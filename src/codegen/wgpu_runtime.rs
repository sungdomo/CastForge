//! Portable WebGPU (`wgpu`) compute execution runtime for emitted WGSL shaders.
//!
//! Enabled via the optional `gpu-wgpu` Cargo feature (`--features gpu-wgpu`). When compiled
//! without `gpu-wgpu`, every entry point returns a clear, non-panicking error instructing the
//! user to rebuild with `--features gpu-wgpu`.

use crate::codegen::{OpProfileRecord, WgslKernelDispatchPlan};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// Environment variable consulted when no explicit `--device` CLI flag is provided.
pub const WGPU_DEVICE_ENV: &str = "CASTFORGE_DEVICE";

/// Return payload for [`benchmark_wgsl_module`]:
/// `(per_repetition_latency_ns, last_output_tensor, optional_stage_op_profiles)`.
pub type WgslBenchmarkOutput = (Vec<Vec<f64>>, Vec<f32>, Option<Vec<OpProfileRecord>>);

/// Return payload for [`benchmark_wgsl_module_with_device`]:
/// `(per_repetition_latency_ns, all_output_tensors, optional_stage_op_profiles, device_info)`.
pub type WgslBenchmarkWithDeviceOutput = (
    Vec<Vec<f64>>,
    Vec<Vec<f32>>,
    Option<Vec<OpProfileRecord>>,
    WgpuDeviceInfo,
);

/// WebGPU alignment (in bytes) required for `resolve_query_set` destination offsets.
pub const WGPU_QUERY_RESOLVE_ALIGNMENT: u64 = 256;

/// Maximum number of compute stages timed by a single WebGPU timestamp `QuerySet`
/// (`QUERY_SET_MAX_QUERIES / 2 = 4096 / 2 = 2048`, since each stage writes begin + end timestamps).
pub const WGPU_MAX_STAGES_PER_QUERY_SET: usize = 2048;

/// Rounds `size` up to the next multiple of `alignment` (which must be a power of two / non-zero).
pub fn align_up_u64(size: u64, alignment: u64) -> Result<u64> {
    if alignment == 0 {
        bail!("Alignment must be non-zero");
    }
    let rem = size % alignment;
    if rem == 0 {
        Ok(size)
    } else {
        size.checked_add(alignment - rem)
            .ok_or_else(|| anyhow::anyhow!("Aligned buffer size overflow"))
    }
}

/// Computes `(chunk_stage_count, resolve_dest_offset_bytes)` pairs and total resolve buffer size
/// for timing `stage_count` stages without exceeding `max_stages_per_query_set` while keeping
/// every `resolve_query_set` destination offset aligned to `WGPU_QUERY_RESOLVE_ALIGNMENT`.
pub fn plan_timestamp_query_chunks(
    stage_count: usize,
    max_stages_per_query_set: usize,
) -> Result<(Vec<(usize, u64)>, u64)> {
    if max_stages_per_query_set == 0 {
        bail!("max_stages_per_query_set must be >= 1");
    }
    let mut chunks = Vec::new();
    let mut offset = 0u64;
    let mut remaining = stage_count;
    while remaining > 0 {
        let count = remaining.min(max_stages_per_query_set);
        let raw_bytes = (count as u64)
            .checked_mul(2)
            .and_then(|q| q.checked_mul(8))
            .ok_or_else(|| anyhow::anyhow!("Timestamp query buffer size overflow"))?;
        let aligned_stride = align_up_u64(raw_bytes, WGPU_QUERY_RESOLVE_ALIGNMENT)?;
        chunks.push((count, offset));
        offset = offset
            .checked_add(aligned_stride)
            .ok_or_else(|| anyhow::anyhow!("Timestamp query resolve offset overflow"))?;
        remaining -= count;
    }
    Ok((chunks, offset))
}

/// Clear diagnostic message returned when an emit-only GPU target is passed to an execution path.
pub fn emit_only_gpu_target_error(target_name: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "GPU target `{target_name}` is emit-only and has no host execution runtime; \
         use `wgsl` (with `--features gpu-wgpu`) for portable GPU execution"
    )
}

/// Result of a read-only `wgpu` Vulkan adapter probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WgpuAdapterProbe {
    /// A compatible Vulkan hardware or software adapter is available on the host.
    Available {
        /// Adapter name reported by the driver (e.g. `"llvmpipe (LLVM 19.1.7, 256 bits)"`).
        name: String,
        /// Graphics backend name (e.g. `"Vulkan"`).
        backend: String,
        /// Device category (e.g. `"DiscreteGpu"`, `"IntegratedGpu"`, `"Cpu"`).
        device_type: String,
        /// Whether the selected adapter is a software/CPU driver (e.g. Mesa Lavapipe).
        is_software: bool,
    },
    /// The `gpu-wgpu` feature is enabled, but no compatible Vulkan adapter was found.
    Unavailable(String),
    /// CastForge was compiled without the optional `gpu-wgpu` Cargo feature.
    FeatureDisabled,
}

/// Adapter compute limits validated against a [`WgslKernelDispatchPlan`] before allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WgpuDispatchLimits {
    /// Maximum number of storage buffers allowed in a single compute shader stage.
    pub max_storage_buffers_per_shader_stage: u32,
    /// Maximum size in bytes of a single storage buffer binding.
    pub max_storage_buffer_binding_size: u64,
    /// Maximum size in bytes of any allocated GPU buffer.
    pub max_buffer_size: u64,
    /// Maximum `@workgroup_size(X)` X-dimension.
    pub max_compute_workgroup_size_x: u32,
    /// Maximum total invocations per compute workgroup.
    pub max_compute_invocations_per_workgroup: u32,
    /// Maximum workgroups dispatched along a single dimension.
    pub max_compute_workgroups_per_dimension: u32,
}

/// Device selection and CPU-fallback policy for `wgpu` execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgpuDeviceOptions {
    /// Optional device selector (`auto`, `vulkan://0`, `cpu://0`, backend name, or adapter-name
    /// substring). `None` behaves identically to `auto`.
    pub device: Option<String>,
    /// Whether `auto` mode (and explicit CPU selectors) may execute on software CPU adapters
    /// such as Mesa Lavapipe. Defaults to `true` for backwards compatibility.
    pub allow_cpu_fallback: bool,
}

impl Default for WgpuDeviceOptions {
    fn default() -> Self {
        Self {
            device: None,
            allow_cpu_fallback: true,
        }
    }
}

impl WgpuDeviceOptions {
    /// Builds [`WgpuDeviceOptions`] from an optional explicit device string, falling back to the
    /// [`WGPU_DEVICE_ENV`] (`CASTFORGE_DEVICE`) environment variable when `device` is `None`.
    pub fn from_arg_or_env(device: Option<&str>, allow_cpu_fallback: bool) -> Self {
        let resolved = device
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                std::env::var(WGPU_DEVICE_ENV)
                    .ok()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty())
            });
        Self {
            device: resolved,
            allow_cpu_fallback,
        }
    }
}

/// Parsed device selector for matching an enumerated `wgpu` adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WgpuDeviceSelector {
    /// Automatically pick the best available hardware GPU, optionally falling back to a CPU
    /// software adapter when `allow_cpu_fallback` is enabled.
    Auto,
    /// Canonical IREE-style device URI (`vulkan://0`, `cpu://0`).
    CanonicalUri {
        /// Lowercase URI scheme (`vulkan`, `cpu`).
        backend: String,
        /// Zero-based adapter index within that scheme.
        index: usize,
    },
    /// Backend-only selector (`vulkan`, `cpu`).
    Backend(String),
    /// Case-insensitive adapter-name substring selector (e.g., `nvidia`, `llvmpipe`).
    NameSubstring(String),
}

/// Structured metadata for an enumerated `wgpu` adapter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WgpuDeviceInfo {
    /// Canonical device URI (e.g., `vulkan://0`, `cpu://0`).
    pub uri: String,
    /// Human-readable adapter name reported by the driver.
    pub name: String,
    /// Lowercase backend identifier (`vulkan`, `noop`, `other`).
    pub backend: String,
    /// Adapter device type (`discrete_gpu`, `integrated_gpu`, `virtual_gpu`, `cpu`, `other`).
    pub device_type: String,
    /// Whether this adapter is a software CPU renderer (e.g., Mesa Lavapipe).
    pub is_cpu: bool,
    /// PCI or platform vendor ID.
    pub vendor_id: u32,
    /// PCI or platform device ID.
    pub device_id: u32,
    /// Driver name reported by `wgpu`.
    pub driver: String,
    /// Additional driver version/build details reported by `wgpu`.
    pub driver_info: String,
    /// Compute dispatch limits supported by this adapter.
    pub limits: WgpuDispatchLimits,
}

/// Output tensors and resolved adapter metadata returned by [`execute_wgsl_module_with_device`].
#[derive(Debug, Clone)]
pub struct WgpuExecutionResult {
    /// First computed output tensor elements (retained for single-output caller compatibility).
    pub outputs: Vec<f32>,
    /// All computed output tensors in return order.
    pub all_outputs: Vec<Vec<f32>>,
    /// Resolved `wgpu` adapter that executed the WGSL kernel.
    pub device: WgpuDeviceInfo,
}

fn is_known_scheme(scheme: &str) -> bool {
    matches!(scheme, "vulkan" | "cpu")
}

/// Parses a device selector string (`auto`, `vulkan://0`, `cpu://0`, backend-only name, or
/// adapter-name substring) into a [`WgpuDeviceSelector`].
pub fn parse_device_selector(raw: &str) -> Result<WgpuDeviceSelector> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return Ok(WgpuDeviceSelector::Auto);
    }
    if let Some((scheme, rest)) = trimmed.split_once("://") {
        let backend = scheme.trim().to_ascii_lowercase();
        if !is_known_scheme(&backend) {
            bail!(
                "Unknown device URI scheme `{scheme}` in `{trimmed}` \
                 (expected `vulkan://N`, `cpu://N`, or `auto`)"
            );
        }
        let idx_str = rest.trim();
        let index = idx_str.parse::<usize>().map_err(|_| {
            anyhow::anyhow!(
                "Invalid device index `{rest}` in device URI `{trimmed}` \
                 (expected non-negative integer)"
            )
        })?;
        return Ok(WgpuDeviceSelector::CanonicalUri { backend, index });
    }
    let lower = trimmed.to_ascii_lowercase();
    if is_known_scheme(&lower) {
        return Ok(WgpuDeviceSelector::Backend(lower));
    }
    Ok(WgpuDeviceSelector::NameSubstring(trimmed.to_string()))
}

/// Formats enumerated adapters into a concise diagnostic list for error messages.
pub fn format_available_adapters(adapters: &[WgpuDeviceInfo]) -> String {
    if adapters.is_empty() {
        return "none detected".to_string();
    }
    adapters
        .iter()
        .map(|a| format!("{} ({}, {}, {})", a.uri, a.name, a.backend, a.device_type))
        .collect::<Vec<_>>()
        .join(", ")
}

fn device_type_rank(device_type: &str, is_cpu: bool) -> u8 {
    if is_cpu || device_type == "cpu" {
        return 4;
    }
    match device_type {
        "discrete_gpu" => 0,
        "integrated_gpu" => 1,
        "virtual_gpu" => 2,
        _ => 3,
    }
}

/// Selects the best matching adapter index from `adapters` according to `options`, returning an
/// actionable error listing all detected adapters if no eligible adapter matches.
pub fn select_adapter_index(
    adapters: &[WgpuDeviceInfo],
    options: &WgpuDeviceOptions,
) -> Result<usize> {
    let raw = options.device.as_deref().unwrap_or("auto");
    let selector = parse_device_selector(raw)?;

    if adapters.is_empty() {
        bail!(
            "No compatible GPU or software adapter found for wgpu WGSL execution \
             (available adapters: none detected). On headless Linux hosts, install a software \
             Vulkan driver such as Mesa Lavapipe (`mesa-vulkan-drivers`)."
        );
    }

    match selector {
        WgpuDeviceSelector::Auto => {
            let best = adapters
                .iter()
                .enumerate()
                .filter(|(_, a)| options.allow_cpu_fallback || !a.is_cpu)
                .min_by_key(|(idx, a)| (device_type_rank(&a.device_type, a.is_cpu), *idx))
                .map(|(idx, _)| idx);
            match best {
                Some(idx) => Ok(idx),
                None => bail!(
                    "No hardware GPU adapter available for `auto` with CPU fallback disabled \
                     (--no-cpu-fallback). Available adapters: {}",
                    format_available_adapters(adapters)
                ),
            }
        }
        WgpuDeviceSelector::CanonicalUri { backend, index } => {
            let target_uri = format!("{backend}://{index}");
            if let Some((idx, adapter)) = adapters
                .iter()
                .enumerate()
                .find(|(_, a)| a.uri == target_uri)
            {
                if adapter.is_cpu && !options.allow_cpu_fallback {
                    bail!(
                        "Device `{target_uri}` ({}) is a software CPU adapter and CPU fallback \
                         is disabled (--no-cpu-fallback). Available adapters: {}",
                        adapter.name,
                        format_available_adapters(adapters)
                    );
                }
                return Ok(idx);
            }
            bail!(
                "No wgpu adapter matched device URI `{target_uri}`. Available adapters: {}",
                format_available_adapters(adapters)
            );
        }
        WgpuDeviceSelector::Backend(backend) => {
            if backend == "cpu" {
                if !options.allow_cpu_fallback {
                    bail!(
                        "Device selector `cpu` targets a software CPU adapter, but CPU fallback \
                         is disabled (--no-cpu-fallback). Available adapters: {}",
                        format_available_adapters(adapters)
                    );
                }
                if let Some((idx, _)) = adapters.iter().enumerate().find(|(_, a)| a.is_cpu) {
                    return Ok(idx);
                }
                bail!(
                    "No software CPU adapter matched device selector `cpu`. \
                     Available adapters: {}",
                    format_available_adapters(adapters)
                );
            }
            let best = adapters
                .iter()
                .enumerate()
                .filter(|(_, a)| a.backend == backend && !a.is_cpu)
                .min_by_key(|(idx, a)| (device_type_rank(&a.device_type, a.is_cpu), *idx))
                .map(|(idx, _)| idx);
            match best {
                Some(idx) => Ok(idx),
                None => bail!(
                    "No hardware wgpu adapter matched backend `{backend}` (software CPU adapters \
                     are not selected implicitly). Available adapters: {}",
                    format_available_adapters(adapters)
                ),
            }
        }
        WgpuDeviceSelector::NameSubstring(needle) => {
            let needle_lower = needle.to_ascii_lowercase();
            let matching: Vec<(usize, &WgpuDeviceInfo)> = adapters
                .iter()
                .enumerate()
                .filter(|(_, a)| a.name.to_ascii_lowercase().contains(&needle_lower))
                .collect();
            if matching.is_empty() {
                bail!(
                    "No wgpu adapter name matched `{needle}`. Available adapters: {}",
                    format_available_adapters(adapters)
                );
            }
            let best = matching
                .into_iter()
                .filter(|(_, a)| options.allow_cpu_fallback || !a.is_cpu)
                .min_by_key(|(idx, a)| (device_type_rank(&a.device_type, a.is_cpu), *idx))
                .map(|(idx, _)| idx);
            match best {
                Some(idx) => Ok(idx),
                None => bail!(
                    "Device selector `{needle}` matched only software CPU adapter(s), but CPU \
                     fallback is disabled (--no-cpu-fallback). Available adapters: {}",
                    format_available_adapters(adapters)
                ),
            }
        }
    }
}

/// Selects the best matching [`WgpuDeviceInfo`] from `adapters` according to `options`.
pub fn select_adapter_from_list<'a>(
    adapters: &'a [WgpuDeviceInfo],
    options: &WgpuDeviceOptions,
) -> Result<&'a WgpuDeviceInfo> {
    let idx = select_adapter_index(adapters, options)?;
    Ok(&adapters[idx])
}

/// Validates a [`WgslKernelDispatchPlan`] against adapter [`WgpuDispatchLimits`], failing fast
/// with an actionable error message if any binding, buffer size, workgroup size, or dispatch
/// extent exceeds the adapter's limits.
pub fn validate_dispatch_plan_limits(
    plan: &WgslKernelDispatchPlan,
    limits: &WgpuDispatchLimits,
) -> Result<()> {
    let binding_count = u32::try_from(plan.bindings.len()).map_err(|_| {
        anyhow::anyhow!(
            "WGSL kernel `{}` storage binding count {} overflows u32",
            plan.kernel_name,
            plan.bindings.len()
        )
    })?;
    if binding_count > limits.max_storage_buffers_per_shader_stage {
        bail!(
            "WGSL kernel `{}` requires {binding_count} storage buffer bindings, exceeding \
             adapter limit max_storage_buffers_per_shader_stage ({})",
            plan.kernel_name,
            limits.max_storage_buffers_per_shader_stage
        );
    }

    for b in &plan.bindings {
        if b.byte_size > limits.max_buffer_size {
            bail!(
                "WGSL kernel `{}` buffer `{}` ({} bytes) exceeds adapter limit \
                 max_buffer_size ({} bytes)",
                plan.kernel_name,
                b.name,
                b.byte_size,
                limits.max_buffer_size
            );
        }
        if b.byte_size > limits.max_storage_buffer_binding_size {
            bail!(
                "WGSL kernel `{}` storage binding `{}` ({} bytes) exceeds adapter limit \
                 max_storage_buffer_binding_size ({} bytes)",
                plan.kernel_name,
                b.name,
                b.byte_size,
                limits.max_storage_buffer_binding_size
            );
        }
    }

    if plan.workgroup_size > limits.max_compute_workgroup_size_x {
        bail!(
            "WGSL kernel `{}` workgroup_size {} exceeds adapter limit \
             max_compute_workgroup_size_x ({})",
            plan.kernel_name,
            plan.workgroup_size,
            limits.max_compute_workgroup_size_x
        );
    }
    if plan.workgroup_size > limits.max_compute_invocations_per_workgroup {
        bail!(
            "WGSL kernel `{}` workgroup_size {} exceeds adapter limit \
             max_compute_invocations_per_workgroup ({})",
            plan.kernel_name,
            plan.workgroup_size,
            limits.max_compute_invocations_per_workgroup
        );
    }

    for stage in &plan.stages {
        if stage.workgroups_x > limits.max_compute_workgroups_per_dimension {
            bail!(
                "WGSL stage `{}` dispatches {} workgroups (extent={}, workgroup_size={}), \
                 exceeding adapter limit max_compute_workgroups_per_dimension ({})",
                stage.entry_point,
                stage.workgroups_x,
                stage.extent,
                plan.workgroup_size,
                limits.max_compute_workgroups_per_dimension
            );
        }
    }

    Ok(())
}

#[cfg(feature = "gpu-wgpu")]
mod imp {
    use super::{
        WGPU_MAX_STAGES_PER_QUERY_SET, WgpuDeviceInfo, WgpuDeviceOptions, WgpuDispatchLimits,
        WgpuExecutionResult, WgslBenchmarkOutput, WgslBenchmarkWithDeviceOutput,
        plan_timestamp_query_chunks, select_adapter_index, validate_dispatch_plan_limits,
    };
    use crate::codegen::{
        OpProfileRecord, TIMING_SOURCE_GPU_TIMESTAMP, TIMING_SOURCE_HOST_SYNC_FALLBACK,
        TargetConfig, WgslBindingKind, WgslCompiledModule, WgslKernelDispatchPlan, WgslStorageType,
        emit_wgsl_module_with_metadata, finalize_op_profile_records, sanitize_ident,
    };
    use crate::ir::Module;
    use anyhow::{Context, Result, anyhow, bail};
    use std::collections::HashMap;
    #[cfg(test)]
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, LazyLock, Mutex, mpsc};
    use std::time::Instant;

    type StageTimedOutputs = (Vec<Vec<f32>>, Vec<f64>, &'static str);

    struct SharedWgpuContext {
        device: wgpu::Device,
        queue: wgpu::Queue,
        device_info: WgpuDeviceInfo,
        adapter_name: String,
        dispatch_limits: WgpuDispatchLimits,
        is_cpu_adapter: bool,
        supports_timestamp_query: bool,
    }

    struct AdapterSnapshot {
        infos: Vec<WgpuDeviceInfo>,
        cache_keys: Vec<String>,
    }

    #[derive(Default)]
    struct ContextCacheState {
        contexts: HashMap<String, Arc<SharedWgpuContext>>,
        adapter_snapshot: Option<AdapterSnapshot>,
    }

    static SHARED_INSTANCE: LazyLock<wgpu::Instance> = LazyLock::new(|| {
        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        })
    });
    static CONTEXT_CACHE: LazyLock<Mutex<ContextCacheState>> =
        LazyLock::new(|| Mutex::new(ContextCacheState::default()));
    // Serialize adapter enumeration, device creation, pipeline compilation, and execution on CPU
    // software adapters (Mesa Lavapipe / LLVM JIT) to avoid concurrent-device/thread crashes.
    // Lock DAG (acyclic):
    //   - `WgpuMutableState` -> `CPU_ADAPTER_LOCK`
    //   - `CONTEXT_CACHE`    -> `CPU_ADAPTER_LOCK`
    static CPU_ADAPTER_LOCK: Mutex<()> = Mutex::new(());
    #[cfg(test)]
    static ADAPTER_ENUMERATION_COUNT: AtomicUsize = AtomicUsize::new(0);
    #[cfg(test)]
    static PROFILED_SUBMIT_COUNT: AtomicUsize = AtomicUsize::new(0);
    #[cfg(test)]
    static PROFILED_POLL_COUNT: AtomicUsize = AtomicUsize::new(0);
    #[cfg(test)]
    static PROFILED_VALIDATION_SCOPE_COUNT: AtomicUsize = AtomicUsize::new(0);

    const EMPTY_STORAGE_BYTES: [u8; 4] = [0u8; 4];

    struct TimestampResources {
        chunks: Vec<(usize, u64)>,
        query_sets: Vec<(u32, wgpu::QuerySet)>,
        resolve_buffer: wgpu::Buffer,
        ts_staging_buffer: wgpu::Buffer,
        total_resolve_bytes: u64,
        validated: bool,
    }

    struct WgpuMutableState {
        staging_buffers: Vec<wgpu::Buffer>,
        upload_scratch: Vec<u8>,
        timestamp_resources: Option<TimestampResources>,
    }

    struct StagingUnmapGuard<'a> {
        buffer: &'a wgpu::Buffer,
    }

    impl Drop for StagingUnmapGuard<'_> {
        fn drop(&mut self) {
            self.buffer.unmap();
        }
    }

    fn backend_to_str(backend: wgpu::Backend) -> &'static str {
        match backend {
            wgpu::Backend::Vulkan => "vulkan",
            wgpu::Backend::Noop => "noop",
            _ => "other",
        }
    }

    fn device_type_to_str(dt: wgpu::DeviceType) -> &'static str {
        match dt {
            wgpu::DeviceType::DiscreteGpu => "discrete_gpu",
            wgpu::DeviceType::IntegratedGpu => "integrated_gpu",
            wgpu::DeviceType::VirtualGpu => "virtual_gpu",
            wgpu::DeviceType::Cpu => "cpu",
            wgpu::DeviceType::Other => "other",
        }
    }

    fn limits_from_wgpu(limits: &wgpu::Limits) -> WgpuDispatchLimits {
        WgpuDispatchLimits {
            max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
        }
    }

    fn adapter_signature_key(info: &WgpuDeviceInfo) -> String {
        format!(
            "{}|{:04x}|{:04x}|{}|{}|{}|{}",
            info.backend,
            info.vendor_id,
            info.device_id,
            info.device_type,
            info.name,
            info.driver,
            info.driver_info
        )
    }

    fn enumerate_adapters_with_info(
        instance: &wgpu::Instance,
    ) -> Vec<(wgpu::Adapter, WgpuDeviceInfo, String)> {
        #[cfg(test)]
        ADAPTER_ENUMERATION_COUNT.fetch_add(1, Ordering::SeqCst);
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
        let mut scheme_counts: HashMap<&'static str, usize> = HashMap::new();
        let mut sig_counts: HashMap<String, usize> = HashMap::new();
        let mut out = Vec::with_capacity(adapters.len());

        for adapter in adapters {
            let info = adapter.get_info();
            let backend_str = backend_to_str(info.backend);
            let is_cpu = info.device_type == wgpu::DeviceType::Cpu;
            let scheme = if is_cpu { "cpu" } else { backend_str };
            let next_idx = scheme_counts.entry(scheme).or_insert(0);
            let uri = format!("{scheme}://{}", *next_idx);
            *next_idx += 1;

            let adapter_limits = adapter.limits();
            let device_info = WgpuDeviceInfo {
                uri,
                name: info.name,
                backend: backend_str.to_string(),
                device_type: device_type_to_str(info.device_type).to_string(),
                is_cpu,
                vendor_id: info.vendor,
                device_id: info.device,
                driver: info.driver,
                driver_info: info.driver_info,
                limits: limits_from_wgpu(&adapter_limits),
            };
            let sig = adapter_signature_key(&device_info);
            let ordinal = sig_counts.entry(sig.clone()).or_insert(0);
            let cache_key = format!("{sig}|{}", *ordinal);
            *ordinal += 1;
            out.push((adapter, device_info, cache_key));
        }

        out
    }

    /// Enumerates all live Vulkan `wgpu` adapters on the host and refreshes the cached adapter
    /// snapshot.
    pub fn list_wgpu_devices() -> Result<Vec<WgpuDeviceInfo>> {
        let mut cache_guard = CONTEXT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let _cpu_guard = CPU_ADAPTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let enumerated = enumerate_adapters_with_info(&SHARED_INSTANCE);
        let mut infos = Vec::with_capacity(enumerated.len());
        let mut cache_keys = Vec::with_capacity(enumerated.len());
        for (_, info, key) in enumerated {
            infos.push(info);
            cache_keys.push(key);
        }
        cache_guard.adapter_snapshot = Some(AdapterSnapshot {
            infos: infos.clone(),
            cache_keys,
        });
        Ok(infos)
    }

    fn resolve_shared_wgpu_context(options: &WgpuDeviceOptions) -> Result<Arc<SharedWgpuContext>> {
        // Hold CONTEXT_CACHE across lookup and device creation (CONTEXT_CACHE -> CPU_ADAPTER_LOCK)
        // so concurrent cold compiles cannot double-initialize the same adapter. Errors are never
        // cached so transient failures remain retryable.
        let mut cache_guard = CONTEXT_CACHE.lock().unwrap_or_else(|e| e.into_inner());

        if let Some(snapshot) = &cache_guard.adapter_snapshot
            && let Ok(selected_idx) = select_adapter_index(&snapshot.infos, options)
            && let Some(cache_key) = snapshot.cache_keys.get(selected_idx)
            && let Some(existing) = cache_guard.contexts.get(cache_key)
        {
            return Ok(Arc::clone(existing));
        }

        let _cpu_guard = CPU_ADAPTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        let mut enumerated = enumerate_adapters_with_info(&SHARED_INSTANCE);
        let infos: Vec<WgpuDeviceInfo> = enumerated.iter().map(|(_, i, _)| i.clone()).collect();
        let cache_keys: Vec<String> = enumerated.iter().map(|(_, _, k)| k.clone()).collect();
        cache_guard.adapter_snapshot = Some(AdapterSnapshot {
            infos: infos.clone(),
            cache_keys,
        });
        let selected_idx = select_adapter_index(&infos, options)?;
        let (adapter, mut device_info, cache_key) = enumerated.swap_remove(selected_idx);

        if let Some(existing) = cache_guard.contexts.get(&cache_key) {
            return Ok(Arc::clone(existing));
        }

        let adapter_name = format!("{} ({})", device_info.name, device_info.backend);
        let is_cpu_adapter = device_info.is_cpu;
        let adapter_limits = adapter.limits();
        let supports_timestamp_query = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let required_features = if supports_timestamp_query {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("castforge_wgpu_device"),
            required_features,
            required_limits: adapter_limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            ..wgpu::DeviceDescriptor::default()
        }))
        .map_err(|e| {
            anyhow!(
                "Failed to create wgpu device on `{}` ({adapter_name}): {e}",
                device_info.uri
            )
        })?;

        let dispatch_limits = limits_from_wgpu(&device.limits());
        device_info.limits = dispatch_limits;

        let new_ctx = Arc::new(SharedWgpuContext {
            device,
            queue,
            device_info,
            adapter_name,
            dispatch_limits,
            is_cpu_adapter,
            supports_timestamp_query,
        });
        cache_guard.contexts.insert(cache_key, Arc::clone(&new_ctx));
        Ok(new_ctx)
    }

    struct OutputBufferEntry {
        output_index: usize,
        storage_type: WgslStorageType,
        elem_count: usize,
        byte_size: u64,
        needs_zero_init: bool,
        buffer: wgpu::Buffer,
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    struct EncodeCommandStats {
        clear_buffer_calls: usize,
        compute_pass_count: usize,
        bind_group_set_calls: usize,
        pipeline_set_calls: usize,
        dispatch_calls: usize,
    }

    /// Compiled, reusable `wgpu` compute pipeline and storage buffers for a WGSL kernel.
    pub struct WgpuExecutor {
        device_info: WgpuDeviceInfo,
        adapter_name: String,
        device: wgpu::Device,
        queue: wgpu::Queue,
        is_cpu_adapter: bool,
        supports_timestamp_query: bool,
        plan: WgslKernelDispatchPlan,
        pipelines: Vec<wgpu::ComputePipeline>,
        empty_bind_groups: Vec<wgpu::BindGroup>,
        bind_group: wgpu::BindGroup,
        input_buffers: Vec<(usize, WgslStorageType, usize, wgpu::Buffer)>,
        #[allow(dead_code)]
        const_buffers: Vec<wgpu::Buffer>,
        workspace_buffers: Vec<(bool, wgpu::Buffer)>,
        output_buffers: Vec<OutputBufferEntry>,
        state: Mutex<WgpuMutableState>,
    }

    impl WgpuExecutor {
        /// Lowers `module` to WGSL, validates adapter limits, and compiles compute pipelines once
        /// using the default (`auto`) device selection policy.
        pub fn compile(
            module: &Module,
            config: &TargetConfig,
            func_name: Option<&str>,
        ) -> Result<Self> {
            Self::compile_with_device(module, config, func_name, &WgpuDeviceOptions::default())
        }

        /// Lowers `module` to WGSL, resolves the requested `wgpu` adapter, validates adapter
        /// limits, and compiles compute pipelines once.
        pub fn compile_with_device(
            module: &Module,
            config: &TargetConfig,
            func_name: Option<&str>,
            device_options: &WgpuDeviceOptions,
        ) -> Result<Self> {
            let compiled = emit_wgsl_module_with_metadata(module, config)?;
            Self::compile_from_compiled_module(&compiled, func_name, device_options)
        }

        fn compile_from_compiled_module(
            compiled: &WgslCompiledModule,
            func_name: Option<&str>,
            device_options: &WgpuDeviceOptions,
        ) -> Result<Self> {
            if compiled.kernels.is_empty() {
                bail!("Module emitted no WGSL kernels for wgpu execution");
            }
            let plan = select_kernel_plan(&compiled.kernels, func_name)?.clone();
            if plan.stages.is_empty() {
                bail!(
                    "WGSL kernel `{}` has no compute stages to dispatch",
                    plan.kernel_name
                );
            }

            let ctx = resolve_shared_wgpu_context(device_options)?;
            validate_dispatch_plan_limits(&plan, &ctx.dispatch_limits)?;

            let _guard = ctx
                .is_cpu_adapter
                .then(|| CPU_ADAPTER_LOCK.lock().unwrap_or_else(|e| e.into_inner()));
            let device = ctx.device.clone();
            let queue = ctx.queue.clone();
            let device_info = ctx.device_info.clone();
            let adapter_name = ctx.adapter_name.clone();
            let is_cpu_adapter = ctx.is_cpu_adapter;
            let supports_timestamp_query = ctx.supports_timestamp_query;

            let shader = create_validated_shader(&device, &compiled.shader_source)?;

            let layout_entries: Vec<wgpu::BindGroupLayoutEntry> = plan
                .bindings
                .iter()
                .map(|b| wgpu::BindGroupLayoutEntry {
                    binding: b.binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage {
                            read_only: b.read_only,
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();

            let bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("castforge_wgsl_bgl"),
                    entries: &layout_entries,
                });

            let mut empty_bgls = Vec::with_capacity(plan.group as usize);
            let mut empty_bind_groups = Vec::with_capacity(plan.group as usize);
            for g in 0..plan.group {
                let empty_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("castforge_wgsl_empty_bgl"),
                    entries: &[],
                });
                let empty_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("castforge_wgsl_empty_bg"),
                    layout: &empty_bgl,
                    entries: &[],
                });
                let _ = g;
                empty_bgls.push(empty_bgl);
                empty_bind_groups.push(empty_bg);
            }

            let mut all_bgls: Vec<Option<&wgpu::BindGroupLayout>> =
                empty_bgls.iter().map(Some).collect();
            all_bgls.push(Some(&bind_group_layout));

            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("castforge_wgsl_pipeline_layout"),
                bind_group_layouts: &all_bgls,
                immediate_size: 0,
            });

            let mut pipelines = Vec::with_capacity(plan.stages.len());
            for stage in &plan.stages {
                let pipeline = create_validated_pipeline(
                    &device,
                    &pipeline_layout,
                    &shader,
                    &stage.entry_point,
                )?;
                pipelines.push(pipeline);
            }

            let mut input_buffers = Vec::new();
            let mut const_buffers = Vec::new();
            let mut workspace_buffers = Vec::new();
            let mut output_buffers = Vec::new();
            let mut binding_refs: Vec<(u32, wgpu::Buffer)> =
                Vec::with_capacity(plan.bindings.len());

            for b in &plan.bindings {
                let usage = match b.kind {
                    WgslBindingKind::Input { .. } => {
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
                    }
                    WgslBindingKind::Constants => {
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
                    }
                    WgslBindingKind::Arena | WgslBindingKind::Workspace => {
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
                    }
                    WgslBindingKind::Output { .. } => {
                        wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST
                    }
                };
                let buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&b.name),
                    size: b.byte_size,
                    usage,
                    mapped_at_creation: false,
                });
                if matches!(b.kind, WgslBindingKind::Constants) {
                    if plan.const_buffer_data.len() as u64 != b.byte_size {
                        bail!(
                            "WGSL kernel `{}` constant buffer `{}` byte size mismatch: \
                             descriptor expects {} bytes, payload has {} bytes",
                            plan.kernel_name,
                            b.name,
                            b.byte_size,
                            plan.const_buffer_data.len()
                        );
                    }
                    queue.write_buffer(&buf, 0, &plan.const_buffer_data);
                }
                binding_refs.push((b.binding, buf));
            }

            let bind_group_entries: Vec<wgpu::BindGroupEntry<'_>> = binding_refs
                .iter()
                .map(|(binding, buf)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: buf.as_entire_binding(),
                })
                .collect();
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("castforge_wgsl_bg"),
                layout: &bind_group_layout,
                entries: &bind_group_entries,
            });

            for (desc, (_, buf)) in plan.bindings.iter().zip(binding_refs) {
                match desc.kind {
                    WgslBindingKind::Input { param_index } => {
                        input_buffers.push((param_index, desc.storage_type, desc.elem_count, buf));
                    }
                    WgslBindingKind::Constants => {
                        const_buffers.push(buf);
                    }
                    WgslBindingKind::Arena | WgslBindingKind::Workspace => {
                        workspace_buffers.push((desc.needs_zero_init, buf));
                    }
                    WgslBindingKind::Output { output_index } => {
                        output_buffers.push(OutputBufferEntry {
                            output_index,
                            storage_type: desc.storage_type,
                            elem_count: desc.elem_count,
                            byte_size: desc.byte_size,
                            needs_zero_init: desc.needs_zero_init,
                            buffer: buf,
                        });
                    }
                }
            }

            if output_buffers.is_empty() {
                bail!(
                    "WGSL kernel `{}` dispatch plan has no output buffer binding",
                    plan.kernel_name
                );
            }
            output_buffers.sort_by_key(|o| o.output_index);

            let staging_buffers: Vec<wgpu::Buffer> = output_buffers
                .iter()
                .map(|out| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(&format!("castforge_wgsl_readback_{}", out.output_index)),
                        size: out.byte_size,
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    })
                })
                .collect();

            Ok(Self {
                device_info,
                adapter_name,
                device,
                queue,
                is_cpu_adapter,
                supports_timestamp_query,
                plan,
                pipelines,
                empty_bind_groups,
                bind_group,
                input_buffers,
                const_buffers,
                workspace_buffers,
                output_buffers,
                state: Mutex::new(WgpuMutableState {
                    staging_buffers,
                    upload_scratch: Vec::new(),
                    timestamp_resources: None,
                }),
            })
        }

        /// Returns the compiled WGSL kernel dispatch plan.
        pub fn plan(&self) -> &WgslKernelDispatchPlan {
            &self.plan
        }

        /// Returns the human-readable name and backend of the active `wgpu` adapter.
        pub fn adapter_name(&self) -> &str {
            &self.adapter_name
        }

        /// Returns `true` when the active `wgpu` device supports GPU timestamp queries.
        pub fn supports_timestamp_query(&self) -> bool {
            self.supports_timestamp_query
        }

        /// Returns the canonical URI of the active `wgpu` adapter (e.g., `vulkan://0`, `cpu://0`).
        pub fn device_uri(&self) -> &str {
            &self.device_info.uri
        }

        /// Returns structured metadata for the active `wgpu` adapter.
        pub fn device_info(&self) -> &WgpuDeviceInfo {
            &self.device_info
        }

        /// Uploads `inputs`, dispatches all ordered WGSL compute stages in one submission,
        /// synchronizes completion, and reads back all output tensors in order.
        pub fn execute_all(&self, inputs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
            let mut state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            self.upload_inputs_locked(inputs, &mut state.upload_scratch)?;

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("castforge_wgsl_encoder"),
                });
            let _ = self.encode_compute_stages(&mut encoder)?;
            self.encode_staging_copies(&mut encoder, &state.staging_buffers);
            self.queue.submit(std::iter::once(encoder.finish()));

            self.map_and_decode_staging_all(&state.staging_buffers)
        }

        /// Uploads `inputs`, dispatches all ordered WGSL compute stages, synchronizes completion,
        /// and reads back the first output tensor.
        pub fn execute(&self, inputs: &[Vec<f32>]) -> Result<Vec<f32>> {
            let mut outputs = self.execute_all(inputs)?;
            outputs.drain(..1).next().ok_or_else(|| {
                anyhow!(
                    "WGSL kernel `{}` produced no output tensors",
                    self.plan.kernel_name
                )
            })
        }

        /// Uploads pre-encoded little-endian storage byte slices matching each input binding's
        /// [`WgslStorageType`], dispatches all ordered WGSL compute stages in one submission,
        /// synchronizes completion, and reads back raw storage bytes for all output tensors in
        /// order.
        pub fn execute_raw_bytes_all(&self, inputs: &[&[u8]]) -> Result<Vec<Vec<u8>>> {
            let state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            self.upload_raw_bytes_locked(inputs)?;

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("castforge_wgsl_raw_encoder"),
                });
            let _ = self.encode_compute_stages(&mut encoder)?;
            self.encode_staging_copies(&mut encoder, &state.staging_buffers);
            self.queue.submit(std::iter::once(encoder.finish()));

            self.map_and_read_staging_raw_all(&state.staging_buffers)
        }

        /// Uploads pre-encoded little-endian storage byte slices, dispatches all ordered WGSL
        /// compute stages, and passes each mapped output staging slice directly to `on_output`
        /// without allocating intermediate `Vec<u8>` host buffers.
        pub fn execute_raw_bytes_with<F>(&self, inputs: &[&[u8]], on_output: F) -> Result<()>
        where
            F: FnMut(usize, &[u8], WgslStorageType) -> Result<()>,
        {
            let state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            self.upload_raw_bytes_locked(inputs)?;

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("castforge_wgsl_raw_into_encoder"),
                });
            let _ = self.encode_compute_stages(&mut encoder)?;
            self.encode_staging_copies(&mut encoder, &state.staging_buffers);
            self.queue.submit(std::iter::once(encoder.finish()));

            self.with_mapped_staging_raw_all(&state.staging_buffers, on_output)
        }

        /// Uploads pre-encoded little-endian storage byte slices matching each input binding's
        /// [`WgslStorageType`], dispatches all ordered WGSL compute stages, synchronizes
        /// completion, and reads back raw storage bytes for the first output tensor.
        pub fn execute_raw_bytes(&self, inputs: &[&[u8]]) -> Result<Vec<u8>> {
            let mut outputs = self.execute_raw_bytes_all(inputs)?;
            outputs.drain(..1).next().ok_or_else(|| {
                anyhow!(
                    "WGSL kernel `{}` produced no output tensors",
                    self.plan.kernel_name
                )
            })
        }

        fn lock_cpu_adapter(&self) -> Option<std::sync::MutexGuard<'static, ()>> {
            self.is_cpu_adapter
                .then(|| CPU_ADAPTER_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
        }

        fn lock_state(&self) -> std::sync::MutexGuard<'_, WgpuMutableState> {
            self.state.lock().unwrap_or_else(|e| e.into_inner())
        }

        fn upload_inputs(&self, inputs: &[Vec<f32>]) -> Result<()> {
            let mut state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            self.upload_inputs_locked(inputs, &mut state.upload_scratch)
        }

        fn upload_inputs_locked(
            &self,
            inputs: &[Vec<f32>],
            upload_scratch: &mut Vec<u8>,
        ) -> Result<()> {
            if inputs.len() != self.input_buffers.len() {
                bail!(
                    "WGSL kernel `{}` expects {} input tensor(s), got {}",
                    self.plan.kernel_name,
                    self.input_buffers.len(),
                    inputs.len()
                );
            }

            for (param_index, storage_type, expected_elems, buf) in &self.input_buffers {
                let vals = inputs.get(*param_index).ok_or_else(|| {
                    anyhow!(
                        "Missing input tensor at parameter index {param_index} for WGSL \
                         kernel `{}`",
                        self.plan.kernel_name
                    )
                })?;
                if vals.len() != *expected_elems {
                    bail!(
                        "WGSL kernel `{}` input[{param_index}] element count mismatch: \
                         expected {expected_elems}, got {}",
                        self.plan.kernel_name,
                        vals.len()
                    );
                }
                let bytes = encode_f32_to_storage_bytes(vals, *storage_type, upload_scratch);
                self.queue.write_buffer(buf, 0, bytes);
            }
            Ok(())
        }

        fn upload_raw_bytes_locked(&self, inputs: &[&[u8]]) -> Result<()> {
            if inputs.len() != self.input_buffers.len() {
                bail!(
                    "WGSL kernel `{}` expects {} input tensor(s), got {}",
                    self.plan.kernel_name,
                    self.input_buffers.len(),
                    inputs.len()
                );
            }

            for (param_index, storage_type, expected_elems, buf) in &self.input_buffers {
                let raw = inputs.get(*param_index).ok_or_else(|| {
                    anyhow!(
                        "Missing input tensor at parameter index {param_index} for WGSL \
                         kernel `{}`",
                        self.plan.kernel_name
                    )
                })?;
                let elem_size = storage_type.byte_size();
                if !raw.len().is_multiple_of(elem_size) {
                    bail!(
                        "WGSL kernel `{}` input[{param_index}] byte length {} is not aligned to \
                         {elem_size}-byte `{}` storage element size",
                        self.plan.kernel_name,
                        raw.len(),
                        storage_type_label(*storage_type)
                    );
                }
                let expected_bytes = expected_elems.checked_mul(elem_size).ok_or_else(|| {
                    anyhow!(
                        "WGSL kernel `{}` input[{param_index}] element count {expected_elems} \
                         overflows byte size",
                        self.plan.kernel_name
                    )
                })?;
                if raw.len() != expected_bytes {
                    bail!(
                        "WGSL kernel `{}` input[{param_index}] byte length mismatch for `{}` \
                         storage: expected {expected_bytes} byte(s) ({expected_elems} \
                         element(s)), got {}",
                        self.plan.kernel_name,
                        storage_type_label(*storage_type),
                        raw.len()
                    );
                }
                let upload_bytes = if raw.is_empty() {
                    &EMPTY_STORAGE_BYTES
                } else {
                    *raw
                };
                self.queue.write_buffer(buf, 0, upload_bytes);
            }
            Ok(())
        }

        fn has_buffers_to_clear(&self) -> bool {
            self.workspace_buffers
                .iter()
                .any(|(needs_zero_init, _)| *needs_zero_init)
                || self.output_buffers.iter().any(|out| out.needs_zero_init)
        }

        fn clear_required_buffers(&self, encoder: &mut wgpu::CommandEncoder) -> usize {
            let mut cleared = 0usize;
            for (needs_zero_init, ws_buf) in &self.workspace_buffers {
                if *needs_zero_init {
                    encoder.clear_buffer(ws_buf, 0, None);
                    cleared += 1;
                }
            }
            for out in &self.output_buffers {
                if out.needs_zero_init {
                    encoder.clear_buffer(&out.buffer, 0, None);
                    cleared += 1;
                }
            }
            cleared
        }

        fn encode_compute_stages(
            &self,
            encoder: &mut wgpu::CommandEncoder,
        ) -> Result<EncodeCommandStats> {
            let clear_buffer_calls = self.clear_required_buffers(encoder);
            if self.plan.stages.is_empty() {
                return Ok(EncodeCommandStats {
                    clear_buffer_calls,
                    ..EncodeCommandStats::default()
                });
            }

            let mut stats = EncodeCommandStats {
                clear_buffer_calls,
                compute_pass_count: 1,
                bind_group_set_calls: 0,
                pipeline_set_calls: 0,
                dispatch_calls: 0,
            };
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&self.plan.kernel_name),
                timestamp_writes: None,
            });
            for (g_idx, empty_bg) in self.empty_bind_groups.iter().enumerate() {
                let g = u32::try_from(g_idx).map_err(|_| anyhow!("Bind group overflow"))?;
                pass.set_bind_group(g, empty_bg, &[]);
                stats.bind_group_set_calls += 1;
            }
            pass.set_bind_group(self.plan.group, &self.bind_group, &[]);
            stats.bind_group_set_calls += 1;

            for (stage, pipeline) in self.plan.stages.iter().zip(self.pipelines.iter()) {
                pass.set_pipeline(pipeline);
                stats.pipeline_set_calls += 1;
                pass.dispatch_workgroups(stage.workgroups_x, 1, 1);
                stats.dispatch_calls += 1;
            }
            Ok(stats)
        }

        fn dispatch_and_sync(&self) -> Result<()> {
            let _state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("castforge_wgsl_encoder"),
                });
            let _ = self.encode_compute_stages(&mut encoder)?;
            self.queue.submit(std::iter::once(encoder.finish()));
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| anyhow!("wgpu device poll failed: {e}"))?;
            Ok(())
        }

        fn readback_outputs_all(&self) -> Result<Vec<Vec<f32>>> {
            let state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            self.submit_staging_copies(&state.staging_buffers, "castforge_wgsl_readback_encoder");

            self.map_and_decode_staging_all(&state.staging_buffers)
        }

        /// Executes all WGSL compute stages with per-stage timing, using GPU timestamp queries
        /// when `TIMESTAMP_QUERY` is supported or falling back to per-stage host synchronization,
        /// and returns all output tensors in order alongside stage profile records.
        pub fn execute_profiled_all(
            &self,
            inputs: &[Vec<f32>],
        ) -> Result<(Vec<Vec<f32>>, Vec<OpProfileRecord>)> {
            let (outputs, stage_ns, timing_source) =
                self.execute_with_stage_timings(inputs, self.supports_timestamp_query)?;
            let calls = vec![1u64; stage_ns.len()];
            let records = build_stage_profile_records(
                &self.plan,
                &calls,
                &stage_ns,
                &stage_ns,
                Some(timing_source),
            );
            Ok((outputs, records))
        }

        /// Executes all WGSL compute stages with per-stage timing, using GPU timestamp queries
        /// when `TIMESTAMP_QUERY` is supported or falling back to per-stage host synchronization.
        pub fn execute_profiled(
            &self,
            inputs: &[Vec<f32>],
        ) -> Result<(Vec<f32>, Vec<OpProfileRecord>)> {
            let (outputs, records) = self.execute_profiled_all(inputs)?;
            let first = outputs.into_iter().next().ok_or_else(|| {
                anyhow!(
                    "WGSL kernel `{}` produced no output tensors",
                    self.plan.kernel_name
                )
            })?;
            Ok((first, records))
        }

        /// Executes all WGSL compute stages using the host-side per-stage synchronization fallback
        /// and returns all output tensors in order alongside stage profile records.
        pub fn execute_profiled_host_fallback_all(
            &self,
            inputs: &[Vec<f32>],
        ) -> Result<(Vec<Vec<f32>>, Vec<OpProfileRecord>)> {
            let (outputs, stage_ns, timing_source) =
                self.execute_with_stage_timings(inputs, false)?;
            let calls = vec![1u64; stage_ns.len()];
            let records = build_stage_profile_records(
                &self.plan,
                &calls,
                &stage_ns,
                &stage_ns,
                Some(timing_source),
            );
            Ok((outputs, records))
        }

        /// Executes all WGSL compute stages using the host-side per-stage synchronization fallback.
        pub fn execute_profiled_host_fallback(
            &self,
            inputs: &[Vec<f32>],
        ) -> Result<(Vec<f32>, Vec<OpProfileRecord>)> {
            let (outputs, records) = self.execute_profiled_host_fallback_all(inputs)?;
            let first = outputs.into_iter().next().ok_or_else(|| {
                anyhow!(
                    "WGSL kernel `{}` produced no output tensors",
                    self.plan.kernel_name
                )
            })?;
            Ok((first, records))
        }

        fn execute_with_stage_timings(
            &self,
            inputs: &[Vec<f32>],
            use_gpu_timestamps: bool,
        ) -> Result<StageTimedOutputs> {
            let mut state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            self.upload_inputs_locked(inputs, &mut state.upload_scratch)?;

            self.execute_profiled_with_locked(
                &mut state,
                use_gpu_timestamps,
                decode_storage_bytes_to_f32,
            )
        }

        /// Uploads pre-encoded little-endian storage byte slices matching each input binding's
        /// [`WgslStorageType`], executes all ordered WGSL compute stages with per-stage timing
        /// (GPU `TIMESTAMP_QUERY` when supported, or serialized host-sync fallback), and returns
        /// raw output storage bytes alongside stage [`OpProfileRecord`]s.
        pub fn execute_raw_bytes_profiled_all(
            &self,
            inputs: &[&[u8]],
        ) -> Result<(Vec<Vec<u8>>, Vec<OpProfileRecord>)> {
            let mut state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            self.upload_raw_bytes_locked(inputs)?;

            let (outputs, stage_ns, timing_source) = self.execute_profiled_with_locked(
                &mut state,
                self.supports_timestamp_query,
                |mapped, elem_count, storage_type| {
                    Ok(validated_mapped_staging_slice(mapped, elem_count, storage_type)?.to_vec())
                },
            )?;
            let calls = vec![1u64; stage_ns.len()];
            let records = build_stage_profile_records(
                &self.plan,
                &calls,
                &stage_ns,
                &stage_ns,
                Some(timing_source),
            );
            Ok((outputs, records))
        }

        /// Uploads pre-encoded little-endian storage byte slices, executes all ordered WGSL
        /// compute stages with per-stage timing, passes each mapped output staging slice directly
        /// to `on_output`, and returns stage [`OpProfileRecord`]s.
        pub fn execute_raw_bytes_profiled_with<F>(
            &self,
            inputs: &[&[u8]],
            mut on_output: F,
        ) -> Result<Vec<OpProfileRecord>>
        where
            F: FnMut(usize, &[u8], WgslStorageType) -> Result<()>,
        {
            let mut state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            self.upload_raw_bytes_locked(inputs)?;

            let mut idx = 0usize;
            let (_, stage_ns, timing_source) = self.execute_profiled_with_locked(
                &mut state,
                self.supports_timestamp_query,
                |mapped, elem_count, storage_type| {
                    let out_idx = idx;
                    idx += 1;
                    let slice = validated_mapped_staging_slice(mapped, elem_count, storage_type)?;
                    on_output(out_idx, slice, storage_type)
                },
            )?;

            let calls = vec![1u64; stage_ns.len()];
            let records = build_stage_profile_records(
                &self.plan,
                &calls,
                &stage_ns,
                &stage_ns,
                Some(timing_source),
            );
            Ok(records)
        }

        fn dispatch_and_sync_profiled(&self) -> Result<(Vec<f64>, &'static str)> {
            let mut state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            self.dispatch_profiled_locked(&mut state, self.supports_timestamp_query)
        }

        fn execute_profiled_with_locked<T, F>(
            &self,
            state: &mut WgpuMutableState,
            use_gpu_timestamps: bool,
            decode: F,
        ) -> Result<(Vec<T>, Vec<f64>, &'static str)>
        where
            F: FnMut(&[u8], usize, WgslStorageType) -> Result<T>,
        {
            let period_ns = f64::from(self.queue.get_timestamp_period());
            if use_gpu_timestamps
                && self.supports_timestamp_query
                && period_ns.is_finite()
                && period_ns > 0.0
            {
                let (outputs, stage_ns) =
                    self.dispatch_with_gpu_timestamps_with_locked(state, period_ns, true, decode)?;
                Ok((outputs, stage_ns, TIMING_SOURCE_GPU_TIMESTAMP))
            } else {
                let stage_ns = self.execute_with_host_stage_timings_locked()?;
                #[cfg(test)]
                PROFILED_SUBMIT_COUNT.fetch_add(1, Ordering::SeqCst);
                self.submit_staging_copies(
                    &state.staging_buffers,
                    "castforge_wgsl_readback_encoder",
                );

                let outputs = self.with_mapped_staging_all(&state.staging_buffers, decode)?;
                Ok((outputs, stage_ns, TIMING_SOURCE_HOST_SYNC_FALLBACK))
            }
        }

        fn dispatch_profiled_locked(
            &self,
            state: &mut WgpuMutableState,
            use_gpu_timestamps: bool,
        ) -> Result<(Vec<f64>, &'static str)> {
            let period_ns = f64::from(self.queue.get_timestamp_period());
            if use_gpu_timestamps
                && self.supports_timestamp_query
                && period_ns.is_finite()
                && period_ns > 0.0
            {
                let stage_ns = self.dispatch_with_gpu_timestamps_locked(state, period_ns)?;
                Ok((stage_ns, TIMING_SOURCE_GPU_TIMESTAMP))
            } else {
                let stage_ns = self.execute_with_host_stage_timings_locked()?;
                Ok((stage_ns, TIMING_SOURCE_HOST_SYNC_FALLBACK))
            }
        }

        fn ensure_timestamp_resources<'a>(
            &self,
            slot: &'a mut Option<TimestampResources>,
        ) -> Result<&'a mut TimestampResources> {
            if slot.is_none() {
                let max_stages =
                    ((wgpu::QUERY_SET_MAX_QUERIES / 2) as usize).min(WGPU_MAX_STAGES_PER_QUERY_SET);
                let (chunks, total_resolve_bytes) =
                    plan_timestamp_query_chunks(self.plan.stages.len(), max_stages)?;

                let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
                let resolve_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("castforge_wgsl_ts_resolve"),
                    size: total_resolve_bytes,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let ts_staging_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("castforge_wgsl_ts_staging"),
                    size: total_resolve_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut query_sets = Vec::with_capacity(chunks.len());
                for &(chunk_stages, _) in &chunks {
                    let query_count = u32::try_from(chunk_stages * 2)
                        .map_err(|_| anyhow!("Timestamp query count overflow"))?;
                    let query_set = self.device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some("castforge_wgsl_timestamps"),
                        ty: wgpu::QueryType::Timestamp,
                        count: query_count,
                    });
                    query_sets.push((query_count, query_set));
                }
                if let Some(err) = pollster::block_on(scope.pop()) {
                    bail!("Failed to allocate wgpu timestamp query resources: {err}");
                }
                *slot = Some(TimestampResources {
                    chunks,
                    query_sets,
                    resolve_buffer,
                    ts_staging_buffer,
                    total_resolve_bytes,
                    validated: false,
                });
            }
            slot.as_mut()
                .ok_or_else(|| anyhow!("Failed to initialize wgpu timestamp resources"))
        }

        fn dispatch_with_gpu_timestamps_locked(
            &self,
            state: &mut WgpuMutableState,
            period_ns: f64,
        ) -> Result<Vec<f64>> {
            let (_, stage_ns) = self.dispatch_with_gpu_timestamps_with_locked(
                state,
                period_ns,
                false,
                |_, _, _| Ok(()),
            )?;
            Ok(stage_ns)
        }

        fn dispatch_with_gpu_timestamps_with_locked<T, F>(
            &self,
            state: &mut WgpuMutableState,
            period_ns: f64,
            copy_outputs: bool,
            mut decode: F,
        ) -> Result<(Vec<T>, Vec<f64>)>
        where
            F: FnMut(&[u8], usize, WgslStorageType) -> Result<T>,
        {
            let staging_buffers: &[wgpu::Buffer] = if copy_outputs {
                &state.staging_buffers
            } else {
                &[]
            };
            let ts = self.ensure_timestamp_resources(&mut state.timestamp_resources)?;

            let validation_scope = (!ts.validated).then(|| {
                #[cfg(test)]
                PROFILED_VALIDATION_SCOPE_COUNT.fetch_add(1, Ordering::SeqCst);
                self.device.push_error_scope(wgpu::ErrorFilter::Validation)
            });

            let cmd_result = (|| -> Result<wgpu::CommandBuffer> {
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("castforge_wgsl_profiled_encoder"),
                        });

                let _ = self.clear_required_buffers(&mut encoder);

                let mut stage_cursor = 0usize;
                for (&(chunk_stages, dest_offset), &(query_count, ref query_set)) in
                    ts.chunks.iter().zip(ts.query_sets.iter())
                {
                    for local_idx in 0..chunk_stages {
                        let stage = &self.plan.stages[stage_cursor + local_idx];
                        let pipeline = &self.pipelines[stage_cursor + local_idx];
                        let begin_idx = u32::try_from(local_idx * 2)
                            .map_err(|_| anyhow!("Timestamp begin index overflow"))?;
                        let end_idx = begin_idx + 1;
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some(&stage.entry_point),
                            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                                query_set,
                                beginning_of_pass_write_index: Some(begin_idx),
                                end_of_pass_write_index: Some(end_idx),
                            }),
                        });
                        pass.set_pipeline(pipeline);
                        for (g_idx, empty_bg) in self.empty_bind_groups.iter().enumerate() {
                            let g =
                                u32::try_from(g_idx).map_err(|_| anyhow!("Bind group overflow"))?;
                            pass.set_bind_group(g, empty_bg, &[]);
                        }
                        pass.set_bind_group(self.plan.group, &self.bind_group, &[]);
                        pass.dispatch_workgroups(stage.workgroups_x, 1, 1);
                    }

                    encoder.resolve_query_set(
                        query_set,
                        0..query_count,
                        &ts.resolve_buffer,
                        dest_offset,
                    );
                    stage_cursor += chunk_stages;
                }

                encoder.copy_buffer_to_buffer(
                    &ts.resolve_buffer,
                    0,
                    &ts.ts_staging_buffer,
                    0,
                    ts.total_resolve_bytes,
                );
                for (out, staging) in self.output_buffers.iter().zip(staging_buffers.iter()) {
                    encoder.copy_buffer_to_buffer(&out.buffer, 0, staging, 0, out.byte_size);
                }
                Ok(encoder.finish())
            })();

            let validation_err = validation_scope.map(|scope| pollster::block_on(scope.pop()));
            let cmd = cmd_result?;
            if let Some(maybe_err) = validation_err {
                if let Some(err) = maybe_err {
                    bail!("wgpu timestamp query resolve validation failed: {err}");
                }
                ts.validated = true;
            }
            #[cfg(test)]
            PROFILED_SUBMIT_COUNT.fetch_add(1, Ordering::SeqCst);
            self.queue.submit(std::iter::once(cmd));

            let _ts_unmap_guard = StagingUnmapGuard {
                buffer: &ts.ts_staging_buffer,
            };
            let _out_unmap_guards: Vec<StagingUnmapGuard<'_>> = staging_buffers
                .iter()
                .map(|buffer| StagingUnmapGuard { buffer })
                .collect();

            let ts_slice = ts.ts_staging_buffer.slice(..);
            let (ts_tx, ts_rx) = mpsc::channel();
            ts_slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = ts_tx.send(res);
            });

            let mut out_channels = Vec::with_capacity(staging_buffers.len());
            for staging in staging_buffers {
                let (tx, rx) = mpsc::channel();
                staging
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |res| {
                        let _ = tx.send(res);
                    });
                out_channels.push(rx);
            }

            #[cfg(test)]
            PROFILED_POLL_COUNT.fetch_add(1, Ordering::SeqCst);
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| anyhow!("wgpu device poll failed: {e}"))?;

            ts_rx
                .recv()
                .context("wgpu timestamp readback channel closed unexpectedly")?
                .map_err(|e| anyhow!("wgpu timestamp staging buffer map_async failed: {e}"))?;

            let mut stage_ns = Vec::with_capacity(self.plan.stages.len());
            {
                let mapped_ts = ts_slice
                    .get_mapped_range()
                    .map_err(|e| anyhow!("wgpu timestamp get_mapped_range failed: {e}"))?;
                for &(chunk_stages, dest_offset) in &ts.chunks {
                    let start_byte = usize::try_from(dest_offset)
                        .map_err(|_| anyhow!("Timestamp offset overflow"))?;
                    let byte_len = chunk_stages
                        .checked_mul(16)
                        .ok_or_else(|| anyhow!("Timestamp chunk byte length overflow"))?;
                    let end_byte = start_byte
                        .checked_add(byte_len)
                        .ok_or_else(|| anyhow!("Timestamp slice end overflow"))?;
                    let chunk_bytes = mapped_ts.get(start_byte..end_byte).ok_or_else(|| {
                        anyhow!(
                            "Timestamp staging buffer too small: need {end_byte}, got {}",
                            mapped_ts.len()
                        )
                    })?;
                    for pair in chunk_bytes.as_chunks::<16>().0 {
                        let begin = u64::from_le_bytes([
                            pair[0], pair[1], pair[2], pair[3], pair[4], pair[5], pair[6], pair[7],
                        ]);
                        let end = u64::from_le_bytes([
                            pair[8], pair[9], pair[10], pair[11], pair[12], pair[13], pair[14],
                            pair[15],
                        ]);
                        let delta_ns = (end.saturating_sub(begin) as f64) * period_ns;
                        let clamped = if delta_ns.is_finite() && delta_ns >= 0.0 {
                            delta_ns
                        } else {
                            0.0
                        };
                        stage_ns.push(clamped);
                    }
                }
            }

            let mut outputs = Vec::with_capacity(staging_buffers.len());
            for ((out, staging), rx) in self
                .output_buffers
                .iter()
                .zip(staging_buffers.iter())
                .zip(out_channels)
            {
                rx.recv()
                    .context("wgpu readback channel closed unexpectedly")?
                    .map_err(|e| anyhow!("wgpu staging buffer map_async failed: {e}"))?;
                let mapped = staging
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| anyhow!("wgpu staging buffer get_mapped_range failed: {e}"))?;
                outputs.push(decode(&mapped, out.elem_count, out.storage_type)?);
            }
            Ok((outputs, stage_ns))
        }

        fn with_mapped_staging_all<T, F>(
            &self,
            staging_buffers: &[wgpu::Buffer],
            mut decode: F,
        ) -> Result<Vec<T>>
        where
            F: FnMut(&[u8], usize, WgslStorageType) -> Result<T>,
        {
            let _unmap_guards: Vec<StagingUnmapGuard<'_>> = staging_buffers
                .iter()
                .map(|buffer| StagingUnmapGuard { buffer })
                .collect();
            let mut channels = Vec::with_capacity(staging_buffers.len());
            for staging in staging_buffers {
                let (tx, rx) = mpsc::channel();
                staging
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |res| {
                        let _ = tx.send(res);
                    });
                channels.push(rx);
            }
            #[cfg(test)]
            PROFILED_POLL_COUNT.fetch_add(1, Ordering::SeqCst);
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| anyhow!("wgpu device poll failed: {e}"))?;

            let mut outputs = Vec::with_capacity(staging_buffers.len());
            for ((out, staging), rx) in self
                .output_buffers
                .iter()
                .zip(staging_buffers.iter())
                .zip(channels)
            {
                rx.recv()
                    .context("wgpu readback channel closed unexpectedly")?
                    .map_err(|e| anyhow!("wgpu staging buffer map_async failed: {e}"))?;
                let mapped = staging
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|e| anyhow!("wgpu staging buffer get_mapped_range failed: {e}"))?;
                outputs.push(decode(&mapped, out.elem_count, out.storage_type)?);
            }
            Ok(outputs)
        }

        fn encode_staging_copies(
            &self,
            encoder: &mut wgpu::CommandEncoder,
            staging_buffers: &[wgpu::Buffer],
        ) {
            for (out, staging) in self.output_buffers.iter().zip(staging_buffers.iter()) {
                encoder.copy_buffer_to_buffer(&out.buffer, 0, staging, 0, out.byte_size);
            }
        }

        fn submit_staging_copies(&self, staging_buffers: &[wgpu::Buffer], label: &str) {
            let mut copy_encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
            self.encode_staging_copies(&mut copy_encoder, staging_buffers);
            self.queue.submit(std::iter::once(copy_encoder.finish()));
        }

        fn with_mapped_staging_raw_all<F>(
            &self,
            staging_buffers: &[wgpu::Buffer],
            mut on_output: F,
        ) -> Result<()>
        where
            F: FnMut(usize, &[u8], WgslStorageType) -> Result<()>,
        {
            let mut idx = 0usize;
            self.with_mapped_staging_all(staging_buffers, |mapped, elem_count, storage_type| {
                let out_idx = idx;
                idx += 1;
                let slice = validated_mapped_staging_slice(mapped, elem_count, storage_type)?;
                on_output(out_idx, slice, storage_type)
            })?;
            Ok(())
        }

        fn map_and_decode_staging_all(
            &self,
            staging_buffers: &[wgpu::Buffer],
        ) -> Result<Vec<Vec<f32>>> {
            self.with_mapped_staging_all(staging_buffers, decode_storage_bytes_to_f32)
        }

        fn map_and_read_staging_raw_all(
            &self,
            staging_buffers: &[wgpu::Buffer],
        ) -> Result<Vec<Vec<u8>>> {
            self.with_mapped_staging_all(staging_buffers, |mapped, elem_count, storage_type| {
                Ok(validated_mapped_staging_slice(mapped, elem_count, storage_type)?.to_vec())
            })
        }

        fn execute_with_host_stage_timings_locked(&self) -> Result<Vec<f64>> {
            if self.has_buffers_to_clear() {
                let mut clear_encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("castforge_wgsl_clear_encoder"),
                        });
                let _ = self.clear_required_buffers(&mut clear_encoder);
                self.queue.submit(std::iter::once(clear_encoder.finish()));
                self.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .map_err(|e| anyhow!("wgpu device poll failed during buffer clear: {e}"))?;
            }

            let mut stage_ns = Vec::with_capacity(self.plan.stages.len());
            for (stage, pipeline) in self.plan.stages.iter().zip(self.pipelines.iter()) {
                let stage_start = Instant::now();
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some(&stage.entry_point),
                        });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(&stage.entry_point),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(pipeline);
                    for (g_idx, empty_bg) in self.empty_bind_groups.iter().enumerate() {
                        let g = u32::try_from(g_idx).map_err(|_| anyhow!("Bind group overflow"))?;
                        pass.set_bind_group(g, empty_bg, &[]);
                    }
                    pass.set_bind_group(self.plan.group, &self.bind_group, &[]);
                    pass.dispatch_workgroups(stage.workgroups_x, 1, 1);
                }
                self.queue.submit(std::iter::once(encoder.finish()));
                self.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .map_err(|e| {
                        anyhow!(
                            "wgpu device poll failed on stage `{}`: {e}",
                            stage.entry_point
                        )
                    })?;
                stage_ns.push(stage_start.elapsed().as_nanos() as f64);
            }

            Ok(stage_ns)
        }
    }

    fn storage_type_label(storage_type: WgslStorageType) -> &'static str {
        match storage_type {
            WgslStorageType::F32 => "f32",
            WgslStorageType::I32 => "i32",
            WgslStorageType::U32 => "u32",
        }
    }

    fn build_stage_profile_records(
        plan: &WgslKernelDispatchPlan,
        stage_calls: &[u64],
        stage_min_ns: &[f64],
        stage_total_ns: &[f64],
        timing_source: Option<&str>,
    ) -> Vec<OpProfileRecord> {
        let dtype = plan
            .outputs
            .first()
            .map_or("f32", |o| storage_type_label(o.storage_type));
        let mut records: Vec<OpProfileRecord> = plan
            .stages
            .iter()
            .enumerate()
            .map(|(idx, stage)| {
                let calls = stage_calls.get(idx).copied().unwrap_or(0);
                let total_ns = stage_total_ns.get(idx).copied().unwrap_or(0.0).max(0.0);
                let avg_ns = if calls > 0 {
                    total_ns / (calls as f64)
                } else {
                    0.0
                };
                let raw_min = stage_min_ns.get(idx).copied().unwrap_or(0.0);
                let min_ns = if raw_min.is_finite() && (0.0..f64::MAX).contains(&raw_min) {
                    raw_min
                } else {
                    0.0
                };
                OpProfileRecord {
                    op_index: idx,
                    result_name: format!("stage_{idx}"),
                    op_name: stage.entry_point.clone(),
                    dialect: "wgsl".to_string(),
                    shape: format!("{} (wg={})", stage.extent, stage.workgroups_x),
                    dtype: dtype.to_string(),
                    calls,
                    min_ns,
                    avg_ns,
                    total_ns,
                    pct_total: 0.0,
                    timing_source: timing_source.map(str::to_string),
                }
            })
            .collect();
        finalize_op_profile_records(&mut records);
        records
    }

    fn select_kernel_plan<'a>(
        kernels: &'a [WgslKernelDispatchPlan],
        func_name: Option<&str>,
    ) -> Result<&'a WgslKernelDispatchPlan> {
        if let Some(name) = func_name {
            let sanitized = sanitize_ident(name);
            if let Some(found) = kernels.iter().find(|k| k.kernel_name == sanitized) {
                return Ok(found);
            }
            if kernels.len() == 1 {
                return Ok(&kernels[0]);
            }
            bail!(
                "Function `@{name}` not found in emitted WGSL kernels ({:?})",
                kernels.iter().map(|k| &k.kernel_name).collect::<Vec<_>>()
            );
        }
        kernels
            .first()
            .ok_or_else(|| anyhow!("No WGSL kernels available for execution"))
    }

    /// Performs a read-only probe for a compatible Vulkan hardware or software adapter.
    ///
    /// Never creates a `wgpu::Device` or writes files; catches driver panics so diagnostic
    /// callers such as `castforge doctor` cannot crash on headless hosts without Vulkan ICDs.
    pub fn probe_adapter_info() -> super::WgpuAdapterProbe {
        let probed = std::panic::catch_unwind(|| {
            let _cpu_guard = CPU_ADAPTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            request_best_adapter(&SHARED_INSTANCE).map(|adapter| {
                let info = adapter.get_info();
                let is_software = info.device_type == wgpu::DeviceType::Cpu;
                super::WgpuAdapterProbe::Available {
                    name: info.name,
                    backend: format!("{:?}", info.backend),
                    device_type: format!("{:?}", info.device_type),
                    is_software,
                }
            })
        });
        match probed {
            Ok(Ok(info)) => info,
            Ok(Err(err)) => super::WgpuAdapterProbe::Unavailable(err.to_string()),
            Err(_) => super::WgpuAdapterProbe::Unavailable(
                "Vulkan adapter probe panicked in host graphics driver".to_string(),
            ),
        }
    }

    fn request_best_adapter(instance: &wgpu::Instance) -> Result<wgpu::Adapter> {
        let primary = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..wgpu::RequestAdapterOptions::default()
        }));
        if let Ok(adapter) = primary {
            return Ok(adapter);
        }

        let fallback = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..wgpu::RequestAdapterOptions::default()
        }));
        match fallback {
            Ok(adapter) => Ok(adapter),
            Err(err) => bail!(
                "No compatible GPU or software Vulkan adapter found for wgpu WGSL execution \
                 ({err}). On headless Linux hosts, install a software Vulkan driver such as \
                 Mesa Lavapipe (`mesa-vulkan-drivers`)."
            ),
        }
    }
    fn create_validated_shader(device: &wgpu::Device, source: &str) -> Result<wgpu::ShaderModule> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("castforge_wgsl_shader"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(source)),
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            bail!("WGSL shader validation failed in wgpu: {err}");
        }
        Ok(shader)
    }

    fn create_validated_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        shader: &wgpu::ShaderModule,
        entry_point: &str,
    ) -> Result<wgpu::ComputePipeline> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point),
            layout: Some(layout),
            module: shader,
            entry_point: Some(entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            bail!("wgpu compute pipeline creation failed for `{entry_point}`: {err}");
        }
        Ok(pipeline)
    }

    fn encode_f32_to_storage_bytes<'a>(
        vals: &'a [f32],
        storage_type: WgslStorageType,
        scratch: &'a mut Vec<u8>,
    ) -> &'a [u8] {
        if vals.is_empty() {
            return &EMPTY_STORAGE_BYTES;
        }
        #[cfg(target_endian = "little")]
        if storage_type == WgslStorageType::F32 {
            // SAFETY: `f32` has no padding bytes, every bit pattern is valid as `u8`,
            // `u8` has alignment 1, and little-endian layout matches `f32::to_le_bytes()`.
            return unsafe {
                std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), size_of_val(vals))
            };
        }

        scratch.clear();
        scratch.reserve(size_of_val(vals));
        match storage_type {
            WgslStorageType::F32 => {
                for &v in vals {
                    scratch.extend_from_slice(&v.to_le_bytes());
                }
            }
            WgslStorageType::I32 => {
                for &v in vals {
                    scratch.extend_from_slice(&(v.round() as i32).to_le_bytes());
                }
            }
            WgslStorageType::U32 => {
                for &v in vals {
                    scratch.extend_from_slice(&(v.round().max(0.0) as u32).to_le_bytes());
                }
            }
        }
        scratch.as_slice()
    }

    fn validated_mapped_staging_slice(
        mapped: &[u8],
        elem_count: usize,
        storage_type: WgslStorageType,
    ) -> Result<&[u8]> {
        if elem_count == 0 {
            return Ok(&[][..]);
        }
        let needed = elem_count
            .checked_mul(storage_type.byte_size())
            .ok_or_else(|| anyhow!("Output element count {elem_count} overflows byte size"))?;
        if mapped.len() < needed {
            bail!(
                "wgpu readback buffer too small: expected at least {needed} bytes, got {}",
                mapped.len()
            );
        }
        Ok(&mapped[..needed])
    }

    fn decode_storage_bytes_to_f32(
        bytes: &[u8],
        elem_count: usize,
        storage_type: WgslStorageType,
    ) -> Result<Vec<f32>> {
        if elem_count == 0 {
            return Ok(Vec::new());
        }
        let needed = elem_count
            .checked_mul(4)
            .ok_or_else(|| anyhow!("Output element count {elem_count} overflows byte size"))?;
        if bytes.len() < needed {
            bail!(
                "wgpu readback buffer too small: expected at least {needed} bytes, got {}",
                bytes.len()
            );
        }
        let mut out = Vec::with_capacity(elem_count);
        for &arr in bytes[..needed].as_chunks::<4>().0 {
            let val = match storage_type {
                WgslStorageType::F32 => f32::from_le_bytes(arr),
                WgslStorageType::I32 => i32::from_le_bytes(arr) as f32,
                WgslStorageType::U32 => u32::from_le_bytes(arr) as f32,
            };
            out.push(val);
        }
        Ok(out)
    }

    /// Compiles and executes `module` once on the default `wgpu` adapter and returns all output
    /// tensors.
    pub fn execute_wgsl_module_all(
        module: &Module,
        config: &TargetConfig,
        func_name: Option<&str>,
        inputs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        let executor = WgpuExecutor::compile(module, config, func_name)?;
        executor.execute_all(inputs)
    }

    /// Compiles and executes `module` once on the default `wgpu` adapter and returns the first
    /// output tensor.
    pub fn execute_wgsl_module(
        module: &Module,
        config: &TargetConfig,
        func_name: Option<&str>,
        inputs: &[Vec<f32>],
    ) -> Result<Vec<f32>> {
        let res = execute_wgsl_module_with_device(
            module,
            config,
            func_name,
            inputs,
            &WgpuDeviceOptions::default(),
        )?;
        Ok(res.outputs)
    }

    /// Compiles and executes `module` once on the default `wgpu` adapter with per-stage timing
    /// enabled, returning `(output_tensor, op_profile_records)`.
    pub fn execute_wgsl_module_profiled(
        module: &Module,
        config: &TargetConfig,
        func_name: Option<&str>,
        inputs: &[Vec<f32>],
    ) -> Result<(Vec<f32>, Vec<OpProfileRecord>)> {
        let (res, records) = execute_wgsl_module_profiled_with_device(
            module,
            config,
            func_name,
            inputs,
            &WgpuDeviceOptions::default(),
        )?;
        Ok((res.outputs, records))
    }

    /// Compiles and executes `module` once on the `wgpu` adapter selected by `device_options`
    /// with per-stage timing enabled, returning `(execution_result, op_profile_records)`.
    pub fn execute_wgsl_module_profiled_with_device(
        module: &Module,
        config: &TargetConfig,
        func_name: Option<&str>,
        inputs: &[Vec<f32>],
        device_options: &WgpuDeviceOptions,
    ) -> Result<(WgpuExecutionResult, Vec<OpProfileRecord>)> {
        let executor =
            WgpuExecutor::compile_with_device(module, config, func_name, device_options)?;
        let (all_outputs, records) = executor.execute_profiled_all(inputs)?;
        let outputs = all_outputs.first().cloned().unwrap_or_default();
        Ok((
            WgpuExecutionResult {
                outputs,
                all_outputs,
                device: executor.device_info().clone(),
            },
            records,
        ))
    }

    /// Compiles and executes `module` once on the `wgpu` adapter selected by `device_options`,
    /// returning all output tensors and the resolved adapter metadata.
    pub fn execute_wgsl_module_with_device(
        module: &Module,
        config: &TargetConfig,
        func_name: Option<&str>,
        inputs: &[Vec<f32>],
        device_options: &WgpuDeviceOptions,
    ) -> Result<WgpuExecutionResult> {
        let executor =
            WgpuExecutor::compile_with_device(module, config, func_name, device_options)?;
        let all_outputs = executor.execute_all(inputs)?;
        let outputs = all_outputs.first().cloned().unwrap_or_default();
        Ok(WgpuExecutionResult {
            outputs,
            all_outputs,
            device: executor.device_info().clone(),
        })
    }

    /// Compiles `module` once on the default `wgpu` adapter, runs warmup and timed repetitions,
    /// and returns `(per_repetition_latency_ns, last_output_tensor, optional_stage_op_profiles)`.
    #[expect(clippy::too_many_arguments)]
    pub fn benchmark_wgsl_module(
        module: &Module,
        config: &TargetConfig,
        func_name: Option<&str>,
        inputs: &[Vec<f32>],
        warmup: usize,
        iterations: usize,
        repetitions: usize,
        min_time_ns: f64,
        profile_ops: bool,
    ) -> Result<WgslBenchmarkOutput> {
        let (rep_samples, all_outputs, op_profiles, _) = benchmark_wgsl_module_with_device(
            module,
            config,
            func_name,
            inputs,
            warmup,
            iterations,
            repetitions,
            min_time_ns,
            profile_ops,
            &WgpuDeviceOptions::default(),
        )?;
        let last_output = all_outputs.into_iter().next().unwrap_or_default();
        Ok((rep_samples, last_output, op_profiles))
    }

    /// Compiles `module` once on the `wgpu` adapter selected by `device_options`, runs warmup and
    /// timed repetitions (without profiling overhead), reads back all output tensors, and
    /// optionally runs a separate post-benchmark profiling pass.
    #[expect(clippy::too_many_arguments)]
    pub fn benchmark_wgsl_module_with_device(
        module: &Module,
        config: &TargetConfig,
        func_name: Option<&str>,
        inputs: &[Vec<f32>],
        warmup: usize,
        iterations: usize,
        repetitions: usize,
        min_time_ns: f64,
        profile_ops: bool,
        device_options: &WgpuDeviceOptions,
    ) -> Result<WgslBenchmarkWithDeviceOutput> {
        let executor =
            WgpuExecutor::compile_with_device(module, config, func_name, device_options)?;
        let device_info = executor.device_info().clone();
        let reps = repetitions.max(1);
        let min_iters = iterations.max(1);

        executor.upload_inputs(inputs)?;

        for _ in 0..warmup {
            executor.dispatch_and_sync()?;
        }

        let mut rep_samples = Vec::with_capacity(reps);
        for _ in 0..reps {
            let mut samples = Vec::with_capacity(min_iters);
            let mut rep_elapsed_ns = 0.0_f64;
            loop {
                let start = Instant::now();
                executor.dispatch_and_sync()?;
                let elapsed_ns = start.elapsed().as_nanos() as f64;
                samples.push(elapsed_ns);
                rep_elapsed_ns += elapsed_ns;
                if samples.len() >= min_iters && rep_elapsed_ns >= min_time_ns {
                    break;
                }
            }
            rep_samples.push(samples);
        }

        let last_outputs = executor.readback_outputs_all()?;
        let op_profiles = if profile_ops {
            let total_iters: usize = rep_samples.iter().map(Vec::len).sum();
            let stage_count = executor.plan().stages.len();
            let mut stage_calls = vec![0u64; stage_count];
            let mut stage_min_ns = vec![f64::MAX; stage_count];
            let mut stage_total_ns = vec![0.0_f64; stage_count];
            let mut timing_source: Option<&'static str> = None;
            for _ in 0..total_iters {
                let (stage_ns, src) = executor.dispatch_and_sync_profiled()?;
                timing_source = Some(src);
                for (idx, &dur_ns) in stage_ns.iter().enumerate() {
                    if let Some(c) = stage_calls.get_mut(idx) {
                        *c += 1;
                    }
                    if let Some(m) = stage_min_ns.get_mut(idx)
                        && dur_ns < *m
                    {
                        *m = dur_ns;
                    }
                    if let Some(t) = stage_total_ns.get_mut(idx) {
                        *t += dur_ns;
                    }
                }
            }
            Some(build_stage_profile_records(
                executor.plan(),
                &stage_calls,
                &stage_min_ns,
                &stage_total_ns,
                timing_source,
            ))
        } else {
            None
        };
        Ok((rep_samples, last_outputs, op_profiles, device_info))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn validated_mapped_staging_slice_handles_empty_exact_padded_overflow_and_short() {
            let empty: &[u8] = &[];
            // Zero-element outputs return an empty slice regardless of mapped buffer contents.
            assert_eq!(
                validated_mapped_staging_slice(&[], 0, WgslStorageType::F32)
                    .expect("empty zero-element slice"),
                empty
            );
            assert_eq!(
                validated_mapped_staging_slice(&[1, 2, 3, 4], 0, WgslStorageType::I32)
                    .expect("padded zero-element slice"),
                empty
            );

            // Exact-size and oversized (padded) mapped buffers truncate to needed bytes.
            let exact = [10u8, 20, 30, 40, 50, 60, 70, 80];
            assert_eq!(
                validated_mapped_staging_slice(&exact, 2, WgslStorageType::F32)
                    .expect("exact slice"),
                &exact[..8]
            );
            let padded = [1u8, 2, 3, 4, 5, 6, 7, 8, 99, 100, 101, 102];
            assert_eq!(
                validated_mapped_staging_slice(&padded, 2, WgslStorageType::U32)
                    .expect("truncated slice"),
                &padded[..8]
            );

            // Element-count overflow is rejected with the exact overflow diagnostic.
            let overflow_err =
                validated_mapped_staging_slice(&padded, usize::MAX, WgslStorageType::F32)
                    .expect_err("overflow must fail");
            assert_eq!(
                overflow_err.to_string(),
                format!("Output element count {} overflows byte size", usize::MAX)
            );

            // Undersized mapped buffers are rejected with expected/actual byte counts.
            let short_err = validated_mapped_staging_slice(&[0u8; 7], 2, WgslStorageType::I32)
                .expect_err("undersized buffer must fail");
            assert_eq!(
                short_err.to_string(),
                "wgpu readback buffer too small: expected at least 8 bytes, got 7"
            );
        }

        #[test]
        fn encode_f32_borrows_directly_on_le_and_reuses_scratch_for_ints() {
            let vals = vec![1.5_f32, -2.25_f32, 0.0_f32, 42.75_f32];
            let mut scratch = Vec::new();

            let f32_bytes = encode_f32_to_storage_bytes(&vals, WgslStorageType::F32, &mut scratch);
            let expected_f32: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(f32_bytes, expected_f32.as_slice());
            #[cfg(target_endian = "little")]
            {
                assert_eq!(f32_bytes.as_ptr(), vals.as_ptr().cast::<u8>());
                assert_eq!(scratch.capacity(), 0);
            }

            let empty_bytes = encode_f32_to_storage_bytes(&[], WgslStorageType::F32, &mut scratch);
            assert_eq!(empty_bytes, &[0u8; 4]);
            assert_eq!(scratch.capacity(), 0);

            let i32_bytes = encode_f32_to_storage_bytes(&vals, WgslStorageType::I32, &mut scratch);
            let expected_i32: Vec<u8> = vals
                .iter()
                .flat_map(|v| (v.round() as i32).to_le_bytes())
                .collect();
            assert_eq!(i32_bytes, expected_i32.as_slice());
            let cap_after_i32 = scratch.capacity();
            assert!(cap_after_i32 >= 16);

            let u32_bytes = encode_f32_to_storage_bytes(&vals, WgslStorageType::U32, &mut scratch);
            let expected_u32: Vec<u8> = vals
                .iter()
                .flat_map(|v| (v.round().max(0.0) as u32).to_le_bytes())
                .collect();
            assert_eq!(u32_bytes, expected_u32.as_slice());
            assert_eq!(scratch.capacity(), cap_after_i32);
        }

        static TEST_ENUM_LOCK: Mutex<()> = Mutex::new(());

        const MULTI_STAGE_TEST_MLIR: &str = r#"
module @multi_stage_runtime_test {
  func.func @forward(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>, %b: tensor<4x4xf32>)
      -> tensor<4x4xf32> {
    %mm = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %sum = stablehlo.add %mm, %b : tensor<4x4xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<4x4xf32>
    %relu = stablehlo.maximum %sum, %zero : tensor<4x4xf32>
    %scaled = stablehlo.multiply %relu, %b : tensor<4x4xf32>
    func.return %scaled : tensor<4x4xf32>
  }
}
"#;

        #[test]
        fn encode_compute_stages_uses_single_pass_single_bind_and_zero_clears_for_dense() {
            let _enum_guard = TEST_ENUM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let module = crate::ir::parse_mlir(MULTI_STAGE_TEST_MLIR).expect("parse MLIR");
            let executor = WgpuExecutor::compile(&module, &TargetConfig::default(), None)
                .expect("compile multi-stage WGSL");
            assert!(
                executor.plan.stages.len() >= 2,
                "expected multi-stage plan, got {} stage(s)",
                executor.plan.stages.len()
            );
            assert!(
                executor.plan.bindings.iter().all(|b| !b.needs_zero_init),
                "dense overwrite kernel should not require zero init"
            );

            let _state = executor.lock_state();
            let _cpu_guard = executor.lock_cpu_adapter();
            let mut encoder =
                executor
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("test_encode_stats"),
                    });
            let stats = executor
                .encode_compute_stages(&mut encoder)
                .expect("encode compute stages");
            assert_eq!(stats.clear_buffer_calls, 0);
            assert_eq!(stats.compute_pass_count, 1);
            assert_eq!(
                stats.bind_group_set_calls,
                executor.empty_bind_groups.len() + 1
            );
            assert_eq!(stats.pipeline_set_calls, executor.plan.stages.len());
            assert_eq!(stats.dispatch_calls, executor.plan.stages.len());
        }

        #[test]
        fn partial_write_kernel_clears_buffers_and_preserves_outputs_across_runs() {
            use crate::codegen::emit_wgsl_with_metadata_from_loop_ir;
            use crate::ir::{IndexExpr, LoopCond, LoopExpr, LoopKernel, LoopModule, LoopStmt};
            use indexmap::IndexMap;

            let _enum_guard = TEST_ENUM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // Conditional write without `else`: elements where x[i] == 0.0 are not written, so
            // back-to-back executions must zero-initialize `out` to avoid leaking stale values.
            let kernel = LoopKernel {
                name: "cond_write".to_string(),
                params: vec![("x".to_string(), 4)],
                outputs: vec![("out".to_string(), 4)],
                is_private: false,
                buffer_dtypes: IndexMap::new(),
                arena_len: 0,
                arena_offsets: IndexMap::new(),
                body: vec![LoopStmt::For {
                    var: "i".to_string(),
                    lower: 0,
                    upper: 4,
                    step: 1,
                    parallel: true,
                    vectorized: false,
                    unroll: 1,
                    body: vec![LoopStmt::If {
                        cond: LoopCond::non_zero(LoopExpr::load("x", IndexExpr::var("i"))),
                        then_body: vec![LoopStmt::Assign {
                            dst: "out".to_string(),
                            index: IndexExpr::var("i"),
                            expr: LoopExpr::load("x", IndexExpr::var("i")),
                        }],
                        else_body: vec![],
                    }],
                }],
            };
            let compiled = emit_wgsl_with_metadata_from_loop_ir(
                &LoopModule {
                    name: "cond_write_mod".to_string(),
                    kernels: vec![kernel],
                },
                64,
            )
            .expect("emit conditional WGSL");
            let out_binding = compiled.kernels[0]
                .bindings
                .iter()
                .find(|b| matches!(b.kind, WgslBindingKind::Output { .. }))
                .expect("output binding");
            assert!(
                out_binding.needs_zero_init,
                "conditional partial write must require zero init"
            );

            let executor = WgpuExecutor::compile_from_compiled_module(
                &compiled,
                None,
                &WgpuDeviceOptions::default(),
            )
            .expect("compile conditional WGSL");

            {
                let _state = executor.lock_state();
                let _cpu_guard = executor.lock_cpu_adapter();
                let mut encoder =
                    executor
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("test_clear_stats"),
                        });
                let stats = executor
                    .encode_compute_stages(&mut encoder)
                    .expect("encode conditional stages");
                assert_eq!(stats.clear_buffer_calls, 1);
            }

            let run1 = executor
                .execute(&[vec![10.0, 20.0, 30.0, 40.0]])
                .expect("run 1");
            assert_eq!(run1, vec![10.0, 20.0, 30.0, 40.0]);

            // On run 2, indices 0 and 2 are skipped by the shader; without clear_buffer they would
            // retain 10.0 and 30.0 from run 1.
            let run2 = executor
                .execute(&[vec![0.0, 5.0, 0.0, 6.0]])
                .expect("run 2");
            assert_eq!(run2, vec![0.0, 5.0, 0.0, 6.0]);

            let run3 = executor
                .execute(&[vec![0.0, 5.0, 0.0, 6.0]])
                .expect("run 3");
            assert_eq!(run3, run2);
        }

        #[test]
        fn warm_context_resolution_skips_enumeration_and_refreshes_on_list_or_miss() {
            let _enum_guard = TEST_ENUM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let opts = WgpuDeviceOptions::default();

            // Warm the cache once.
            let ctx1 = resolve_shared_wgpu_context(&opts).expect("initial context resolution");
            let count_after_warm = ADAPTER_ENUMERATION_COUNT.load(Ordering::SeqCst);

            // Repeated resolve + compile_with_device calls with matching options must not
            // re-enumerate Vulkan adapters.
            let ctx2 = resolve_shared_wgpu_context(&opts).expect("warm context resolution");
            assert!(Arc::ptr_eq(&ctx1, &ctx2));
            assert_eq!(
                ADAPTER_ENUMERATION_COUNT.load(Ordering::SeqCst),
                count_after_warm,
                "warm resolve_shared_wgpu_context must not call enumerate_adapters_with_info"
            );

            let module = crate::ir::parse_mlir(MULTI_STAGE_TEST_MLIR).expect("parse MLIR");
            let _exec1 =
                WgpuExecutor::compile_with_device(&module, &TargetConfig::default(), None, &opts)
                    .expect("warm compile 1");
            let _exec2 =
                WgpuExecutor::compile_with_device(&module, &TargetConfig::default(), None, &opts)
                    .expect("warm compile 2");
            assert_eq!(
                ADAPTER_ENUMERATION_COUNT.load(Ordering::SeqCst),
                count_after_warm,
                "repeated compile_with_device must reuse cached adapter snapshot and context"
            );

            // list_wgpu_devices must refresh the adapter snapshot (1 live enumeration).
            let devices = list_wgpu_devices().expect("list devices");
            assert!(!devices.is_empty());
            let count_after_list = ADAPTER_ENUMERATION_COUNT.load(Ordering::SeqCst);
            assert_eq!(count_after_list, count_after_warm + 1);

            // Subsequent warm resolution still hits cache without re-enumerating.
            let ctx3 = resolve_shared_wgpu_context(&opts).expect("post-list warm resolution");
            assert!(Arc::ptr_eq(&ctx1, &ctx3));
            assert_eq!(
                ADAPTER_ENUMERATION_COUNT.load(Ordering::SeqCst),
                count_after_list
            );

            // Cache miss refreshes the snapshot and never caches the error.
            let missing_opts = WgpuDeviceOptions {
                device: Some("nonexistent_adapter_for_cache_miss_test".to_string()),
                allow_cpu_fallback: true,
            };
            assert!(resolve_shared_wgpu_context(&missing_opts).is_err());
            let count_after_miss1 = ADAPTER_ENUMERATION_COUNT.load(Ordering::SeqCst);
            assert_eq!(count_after_miss1, count_after_list + 1);

            assert!(resolve_shared_wgpu_context(&missing_opts).is_err());
            assert_eq!(
                ADAPTER_ENUMERATION_COUNT.load(Ordering::SeqCst),
                count_after_miss1 + 1,
                "errors must never be cached"
            );
        }

        const MULTI_OUTPUT_PROFILED_TEST_MLIR: &str = r#"
module @multi_output_profiled_test {
  func.func @forward(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<8xf32>)
      -> (tensor<4xf32>, tensor<8xf32>) {
    %sum = stablehlo.add %a, %b : tensor<4xf32>
    %sq = stablehlo.multiply %c, %c : tensor<8xf32>
    func.return %sum, %sq : tensor<4xf32>, tensor<8xf32>
  }
}
"#;

        #[test]
        fn profiled_paths_use_single_submit_single_poll_once_validation_and_match_outputs() {
            let _enum_guard = TEST_ENUM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let module =
                crate::ir::parse_mlir(MULTI_OUTPUT_PROFILED_TEST_MLIR).expect("parse MLIR");
            let executor = WgpuExecutor::compile(&module, &TargetConfig::default(), None)
                .expect("compile multi-output WGSL");

            let a = vec![1.0_f32, 2.5, -3.0, 4.25];
            let b = vec![10.0_f32, -0.5, 6.0, 0.75];
            let c = vec![1.0_f32, 2.0, 3.0, 4.0, -5.0, 6.0, -7.0, 8.0];
            let inputs = vec![a.clone(), b.clone(), c.clone()];

            let a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
            let c_bytes: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
            let raw_inputs: [&[u8]; 3] = [&a_bytes, &b_bytes, &c_bytes];

            let expected_outputs = executor.execute_all(&inputs).expect("baseline execute_all");
            let expected_raw = executor
                .execute_raw_bytes_all(&raw_inputs)
                .expect("baseline execute_raw_bytes_all");
            let expected_stages = executor.plan.stages.len();

            // 1. First profiled call: validates timestamp encoding once and uses 1 submit + 1 poll.
            let s0 = PROFILED_SUBMIT_COUNT.load(Ordering::SeqCst);
            let p0 = PROFILED_POLL_COUNT.load(Ordering::SeqCst);
            let v0 = PROFILED_VALIDATION_SCOPE_COUNT.load(Ordering::SeqCst);
            let (prof_outputs, prof_records) = executor
                .execute_profiled_all(&inputs)
                .expect("first execute_profiled_all");
            assert_eq!(prof_outputs, expected_outputs);
            assert_eq!(prof_records.len(), expected_stages);
            for rec in &prof_records {
                assert_eq!(rec.calls, 1);
                assert!(rec.total_ns.is_finite() && rec.total_ns >= 0.0);
            }

            let uses_gpu_ts = executor.supports_timestamp_query()
                && f64::from(executor.queue.get_timestamp_period()) > 0.0;
            if uses_gpu_ts {
                assert_eq!(
                    PROFILED_SUBMIT_COUNT.load(Ordering::SeqCst) - s0,
                    1,
                    "GPU-timestamped execute_profiled_all must use 1 queue.submit"
                );
                assert_eq!(
                    PROFILED_POLL_COUNT.load(Ordering::SeqCst) - p0,
                    1,
                    "GPU-timestamped execute_profiled_all must use 1 device.poll"
                );
                assert_eq!(
                    PROFILED_VALIDATION_SCOPE_COUNT.load(Ordering::SeqCst) - v0,
                    1,
                    "first GPU-timestamped dispatch must run validation error scope once"
                );
                assert!(
                    executor
                        .lock_state()
                        .timestamp_resources
                        .as_ref()
                        .expect("timestamp resources initialized")
                        .validated,
                    "timestamp resources must be marked validated after first dispatch"
                );
                assert!(
                    prof_records
                        .iter()
                        .all(|r| r.timing_source.as_deref() == Some(TIMING_SOURCE_GPU_TIMESTAMP))
                );
            }

            // 2. Second execute_profiled_all: 1 submit, 1 poll, 0 validation scopes.
            let s1 = PROFILED_SUBMIT_COUNT.load(Ordering::SeqCst);
            let p1 = PROFILED_POLL_COUNT.load(Ordering::SeqCst);
            let v1 = PROFILED_VALIDATION_SCOPE_COUNT.load(Ordering::SeqCst);
            let (prof_outputs_2, prof_records_2) = executor
                .execute_profiled_all(&inputs)
                .expect("second execute_profiled_all");
            assert_eq!(prof_outputs_2, expected_outputs);
            assert_eq!(prof_records_2.len(), expected_stages);
            if uses_gpu_ts {
                assert_eq!(PROFILED_SUBMIT_COUNT.load(Ordering::SeqCst) - s1, 1);
                assert_eq!(PROFILED_POLL_COUNT.load(Ordering::SeqCst) - p1, 1);
                assert_eq!(
                    PROFILED_VALIDATION_SCOPE_COUNT.load(Ordering::SeqCst) - v1,
                    0,
                    "subsequent GPU-timestamped dispatches must skip validation error scope"
                );
            }

            // 3. execute_raw_bytes_profiled_all: 1 submit, 1 poll, 0 validation scopes.
            let s2 = PROFILED_SUBMIT_COUNT.load(Ordering::SeqCst);
            let p2 = PROFILED_POLL_COUNT.load(Ordering::SeqCst);
            let v2 = PROFILED_VALIDATION_SCOPE_COUNT.load(Ordering::SeqCst);
            let (raw_prof_outputs, raw_prof_records) = executor
                .execute_raw_bytes_profiled_all(&raw_inputs)
                .expect("execute_raw_bytes_profiled_all");
            assert_eq!(raw_prof_outputs, expected_raw);
            assert_eq!(raw_prof_records.len(), expected_stages);
            if uses_gpu_ts {
                assert_eq!(PROFILED_SUBMIT_COUNT.load(Ordering::SeqCst) - s2, 1);
                assert_eq!(PROFILED_POLL_COUNT.load(Ordering::SeqCst) - p2, 1);
                assert_eq!(
                    PROFILED_VALIDATION_SCOPE_COUNT.load(Ordering::SeqCst) - v2,
                    0
                );
            }

            // 4. execute_raw_bytes_profiled_with: 1 submit, 1 poll, 0 validation scopes.
            let s3 = PROFILED_SUBMIT_COUNT.load(Ordering::SeqCst);
            let p3 = PROFILED_POLL_COUNT.load(Ordering::SeqCst);
            let v3 = PROFILED_VALIDATION_SCOPE_COUNT.load(Ordering::SeqCst);
            let mut visited = Vec::new();
            let with_records = executor
                .execute_raw_bytes_profiled_with(&raw_inputs, |out_idx, slice, storage_type| {
                    assert_eq!(storage_type, WgslStorageType::F32);
                    visited.push((out_idx, slice.to_vec()));
                    Ok(())
                })
                .expect("execute_raw_bytes_profiled_with");
            assert_eq!(visited.len(), 2);
            assert_eq!(visited[0], (0, expected_raw[0].clone()));
            assert_eq!(visited[1], (1, expected_raw[1].clone()));
            assert_eq!(with_records.len(), expected_stages);
            if uses_gpu_ts {
                assert_eq!(PROFILED_SUBMIT_COUNT.load(Ordering::SeqCst) - s3, 1);
                assert_eq!(PROFILED_POLL_COUNT.load(Ordering::SeqCst) - p3, 1);
                assert_eq!(
                    PROFILED_VALIDATION_SCOPE_COUNT.load(Ordering::SeqCst) - v3,
                    0
                );
            }

            // 5. dispatch_and_sync_profiled (no output staging copy/map): 1 submit, 1 poll, 0 val.
            let s4 = PROFILED_SUBMIT_COUNT.load(Ordering::SeqCst);
            let p4 = PROFILED_POLL_COUNT.load(Ordering::SeqCst);
            let v4 = PROFILED_VALIDATION_SCOPE_COUNT.load(Ordering::SeqCst);
            let (stage_ns, timing_source) = executor
                .dispatch_and_sync_profiled()
                .expect("dispatch_and_sync_profiled");
            assert_eq!(stage_ns.len(), expected_stages);
            assert!(stage_ns.iter().all(|ns| ns.is_finite() && *ns >= 0.0));
            if uses_gpu_ts {
                assert_eq!(timing_source, TIMING_SOURCE_GPU_TIMESTAMP);
                assert_eq!(PROFILED_SUBMIT_COUNT.load(Ordering::SeqCst) - s4, 1);
                assert_eq!(PROFILED_POLL_COUNT.load(Ordering::SeqCst) - p4, 1);
                assert_eq!(
                    PROFILED_VALIDATION_SCOPE_COUNT.load(Ordering::SeqCst) - v4,
                    0
                );
            }

            // 6. execute_profiled_host_fallback_all: matches outputs and reports host fallback.
            let (fb_outputs, fb_records) = executor
                .execute_profiled_host_fallback_all(&inputs)
                .expect("execute_profiled_host_fallback_all");
            assert_eq!(fb_outputs, expected_outputs);
            assert_eq!(fb_records.len(), expected_stages);
            assert!(
                fb_records
                    .iter()
                    .all(|r| r.timing_source.as_deref() == Some(TIMING_SOURCE_HOST_SYNC_FALLBACK))
            );
        }

        #[test]
        fn profiled_raw_with_error_unmaps_timestamp_and_output_staging_buffers() {
            let _enum_guard = TEST_ENUM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let module =
                crate::ir::parse_mlir(MULTI_OUTPUT_PROFILED_TEST_MLIR).expect("parse MLIR");
            let executor = WgpuExecutor::compile(&module, &TargetConfig::default(), None)
                .expect("compile multi-output WGSL");

            let a = vec![2.0_f32, 3.0, 4.0, 5.0];
            let b = vec![1.0_f32, 1.0, 1.0, 1.0];
            let c = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
            let inputs = vec![a.clone(), b.clone(), c.clone()];
            let a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
            let c_bytes: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
            let raw_inputs: [&[u8]; 3] = [&a_bytes, &b_bytes, &c_bytes];

            let expected = executor.execute_all(&inputs).expect("baseline execute_all");

            // Fail inside callback on output 0 while ts_staging_buffer and output 1 are still
            // mapped; StagingUnmapGuard must unmap every buffer cleanly.
            let err = executor
                .execute_raw_bytes_profiled_with(&raw_inputs, |out_idx, _slice, _ty| {
                    bail!("intentional callback failure on output {out_idx}")
                })
                .expect_err("callback error must propagate");
            assert!(err.to_string().contains("intentional callback failure"));

            // Subsequent profiled execution on the same executor must succeed cleanly.
            let (recovered_outputs, records) = executor
                .execute_profiled_all(&inputs)
                .expect("subsequent execute_profiled_all after callback error");
            assert_eq!(recovered_outputs, expected);
            assert_eq!(records.len(), executor.plan.stages.len());
        }
    }
}

#[cfg(not(feature = "gpu-wgpu"))]
mod imp {
    use super::{
        WgpuDeviceInfo, WgpuDeviceOptions, WgpuExecutionResult, WgslBenchmarkOutput,
        WgslBenchmarkWithDeviceOutput,
    };
    use crate::codegen::{OpProfileRecord, TargetConfig, WgslKernelDispatchPlan};
    use crate::ir::Module;
    use anyhow::{Result, bail};

    fn missing_feature_error() -> anyhow::Error {
        anyhow::anyhow!(
            "WGSL GPU execution requires the `gpu-wgpu` Cargo feature; \
             rebuild CastForge with `--features gpu-wgpu` \
             (or `cargo build -p castforge-capi --features gpu-wgpu` for the C/Python library)"
        )
    }

    /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
    pub fn list_wgpu_devices() -> Result<Vec<WgpuDeviceInfo>> {
        Err(missing_feature_error())
    }

    /// Stub `wgpu` compute executor when built without the `gpu-wgpu` feature.
    pub struct WgpuExecutor {
        _private: (),
    }

    impl WgpuExecutor {
        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn compile(
            _module: &Module,
            _config: &TargetConfig,
            _func_name: Option<&str>,
        ) -> Result<Self> {
            Err(missing_feature_error())
        }

        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn compile_with_device(
            _module: &Module,
            _config: &TargetConfig,
            _func_name: Option<&str>,
            _device_options: &WgpuDeviceOptions,
        ) -> Result<Self> {
            Err(missing_feature_error())
        }

        /// Unreachable stub; compiling without `gpu-wgpu` always fails in [`Self::compile`].
        pub fn plan(&self) -> &WgslKernelDispatchPlan {
            unreachable!("WgpuExecutor cannot be constructed without the `gpu-wgpu` feature")
        }

        /// Unreachable stub; compiling without `gpu-wgpu` always fails in [`Self::compile`].
        pub fn adapter_name(&self) -> &str {
            "unavailable"
        }

        /// Always returns `false` when built without the `gpu-wgpu` feature.
        pub fn supports_timestamp_query(&self) -> bool {
            false
        }

        /// Unreachable stub; compiling without `gpu-wgpu` always fails in [`Self::compile`].
        pub fn device_uri(&self) -> &str {
            "unavailable"
        }

        /// Unreachable stub; compiling without `gpu-wgpu` always fails in [`Self::compile`].
        pub fn device_info(&self) -> &WgpuDeviceInfo {
            unreachable!("WgpuExecutor cannot be constructed without the `gpu-wgpu` feature")
        }

        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn execute_all(&self, _inputs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
            Err(missing_feature_error())
        }

        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn execute(&self, _inputs: &[Vec<f32>]) -> Result<Vec<f32>> {
            Err(missing_feature_error())
        }

        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn execute_raw_bytes_all(&self, _inputs: &[&[u8]]) -> Result<Vec<Vec<u8>>> {
            Err(missing_feature_error())
        }

        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn execute_raw_bytes_with<F>(&self, _inputs: &[&[u8]], _on_output: F) -> Result<()>
        where
            F: FnMut(usize, &[u8], crate::codegen::WgslStorageType) -> Result<()>,
        {
            Err(missing_feature_error())
        }

        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn execute_raw_bytes(&self, _inputs: &[&[u8]]) -> Result<Vec<u8>> {
            Err(missing_feature_error())
        }

        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn execute_raw_bytes_profiled_all(
            &self,
            _inputs: &[&[u8]],
        ) -> Result<(Vec<Vec<u8>>, Vec<OpProfileRecord>)> {
            Err(missing_feature_error())
        }

        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn execute_raw_bytes_profiled_with<F>(
            &self,
            _inputs: &[&[u8]],
            _on_output: F,
        ) -> Result<Vec<OpProfileRecord>>
        where
            F: FnMut(usize, &[u8], crate::codegen::WgslStorageType) -> Result<()>,
        {
            Err(missing_feature_error())
        }

        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn execute_profiled_all(
            &self,
            _inputs: &[Vec<f32>],
        ) -> Result<(Vec<Vec<f32>>, Vec<OpProfileRecord>)> {
            Err(missing_feature_error())
        }

        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn execute_profiled(
            &self,
            _inputs: &[Vec<f32>],
        ) -> Result<(Vec<f32>, Vec<OpProfileRecord>)> {
            Err(missing_feature_error())
        }

        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn execute_profiled_host_fallback_all(
            &self,
            _inputs: &[Vec<f32>],
        ) -> Result<(Vec<Vec<f32>>, Vec<OpProfileRecord>)> {
            Err(missing_feature_error())
        }

        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn execute_profiled_host_fallback(
            &self,
            _inputs: &[Vec<f32>],
        ) -> Result<(Vec<f32>, Vec<OpProfileRecord>)> {
            Err(missing_feature_error())
        }
    }

    /// Reports that CastForge was compiled without the optional `gpu-wgpu` Cargo feature.
    pub fn probe_adapter_info() -> super::WgpuAdapterProbe {
        super::WgpuAdapterProbe::FeatureDisabled
    }

    /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
    pub fn execute_wgsl_module_all(
        _module: &Module,
        _config: &TargetConfig,
        _func_name: Option<&str>,
        _inputs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        bail!("{}", missing_feature_error())
    }

    /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
    pub fn execute_wgsl_module(
        _module: &Module,
        _config: &TargetConfig,
        _func_name: Option<&str>,
        _inputs: &[Vec<f32>],
    ) -> Result<Vec<f32>> {
        bail!("{}", missing_feature_error())
    }

    /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
    pub fn execute_wgsl_module_profiled(
        _module: &Module,
        _config: &TargetConfig,
        _func_name: Option<&str>,
        _inputs: &[Vec<f32>],
    ) -> Result<(Vec<f32>, Vec<OpProfileRecord>)> {
        bail!("{}", missing_feature_error())
    }

    /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
    pub fn execute_wgsl_module_profiled_with_device(
        _module: &Module,
        _config: &TargetConfig,
        _func_name: Option<&str>,
        _inputs: &[Vec<f32>],
        _device_options: &WgpuDeviceOptions,
    ) -> Result<(WgpuExecutionResult, Vec<OpProfileRecord>)> {
        bail!("{}", missing_feature_error())
    }

    /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
    pub fn execute_wgsl_module_with_device(
        _module: &Module,
        _config: &TargetConfig,
        _func_name: Option<&str>,
        _inputs: &[Vec<f32>],
        _device_options: &WgpuDeviceOptions,
    ) -> Result<WgpuExecutionResult> {
        bail!("{}", missing_feature_error())
    }

    /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
    #[expect(clippy::too_many_arguments)]
    pub fn benchmark_wgsl_module(
        _module: &Module,
        _config: &TargetConfig,
        _func_name: Option<&str>,
        _inputs: &[Vec<f32>],
        _warmup: usize,
        _iterations: usize,
        _repetitions: usize,
        _min_time_ns: f64,
        _profile_ops: bool,
    ) -> Result<WgslBenchmarkOutput> {
        bail!("{}", missing_feature_error())
    }

    /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
    #[expect(clippy::too_many_arguments)]
    pub fn benchmark_wgsl_module_with_device(
        _module: &Module,
        _config: &TargetConfig,
        _func_name: Option<&str>,
        _inputs: &[Vec<f32>],
        _warmup: usize,
        _iterations: usize,
        _repetitions: usize,
        _min_time_ns: f64,
        _profile_ops: bool,
        _device_options: &WgpuDeviceOptions,
    ) -> Result<WgslBenchmarkWithDeviceOutput> {
        bail!("{}", missing_feature_error())
    }
}

pub use imp::{
    WgpuExecutor, benchmark_wgsl_module, benchmark_wgsl_module_with_device, execute_wgsl_module,
    execute_wgsl_module_all, execute_wgsl_module_profiled,
    execute_wgsl_module_profiled_with_device, execute_wgsl_module_with_device, list_wgpu_devices,
    probe_adapter_info,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_limits() -> WgpuDispatchLimits {
        WgpuDispatchLimits {
            max_storage_buffers_per_shader_stage: 8,
            max_storage_buffer_binding_size: 1 << 27,
            max_buffer_size: 1 << 28,
            max_compute_workgroup_size_x: 256,
            max_compute_invocations_per_workgroup: 256,
            max_compute_workgroups_per_dimension: 65535,
        }
    }

    fn make_device(
        uri: &str,
        name: &str,
        backend: &str,
        device_type: &str,
        is_cpu: bool,
    ) -> WgpuDeviceInfo {
        WgpuDeviceInfo {
            uri: uri.to_string(),
            name: name.to_string(),
            backend: backend.to_string(),
            device_type: device_type.to_string(),
            is_cpu,
            vendor_id: 0x10de,
            device_id: 0x2684,
            driver: "test-driver".to_string(),
            driver_info: "1.0".to_string(),
            limits: sample_limits(),
        }
    }

    #[test]
    fn test_parse_device_selector_variants() {
        assert_eq!(
            parse_device_selector("auto").expect("auto"),
            WgpuDeviceSelector::Auto
        );
        assert_eq!(
            parse_device_selector("  AUTO ").expect("AUTO"),
            WgpuDeviceSelector::Auto
        );
        assert_eq!(
            parse_device_selector("").expect("empty"),
            WgpuDeviceSelector::Auto
        );
        assert_eq!(
            parse_device_selector("vulkan://0").expect("vulkan://0"),
            WgpuDeviceSelector::CanonicalUri {
                backend: "vulkan".to_string(),
                index: 0,
            }
        );
        assert_eq!(
            parse_device_selector("cpu://0").expect("cpu://0"),
            WgpuDeviceSelector::CanonicalUri {
                backend: "cpu".to_string(),
                index: 0,
            }
        );
        assert_eq!(
            parse_device_selector("VULKAN://1").expect("VULKAN://1"),
            WgpuDeviceSelector::CanonicalUri {
                backend: "vulkan".to_string(),
                index: 1,
            }
        );
        assert_eq!(
            parse_device_selector("vulkan").expect("vulkan"),
            WgpuDeviceSelector::Backend("vulkan".to_string())
        );
        assert_eq!(
            parse_device_selector("NVIDIA RTX 4090").expect("substring"),
            WgpuDeviceSelector::NameSubstring("NVIDIA RTX 4090".to_string())
        );

        for unsupported in ["cuda://0", "metal://0", "dx12://0", "gl://0", "webgpu://0"] {
            let err =
                parse_device_selector(unsupported).expect_err("unsupported scheme should fail");
            assert!(
                err.to_string().contains("Unknown device URI scheme"),
                "{unsupported}: {err}"
            );
        }

        let bad_idx = parse_device_selector("vulkan://abc").expect_err("bad index should fail");
        assert!(bad_idx.to_string().contains("Invalid device index"));
    }

    #[test]
    fn test_select_adapter_multi_gpu_and_preference() {
        let adapters = vec![
            make_device(
                "cpu://0",
                "llvmpipe (LLVM 19.1, 256 bits)",
                "vulkan",
                "cpu",
                true,
            ),
            make_device(
                "vulkan://0",
                "Intel UHD Graphics",
                "vulkan",
                "integrated_gpu",
                false,
            ),
            make_device(
                "vulkan://1",
                "NVIDIA GeForce RTX 4090",
                "vulkan",
                "discrete_gpu",
                false,
            ),
        ];

        // Auto prefers discrete GPU over integrated and CPU.
        let picked = select_adapter_from_list(&adapters, &WgpuDeviceOptions::default())
            .expect("auto should pick discrete");
        assert_eq!(picked.uri, "vulkan://1");

        // Explicit canonical URI picks exact adapter.
        let picked = select_adapter_from_list(
            &adapters,
            &WgpuDeviceOptions {
                device: Some("vulkan://0".to_string()),
                allow_cpu_fallback: false,
            },
        )
        .expect("vulkan://0");
        assert_eq!(picked.name, "Intel UHD Graphics");

        // Backend-only selector picks best hardware adapter on that backend.
        let picked = select_adapter_from_list(
            &adapters,
            &WgpuDeviceOptions {
                device: Some("vulkan".to_string()),
                allow_cpu_fallback: false,
            },
        )
        .expect("vulkan");
        assert_eq!(picked.uri, "vulkan://1");

        // Substring selector is case-insensitive.
        let picked = select_adapter_from_list(
            &adapters,
            &WgpuDeviceOptions {
                device: Some("rtx 4090".to_string()),
                allow_cpu_fallback: false,
            },
        )
        .expect("substring");
        assert_eq!(picked.uri, "vulkan://1");

        // Unsupported non-Vulkan selectors fail fast.
        for bad in ["metal://0", "dx12://0"] {
            let err = select_adapter_from_list(
                &adapters,
                &WgpuDeviceOptions {
                    device: Some(bad.to_string()),
                    allow_cpu_fallback: true,
                },
            )
            .expect_err("non-Vulkan selector should fail");
            assert!(err.to_string().contains("Unknown device URI scheme"));
        }
    }

    #[test]
    fn test_select_adapter_cpu_only_fallback_and_rejection() {
        let cpu_only = vec![make_device(
            "cpu://0",
            "llvmpipe (LLVM 19.1, 256 bits)",
            "vulkan",
            "cpu",
            true,
        )];

        // Auto with default allow_cpu_fallback=true selects cpu://0.
        let picked = select_adapter_from_list(&cpu_only, &WgpuDeviceOptions::default())
            .expect("auto with fallback");
        assert_eq!(picked.uri, "cpu://0");
        assert!(picked.is_cpu);

        // Auto with allow_cpu_fallback=false fails and lists available adapters.
        let err = select_adapter_from_list(
            &cpu_only,
            &WgpuDeviceOptions {
                device: Some("auto".to_string()),
                allow_cpu_fallback: false,
            },
        )
        .expect_err("no-cpu-fallback should reject cpu-only host");
        let msg = err.to_string();
        assert!(msg.contains("cpu://0"), "got: {msg}");
        assert!(msg.contains("llvmpipe"), "got: {msg}");

        // Explicit vulkan://0 on CPU-only host fails (no silent CPU fallback).
        let err = select_adapter_from_list(
            &cpu_only,
            &WgpuDeviceOptions {
                device: Some("vulkan://0".to_string()),
                allow_cpu_fallback: true,
            },
        )
        .expect_err("vulkan://0 should not silently fall back to cpu://0");
        let msg = err.to_string();
        assert!(msg.contains("vulkan://0"), "got: {msg}");
        assert!(msg.contains("cpu://0"), "got: {msg}");

        // Explicit backend `vulkan` on CPU-only host fails (no silent CPU fallback).
        let err = select_adapter_from_list(
            &cpu_only,
            &WgpuDeviceOptions {
                device: Some("vulkan".to_string()),
                allow_cpu_fallback: true,
            },
        )
        .expect_err("vulkan backend should not silently fall back to cpu");
        assert!(err.to_string().contains("cpu://0"));

        // Explicit cpu://0 succeeds when allow_cpu_fallback=true, fails when false.
        let picked = select_adapter_from_list(
            &cpu_only,
            &WgpuDeviceOptions {
                device: Some("cpu://0".to_string()),
                allow_cpu_fallback: true,
            },
        )
        .expect("explicit cpu://0");
        assert_eq!(picked.uri, "cpu://0");

        let err = select_adapter_from_list(
            &cpu_only,
            &WgpuDeviceOptions {
                device: Some("cpu://0".to_string()),
                allow_cpu_fallback: false,
            },
        )
        .expect_err("cpu://0 with no-cpu-fallback should fail");
        assert!(err.to_string().contains("cpu://0"));
    }
}
