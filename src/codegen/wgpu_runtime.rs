//! Portable WebGPU (`wgpu`) compute execution runtime for emitted WGSL shaders.
//!
//! Enabled via the optional `gpu-wgpu` Cargo feature (`--features gpu-wgpu`). When compiled
//! without `gpu-wgpu`, every entry point returns a clear, non-panicking error instructing the
//! user to rebuild with `--features gpu-wgpu`.

use crate::codegen::{OpProfileRecord, WgslKernelDispatchPlan};
use anyhow::{Result, bail};

/// Return payload for [`benchmark_wgsl_module`]:
/// `(per_repetition_latency_ns, last_output_tensor, optional_stage_op_profiles)`.
pub type WgslBenchmarkOutput = (Vec<Vec<f64>>, Vec<f32>, Option<Vec<OpProfileRecord>>);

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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
        WGPU_MAX_STAGES_PER_QUERY_SET, WgpuDispatchLimits, WgslBenchmarkOutput,
        plan_timestamp_query_chunks, validate_dispatch_plan_limits,
    };
    use crate::codegen::{
        OpProfileRecord, TargetConfig, WgslBindingKind, WgslKernelDispatchPlan, WgslStorageType,
        emit_wgsl_module_with_metadata, finalize_op_profile_records, sanitize_ident,
    };
    use crate::ir::Module;
    use anyhow::{Context, Result, anyhow, bail};
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Instant;

    struct SharedWgpuContext {
        _instance: wgpu::Instance,
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        dispatch_limits: WgpuDispatchLimits,
        is_cpu_adapter: bool,
        supports_timestamp_query: bool,
    }

    static SHARED_CONTEXT: Mutex<Option<Arc<SharedWgpuContext>>> = Mutex::new(None);
    // Serialize pipeline compilation and execution on CPU software adapters (Mesa Lavapipe /
    // LLVM JIT) to avoid concurrent-device/thread crashes observed in coverage/CI runs.
    static CPU_ADAPTER_LOCK: Mutex<()> = Mutex::new(());

    fn get_or_try_init_context<T, F>(cell: &Mutex<Option<Arc<T>>>, init: F) -> Result<Arc<T>>
    where
        F: FnOnce() -> Result<T>,
    {
        let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ctx) = guard.as_ref() {
            return Ok(Arc::clone(ctx));
        }
        let initialized = Arc::new(init()?);
        *guard = Some(Arc::clone(&initialized));
        Ok(initialized)
    }

    fn init_shared_wgpu_context() -> Result<SharedWgpuContext> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let adapter = request_best_adapter(&instance)?;
        let adapter_info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", adapter_info.name, adapter_info.backend);
        let is_cpu_adapter = adapter_info.device_type == wgpu::DeviceType::Cpu;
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
        .map_err(|e| anyhow!("Failed to create wgpu device on `{adapter_name}`: {e}"))?;

        let limits = device.limits();
        let dispatch_limits = WgpuDispatchLimits {
            max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
        };

        Ok(SharedWgpuContext {
            _instance: instance,
            device,
            queue,
            adapter_name,
            dispatch_limits,
            is_cpu_adapter,
            supports_timestamp_query,
        })
    }

    fn shared_wgpu_context() -> Result<Arc<SharedWgpuContext>> {
        get_or_try_init_context(&SHARED_CONTEXT, init_shared_wgpu_context)
    }

    const EMPTY_STORAGE_BYTES: [u8; 4] = [0u8; 4];

    struct TimestampResources {
        chunks: Vec<(usize, u64)>,
        query_sets: Vec<(u32, wgpu::QuerySet)>,
        resolve_buffer: wgpu::Buffer,
        ts_staging_buffer: wgpu::Buffer,
        total_resolve_bytes: u64,
    }

    struct WgpuMutableState {
        staging_buffer: wgpu::Buffer,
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

    /// Compiled, reusable `wgpu` compute pipeline and storage buffers for a WGSL kernel.
    pub struct WgpuExecutor {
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
        workspace_buffers: Vec<wgpu::Buffer>,
        output_buffer: wgpu::Buffer,
        output_byte_size: u64,
        state: Mutex<WgpuMutableState>,
    }

    impl WgpuExecutor {
        /// Lowers `module` to WGSL, validates adapter limits, and compiles compute pipelines once.
        pub fn compile(
            module: &Module,
            config: &TargetConfig,
            func_name: Option<&str>,
        ) -> Result<Self> {
            let compiled = emit_wgsl_module_with_metadata(module, config)?;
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

            let ctx = shared_wgpu_context()?;
            validate_dispatch_plan_limits(&plan, &ctx.dispatch_limits)?;

            let _guard = ctx
                .is_cpu_adapter
                .then(|| CPU_ADAPTER_LOCK.lock().unwrap_or_else(|e| e.into_inner()));
            let device = ctx.device.clone();
            let queue = ctx.queue.clone();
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
            let mut workspace_buffers = Vec::new();
            let mut output_buffer_opt: Option<(wgpu::Buffer, u64)> = None;
            let mut binding_refs: Vec<(u32, wgpu::Buffer)> =
                Vec::with_capacity(plan.bindings.len());

            for b in &plan.bindings {
                let usage = match b.kind {
                    WgslBindingKind::Input { .. } => {
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
                    }
                    WgslBindingKind::Arena | WgslBindingKind::Workspace => {
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
                    }
                    WgslBindingKind::Output => {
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
                    WgslBindingKind::Arena | WgslBindingKind::Workspace => {
                        workspace_buffers.push(buf);
                    }
                    WgslBindingKind::Output => {
                        output_buffer_opt = Some((buf, desc.byte_size));
                    }
                }
            }

            let (output_buffer, output_byte_size) = output_buffer_opt.ok_or_else(|| {
                anyhow!(
                    "WGSL kernel `{}` dispatch plan has no output buffer binding",
                    plan.kernel_name
                )
            })?;

            let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("castforge_wgsl_readback"),
                size: output_byte_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            Ok(Self {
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
                workspace_buffers,
                output_buffer,
                output_byte_size,
                state: Mutex::new(WgpuMutableState {
                    staging_buffer,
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

        /// Uploads `inputs`, dispatches all ordered WGSL compute stages, synchronizes completion,
        /// and reads back the output tensor.
        pub fn execute(&self, inputs: &[Vec<f32>]) -> Result<Vec<f32>> {
            let mut state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            self.upload_inputs_locked(inputs, &mut state.upload_scratch)?;

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("castforge_wgsl_encoder"),
                });
            self.encode_compute_stages(&mut encoder)?;
            encoder.copy_buffer_to_buffer(
                &self.output_buffer,
                0,
                &state.staging_buffer,
                0,
                self.output_byte_size,
            );
            self.queue.submit(std::iter::once(encoder.finish()));

            self.map_and_decode_staging(&state.staging_buffer)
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

        fn encode_compute_stages(&self, encoder: &mut wgpu::CommandEncoder) -> Result<()> {
            for ws_buf in &self.workspace_buffers {
                encoder.clear_buffer(ws_buf, 0, None);
            }
            encoder.clear_buffer(&self.output_buffer, 0, None);

            for (stage, pipeline) in self.plan.stages.iter().zip(self.pipelines.iter()) {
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
            Ok(())
        }

        fn dispatch_and_sync(&self) -> Result<()> {
            let _state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("castforge_wgsl_encoder"),
                });
            self.encode_compute_stages(&mut encoder)?;
            self.queue.submit(std::iter::once(encoder.finish()));
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| anyhow!("wgpu device poll failed: {e}"))?;
            Ok(())
        }

        fn readback_output(&self) -> Result<Vec<f32>> {
            let state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("castforge_wgsl_readback_encoder"),
                });
            encoder.copy_buffer_to_buffer(
                &self.output_buffer,
                0,
                &state.staging_buffer,
                0,
                self.output_byte_size,
            );
            self.queue.submit(std::iter::once(encoder.finish()));

            self.map_and_decode_staging(&state.staging_buffer)
        }

        /// Executes all WGSL compute stages with per-stage timing, using GPU timestamp queries
        /// when `TIMESTAMP_QUERY` is supported or falling back to per-stage host synchronization.
        pub fn execute_profiled(
            &self,
            inputs: &[Vec<f32>],
        ) -> Result<(Vec<f32>, Vec<OpProfileRecord>)> {
            let (output, stage_ns) =
                self.execute_with_stage_timings(inputs, self.supports_timestamp_query)?;
            let calls = vec![1u64; stage_ns.len()];
            let records = build_stage_profile_records(&self.plan, &calls, &stage_ns, &stage_ns);
            Ok((output, records))
        }

        /// Executes all WGSL compute stages using the host-side per-stage synchronization fallback.
        pub fn execute_profiled_host_fallback(
            &self,
            inputs: &[Vec<f32>],
        ) -> Result<(Vec<f32>, Vec<OpProfileRecord>)> {
            let (output, stage_ns) = self.execute_with_stage_timings(inputs, false)?;
            let calls = vec![1u64; stage_ns.len()];
            let records = build_stage_profile_records(&self.plan, &calls, &stage_ns, &stage_ns);
            Ok((output, records))
        }

        fn execute_with_stage_timings(
            &self,
            inputs: &[Vec<f32>],
            use_gpu_timestamps: bool,
        ) -> Result<(Vec<f32>, Vec<f64>)> {
            let mut state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            self.upload_inputs_locked(inputs, &mut state.upload_scratch)?;

            let stage_ns = self.dispatch_profiled_locked(&mut state, use_gpu_timestamps)?;

            let mut copy_encoder =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("castforge_wgsl_readback_encoder"),
                    });
            copy_encoder.copy_buffer_to_buffer(
                &self.output_buffer,
                0,
                &state.staging_buffer,
                0,
                self.output_byte_size,
            );
            self.queue.submit(std::iter::once(copy_encoder.finish()));

            let output = self.map_and_decode_staging(&state.staging_buffer)?;
            Ok((output, stage_ns))
        }

        fn dispatch_and_sync_profiled(&self) -> Result<Vec<f64>> {
            let mut state = self.lock_state();
            let _cpu_guard = self.lock_cpu_adapter();
            self.dispatch_profiled_locked(&mut state, self.supports_timestamp_query)
        }

        fn dispatch_profiled_locked(
            &self,
            state: &mut WgpuMutableState,
            use_gpu_timestamps: bool,
        ) -> Result<Vec<f64>> {
            let period_ns = f64::from(self.queue.get_timestamp_period());
            if use_gpu_timestamps
                && self.supports_timestamp_query
                && period_ns.is_finite()
                && period_ns > 0.0
            {
                self.dispatch_with_gpu_timestamps_locked(state, period_ns)
            } else {
                self.execute_with_host_stage_timings_locked()
            }
        }

        fn ensure_timestamp_resources<'a>(
            &self,
            slot: &'a mut Option<TimestampResources>,
        ) -> Result<&'a TimestampResources> {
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
                });
            }
            slot.as_ref()
                .ok_or_else(|| anyhow!("Failed to initialize wgpu timestamp resources"))
        }

        fn dispatch_with_gpu_timestamps_locked(
            &self,
            state: &mut WgpuMutableState,
            period_ns: f64,
        ) -> Result<Vec<f64>> {
            let ts = self.ensure_timestamp_resources(&mut state.timestamp_resources)?;

            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("castforge_wgsl_profiled_encoder"),
                });

            for ws_buf in &self.workspace_buffers {
                encoder.clear_buffer(ws_buf, 0, None);
            }
            encoder.clear_buffer(&self.output_buffer, 0, None);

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
                        let g = u32::try_from(g_idx).map_err(|_| anyhow!("Bind group overflow"))?;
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
            let cmd = encoder.finish();
            if let Some(err) = pollster::block_on(scope.pop()) {
                bail!("wgpu timestamp query resolve validation failed: {err}");
            }
            self.queue.submit(std::iter::once(cmd));

            let _ts_unmap_guard = StagingUnmapGuard {
                buffer: &ts.ts_staging_buffer,
            };
            let ts_slice = ts.ts_staging_buffer.slice(..);
            let (ts_tx, ts_rx) = mpsc::channel();
            ts_slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = ts_tx.send(res);
            });
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| anyhow!("wgpu device poll failed: {e}"))?;
            ts_rx
                .recv()
                .context("wgpu timestamp readback channel closed unexpectedly")?
                .map_err(|e| anyhow!("wgpu timestamp staging buffer map_async failed: {e}"))?;

            let mut stage_ns = Vec::with_capacity(self.plan.stages.len());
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
            Ok(stage_ns)
        }

        fn map_and_decode_staging(&self, staging: &wgpu::Buffer) -> Result<Vec<f32>> {
            let _unmap_guard = StagingUnmapGuard { buffer: staging };
            let slice = staging.slice(..);
            let (tx, rx) = mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| anyhow!("wgpu device poll failed: {e}"))?;
            rx.recv()
                .context("wgpu readback channel closed unexpectedly")?
                .map_err(|e| anyhow!("wgpu staging buffer map_async failed: {e}"))?;

            let mapped = slice
                .get_mapped_range()
                .map_err(|e| anyhow!("wgpu staging buffer get_mapped_range failed: {e}"))?;
            decode_storage_bytes_to_f32(
                &mapped,
                self.plan.output_elems,
                self.plan.output_storage_type,
            )
        }

        fn execute_with_host_stage_timings_locked(&self) -> Result<Vec<f64>> {
            let mut clear_encoder =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("castforge_wgsl_clear_encoder"),
                    });
            for ws_buf in &self.workspace_buffers {
                clear_encoder.clear_buffer(ws_buf, 0, None);
            }
            clear_encoder.clear_buffer(&self.output_buffer, 0, None);
            self.queue.submit(std::iter::once(clear_encoder.finish()));
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| anyhow!("wgpu device poll failed during buffer clear: {e}"))?;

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
    ) -> Vec<OpProfileRecord> {
        let dtype = storage_type_label(plan.output_storage_type);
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
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            request_best_adapter(&instance).map(|adapter| {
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

    /// Compiles and executes `module` once on a `wgpu` adapter and returns the output tensor.
    pub fn execute_wgsl_module(
        module: &Module,
        config: &TargetConfig,
        func_name: Option<&str>,
        inputs: &[Vec<f32>],
    ) -> Result<Vec<f32>> {
        let executor = WgpuExecutor::compile(module, config, func_name)?;
        executor.execute(inputs)
    }

    /// Compiles and executes `module` once on a `wgpu` adapter with per-stage timing enabled,
    /// returning `(output_tensor, op_profile_records)`.
    pub fn execute_wgsl_module_profiled(
        module: &Module,
        config: &TargetConfig,
        func_name: Option<&str>,
        inputs: &[Vec<f32>],
    ) -> Result<(Vec<f32>, Vec<OpProfileRecord>)> {
        let executor = WgpuExecutor::compile(module, config, func_name)?;
        executor.execute_profiled(inputs)
    }

    /// Compiles `module` once on a `wgpu` adapter, runs warmup and timed repetitions, and returns
    /// `(per_repetition_latency_ns, last_output_tensor, optional_stage_op_profiles)`.
    #[allow(clippy::too_many_arguments)]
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
        let executor = WgpuExecutor::compile(module, config, func_name)?;
        let reps = repetitions.max(1);
        let min_iters = iterations.max(1);

        executor.upload_inputs(inputs)?;

        for _ in 0..warmup {
            executor.dispatch_and_sync()?;
        }

        let stage_count = executor.plan().stages.len();
        let mut stage_calls = vec![0u64; stage_count];
        let mut stage_min_ns = vec![f64::MAX; stage_count];
        let mut stage_total_ns = vec![0.0_f64; stage_count];

        let mut rep_samples = Vec::with_capacity(reps);
        for _ in 0..reps {
            let mut samples = Vec::with_capacity(min_iters);
            let mut rep_elapsed_ns = 0.0_f64;
            loop {
                let start = Instant::now();
                if profile_ops {
                    let stage_ns = executor.dispatch_and_sync_profiled()?;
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
                } else {
                    executor.dispatch_and_sync()?;
                }
                let elapsed_ns = start.elapsed().as_nanos() as f64;
                samples.push(elapsed_ns);
                rep_elapsed_ns += elapsed_ns;
                if samples.len() >= min_iters && rep_elapsed_ns >= min_time_ns {
                    break;
                }
            }
            rep_samples.push(samples);
        }

        let last_output = executor.readback_output()?;
        let op_profiles = profile_ops.then(|| {
            build_stage_profile_records(
                executor.plan(),
                &stage_calls,
                &stage_min_ns,
                &stage_total_ns,
            )
        });
        Ok((rep_samples, last_output, op_profiles))
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[test]
        fn test_retryable_context_init_does_not_cache_errors() {
            let cell: Mutex<Option<Arc<usize>>> = Mutex::new(None);
            let attempts = AtomicUsize::new(0);

            let first = get_or_try_init_context(&cell, || {
                attempts.fetch_add(1, Ordering::SeqCst);
                bail!("transient adapter error")
            });
            assert!(first.is_err());
            assert_eq!(attempts.load(Ordering::SeqCst), 1);

            let second = get_or_try_init_context(&cell, || {
                attempts.fetch_add(1, Ordering::SeqCst);
                Ok(42usize)
            })
            .expect("second attempt should succeed");
            assert_eq!(*second, 42);
            assert_eq!(attempts.load(Ordering::SeqCst), 2);

            let third = get_or_try_init_context(&cell, || {
                attempts.fetch_add(1, Ordering::SeqCst);
                Ok(99usize)
            })
            .expect("third attempt should reuse cached context");
            assert_eq!(*third, 42);
            assert_eq!(attempts.load(Ordering::SeqCst), 2);
            assert!(Arc::ptr_eq(&second, &third));
        }

        #[test]
        fn test_retryable_context_init_recovers_from_poisoned_mutex() {
            let cell = Arc::new(Mutex::new(None::<Arc<usize>>));
            let cell_clone = Arc::clone(&cell);
            let handle = std::thread::spawn(move || {
                let _guard = cell_clone.lock().expect("lock mutex");
                panic!("simulate panic while holding context lock");
            });
            assert!(handle.join().is_err());

            let recovered = get_or_try_init_context(&cell, || Ok(7usize))
                .expect("should recover from poisoned mutex");
            assert_eq!(*recovered, 7);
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
    }
}

#[cfg(not(feature = "gpu-wgpu"))]
mod imp {
    use super::WgslBenchmarkOutput;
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

        /// Returns an actionable error explaining that `--features gpu-wgpu` is required.
        pub fn execute(&self, _inputs: &[Vec<f32>]) -> Result<Vec<f32>> {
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
    #[allow(clippy::too_many_arguments)]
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
}

pub use imp::{
    WgpuExecutor, benchmark_wgsl_module, execute_wgsl_module, execute_wgsl_module_profiled,
    probe_adapter_info,
};
