//! Reusable C ABI inference session handle (`CastForgeSession`) and binary tensor FFI
//! (`CastForgeTensor`, `CastForgeDType`).

use super::{
    CastForgeStatus, FfiError, WeightLoadMode, build_pass_manager, classify_anyhow_error,
    classify_anyhow_with_message, finalize_loaded_module, init_out_ptr, load_module_from_bytes,
    load_module_from_file, parse_mlir, read_optional_c_str, read_required_c_str,
    resolve_target_config, resolve_target_func, run_ffi_checked, write_c_string,
};
use crate::codegen::{
    ArtifactMetadata, ArtifactTensorSpec, CompiledArtifact, DiskArtifactCache, OpProfileMeta,
    OpProfiler, STACK_ARENA_MAX_ELEMS, TargetConfig, TraceSpan, WgslBindingKind, WgslStorageType,
    create_secure_temp_dir, current_host_triple, current_trace_tid, evaluate_function,
    evaluate_function_profiled, read_regular_file_bounded, sanitize_ident, sidecar_path_for_lib,
    trace_spans_from_records, write_chrome_trace_with_metadata,
};
use crate::ir::{DType, Dim, Module, OpId, Type, f16_bits_to_f32, f32_to_f16_bits};
use crate::passes::{Pass, SpecializeShapesPass};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize, Serializer};
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
#[cfg(unix)]
use std::sync::{OnceLock, Weak};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_SHAPE_CACHE_SIZE: usize = 16;
const MAX_SHAPE_CACHE_SIZE: usize = 256;
const DEFAULT_PROFILE_FILE_PREFIX: &str = "castforge_profile";
const DEFAULT_PROFILE_MAX_SPANS: usize = 100_000;
static PROFILE_FILE_SEQ: AtomicU64 = AtomicU64::new(0);
const F32_MAX_EXACT_INT_I64: i64 = 1 << 24;
const F32_MIN_EXACT_INT_I64: i64 = -(1 << 24);
const F32_MAX_EXACT_INT_U64: u64 = 1 << 24;
const F32_MAX_EXACT_INT_I32: i32 = 1 << 24;
const F32_MIN_EXACT_INT_I32: i32 = -(1 << 24);
const F32_MAX_EXACT_INT_U32: u32 = 1 << 24;
const F32_MAX_EXACT_INT_F32: f32 = 16_777_216.0;
const F32_MIN_EXACT_INT_F32: f32 = -16_777_216.0;
const LOSSY_NARROWING_REMEDIATION: &str = "Use `execution_mode: \"compiled\"` for native \
    64-bit precision or set `allow_lossy_narrowing: true` to opt in to f32 approximation";

type ShapeKey = Vec<Vec<i64>>;

/// Element data type tag matching `CastForgeDType` in `include/castforge.h` and [`DType`].
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CastForgeDType {
    /// 1-bit boolean (`i1`), stored as 1 byte per element (`0` or `1`).
    I1 = 0,
    /// 4-bit signed integer (`i4`), stored as 1 byte per element in binary buffers.
    I4 = 1,
    /// 8-bit signed integer (`i8`).
    I8 = 2,
    /// 16-bit signed integer (`i16`).
    I16 = 3,
    /// 32-bit signed integer (`i32`).
    I32 = 4,
    /// 64-bit signed integer (`i64`).
    I64 = 5,
    /// 8-bit unsigned integer (`ui8`).
    U8 = 6,
    /// 16-bit unsigned integer (`ui16`).
    U16 = 7,
    /// 32-bit unsigned integer (`ui32`).
    U32 = 8,
    /// 64-bit unsigned integer (`ui64`).
    U64 = 9,
    /// 8-bit FP8 E4M3FN (`f8E4M3FN`).
    F8E4M3FN = 10,
    /// 8-bit FP8 E5M2 (`f8E5M2`).
    F8E5M2 = 11,
    /// IEEE 754 binary16 (`f16`).
    F16 = 12,
    /// Brain floating point (`bf16`).
    BF16 = 13,
    /// IEEE 754 binary32 (`f32`).
    F32 = 14,
    /// IEEE 754 binary64 (`f64`).
    F64 = 15,
    /// Platform index integer (`index`), stored as 64-bit signed integer.
    Index = 16,
    /// Uniform quantized type (`!quant.uniform<...>`).
    QuantUniform = 17,
    /// 4-bit unsigned integer (`ui4`).
    U4 = 18,
}

impl CastForgeDType {
    /// Maps an IR [`DType`] to its corresponding C ABI tag.
    pub fn from_ir(dtype: &DType) -> Self {
        match dtype {
            DType::I1 => Self::I1,
            DType::I4 => Self::I4,
            DType::I8 => Self::I8,
            DType::I16 => Self::I16,
            DType::I32 => Self::I32,
            DType::I64 => Self::I64,
            DType::U4 => Self::U4,
            DType::U8 => Self::U8,
            DType::U16 => Self::U16,
            DType::U32 => Self::U32,
            DType::U64 => Self::U64,
            DType::F8E4M3FN => Self::F8E4M3FN,
            DType::F8E5M2 => Self::F8E5M2,
            DType::F16 => Self::F16,
            DType::BF16 => Self::BF16,
            DType::F32 => Self::F32,
            DType::F64 => Self::F64,
            DType::Index => Self::Index,
            DType::QuantUniform { .. } => Self::QuantUniform,
        }
    }

    /// Parses a raw C `int32_t` dtype tag.
    pub fn from_raw(raw: i32) -> Result<Self, String> {
        match raw {
            0 => Ok(Self::I1),
            1 => Ok(Self::I4),
            2 => Ok(Self::I8),
            3 => Ok(Self::I16),
            4 => Ok(Self::I32),
            5 => Ok(Self::I64),
            6 => Ok(Self::U8),
            7 => Ok(Self::U16),
            8 => Ok(Self::U32),
            9 => Ok(Self::U64),
            10 => Ok(Self::F8E4M3FN),
            11 => Ok(Self::F8E5M2),
            12 => Ok(Self::F16),
            13 => Ok(Self::BF16),
            14 => Ok(Self::F32),
            15 => Ok(Self::F64),
            16 => Ok(Self::Index),
            17 => Ok(Self::QuantUniform),
            18 => Ok(Self::U4),
            other => Err(format!("Unknown CastForgeDType tag `{other}`")),
        }
    }

    /// Returns the element storage size in bytes for contiguous binary buffers.
    pub fn byte_size(self) -> usize {
        match self {
            Self::I1
            | Self::I4
            | Self::U4
            | Self::I8
            | Self::U8
            | Self::F8E4M3FN
            | Self::F8E5M2
            | Self::QuantUniform => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 | Self::Index => 8,
        }
    }

    /// Returns the canonical MLIR-style dtype name string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::I1 => "i1",
            Self::I4 => "i4",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U4 => "ui4",
            Self::U8 => "ui8",
            Self::U16 => "ui16",
            Self::U32 => "ui32",
            Self::U64 => "ui64",
            Self::F8E4M3FN => "f8E4M3FN",
            Self::F8E5M2 => "f8E5M2",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Index => "index",
            Self::QuantUniform => "quant_uniform",
        }
    }

    /// Returns `true` if this dtype is supported for binary FFI conversion in
    /// [`CastForgeSession`].
    pub fn is_supported_in_session(self) -> bool {
        !matches!(
            self,
            Self::I4 | Self::U4 | Self::F8E4M3FN | Self::F8E5M2 | Self::QuantUniform
        )
    }

    /// Encodes a slice of `f32` values into contiguous little-endian bytes for this dtype.
    pub fn encode_f32_slice(self, values: &[f32]) -> Result<Vec<u8>, String> {
        f32_slice_to_bytes(values, self, true, 0, "tensor")
    }

    /// Decodes contiguous little-endian bytes for this dtype into `f32` values.
    pub fn decode_to_f32_vec(self, bytes: &[u8]) -> Result<Vec<f32>, String> {
        bytes_to_f32_vec(bytes, self, true, 0, "tensor")
    }

    /// Returns the required C99 scalar alignment in bytes for native compiled kernels.
    fn c_alignment(self) -> usize {
        match self {
            Self::I1
            | Self::I4
            | Self::U4
            | Self::I8
            | Self::U8
            | Self::F8E4M3FN
            | Self::F8E5M2
            | Self::QuantUniform => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 | Self::Index => 8,
        }
    }
}

/// Contiguous binary tensor descriptor matching `struct CastForgeTensor` in `include/castforge.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CastForgeTensor {
    /// Pointer to `byte_len` host-endian contiguous element bytes.
    pub data: *mut u8,
    /// Length of the buffer pointed to by `data` in bytes.
    pub byte_len: usize,
    /// Pointer to `rank` signed dimension extents (`-1` denotes dynamic in specs).
    pub shape: *mut i64,
    /// Number of dimensions (tensor rank).
    pub rank: usize,
    /// Element data type tag (`CastForgeDType as i32`).
    pub dtype: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExecutionMode {
    Interpreter,
    Compiled,
    Wgpu,
}

impl ExecutionMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Interpreter => "interpreter",
            Self::Compiled => "compiled",
            Self::Wgpu => "wgpu",
        }
    }
}

/// Public descriptor for a session input or output tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTensorInfo {
    /// Tensor name matching the compiled function signature.
    pub name: String,
    /// Static tensor dimensions (`-1` for dynamic dimensions in interpreter mode).
    pub shape: Vec<i64>,
    /// Element datatype tag.
    pub dtype: CastForgeDType,
    /// Total static element count.
    pub num_elements: usize,
    /// Total static byte length.
    pub byte_len: usize,
}

/// Owned typed tensor buffer returned by [`CastForgeSession::run_typed`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTensorData {
    /// Tensor name matching the session metadata.
    pub name: String,
    /// Static tensor shape.
    pub shape: Vec<i64>,
    /// Element datatype tag.
    pub dtype: CastForgeDType,
    /// Contiguous little-endian element bytes.
    pub bytes: Vec<u8>,
}

impl SessionTensorData {
    /// Decodes the raw little-endian bytes into `f32` values.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, String> {
        bytes_to_f32_vec(&self.bytes, self.dtype, true, 0, &self.name)
    }
}

#[derive(Debug, Clone)]
struct SessionTensorSpec {
    name: String,
    shape: Vec<i64>,
    dims: Vec<Dim>,
    dtype: String,
    dtype_code: i32,
    num_elements: usize,
    byte_len: usize,
}

#[derive(Serialize)]
#[serde(untagged)]
enum SymbolicDimValue<'a> {
    Static(i64),
    Symbolic(&'a str),
}

impl Serialize for SessionTensorSpec {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        #[derive(Serialize)]
        struct SessionTensorSpecJson<'a> {
            name: &'a str,
            shape: &'a [i64],
            symbolic_shape: Vec<Option<SymbolicDimValue<'a>>>,
            dim_params: Vec<Option<&'a str>>,
            dtype: &'a str,
            dtype_code: i32,
            num_elements: usize,
            byte_len: usize,
        }

        let symbolic_shape: Vec<Option<SymbolicDimValue<'_>>> = self
            .dims
            .iter()
            .map(|dim| match dim {
                Dim::Static(n) => Some(SymbolicDimValue::Static(*n)),
                Dim::Symbolic(name) => Some(SymbolicDimValue::Symbolic(name.as_str())),
                Dim::Dynamic => None,
            })
            .collect();
        let dim_params: Vec<Option<&str>> = self
            .dims
            .iter()
            .map(|dim| match dim {
                Dim::Symbolic(name) => Some(name.as_str()),
                Dim::Static(_) | Dim::Dynamic => None,
            })
            .collect();

        SessionTensorSpecJson {
            name: &self.name,
            shape: &self.shape,
            symbolic_shape,
            dim_params,
            dtype: &self.dtype,
            dtype_code: self.dtype_code,
            num_elements: self.num_elements,
            byte_len: self.byte_len,
        }
        .serialize(serializer)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct ProviderFallbackRecord {
    provider: String,
    status: String,
    status_code: i32,
    error: String,
}

#[derive(Debug, Clone, Serialize)]
struct SessionMetadata {
    function: String,
    execution_mode: String,
    providers: Vec<String>,
    provider_options: IndexMap<String, serde_json::Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    provider_fallbacks: Vec<ProviderFallbackRecord>,
    openmp_enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    intra_op_num_threads: Option<usize>,
    inputs: Vec<SessionTensorSpec>,
    outputs: Vec<SessionTensorSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    device_uri: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    adapter_name: Option<String>,
}

#[derive(Debug, Clone)]
struct ProviderSpec {
    mode: ExecutionMode,
    target_cfg: TargetConfig,
    cache_dir: Option<PathBuf>,
    no_cache: bool,
    wgpu_device: crate::codegen::WgpuDeviceOptions,
    shape_cache_size: usize,
    allow_lossy_narrowing: bool,
    raw_options: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug)]
struct ParsedSessionConfig {
    mode: ExecutionMode,
    providers: Option<Vec<ProviderSpec>>,
    target_cfg: TargetConfig,
    cache_dir: Option<PathBuf>,
    no_cache: bool,
    wgpu_device: crate::codegen::WgpuDeviceOptions,
    free_dim_overrides: IndexMap<String, i64>,
    shape_cache_size: usize,
    allow_lossy_narrowing: bool,
    enable_profiling: bool,
    profile_file_prefix: String,
    profile_max_spans: usize,
}

fn validate_profile_parent_dir(prefix: &str) -> Result<(), String> {
    let prefix_path = Path::new(prefix);
    if let Some(parent) = prefix_path.parent()
        && !parent.as_os_str().is_empty()
    {
        if !parent.exists() {
            return Err(format!(
                "Profile output directory `{}` does not exist",
                parent.display()
            ));
        }
        if !parent.is_dir() {
            return Err(format!(
                "Profile output parent path `{}` is not a directory",
                parent.display()
            ));
        }
    }
    Ok(())
}

fn validate_profile_file_prefix(raw: &str, check_parent_dir: bool) -> Result<String, String> {
    if raw.contains('\0') {
        return Err(
            "Invalid `profile_file_prefix` in config_json: must not contain NUL bytes".to_string(),
        );
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Invalid `profile_file_prefix` in config_json: must not be empty".to_string());
    }
    if trimmed.ends_with('/') || trimmed.ends_with('\\') || Path::new(trimmed).file_name().is_none()
    {
        return Err(
            "Invalid `profile_file_prefix` in config_json: must include a file name prefix"
                .to_string(),
        );
    }
    if check_parent_dir {
        validate_profile_parent_dir(trimmed)?;
    }
    Ok(trimmed.to_string())
}

fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

fn build_profile_output_path(prefix: &str) -> Result<PathBuf, String> {
    validate_profile_parent_dir(prefix)?;
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs();
    let days = (total_secs / 86_400) as i64;
    let rem = total_secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    let micros = dur.subsec_micros();
    let (year, month, day) = civil_from_days(days);
    let seq = PROFILE_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    Ok(PathBuf::from(format!(
        "{prefix}_{year:04}-{month:02}-{day:02}_{hour:02}-{minute:02}-{second:02}\
         _{micros:06}_{seq}.json"
    )))
}

struct SessionProfilerInner {
    origin: Instant,
    profile_file_prefix: String,
    max_spans: usize,
    dropped_spans: u64,
    ended: bool,
    spans: Vec<TraceSpan>,
}

struct SessionProfilerState {
    active: AtomicBool,
    inner: Mutex<SessionProfilerInner>,
}

impl SessionProfilerState {
    fn new(profile_file_prefix: String, max_spans: usize) -> Self {
        Self {
            active: AtomicBool::new(true),
            inner: Mutex::new(SessionProfilerInner {
                origin: Instant::now(),
                profile_file_prefix,
                max_spans: max_spans.max(1),
                dropped_spans: 0,
                ended: false,
                spans: Vec::new(),
            }),
        }
    }

    fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    fn dropped_spans(&self) -> u64 {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.dropped_spans
    }

    fn record_spans_at(&self, run_start: Instant, mut spans: Vec<TraceSpan>) {
        if spans.is_empty() || !self.is_active() {
            return;
        }
        let pid = std::process::id();
        let tid = current_trace_tid();
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.ended {
            return;
        }
        let remaining = guard.max_spans.saturating_sub(guard.spans.len());
        if remaining == 0 {
            guard.dropped_spans = guard.dropped_spans.saturating_add(spans.len() as u64);
            return;
        }
        let keep = spans.len().min(remaining);
        let dropped = spans.len() - keep;
        if dropped > 0 {
            guard.dropped_spans = guard.dropped_spans.saturating_add(dropped as u64);
            spans.truncate(keep);
        }
        let base_us = run_start
            .saturating_duration_since(guard.origin)
            .as_secs_f64()
            * 1e6;
        for span in &mut spans {
            span.ts_us += base_us;
            if span.pid.is_none() {
                span.pid = Some(pid);
            }
            if span.tid.is_none() {
                span.tid = Some(tid);
            }
        }
        guard.spans.extend(spans);
    }

    fn record_compiled_run(
        &self,
        run_start: Instant,
        dur_us: f64,
        function_name: &str,
        outputs: &[SessionTensorSpec],
        op_spans: Vec<TraceSpan>,
    ) {
        if !self.is_active() {
            return;
        }
        let (result_name, shape, dtype) = if let Some(first) = outputs.first() {
            let sh = if first.shape.is_empty() {
                "scalar".to_string()
            } else {
                first
                    .shape
                    .iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join("x")
            };
            (first.name.clone(), sh, first.dtype.clone())
        } else {
            (String::new(), String::new(), String::new())
        };
        let parent_dur_us = if dur_us.is_finite() {
            dur_us.max(0.0)
        } else {
            0.0
        };
        let pid = Some(std::process::id());
        let tid = Some(current_trace_tid());
        let mut all_spans = Vec::with_capacity(1 + op_spans.len());
        all_spans.push(TraceSpan {
            name: function_name.to_string(),
            cat: "compiled".to_string(),
            ts_us: 0.0,
            dur_us: parent_dur_us,
            result_name,
            shape,
            dtype,
            calls: 1,
            timing_source: None,
            pid,
            tid,
        });
        for mut child in op_spans {
            let child_ts = if child.ts_us.is_finite() {
                child.ts_us.clamp(0.0, parent_dur_us)
            } else {
                0.0
            };
            let remaining = (parent_dur_us - child_ts).max(0.0);
            let child_dur = if child.dur_us.is_finite() {
                child.dur_us.clamp(0.0, remaining)
            } else {
                0.0
            };
            child.ts_us = child_ts;
            child.dur_us = child_dur;
            if child.pid.is_none() {
                child.pid = pid;
            }
            if child.tid.is_none() {
                child.tid = tid;
            }
            all_spans.push(child);
        }
        self.record_spans_at(run_start, all_spans);
    }

    fn end_and_write(&self, target: &str) -> Result<String, FfiError> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.ended {
            return Err(FfiError::invalid_state(
                "Profiling has already ended for this session",
            ));
        }
        let out_path = build_profile_output_path(&guard.profile_file_prefix)
            .map_err(FfiError::invalid_argument)?;
        let other_data = (guard.dropped_spans > 0).then(|| {
            serde_json::json!({
                "truncated": true,
                "dropped_spans": guard.dropped_spans,
                "max_spans": guard.max_spans,
            })
        });
        write_chrome_trace_with_metadata(&out_path, &guard.spans, target, other_data.as_ref())
            .map_err(|e| classify_anyhow_with_message(&e, CastForgeStatus::Io, format!("{e:#}")))?;
        guard.ended = true;
        guard.spans.clear();
        self.active.store(false, Ordering::Release);
        Ok(out_path.to_string_lossy().into_owned())
    }
}

/// Snapshot of per-session shape-specialized JIT cache statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeCacheStats {
    /// Current number of specialized entries resident in the cache.
    pub len: usize,
    /// Maximum number of specialized entries allowed before LRU eviction.
    pub capacity: usize,
    /// Total number of cache hits that reused an existing compiled handle.
    pub hits: u64,
    /// Total number of cache misses that triggered specialization and compilation.
    pub misses: u64,
    /// Total number of least-recently-used entries evicted.
    pub evictions: u64,
}

struct ShapeLruCache<V> {
    capacity: usize,
    tick: u64,
    entries: HashMap<ShapeKey, (u64, Arc<V>)>,
}

impl<V> ShapeLruCache<V> {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            tick: 0,
            entries: HashMap::new(),
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn get(&mut self, key: &[Vec<i64>]) -> Option<Arc<V>> {
        let now = self.next_tick();
        if let Some((last_used, val)) = self.entries.get_mut(key) {
            *last_used = now;
            Some(Arc::clone(val))
        } else {
            None
        }
    }

    fn insert(&mut self, key: ShapeKey, value: Arc<V>) -> Option<Arc<V>> {
        let now = self.next_tick();
        if let Some(existing) = self.entries.get_mut(&key) {
            existing.0 = now;
            let old = std::mem::replace(&mut existing.1, value);
            return Some(old);
        }
        let mut evicted = None;
        if self.entries.len() >= self.capacity
            && let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, (used, _))| *used)
                .map(|(k, _)| k.clone())
        {
            evicted = self.entries.remove(&lru_key).map(|(_, v)| v);
        }
        self.entries.insert(key, (now, value));
        evicted
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

struct CompiledShapeEntry {
    lib: CompiledNativeLib,
    outputs: Vec<SessionTensorSpec>,
}

struct WgpuShapeEntry {
    executor: crate::codegen::WgpuExecutor,
    outputs: Vec<SessionTensorSpec>,
}

struct ShapeJitState {
    module: Module,
    fn_id: OpId,
    target_cfg: TargetConfig,
    cache_dir: Option<PathBuf>,
    no_cache: bool,
    wgpu_device: crate::codegen::WgpuDeviceOptions,
    free_dim_overrides: IndexMap<String, i64>,
    capacity: usize,
    compile_lock: Mutex<()>,
    compiled_cache: Mutex<ShapeLruCache<CompiledShapeEntry>>,
    wgpu_cache: Mutex<ShapeLruCache<WgpuShapeEntry>>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}

impl ShapeJitState {
    #[expect(clippy::too_many_arguments)]
    fn new(
        module: Module,
        fn_id: OpId,
        target_cfg: TargetConfig,
        cache_dir: Option<PathBuf>,
        no_cache: bool,
        wgpu_device: crate::codegen::WgpuDeviceOptions,
        free_dim_overrides: IndexMap<String, i64>,
        capacity: usize,
    ) -> Self {
        let cap = capacity.max(1);
        Self {
            module,
            fn_id,
            target_cfg,
            cache_dir,
            no_cache,
            wgpu_device,
            free_dim_overrides,
            capacity: cap,
            compile_lock: Mutex::new(()),
            compiled_cache: Mutex::new(ShapeLruCache::new(cap)),
            wgpu_cache: Mutex::new(ShapeLruCache::new(cap)),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
        }
    }

    fn stats(&self, mode: ExecutionMode) -> ShapeCacheStats {
        let len = match mode {
            ExecutionMode::Compiled => self
                .compiled_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            ExecutionMode::Wgpu => self
                .wgpu_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            ExecutionMode::Interpreter => 0,
        };
        ShapeCacheStats {
            len,
            capacity: self.capacity,
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }
}

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

#[cfg(unix)]
const RTLD_NOW: c_int = 2;
#[cfg(unix)]
const RTLD_LOCAL: c_int = 0;
#[cfg(target_os = "linux")]
const RTLD_NOLOAD: c_int = 0x00004;
#[cfg(target_os = "linux")]
const RTLD_NODELETE: c_int = 0x01000;

/// Pins any OpenMP runtime (`libgomp` / `libomp`) pulled in by a compiled session `.so` so
/// `dlclose` on the session kernel does not unmap the runtime while its worker pool is alive.
#[cfg(target_os = "linux")]
unsafe fn pin_loaded_openmp_runtime() -> bool {
    const OMP_LIBS: &[&[u8]] = &[b"libgomp.so.1\0", b"libomp.so.5\0", b"libomp.so\0"];
    let mut pinned = false;
    for name in OMP_LIBS {
        let h = unsafe {
            dlopen(
                name.as_ptr().cast::<c_char>(),
                RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE,
            )
        };
        if !h.is_null() {
            unsafe {
                let _ = dlclose(h);
            }
            pinned = true;
        }
    }
    pinned
}

const SESSION_ENTRY_SUFFIX: &str = "__cf_session_entry";

fn session_entry_symbol(symbol_name: &str) -> String {
    format!("{symbol_name}{SESSION_ENTRY_SUFFIX}")
}

#[cfg(unix)]
type DsoOpProfilerLockMap = HashMap<usize, Weak<RwLock<()>>>;

#[cfg(unix)]
static DSO_OP_PROFILER_LOCKS: OnceLock<Mutex<DsoOpProfilerLockMap>> = OnceLock::new();

thread_local! {
    /// Non-zero DSO key (`reset_ptr.addr()`) while the current thread holds the exclusive write
    /// lock for that DSO's C99 `op_profiler` globals inside
    /// [`CompiledNativeLib::invoke_profiled_with`].
    static ACTIVE_OP_PROFILER_DSO: Cell<usize> = const { Cell::new(0) };
}

#[cfg(unix)]
fn shared_dso_op_profiler_lock(dso_key: usize) -> Arc<RwLock<()>> {
    let registry = DSO_OP_PROFILER_LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = registry.lock().unwrap_or_else(|e| e.into_inner());
    map.retain(|_, weak| weak.strong_count() > 0);
    if let Some(existing) = map.get(&dso_key).and_then(Weak::upgrade) {
        return existing;
    }
    let lock = Arc::new(RwLock::new(()));
    map.insert(dso_key, Arc::downgrade(&lock));
    lock
}

struct CompiledOpProfiler {
    dso_key: usize,
    reset_fn: unsafe extern "C" fn(i32),
    num_slots_fn: unsafe extern "C" fn() -> i32,
    read_slot_fn: unsafe extern "C" fn(i32, *mut u64, *mut f64, *mut f64) -> i32,
    op_meta: Vec<OpProfileMeta>,
    lock: Arc<RwLock<()>>,
}

struct OpProfResetGuard<'a> {
    op_prof: &'a CompiledOpProfiler,
    prev_dso_key: usize,
}

impl<'a> OpProfResetGuard<'a> {
    fn enter(op_prof: &'a CompiledOpProfiler) -> Self {
        // SAFETY: Caller holds the exclusive write guard on `op_prof.lock`, serializing all
        // access to this DSO's C99 profiler globals across sessions and threads.
        unsafe { (op_prof.reset_fn)(1) };
        let prev_dso_key = ACTIVE_OP_PROFILER_DSO.with(|cell| cell.replace(op_prof.dso_key));
        Self {
            op_prof,
            prev_dso_key,
        }
    }
}

impl Drop for OpProfResetGuard<'_> {
    fn drop(&mut self) {
        ACTIVE_OP_PROFILER_DSO.with(|cell| cell.set(self.prev_dso_key));
        // SAFETY: The caller's `write_guard` is declared before this guard and therefore remains
        // held until after `Drop::drop` finishes, including during panic unwinding.
        unsafe { (self.op_prof.reset_fn)(0) };
    }
}

impl CompiledOpProfiler {
    fn collect_spans(&self) -> Vec<TraceSpan> {
        let count = unsafe { (self.num_slots_fn)() };
        if count <= 0 {
            return Vec::new();
        }
        let mut spans = Vec::with_capacity(count as usize);
        let mut cursor_us = 0.0_f64;
        let pid = Some(std::process::id());
        let tid = Some(current_trace_tid());
        for idx in 0..count {
            let mut calls = 0u64;
            let mut min_ns = 0.0_f64;
            let mut total_ns = 0.0_f64;
            let ok = unsafe {
                (self.read_slot_fn)(idx, &raw mut calls, &raw mut min_ns, &raw mut total_ns)
            };
            if ok == 0 || calls == 0 {
                continue;
            }
            let dur_us = (total_ns / 1e3).max(0.0);
            if let Some(meta) = self.op_meta.get(idx as usize) {
                let cat = if meta.dialect.is_empty() {
                    "compiled".to_string()
                } else {
                    format!("{},compiled", meta.dialect)
                };
                spans.push(TraceSpan {
                    name: meta.op_name.clone(),
                    cat,
                    ts_us: cursor_us,
                    dur_us,
                    result_name: meta.result_name.clone(),
                    shape: meta.shape.clone(),
                    dtype: meta.dtype.clone(),
                    calls,
                    timing_source: None,
                    pid,
                    tid,
                });
            } else {
                spans.push(TraceSpan {
                    name: format!("op_{idx}"),
                    cat: "compiled".to_string(),
                    ts_us: cursor_us,
                    dur_us,
                    result_name: String::new(),
                    shape: String::new(),
                    dtype: String::new(),
                    calls,
                    timing_source: None,
                    pid,
                    tid,
                });
            }
            cursor_us += dur_us;
        }
        spans
    }
}

struct CompiledNativeLib {
    handle: *mut c_void,
    fn_ptr: *mut c_void,
    session_abi_version: u32,
    arena_f32_len: usize,
    arena_pool: Mutex<Vec<AlignedF32Arena>>,
    arena_pool_cap: usize,
    temp_dir: Option<PathBuf>,
    op_profiler: Option<CompiledOpProfiler>,
}

struct PooledArenaGuard<'a> {
    pool: &'a Mutex<Vec<AlignedF32Arena>>,
    max_retained: usize,
    arena: Option<AlignedF32Arena>,
}

impl PooledArenaGuard<'_> {
    fn as_mut_slice(&mut self) -> &mut [f32] {
        self.arena
            .as_mut()
            .map_or(&mut [], AlignedF32Arena::as_mut_slice)
    }
}

impl Drop for PooledArenaGuard<'_> {
    fn drop(&mut self) {
        let Some(arena) = self.arena.take() else {
            return;
        };
        let excess = {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < self.max_retained {
                pool.push(arena);
                None
            } else {
                Some(arena)
            }
        };
        drop(excess);
    }
}

fn default_arena_pool_cap() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4)
        .clamp(1, 8)
}

// SAFETY: Compiled native kernels are pure stateless C functions loaded from an immutable `.so`.
unsafe impl Send for CompiledNativeLib {}
unsafe impl Sync for CompiledNativeLib {}

impl Drop for CompiledNativeLib {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.handle.is_null() {
            unsafe {
                let _ = dlclose(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
        if let Some(temp_dir) = &self.temp_dir {
            let _ = std::fs::remove_dir_all(temp_dir);
        }
    }
}

impl CompiledNativeLib {
    #[cfg(unix)]
    fn load_path_with_temp(
        lib_path: &Path,
        symbol_name: &str,
        temp_dir: Option<PathBuf>,
        uses_openmp: bool,
        session_abi_version: u32,
        arena_f32_len: usize,
        op_profile_meta: Vec<OpProfileMeta>,
    ) -> Result<Self, String> {
        let resolved_path = if let Ok(canon) = std::fs::canonicalize(lib_path) {
            canon
        } else if lib_path.components().count() == 1 {
            Path::new(".").join(lib_path)
        } else {
            lib_path.to_path_buf()
        };

        let cleanup = |dir: &Option<PathBuf>| {
            if let Some(d) = dir {
                let _ = std::fs::remove_dir_all(d);
            }
        };

        let path_cstr = CString::new(resolved_path.to_string_lossy().as_bytes()).map_err(|e| {
            cleanup(&temp_dir);
            format!("Invalid compiled library path: {e}")
        })?;
        let sym_cstr = CString::new(symbol_name).map_err(|e| {
            cleanup(&temp_dir);
            format!("Invalid compiled symbol name `{symbol_name}`: {e}")
        })?;

        let handle = unsafe { dlopen(path_cstr.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            let err_msg = unsafe { last_dlerror() };
            cleanup(&temp_dir);
            return Err(format!("dlopen failed for compiled session: {err_msg}"));
        }

        #[cfg(target_os = "linux")]
        {
            // Always pin any already-loaded OpenMP runtime (RTLD_NOLOAD is a no-op if absent)
            // so legacy sidecars omitting `openmp_enabled` stay safe across dlclose.
            let omp_pinned = unsafe { pin_loaded_openmp_runtime() };
            if uses_openmp && !omp_pinned {
                let pinned =
                    unsafe { dlopen(path_cstr.as_ptr(), RTLD_NOW | RTLD_NOLOAD | RTLD_NODELETE) };
                if !pinned.is_null() {
                    unsafe {
                        let _ = dlclose(pinned);
                    }
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = uses_openmp;

        let fn_ptr = unsafe { dlsym(handle, sym_cstr.as_ptr()) };
        if fn_ptr.is_null() {
            let err_msg = unsafe { last_dlerror() };
            let legacy_hint = symbol_name
                .strip_suffix(SESSION_ENTRY_SUFFIX)
                .and_then(|legacy_sym| CString::new(legacy_sym).ok())
                .filter(|legacy_cstr| unsafe { !dlsym(handle, legacy_cstr.as_ptr()).is_null() })
                .map(|_| {
                    " (found legacy pre-multi-output ABI symbol without `__cf_session_entry`; \
                     rebuild this shared library with the current CastForge version)"
                })
                .unwrap_or("");
            unsafe {
                let _ = dlclose(handle);
            }
            cleanup(&temp_dir);
            return Err(format!(
                "dlsym failed for symbol `{symbol_name}` in compiled session: \
                 {err_msg}{legacy_hint}"
            ));
        }

        let op_profiler = unsafe {
            let reset_ptr = dlsym(handle, c"castforge_prof_api_reset".as_ptr());
            let num_ptr = dlsym(handle, c"castforge_prof_api_num_slots".as_ptr());
            let read_ptr = dlsym(handle, c"castforge_prof_api_read_slot".as_ptr());
            (!reset_ptr.is_null() && !num_ptr.is_null() && !read_ptr.is_null()).then(|| {
                let dso_key = reset_ptr.addr();
                CompiledOpProfiler {
                    dso_key,
                    reset_fn: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(i32)>(
                        reset_ptr,
                    ),
                    num_slots_fn: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(
                        num_ptr,
                    ),
                    read_slot_fn: std::mem::transmute::<
                        *mut c_void,
                        unsafe extern "C" fn(i32, *mut u64, *mut f64, *mut f64) -> i32,
                    >(read_ptr),
                    op_meta: op_profile_meta,
                    lock: shared_dso_op_profiler_lock(dso_key),
                }
            })
        };

        Ok(Self {
            handle,
            fn_ptr,
            session_abi_version,
            arena_f32_len,
            arena_pool: Mutex::new(Vec::new()),
            arena_pool_cap: default_arena_pool_cap(),
            temp_dir,
            op_profiler,
        })
    }

    #[cfg(unix)]
    fn load(
        so_bytes: &[u8],
        symbol_name: &str,
        uses_openmp: bool,
        session_abi_version: u32,
        arena_f32_len: usize,
        op_profile_meta: Vec<OpProfileMeta>,
    ) -> Result<Self, String> {
        use std::io::Write as _;
        use std::os::unix::fs::OpenOptionsExt;

        let temp_dir = create_secure_temp_dir("castforge_session_lib")
            .map_err(|e| format!("Failed to create temporary library directory: {e}"))?;
        let lib_path = temp_dir.join("libcastforge_session_kernel.so");
        let write_res = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o700)
            .open(&lib_path)
            .and_then(|mut f| f.write_all(so_bytes));
        if let Err(e) = write_res {
            let _ = std::fs::remove_dir_all(&temp_dir);
            return Err(format!("Failed to write compiled shared library: {e}"));
        }
        Self::load_path_with_temp(
            &lib_path,
            symbol_name,
            Some(temp_dir),
            uses_openmp,
            session_abi_version,
            arena_f32_len,
            op_profile_meta,
        )
    }

    #[cfg(not(unix))]
    fn load(
        _so_bytes: &[u8],
        _symbol_name: &str,
        _uses_openmp: bool,
        _session_abi_version: u32,
        _arena_f32_len: usize,
        _op_profile_meta: Vec<OpProfileMeta>,
    ) -> Result<Self, String> {
        Err("Compiled native session execution is only supported on Unix/Linux hosts".to_string())
    }

    fn invoke_profiled_with<T, F>(
        &self,
        profiling: &SessionProfilerState,
        function_name: &str,
        outputs: &[SessionTensorSpec],
        f: F,
    ) -> Result<T, String>
    where
        F: FnOnce() -> Result<T, String>,
    {
        if let Some(ref op_prof) = self.op_profiler {
            let write_guard = op_prof.lock.write().unwrap_or_else(|e| e.into_inner());
            let reset_guard = OpProfResetGuard::enter(op_prof);
            let run_start = Instant::now();
            let res = f();
            let dur_us = run_start.elapsed().as_secs_f64() * 1e6;
            let op_spans = if res.is_ok() {
                op_prof.collect_spans()
            } else {
                Vec::new()
            };
            drop(reset_guard);
            drop(write_guard);
            if res.is_ok() {
                profiling.record_compiled_run(run_start, dur_us, function_name, outputs, op_spans);
            }
            res
        } else {
            let run_start = Instant::now();
            let res = f();
            if res.is_ok() {
                let dur_us = run_start.elapsed().as_secs_f64() * 1e6;
                profiling.record_compiled_run(
                    run_start,
                    dur_us,
                    function_name,
                    outputs,
                    Vec::new(),
                );
            }
            res
        }
    }

    fn needs_pooled_arena(&self) -> bool {
        self.arena_f32_len > STACK_ARENA_MAX_ELEMS && self.session_abi_version >= 4
    }

    fn checkout_arena(&self) -> Option<PooledArenaGuard<'_>> {
        if !self.needs_pooled_arena() {
            return None;
        }
        let popped = {
            let mut pool = self.arena_pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.pop()
        };
        let arena = match popped {
            Some(buf) if buf.len() >= self.arena_f32_len => buf,
            _ => AlignedF32Arena::new(self.arena_f32_len),
        };
        Some(PooledArenaGuard {
            pool: &self.arena_pool,
            max_retained: self.arena_pool_cap,
            arena: Some(arena),
        })
    }

    unsafe fn invoke(
        &self,
        input_ptrs: &[*const c_void],
        output_ptrs: &[*mut c_void],
        intra_op_num_threads: i32,
        arena: Option<&mut [f32]>,
    ) -> Result<(), String> {
        // Hold a shared read lock on the DSO's C99 profiler lock whenever this `.so` was
        // compiled with `profile_ops` and this thread is not already holding the exclusive write
        // lock inside `invoke_profiled_with`. Concurrent unprofiled calls run in parallel while
        // never racing with an in-flight profiled call (even after `end_profiling()` or across
        // multiple sessions sharing one `.so`).
        let _prof_read_guard = self.op_profiler.as_ref().and_then(|op_prof| {
            let already_holding_write =
                ACTIVE_OP_PROFILER_DSO.with(|cell| cell.get() == op_prof.dso_key);
            (!already_holding_write).then(|| op_prof.lock.read().unwrap_or_else(|e| e.into_inner()))
        });
        let in_ptr = if input_ptrs.is_empty() {
            std::ptr::null()
        } else {
            input_ptrs.as_ptr()
        };
        let out_ptr = if output_ptrs.is_empty() {
            std::ptr::null()
        } else {
            output_ptrs.as_ptr()
        };
        match self.session_abi_version {
            2 => {
                let f: unsafe extern "C" fn(*const *const c_void, *const *mut c_void) =
                    unsafe { std::mem::transmute(self.fn_ptr) };
                unsafe { f(in_ptr, out_ptr) };
                Ok(())
            }
            3 => {
                let f: unsafe extern "C" fn(*const *const c_void, *const *mut c_void, i32) =
                    unsafe { std::mem::transmute(self.fn_ptr) };
                unsafe { f(in_ptr, out_ptr, intra_op_num_threads) };
                Ok(())
            }
            4 => {
                let (arena_ptr, arena_elems) = match arena {
                    Some(buf) if !buf.is_empty() => (buf.as_mut_ptr(), buf.len()),
                    _ => (std::ptr::null_mut(), 0usize),
                };
                let f: unsafe extern "C" fn(
                    *const *const c_void,
                    *const *mut c_void,
                    i32,
                    *mut f32,
                    usize,
                ) = unsafe { std::mem::transmute(self.fn_ptr) };
                unsafe {
                    f(
                        in_ptr,
                        out_ptr,
                        intra_op_num_threads,
                        arena_ptr,
                        arena_elems,
                    )
                };
                Ok(())
            }
            _ => {
                let (arena_ptr, arena_elems) = match arena {
                    Some(buf) if !buf.is_empty() => (buf.as_mut_ptr(), buf.len()),
                    _ => (std::ptr::null_mut(), 0usize),
                };
                let f: unsafe extern "C" fn(
                    *const *const c_void,
                    *const *mut c_void,
                    i32,
                    *mut f32,
                    usize,
                ) -> i32 = unsafe { std::mem::transmute(self.fn_ptr) };
                let status = unsafe {
                    f(
                        in_ptr,
                        out_ptr,
                        intra_op_num_threads,
                        arena_ptr,
                        arena_elems,
                    )
                };
                match status {
                    0 => Ok(()),
                    -1 => Err(
                        "Compiled kernel failed: out of memory allocating activation workspace"
                            .to_string(),
                    ),
                    -2 => Err(format!(
                        "Compiled kernel failed: caller-provided activation workspace is \
                         undersized (provided {arena_elems} f32 elements, required {})",
                        self.arena_f32_len
                    )),
                    code => Err(format!("Compiled kernel failed with status code {code}")),
                }
            }
        }
    }
}

#[cfg(unix)]
unsafe fn last_dlerror() -> String {
    let ptr = unsafe { dlerror() };
    if ptr.is_null() {
        return "unknown dynamic loader error".to_string();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

type ValidatedCompiledInput<'a> = (&'a [u8], &'a [i64], CastForgeDType);

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AlignedArenaBlock([f32; 16]);

struct AlignedF32Arena {
    blocks: Vec<AlignedArenaBlock>,
    len: usize,
}

impl AlignedF32Arena {
    fn new(len: usize) -> Self {
        let blocks = if len == 0 {
            Vec::new()
        } else {
            vec![AlignedArenaBlock([0.0_f32; 16]); len.div_ceil(16)]
        };
        Self { blocks, len }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn as_mut_slice(&mut self) -> &mut [f32] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `self.blocks` has at least `self.len.div_ceil(16) * 16 >= self.len`
            // contiguous initialized `f32` elements aligned to 64 bytes (a multiple of 4).
            unsafe {
                std::slice::from_raw_parts_mut(self.blocks.as_mut_ptr().cast::<f32>(), self.len)
            }
        }
    }
}

/// Caller-owned reusable execution buffers for repeated compiled [`CastForgeSession`]
/// invocations.
///
/// Created once via [`CastForgeSession::create_compiled_workspace`] and passed to
/// [`CastForgeSession::run_typed_with_workspace`] so steady-state invocations reuse aligned
/// output buffers, staging buffers, pointer arrays, and the activation arena without reallocating
/// on every call.
pub struct CompiledExecutionWorkspace {
    input_sigs: Vec<WorkspaceTensorSig>,
    output_sigs: Vec<WorkspaceTensorSig>,
    input_staging: Vec<Vec<u64>>,
    dummy_ins: Vec<u64>,
    input_ptrs: Vec<*const c_void>,
    overlap_ranges: Vec<(usize, usize, usize)>,
    stage_flags: Vec<bool>,
    outputs: Vec<CompiledOutput>,
    output_bytes_scratch: Vec<Vec<u8>>,
    dummy_outs: Vec<u64>,
    output_ptrs: Vec<*mut c_void>,
    activation_arena: AlignedF32Arena,
}

// SAFETY: `CompiledExecutionWorkspace` exclusively owns all backing buffers (`Vec<u8>`,
// `Vec<u64>`, `CompiledOutput`, etc.). `input_ptrs` and `output_ptrs` are only populated
// transiently inside `CastForgeSession::run_typed_with_workspace` (which requires `&mut self`)
// and are cleared on every exit path by `WorkspacePtrClearGuard`, so no raw pointers can escape
// an invocation or be observed from another thread.
unsafe impl Send for CompiledExecutionWorkspace {}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<CompiledExecutionWorkspace>();
};

struct WorkspacePtrClearGuard<'a> {
    workspace: &'a mut CompiledExecutionWorkspace,
}

impl<'a> WorkspacePtrClearGuard<'a> {
    fn new(workspace: &'a mut CompiledExecutionWorkspace) -> Self {
        Self { workspace }
    }
}

impl Drop for WorkspacePtrClearGuard<'_> {
    fn drop(&mut self) {
        self.workspace.input_ptrs.clear();
        self.workspace.output_ptrs.clear();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WorkspaceTensorSig {
    byte_len: usize,
    dtype: CastForgeDType,
}

impl CompiledExecutionWorkspace {
    /// Returns the number of output tensors configured in this workspace.
    pub fn num_outputs(&self) -> usize {
        self.outputs.len()
    }

    /// Returns the pre-allocated activation arena capacity in `f32` elements.
    pub fn arena_f32_len(&self) -> usize {
        self.activation_arena.len()
    }

    /// Returns the element dtype for output tensor `index`, or `None` if out of bounds.
    pub fn output_dtype(&self, index: usize) -> Option<CastForgeDType> {
        self.output_sigs.get(index).map(|sig| sig.dtype)
    }

    /// Returns the little-endian raw output bytes produced by the most recent execution for
    /// output tensor `index`, or `None` if out of bounds.
    pub fn output_bytes(&self, index: usize) -> Option<&[u8]> {
        match self.outputs.get(index)? {
            CompiledOutput::Empty => Some(&[]),
            CompiledOutput::Direct(bytes) => Some(bytes.as_slice()),
            CompiledOutput::Staged { .. } => {
                self.output_bytes_scratch.get(index).map(Vec::as_slice)
            }
        }
    }

    /// Decodes the most recent execution's output tensor `index` into `f32` values.
    pub fn output_to_f32_vec(&self, index: usize) -> Result<Vec<f32>, String> {
        let Some(sig) = self.output_sigs.get(index) else {
            return Err(format!(
                "Workspace output index {index} out of bounds for {} output(s)",
                self.output_sigs.len()
            ));
        };
        let bytes = self.output_bytes(index).unwrap_or(&[]);
        bytes_to_f32_vec(bytes, sig.dtype, true, index, "output")
    }
}

/// Opaque reusable inference session handle holding optional prepared IR/weights, target
/// function metadata, and an optional compiled native shared library.
pub struct CastForgeSession {
    interpreter_state: Option<(Module, OpId)>,
    function_name: String,
    execution_mode: ExecutionMode,
    active_provider_options: serde_json::Map<String, serde_json::Value>,
    provider_fallbacks: Vec<ProviderFallbackRecord>,
    allow_lossy_narrowing: bool,
    openmp_enabled: bool,
    intra_op_num_threads: Option<usize>,
    inputs: Vec<SessionTensorSpec>,
    outputs: Vec<SessionTensorSpec>,
    compiled_lib: Option<CompiledNativeLib>,
    wgpu_executor: Option<crate::codegen::WgpuExecutor>,
    dynamic_wgpu_device_uri: Option<String>,
    dynamic_wgpu_adapter_name: Option<String>,
    shape_jit: Option<ShapeJitState>,
    profiling: Option<SessionProfilerState>,
}

impl CastForgeSession {
    /// Opens a precompiled native `.so` artifact and its companion JSON metadata sidecar without
    /// parsing MLIR or invoking a host compiler.
    pub fn from_precompiled_lib(
        lib_path: &Path,
        metadata_path: Option<&Path>,
    ) -> Result<Self, String> {
        Self::from_precompiled_lib_with_threads(lib_path, metadata_path, None)
    }

    /// Opens a precompiled native `.so` artifact and its companion JSON metadata sidecar with an
    /// optional runtime `intra_op_num_threads` override (`1..=i32::MAX`, or `None` to inherit the
    /// sidecar / OpenMP runtime default).
    pub fn from_precompiled_lib_with_threads(
        lib_path: &Path,
        metadata_path: Option<&Path>,
        intra_op_num_threads: Option<usize>,
    ) -> Result<Self, String> {
        Self::from_precompiled_lib_with_profiling(
            lib_path,
            metadata_path,
            intra_op_num_threads,
            false,
            DEFAULT_PROFILE_FILE_PREFIX.to_string(),
            DEFAULT_PROFILE_MAX_SPANS,
        )
    }

    fn from_precompiled_lib_with_profiling(
        lib_path: &Path,
        metadata_path: Option<&Path>,
        intra_op_num_threads: Option<usize>,
        enable_profiling: bool,
        profile_file_prefix: String,
        profile_max_spans: usize,
    ) -> Result<Self, String> {
        Self::from_precompiled_lib_with_profiling_ffi(
            lib_path,
            metadata_path,
            intra_op_num_threads,
            enable_profiling,
            profile_file_prefix,
            profile_max_spans,
        )
        .map_err(|e| e.message)
    }

    fn from_precompiled_lib_with_profiling_ffi(
        lib_path: &Path,
        metadata_path: Option<&Path>,
        intra_op_num_threads: Option<usize>,
        enable_profiling: bool,
        profile_file_prefix: String,
        profile_max_spans: usize,
    ) -> Result<Self, FfiError> {
        let profile_file_prefix = if enable_profiling {
            validate_profile_file_prefix(&profile_file_prefix, true)
                .map_err(FfiError::invalid_argument)?
        } else {
            profile_file_prefix
        };
        let requested_threads = match intra_op_num_threads {
            Some(n) => Some(
                crate::codegen::validate_thread_count(n)
                    .map_err(|e| FfiError::invalid_argument(e.to_string()))?,
            ),
            None => None,
        };
        let sidecar = metadata_path
            .map(Path::to_path_buf)
            .unwrap_or_else(|| sidecar_path_for_lib(lib_path));
        const MAX_ARTIFACT_SIDECAR_BYTES: u64 = 1024 * 1024;
        let meta_bytes = read_regular_file_bounded(&sidecar, Some(MAX_ARTIFACT_SIDECAR_BYTES))
            .map_err(|e| {
                let msg = if e.kind() == std::io::ErrorKind::NotFound {
                    format!(
                        "Failed to read artifact metadata sidecar `{}`: {e}. \
                         Note: `castforge codegen -t lib` omits sidecar generation when \
                         `--no-sidecar` is passed, or for dynamic-shape, zero-output, or \
                         unsupported-dtype functions.",
                        sidecar.display()
                    )
                } else {
                    format!(
                        "Failed to read artifact metadata sidecar `{}`: {e}",
                        sidecar.display()
                    )
                };
                FfiError::from_io_with_context(&e, msg)
            })?;
        let meta_raw = std::str::from_utf8(&meta_bytes).map_err(|e| {
            FfiError::invalid_model(format!(
                "Invalid UTF-8 in artifact metadata sidecar `{}`: {e}",
                sidecar.display()
            ))
        })?;
        let meta: ArtifactMetadata = serde_json::from_str(meta_raw).map_err(|e| {
            FfiError::invalid_model(format!(
                "Invalid artifact metadata sidecar `{}`: {e}",
                sidecar.display()
            ))
        })?;
        meta.validate_for_runtime()
            .map_err(FfiError::invalid_model)?;
        if meta.session_abi_version == 2
            && let Some(n) = requested_threads
            && (meta.openmp_enabled || requested_threads != meta.intra_op_num_threads)
        {
            return Err(FfiError::unsupported(format!(
                "Cannot override runtime `intra_op_num_threads = {n}` for session ABI v2 \
                 artifact `{}`: runtime thread overrides require session ABI v3; rebuild the \
                 artifact with `castforge codegen -t lib`",
                lib_path.display()
            )));
        }
        if !meta.openmp_enabled
            && let Some(n) = requested_threads
            && n >= 2
        {
            return Err(FfiError::invalid_argument(format!(
                "Cannot set runtime `intra_op_num_threads = {n}` for precompiled artifact `{}`: \
                 artifact was compiled without OpenMP (`openmp_enabled: false`); rebuild with \
                 OpenMP enabled or use `intra_op_num_threads = 1` / `None`",
                lib_path.display()
            )));
        }
        let lib_bytes = read_regular_file_bounded(lib_path, None).map_err(|e| {
            FfiError::from_io_with_context(
                &e,
                format!(
                    "Failed to read precompiled shared library `{}` for integrity check: {e}",
                    lib_path.display()
                ),
            )
        })?;
        let actual_sha = crate::codegen::sha256_hex(&lib_bytes);
        if !actual_sha.eq_ignore_ascii_case(&meta.lib_sha256) {
            return Err(FfiError::invalid_model(format!(
                "Artifact integrity mismatch for `{}`: sidecar lib_sha256 is `{}`, actual is \
                 `{actual_sha}`",
                lib_path.display(),
                meta.lib_sha256
            )));
        }

        let entry_sym = session_entry_symbol(&meta.symbol);
        let lib = CompiledNativeLib::load(
            &lib_bytes,
            &entry_sym,
            meta.openmp_enabled,
            meta.session_abi_version,
            meta.arena_f32_len,
            meta.op_profile_meta,
        )
        .map_err(FfiError::runtime)?;
        let inputs = meta
            .inputs
            .into_iter()
            .map(session_spec_from_artifact)
            .collect();
        let outputs = meta
            .outputs
            .into_iter()
            .map(session_spec_from_artifact)
            .collect();
        let effective_threads = if meta.openmp_enabled {
            requested_threads.or(meta.intra_op_num_threads)
        } else {
            Some(1)
        };
        let profiling = enable_profiling
            .then(|| SessionProfilerState::new(profile_file_prefix, profile_max_spans));

        Ok(Self {
            interpreter_state: None,
            function_name: meta.function,
            execution_mode: ExecutionMode::Compiled,
            active_provider_options: serde_json::Map::new(),
            provider_fallbacks: Vec::new(),
            allow_lossy_narrowing: false,
            openmp_enabled: meta.openmp_enabled,
            intra_op_num_threads: effective_threads,
            inputs,
            outputs,
            compiled_lib: Some(lib),
            wgpu_executor: None,
            dynamic_wgpu_device_uri: None,
            dynamic_wgpu_adapter_name: None,
            shape_jit: None,
            profiling,
        })
    }

    fn is_profiling_active(&self) -> bool {
        self.profiling
            .as_ref()
            .is_some_and(SessionProfilerState::is_active)
    }

    fn end_profiling_ffi(&self) -> Result<String, FfiError> {
        let Some(ref prof) = self.profiling else {
            return Err(FfiError::invalid_state(
                "Profiling is not enabled for this session",
            ));
        };
        prof.end_and_write(self.execution_mode.as_str())
    }

    /// Ends session profiling, writes collected Chrome Trace spans to a timestamped JSON file,
    /// disables further profiling on this session, and returns the written file path.
    pub fn end_profiling(&self) -> Result<String, String> {
        self.end_profiling_ffi().map_err(|e| e.message)
    }

    /// Returns the number of profiling spans dropped after reaching `profile_max_spans` (or `0`
    /// when profiling is disabled or no spans were dropped).
    pub fn profile_dropped_spans(&self) -> u64 {
        self.profiling
            .as_ref()
            .map_or(0, SessionProfilerState::dropped_spans)
    }

    fn effective_runtime_num_threads_i32(&self) -> i32 {
        match self.intra_op_num_threads {
            Some(n) => i32::try_from(n).unwrap_or(i32::MAX),
            None => 0,
        }
    }

    /// Returns shape-specialized JIT cache statistics when this session uses lazy per-shape
    /// compilation, or `None` for static-shape and interpreter sessions.
    pub fn shape_cache_stats(&self) -> Option<ShapeCacheStats> {
        self.shape_jit
            .as_ref()
            .map(|jit| jit.stats(self.execution_mode))
    }

    /// Returns the target function name bound to this session.
    pub fn function_name(&self) -> &str {
        &self.function_name
    }

    /// Returns `true` when the loaded native session library was effectively linked with OpenMP.
    pub fn openmp_enabled(&self) -> bool {
        self.openmp_enabled
    }

    /// Returns the effective intra-op thread count configured for this session.
    pub fn intra_op_num_threads(&self) -> Option<usize> {
        self.intra_op_num_threads
    }

    /// Returns the required caller-owned activation arena capacity in `f32` elements for this
    /// compiled session, or `0` when no activation arena is required.
    pub fn arena_f32_len(&self) -> usize {
        self.compiled_lib
            .as_ref()
            .map_or(0, |lib| lib.arena_f32_len)
    }

    /// Returns `(name, shape, num_elements)` for each session input tensor.
    pub fn input_specs_summary(&self) -> Vec<(String, Vec<i64>, usize)> {
        self.inputs
            .iter()
            .map(|s| (s.name.clone(), s.shape.clone(), s.num_elements))
            .collect()
    }

    /// Returns `(name, shape, num_elements)` for each session output tensor.
    pub fn output_specs_summary(&self) -> Vec<(String, Vec<i64>, usize)> {
        self.outputs
            .iter()
            .map(|s| (s.name.clone(), s.shape.clone(), s.num_elements))
            .collect()
    }

    /// Returns typed tensor descriptors for each session input tensor.
    pub fn input_specs(&self) -> Result<Vec<SessionTensorInfo>, String> {
        self.inputs
            .iter()
            .map(|s| {
                Ok(SessionTensorInfo {
                    name: s.name.clone(),
                    shape: s.shape.clone(),
                    dtype: CastForgeDType::from_raw(s.dtype_code)?,
                    num_elements: s.num_elements,
                    byte_len: s.byte_len,
                })
            })
            .collect()
    }

    /// Returns typed tensor descriptors for each session output tensor.
    pub fn output_specs(&self) -> Result<Vec<SessionTensorInfo>, String> {
        self.outputs
            .iter()
            .map(|s| {
                Ok(SessionTensorInfo {
                    name: s.name.clone(),
                    shape: s.shape.clone(),
                    dtype: CastForgeDType::from_raw(s.dtype_code)?,
                    num_elements: s.num_elements,
                    byte_len: s.byte_len,
                })
            })
            .collect()
    }

    /// Validates that all session inputs and outputs are `f32` and the session has exactly one
    /// output tensor (required by [`Self::run_f32`]).
    pub fn validate_f32_single_output(&self) -> Result<(), String> {
        if self.outputs.len() != 1 {
            return Err(format!(
                "run_f32 requires a single-output session, got {} outputs",
                self.outputs.len()
            ));
        }
        for spec in &self.inputs {
            if spec.dtype_code != CastForgeDType::F32 as i32 {
                return Err(format!(
                    "run_f32 supports only f32 inputs; input `{}` has dtype `{}`",
                    spec.name, spec.dtype
                ));
            }
        }
        for spec in &self.outputs {
            if spec.dtype_code != CastForgeDType::F32 as i32 {
                return Err(format!(
                    "run_f32 supports only f32 outputs; output `{}` has dtype `{}`",
                    spec.name, spec.dtype
                ));
            }
        }
        Ok(())
    }

    /// Creates a caller-owned [`CompiledExecutionWorkspace`] with pre-allocated aligned output
    /// buffers, input staging buffers, and pointer arrays matching this compiled session's
    /// signature.
    pub fn create_compiled_workspace(&self) -> Result<CompiledExecutionWorkspace, String> {
        let lib = self
            .compiled_lib
            .as_ref()
            .ok_or_else(|| "Compiled native library is not loaded".to_string())?;
        if self.outputs.is_empty() {
            return Err("Compiled session has no output specification".to_string());
        }

        let mut input_sigs = Vec::with_capacity(self.inputs.len());
        let mut input_staging = Vec::with_capacity(self.inputs.len());
        for (idx, spec) in self.inputs.iter().enumerate() {
            let dtype = CastForgeDType::from_raw(spec.dtype_code)?;
            if !dtype.is_supported_in_session() {
                return Err(format!(
                    "Unsupported dtype `{}` for compiled session input #{idx} (`{}`)",
                    spec.dtype, spec.name
                ));
            }
            input_sigs.push(WorkspaceTensorSig {
                byte_len: spec.byte_len,
                dtype,
            });
            input_staging.push(Vec::with_capacity(spec.byte_len.div_ceil(8)));
        }

        let mut output_sigs = Vec::with_capacity(self.outputs.len());
        let mut outputs = Vec::with_capacity(self.outputs.len());
        let mut output_bytes_scratch = Vec::with_capacity(self.outputs.len());
        for out_spec in &self.outputs {
            let out_dtype = CastForgeDType::from_raw(out_spec.dtype_code)?;
            if !out_dtype.is_supported_in_session() {
                return Err(format!(
                    "Unsupported dtype `{}` for compiled session output `{}`",
                    out_spec.dtype, out_spec.name
                ));
            }
            output_sigs.push(WorkspaceTensorSig {
                byte_len: out_spec.byte_len,
                dtype: out_dtype,
            });
            let prepared = prepare_compiled_output(out_spec.byte_len, out_dtype);
            let scratch = match &prepared {
                CompiledOutput::Staged { byte_len, .. } => vec![0u8; *byte_len],
                CompiledOutput::Empty | CompiledOutput::Direct(_) => Vec::new(),
            };
            outputs.push(prepared);
            output_bytes_scratch.push(scratch);
        }

        Ok(CompiledExecutionWorkspace {
            input_sigs,
            output_sigs,
            input_staging,
            dummy_ins: vec![0u64; self.inputs.len()],
            input_ptrs: Vec::with_capacity(self.inputs.len()),
            overlap_ranges: Vec::with_capacity(self.inputs.len()),
            stage_flags: vec![false; self.inputs.len()],
            outputs,
            output_bytes_scratch,
            dummy_outs: vec![0u64; self.outputs.len()],
            output_ptrs: Vec::with_capacity(self.outputs.len()),
            activation_arena: AlignedF32Arena::new(lib.arena_f32_len),
        })
    }

    fn validate_workspace_signature(
        &self,
        workspace: &CompiledExecutionWorkspace,
    ) -> Result<(), String> {
        if workspace.input_sigs.len() != self.inputs.len() {
            return Err(format!(
                "Workspace input count mismatch for `@{}`: expected {}, got {}",
                self.function_name,
                self.inputs.len(),
                workspace.input_sigs.len()
            ));
        }
        for (idx, (sig, spec)) in workspace
            .input_sigs
            .iter()
            .zip(self.inputs.iter())
            .enumerate()
        {
            if sig.byte_len != spec.byte_len || sig.dtype as i32 != spec.dtype_code {
                return Err(format!(
                    "Workspace input #{idx} (`{}`) signature mismatch: expected {} byte(s) of \
                     `{}`, got {} byte(s) of `{}`",
                    spec.name,
                    spec.byte_len,
                    spec.dtype,
                    sig.byte_len,
                    sig.dtype.as_str()
                ));
            }
        }
        if workspace.output_sigs.len() != self.outputs.len() {
            return Err(format!(
                "Workspace output count mismatch for `@{}`: expected {}, got {}",
                self.function_name,
                self.outputs.len(),
                workspace.output_sigs.len()
            ));
        }
        for (idx, (sig, spec)) in workspace
            .output_sigs
            .iter()
            .zip(self.outputs.iter())
            .enumerate()
        {
            if sig.byte_len != spec.byte_len || sig.dtype as i32 != spec.dtype_code {
                return Err(format!(
                    "Workspace output #{idx} (`{}`) signature mismatch: expected {} byte(s) of \
                     `{}`, got {} byte(s) of `{}`",
                    spec.name,
                    spec.byte_len,
                    spec.dtype,
                    sig.byte_len,
                    sig.dtype.as_str()
                ));
            }
        }
        let required_arena = self.arena_f32_len();
        if workspace.activation_arena.len() < required_arena {
            return Err(format!(
                "Workspace activation arena capacity mismatch for `@{}`: expected at least \
                 {required_arena} f32 element(s), got {}",
                self.function_name,
                workspace.activation_arena.len()
            ));
        }
        Ok(())
    }

    /// Executes a compiled session on little-endian raw byte buffers using a caller-owned
    /// [`CompiledExecutionWorkspace`], reusing pre-allocated output buffers, staging buffers,
    /// and pointer arrays without allocating or zero-filling output buffers on repeat calls.
    pub fn run_typed_with_workspace<B: AsRef<[u8]>>(
        &self,
        inputs: &[B],
        workspace: &mut CompiledExecutionWorkspace,
    ) -> Result<(), String> {
        let ptr_guard = WorkspacePtrClearGuard::new(workspace);
        let lib = self
            .compiled_lib
            .as_ref()
            .ok_or_else(|| "Compiled native library is not loaded".to_string())?;
        if self.outputs.is_empty() {
            return Err("Compiled session has no output specification".to_string());
        }
        self.validate_workspace_signature(ptr_guard.workspace)?;
        if inputs.len() != self.inputs.len() {
            return Err(format!(
                "Expected {} input tensor(s) for `@{}` but got {}",
                self.inputs.len(),
                self.function_name,
                inputs.len()
            ));
        }
        for (idx, (buf, spec)) in inputs.iter().zip(self.inputs.iter()).enumerate() {
            let bytes = buf.as_ref();
            if bytes.len() != spec.byte_len {
                return Err(format!(
                    "Input tensor #{idx} (`{}`) byte length mismatch: expected {} byte(s) \
                     for {} `{}` element(s), got {}",
                    spec.name,
                    spec.byte_len,
                    spec.num_elements,
                    spec.dtype,
                    bytes.len()
                ));
            }
        }

        prepare_workspace_inputs(inputs, ptr_guard.workspace)?;

        ptr_guard.workspace.output_ptrs.clear();
        for (out, dummy) in ptr_guard
            .workspace
            .outputs
            .iter_mut()
            .zip(ptr_guard.workspace.dummy_outs.iter_mut())
        {
            ptr_guard
                .workspace
                .output_ptrs
                .push(out.as_kernel_ptr(dummy));
        }

        // SAFETY: `workspace.input_ptrs`, `workspace.output_ptrs`, and
        // `workspace.activation_arena` point to aligned, non-overlapping buffers whose lengths
        // match the compiled kernel signature validated against `self.inputs`, `self.outputs`,
        // and `lib.arena_f32_len`.
        let num_threads = self.effective_runtime_num_threads_i32();
        if let Some(ref prof) = self.profiling
            && prof.is_active()
        {
            lib.invoke_profiled_with(prof, &self.function_name, &self.outputs, || unsafe {
                lib.invoke(
                    &ptr_guard.workspace.input_ptrs,
                    &ptr_guard.workspace.output_ptrs,
                    num_threads,
                    Some(ptr_guard.workspace.activation_arena.as_mut_slice()),
                )
            })?;
        } else {
            unsafe {
                lib.invoke(
                    &ptr_guard.workspace.input_ptrs,
                    &ptr_guard.workspace.output_ptrs,
                    num_threads,
                    Some(ptr_guard.workspace.activation_arena.as_mut_slice()),
                )?;
            }
        }
        drop(ptr_guard);

        for ((out, sig), scratch) in workspace
            .outputs
            .iter()
            .zip(workspace.output_sigs.iter())
            .zip(workspace.output_bytes_scratch.iter_mut())
        {
            out.copy_staged_bytes_into(sig.dtype, scratch);
        }
        Ok(())
    }

    fn validate_byte_inputs<'a, B: AsRef<[u8]>>(
        &'a self,
        inputs: &'a [B],
    ) -> Result<Vec<ValidatedCompiledInput<'a>>, String> {
        if inputs.len() != self.inputs.len() {
            return Err(format!(
                "Expected {} input tensor(s) for `@{}` but got {}",
                self.inputs.len(),
                self.function_name,
                inputs.len()
            ));
        }
        let mut validated_inputs = Vec::with_capacity(self.inputs.len());
        for (idx, (buf, spec)) in inputs.iter().zip(self.inputs.iter()).enumerate() {
            let dtype = CastForgeDType::from_raw(spec.dtype_code)?;
            if !dtype.is_supported_in_session() {
                return Err(format!(
                    "Unsupported dtype `{}` for compiled session input #{idx} (`{}`)",
                    spec.dtype, spec.name
                ));
            }
            let bytes = buf.as_ref();
            if bytes.len() != spec.byte_len {
                return Err(format!(
                    "Input tensor #{idx} (`{}`) byte length mismatch: expected {} byte(s) \
                     for {} `{}` element(s), got {}",
                    spec.name,
                    spec.byte_len,
                    spec.num_elements,
                    spec.dtype,
                    bytes.len()
                ));
            }
            validated_inputs.push((bytes, spec.shape.as_slice(), dtype));
        }
        Ok(validated_inputs)
    }

    /// Invokes the loaded compiled native library on pre-validated little-endian byte slices,
    /// returning raw little-endian byte buffers and their dtypes without cloning tensor names
    /// or shapes.
    fn invoke_compiled_raw(
        &self,
        validated_inputs: &[(&[u8], &[i64], CastForgeDType)],
    ) -> Result<Vec<(CastForgeDType, Vec<u8>)>, String> {
        let lib = self
            .compiled_lib
            .as_ref()
            .ok_or_else(|| "Compiled native library is not loaded".to_string())?;
        invoke_compiled_raw_with_lib(
            lib,
            &self.outputs,
            validated_inputs,
            self.effective_runtime_num_threads_i32(),
        )
    }

    fn get_or_compile_native_entry(
        &self,
        jit: &ShapeJitState,
        shape_key: &[Vec<i64>],
        input_shapes: &[&[i64]],
        sym_bindings: &HashMap<&str, i64>,
    ) -> Result<Arc<CompiledShapeEntry>, String> {
        {
            let mut cache = jit.compiled_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get(shape_key) {
                jit.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(entry);
            }
        }

        let _compile_guard = jit.compile_lock.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut cache = jit.compiled_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get(shape_key) {
                jit.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(entry);
            }
        }

        let (specialized, spec_inputs, spec_outputs) =
            specialize_module_for_runtime(jit, input_shapes, sym_bindings)?;
        validate_compiled_specs(&spec_inputs, &spec_outputs)?;
        verify_specialized_outputs(&self.outputs, &spec_outputs, sym_bindings)?;
        let (lib, _) = compile_and_load_native_lib(
            &specialized,
            &self.function_name,
            &jit.target_cfg,
            jit.cache_dir.as_deref(),
            jit.no_cache,
        )?;
        let entry = Arc::new(CompiledShapeEntry {
            lib,
            outputs: spec_outputs,
        });
        jit.misses.fetch_add(1, Ordering::Relaxed);
        let evicted = {
            let mut cache = jit.compiled_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.insert(shape_key.to_vec(), Arc::clone(&entry))
        };
        if evicted.is_some() {
            jit.evictions.fetch_add(1, Ordering::Relaxed);
        }
        drop(evicted);
        Ok(entry)
    }

    fn get_or_compile_wgpu_entry(
        &self,
        jit: &ShapeJitState,
        shape_key: &[Vec<i64>],
        input_shapes: &[&[i64]],
        sym_bindings: &HashMap<&str, i64>,
    ) -> Result<Arc<WgpuShapeEntry>, String> {
        {
            let mut cache = jit.wgpu_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get(shape_key) {
                jit.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(entry);
            }
        }

        let _compile_guard = jit.compile_lock.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut cache = jit.wgpu_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get(shape_key) {
                jit.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(entry);
            }
        }

        let (specialized, spec_inputs, spec_outputs) =
            specialize_module_for_runtime(jit, input_shapes, sym_bindings)?;
        validate_wgpu_specs(&spec_inputs, &spec_outputs, self.allow_lossy_narrowing)?;
        verify_specialized_outputs(&self.outputs, &spec_outputs, sym_bindings)?;
        let executor = crate::codegen::WgpuExecutor::compile_with_device(
            &specialized,
            &jit.target_cfg,
            Some(&self.function_name),
            &jit.wgpu_device,
        )
        .map_err(|e| e.to_string())?;
        validate_wgpu_storage_compatibility(
            &spec_inputs,
            &spec_outputs,
            executor.plan(),
            self.allow_lossy_narrowing,
        )?;
        let entry = Arc::new(WgpuShapeEntry {
            executor,
            outputs: spec_outputs,
        });
        jit.misses.fetch_add(1, Ordering::Relaxed);
        let evicted = {
            let mut cache = jit.wgpu_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.insert(shape_key.to_vec(), Arc::clone(&entry))
        };
        if evicted.is_some() {
            jit.evictions.fetch_add(1, Ordering::Relaxed);
        }
        drop(evicted);
        Ok(entry)
    }

    fn eval_interpreter_f32<'a, I>(&self, inputs: I) -> Result<Vec<Vec<f32>>, FfiError>
    where
        I: IntoIterator<Item = (&'a [u8], CastForgeDType)>,
        I::IntoIter: ExactSizeIterator,
    {
        let (module, fn_id) = self.interpreter_state.as_ref().ok_or_else(|| {
            FfiError::invalid_state("Interpreter IR module is not loaded for this session")
        })?;
        let iter = inputs.into_iter();
        let mut f32_inputs: Vec<Vec<f32>> = Vec::with_capacity(iter.len());
        for (idx, ((bytes, dtype), spec)) in iter.zip(self.inputs.iter()).enumerate() {
            f32_inputs.push(
                bytes_to_f32_vec(bytes, dtype, self.allow_lossy_narrowing, idx, &spec.name)
                    .map_err(classify_tensor_conv_err)?,
            );
        }
        let f32_outputs = if let Some(prof) = self.profiling.as_ref().filter(|p| p.is_active()) {
            let run_start = Instant::now();
            let mut op_profiler = OpProfiler::new();
            let outs = evaluate_function_profiled(module, *fn_id, &f32_inputs, &mut op_profiler)
                .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Runtime))?;
            prof.record_spans_at(run_start, op_profiler.trace_spans());
            outs
        } else {
            evaluate_function(module, *fn_id, &f32_inputs)
                .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Runtime))?
        };
        if f32_outputs.len() != self.outputs.len() {
            return Err(FfiError::runtime(format!(
                "Interpreter returned {} output(s), expected {}",
                f32_outputs.len(),
                self.outputs.len()
            )));
        }
        Ok(f32_outputs)
    }

    fn resolve_compiled_target<'a>(
        &'a self,
        input_shapes: &[&[i64]],
        sym_bindings: &HashMap<&str, i64>,
    ) -> Result<ResolvedCompiledTarget<'a>, FfiError> {
        if let Some(lib) = self.compiled_lib.as_ref() {
            return Ok(ResolvedCompiledTarget::Static(lib, &self.outputs));
        }
        let jit = self.shape_jit.as_ref().ok_or_else(|| {
            FfiError::invalid_state("Compiled native library is not loaded for this session")
        })?;
        let shape_key: ShapeKey = input_shapes.iter().map(|s| s.to_vec()).collect();
        let entry = self
            .get_or_compile_native_entry(jit, &shape_key, input_shapes, sym_bindings)
            .map_err(FfiError::compile)?;
        verify_specialized_outputs(&self.outputs, &entry.outputs, sym_bindings)
            .map_err(FfiError::compile)?;
        Ok(ResolvedCompiledTarget::Jit(entry))
    }

    fn invoke_compiled_maybe_profiled<T, F>(
        &self,
        lib: &CompiledNativeLib,
        outputs: &[SessionTensorSpec],
        f: F,
    ) -> Result<T, FfiError>
    where
        F: FnOnce() -> Result<T, String>,
    {
        if let Some(prof) = self.profiling.as_ref().filter(|p| p.is_active()) {
            lib.invoke_profiled_with(prof, &self.function_name, outputs, f)
                .map_err(FfiError::runtime)
        } else {
            f().map_err(FfiError::runtime)
        }
    }

    fn resolve_wgpu_target<'a>(
        &'a self,
        input_shapes: &[&[i64]],
        sym_bindings: &HashMap<&str, i64>,
    ) -> Result<ResolvedWgpuTarget<'a>, FfiError> {
        if let Some(executor) = self.wgpu_executor.as_ref() {
            return Ok(ResolvedWgpuTarget::Static(executor, &self.outputs));
        }
        let jit = self
            .shape_jit
            .as_ref()
            .ok_or_else(|| FfiError::invalid_state("Wgpu compute executor is not initialized"))?;
        let shape_key: ShapeKey = input_shapes.iter().map(|s| s.to_vec()).collect();
        let entry = self
            .get_or_compile_wgpu_entry(jit, &shape_key, input_shapes, sym_bindings)
            .map_err(FfiError::device)?;
        verify_specialized_outputs(&self.outputs, &entry.outputs, sym_bindings)
            .map_err(FfiError::device)?;
        Ok(ResolvedWgpuTarget::Jit(entry))
    }

    /// Executes a compiled session on little-endian raw byte buffers ordered to match
    /// [`Self::input_specs`], returning only raw little-endian output byte buffers without
    /// cloning tensor names or shapes.
    pub fn run_typed_bytes<B: AsRef<[u8]>>(&self, inputs: &[B]) -> Result<Vec<Vec<u8>>, String> {
        let validated_inputs = self.validate_byte_inputs(inputs)?;
        self.invoke_compiled_raw(&validated_inputs)
            .map(|outputs| outputs.into_iter().map(|(_, bytes)| bytes).collect())
    }

    /// Executes a compiled session on little-endian raw byte buffers ordered to match
    /// [`Self::input_specs`], returning all output tensors with their shapes, dtypes, and bytes.
    pub fn run_typed<B: AsRef<[u8]>>(
        &self,
        inputs: &[B],
    ) -> Result<Vec<SessionTensorData>, String> {
        let validated_inputs = self.validate_byte_inputs(inputs)?;
        let raw_outputs = self.invoke_compiled_raw(&validated_inputs)?;
        Ok(raw_outputs
            .into_iter()
            .zip(self.outputs.iter())
            .map(|((out_dtype, bytes), out_spec)| SessionTensorData {
                name: out_spec.name.clone(),
                shape: out_spec.shape.clone(),
                dtype: out_dtype,
                bytes,
            })
            .collect())
    }

    /// Executes a compiled session directly on `f32` input slices, returning the `f32` output
    /// vector without requiring FFI pointer marshaling.
    pub fn run_f32(&self, inputs: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        self.validate_f32_single_output()?;
        if inputs.len() != self.inputs.len() {
            return Err(format!(
                "Expected {} input tensor(s) for `@{}` but got {}",
                self.inputs.len(),
                self.function_name,
                inputs.len()
            ));
        }
        for (idx, (vals, spec)) in inputs.iter().zip(self.inputs.iter()).enumerate() {
            if vals.len() != spec.num_elements {
                return Err(format!(
                    "Input tensor #{idx} (`{}`) length mismatch: expected {} element(s), got {}",
                    spec.name,
                    spec.num_elements,
                    vals.len()
                ));
            }
        }
        let lib = self
            .compiled_lib
            .as_ref()
            .ok_or_else(|| "Compiled native library is not loaded".to_string())?;
        let out_spec = self
            .outputs
            .first()
            .ok_or_else(|| "Compiled session has no output specification".to_string())?;
        let mut out_f32 = vec![0.0_f32; out_spec.num_elements];
        let mut dummy_in: f32 = 0.0;
        let mut dummy_out: f32 = 0.0;
        let input_ptrs: Vec<*const c_void> = inputs
            .iter()
            .map(|buf| {
                if buf.is_empty() {
                    (&raw mut dummy_in).cast::<c_void>().cast_const()
                } else {
                    buf.as_ptr().cast::<c_void>()
                }
            })
            .collect();
        let out_ptr = if out_f32.is_empty() {
            (&raw mut dummy_out).cast::<c_void>()
        } else {
            out_f32.as_mut_ptr().cast::<c_void>()
        };
        let mut pooled_arena = lib.checkout_arena();
        unsafe {
            lib.invoke(
                &input_ptrs,
                &[out_ptr],
                self.effective_runtime_num_threads_i32(),
                pooled_arena.as_mut().map(PooledArenaGuard::as_mut_slice),
            )?;
        }
        Ok(out_f32)
    }
}

/// Builds companion [`ArtifactMetadata`] for a module's target function using default
/// [`TargetConfig`] settings, suitable for emitting `<lib_path>.castforge.json` alongside
/// `castforge codegen -t lib`.
pub fn build_artifact_metadata(
    module: &Module,
    fn_opt: Option<&str>,
    target_triple: Option<&str>,
) -> Result<ArtifactMetadata, String> {
    build_artifact_metadata_with_config(module, fn_opt, target_triple, &TargetConfig::default())
}

/// Builds companion [`ArtifactMetadata`] using `target_cfg`, persisting per-operator profiling
/// metadata (`op_profile_meta`) whenever `target_cfg.profile_ops` is enabled.
pub fn build_artifact_metadata_with_config(
    module: &Module,
    fn_opt: Option<&str>,
    target_triple: Option<&str>,
    target_cfg: &TargetConfig,
) -> Result<ArtifactMetadata, String> {
    let (fn_id, function_name) = resolve_target_func(module, fn_opt).map_err(|e| e.message)?;
    let (inputs, outputs) = extract_function_specs(module, fn_id)?;
    validate_compiled_specs(&inputs, &outputs)?;
    let arena_f32_len =
        crate::codegen::targets::required_function_arena_f32_len(module, fn_id, target_cfg)
            .map_err(|e| e.to_string())?;
    let op_profile_meta = if target_cfg.profile_ops {
        crate::codegen::profiler::collect_module_profiled_ops(module)
    } else {
        Vec::new()
    };
    let host_triple = target_triple
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(current_host_triple);
    Ok(ArtifactMetadata {
        abi_version: super::CASTFORGE_ABI_VERSION,
        session_abi_version: crate::codegen::ARTIFACT_SESSION_ABI_VERSION,
        host_triple,
        symbol: sanitize_ident(&function_name),
        lib_sha256: String::new(),
        function: function_name,
        inputs: inputs.into_iter().map(artifact_spec_from_session).collect(),
        outputs: outputs
            .into_iter()
            .map(artifact_spec_from_session)
            .collect(),
        openmp_enabled: false,
        intra_op_num_threads: None,
        arena_f32_len,
        op_profile_meta,
    })
}

/// Builds companion [`ArtifactMetadata`] after applying optional symbolic `free_dim_overrides`
/// via [`SpecializeShapesPass`].
pub fn build_artifact_metadata_with_overrides(
    module: &Module,
    fn_opt: Option<&str>,
    target_triple: Option<&str>,
    free_dim_overrides: &IndexMap<String, i64>,
) -> Result<ArtifactMetadata, String> {
    validate_free_dim_overrides(free_dim_overrides)?;
    if free_dim_overrides.is_empty() {
        return build_artifact_metadata(module, fn_opt, target_triple);
    }
    let mut specialized = module.clone();
    apply_shape_overrides(&mut specialized, free_dim_overrides)?;
    build_artifact_metadata(&specialized, fn_opt, target_triple)
}

fn invoke_compiled_raw_with_lib(
    lib: &CompiledNativeLib,
    outputs: &[SessionTensorSpec],
    validated_inputs: &[(&[u8], &[i64], CastForgeDType)],
    intra_op_num_threads: i32,
) -> Result<Vec<(CastForgeDType, Vec<u8>)>, String> {
    if outputs.is_empty() {
        return Err("Compiled session has no output specification".to_string());
    }
    let prepared_inputs = prepare_compiled_inputs(validated_inputs)?;
    let dummy_ins = vec![0u64; prepared_inputs.len()];
    let input_ptrs: Vec<*const c_void> = prepared_inputs
        .iter()
        .enumerate()
        .map(|(idx, input)| input.as_kernel_ptr(&dummy_ins[idx]))
        .collect();

    let mut out_dtypes = Vec::with_capacity(outputs.len());
    let mut prepared_outputs = Vec::with_capacity(outputs.len());
    for out_spec in outputs {
        let out_dtype = CastForgeDType::from_raw(out_spec.dtype_code)?;
        if !out_dtype.is_supported_in_session() {
            return Err(format!(
                "Unsupported dtype `{}` for compiled session output `{}`",
                out_spec.dtype, out_spec.name
            ));
        }
        out_dtypes.push(out_dtype);
        prepared_outputs.push(prepare_compiled_output(out_spec.byte_len, out_dtype));
    }
    let mut dummy_outs = vec![0u64; prepared_outputs.len()];
    let output_ptrs: Vec<*mut c_void> = prepared_outputs
        .iter_mut()
        .zip(dummy_outs.iter_mut())
        .map(|(out, dummy)| out.as_kernel_ptr(dummy))
        .collect();

    // SAFETY: `input_ptrs`, `output_ptrs`, and any checked-out `pooled_arena` point to aligned,
    // non-overlapping buffers whose lengths match the compiled kernel signature validated against
    // `validated_inputs`, `outputs`, and `lib.arena_f32_len`.
    let mut pooled_arena = lib.checkout_arena();
    unsafe {
        lib.invoke(
            &input_ptrs,
            &output_ptrs,
            intra_op_num_threads,
            pooled_arena.as_mut().map(PooledArenaGuard::as_mut_slice),
        )?;
    }

    Ok(prepared_outputs
        .into_iter()
        .zip(out_dtypes)
        .map(|(out, out_dtype)| (out_dtype, out.into_bytes(out_dtype)))
        .collect())
}

enum ResolvedCompiledTarget<'a> {
    Static(&'a CompiledNativeLib, &'a [SessionTensorSpec]),
    Jit(Arc<CompiledShapeEntry>),
}

impl ResolvedCompiledTarget<'_> {
    fn lib(&self) -> &CompiledNativeLib {
        match self {
            Self::Static(lib, _) => lib,
            Self::Jit(entry) => &entry.lib,
        }
    }

    fn outputs(&self) -> &[SessionTensorSpec] {
        match self {
            Self::Static(_, outputs) => outputs,
            Self::Jit(entry) => &entry.outputs,
        }
    }
}

enum ResolvedWgpuTarget<'a> {
    Static(&'a crate::codegen::WgpuExecutor, &'a [SessionTensorSpec]),
    Jit(Arc<WgpuShapeEntry>),
}

impl ResolvedWgpuTarget<'_> {
    fn executor(&self) -> &crate::codegen::WgpuExecutor {
        match self {
            Self::Static(executor, _) => executor,
            Self::Jit(entry) => &entry.executor,
        }
    }

    fn outputs(&self) -> &[SessionTensorSpec] {
        match self {
            Self::Static(_, outputs) => outputs,
            Self::Jit(entry) => &entry.outputs,
        }
    }
}

fn prepare_wgpu_inputs<'a, I>(
    plan: &crate::codegen::WgslKernelDispatchPlan,
    in_specs: &[SessionTensorSpec],
    out_specs: &[SessionTensorSpec],
    inputs: I,
    caller_outputs: Option<&[RawOutputTensor<'_>]>,
    allow_lossy_narrowing: bool,
) -> Result<Vec<Cow<'a, [u8]>>, String>
where
    I: IntoIterator<Item = (&'a [u8], CastForgeDType, Option<(usize, usize)>)>,
    I::IntoIter: ExactSizeIterator,
{
    if out_specs.is_empty() {
        return Err("Wgpu session has no output specification".to_string());
    }
    if let Some(outputs) = caller_outputs {
        validate_outputs_against_concrete_specs(outputs, out_specs)?;
    }
    if plan.outputs.len() != out_specs.len() {
        return Err(format!(
            "Wgpu dispatch plan has {} output descriptor(s), expected {}",
            plan.outputs.len(),
            out_specs.len()
        ));
    }

    let iter = inputs.into_iter();
    let mut input_storage_types: Vec<Option<WgslStorageType>> = vec![None; iter.len()];
    for binding in &plan.bindings {
        if let WgslBindingKind::Input { param_index } = binding.kind
            && let Some(slot) = input_storage_types.get_mut(param_index)
        {
            *slot = Some(binding.storage_type);
        }
    }

    let mut marshaled_inputs: Vec<Cow<'a, [u8]>> = Vec::with_capacity(iter.len());
    for (idx, ((bytes, dtype, in_range), spec)) in iter.zip(in_specs.iter()).enumerate() {
        let storage_type = input_storage_types
            .get(idx)
            .copied()
            .flatten()
            .ok_or_else(|| {
                format!(
                    "Wgpu dispatch plan missing input binding at parameter index {idx} (`{}`)",
                    spec.name
                )
            })?;
        let marshaled = marshal_host_bytes_to_wgsl(
            bytes,
            dtype,
            storage_type,
            idx,
            &spec.name,
            allow_lossy_narrowing,
        )?;
        let overlaps_output = caller_outputs.is_some_and(|outputs| {
            in_range.is_some_and(|range| {
                outputs
                    .iter()
                    .filter_map(RawOutputTensor::byte_range)
                    .any(|out_range| byte_ranges_overlap(range, out_range))
            })
        });
        let safe_marshaled = if overlaps_output {
            match marshaled {
                Cow::Borrowed(slice) => Cow::Owned(slice.to_vec()),
                owned @ Cow::Owned(_) => owned,
            }
        } else {
            marshaled
        };
        marshaled_inputs.push(safe_marshaled);
    }
    Ok(marshaled_inputs)
}

fn invoke_wgpu_with_executor(
    executor: &crate::codegen::WgpuExecutor,
    inputs: &[SessionTensorSpec],
    outputs: &[SessionTensorSpec],
    validated_inputs: &[(&[u8], &[i64], CastForgeDType)],
    allow_lossy_narrowing: bool,
    profiling: Option<&SessionProfilerState>,
) -> Result<Vec<CastForgeTensor>, String> {
    let plan = executor.plan();
    let marshaled_inputs = prepare_wgpu_inputs(
        plan,
        inputs,
        outputs,
        validated_inputs
            .iter()
            .map(|(bytes, _, dtype)| (*bytes, *dtype, None)),
        None,
        allow_lossy_narrowing,
    )?;
    let raw_input_slices: Vec<&[u8]> = marshaled_inputs.iter().map(Cow::as_ref).collect();
    let out_raws = if let Some(prof) = profiling.filter(|p| p.is_active()) {
        let run_start = Instant::now();
        let (raws, records) = executor
            .execute_raw_bytes_profiled_all(&raw_input_slices)
            .map_err(|e| e.to_string())?;
        let spans = trace_spans_from_records(&records, "wgpu");
        prof.record_spans_at(run_start, spans);
        raws
    } else {
        executor
            .execute_raw_bytes_all(&raw_input_slices)
            .map_err(|e| e.to_string())?
    };
    if out_raws.len() != outputs.len() {
        return Err(format!(
            "Wgpu executor returned {} output(s), expected {}",
            out_raws.len(),
            outputs.len()
        ));
    }
    let mut tensors = Vec::with_capacity(out_raws.len());
    for (idx, ((raw_bytes, out_spec), out_desc)) in out_raws
        .into_iter()
        .zip(outputs.iter())
        .zip(plan.outputs.iter())
        .enumerate()
    {
        let out_dtype = CastForgeDType::from_raw(out_spec.dtype_code)?;
        let out_bytes = unmarshal_wgsl_bytes_to_host(
            raw_bytes,
            out_dtype,
            out_desc.storage_type,
            idx,
            &out_spec.name,
        )?;
        tensors.push(build_owned_tensor(out_bytes, &out_spec.shape, out_dtype));
    }
    Ok(tensors)
}

fn validate_free_dim_overrides(overrides: &IndexMap<String, i64>) -> Result<(), String> {
    for (dim_name, &val) in overrides {
        if dim_name.trim().is_empty() {
            return Err(
                "Invalid `free_dim_overrides`: dimension name must not be empty".to_string(),
            );
        }
        if val <= 0 {
            return Err(format!(
                "Invalid `free_dim_overrides` for dimension `{dim_name}`: \
                 expected positive integer (> 0), got {val}"
            ));
        }
    }
    Ok(())
}

fn apply_shape_overrides(
    module: &mut Module,
    overrides: &IndexMap<String, i64>,
) -> Result<(), String> {
    let mut pass = SpecializeShapesPass {
        bindings: overrides.clone(),
        preserve_unbound: true,
        ..Default::default()
    };
    pass.run(module).map_err(|e| e.to_string())?;
    Ok(())
}

fn specialize_module_for_runtime(
    jit: &ShapeJitState,
    input_shapes: &[&[i64]],
    sym_bindings: &HashMap<&str, i64>,
) -> Result<(Module, Vec<SessionTensorSpec>, Vec<SessionTensorSpec>), String> {
    let mut specialized = jit.module.clone();
    SpecializeShapesPass::bind_function_input_shapes(&mut specialized, jit.fn_id, input_shapes);
    let mut bindings = jit.free_dim_overrides.clone();
    for (&sym, &val) in sym_bindings {
        bindings.insert(sym.to_string(), val);
    }
    let mut pass = SpecializeShapesPass {
        bindings,
        preserve_unbound: true,
        ..Default::default()
    };
    pass.run(&mut specialized).map_err(|e| e.to_string())?;
    crate::codegen::ensure_static_tensor_shapes(&specialized, "runtime JIT specialization")
        .map_err(|e| e.to_string())?;
    let (spec_inputs, spec_outputs) = extract_function_specs(&specialized, jit.fn_id)?;
    Ok((specialized, spec_inputs, spec_outputs))
}

fn verify_specialized_outputs(
    orig_outputs: &[SessionTensorSpec],
    spec_outputs: &[SessionTensorSpec],
    sym_bindings: &HashMap<&str, i64>,
) -> Result<(), String> {
    if spec_outputs.len() != orig_outputs.len() {
        return Err(format!(
            "Specialized function output count mismatch: expected {}, got {}",
            orig_outputs.len(),
            spec_outputs.len()
        ));
    }
    for (orig, spec) in orig_outputs.iter().zip(spec_outputs.iter()) {
        if spec.shape.len() != orig.dims.len() {
            return Err(format!(
                "Specialized output `{}` rank mismatch: expected {}, got {}",
                orig.name,
                orig.dims.len(),
                spec.shape.len()
            ));
        }
        let mut unresolved_count = 0usize;
        for (axis, (dim, &actual)) in orig.dims.iter().zip(spec.shape.iter()).enumerate() {
            match dim {
                Dim::Static(expected) if *expected != actual => {
                    return Err(format!(
                        "Specialized output `{}` dimension mismatch at axis {axis}: \
                         expected {expected}, got {actual}",
                        orig.name
                    ));
                }
                Dim::Symbolic(sym) => {
                    if let Some(&bound) = sym_bindings.get(sym.as_str()) {
                        if bound != actual {
                            return Err(format!(
                                "Specialized output `{}` symbolic dimension `{sym}` at axis \
                                 {axis} mismatch: bound to {bound}, got {actual}",
                                orig.name
                            ));
                        }
                    } else {
                        unresolved_count += 1;
                    }
                }
                Dim::Dynamic => {
                    unresolved_count += 1;
                }
                Dim::Static(_) => {}
            }
        }
        if unresolved_count <= 1 {
            let resolved = resolve_output_shape(orig, spec.num_elements, sym_bindings)?;
            if resolved != spec.shape {
                return Err(format!(
                    "Specialized output `{}` shape mismatch: expected {:?}, got {:?}",
                    orig.name, resolved, spec.shape
                ));
            }
        }
    }
    Ok(())
}

fn has_dynamic_dims(inputs: &[SessionTensorSpec], outputs: &[SessionTensorSpec]) -> bool {
    inputs
        .iter()
        .chain(outputs.iter())
        .any(|spec| spec.shape.iter().any(|&d| d < 0))
}

fn compile_and_load_native_lib(
    module: &Module,
    function_name: &str,
    target_cfg: &TargetConfig,
    cache_dir: Option<&Path>,
    no_cache: bool,
) -> Result<(CompiledNativeLib, bool), String> {
    let (fn_id, _) = resolve_target_func(module, Some(function_name)).map_err(|e| e.message)?;
    let arena_f32_len =
        crate::codegen::targets::required_function_arena_f32_len(module, fn_id, target_cfg)
            .map_err(|e| e.to_string())?;
    let (artifact, cache_origin) = crate::codegen::targets::compile_shared_lib_cached_for_session(
        module, target_cfg, cache_dir, no_cache,
    )
    .map_err(|e| e.to_string())?;
    let sym = session_entry_symbol(&sanitize_ident(function_name));
    let (bytes, openmp_enabled) = match artifact {
        CompiledArtifact::InMemory {
            bytes,
            openmp_enabled,
        } => (bytes, openmp_enabled),
        CompiledArtifact::CachedPath {
            path,
            openmp_enabled,
        } => {
            let bytes = read_regular_file_bounded(&path, None).map_err(|e| {
                format!(
                    "Failed to read cached shared library `{}`: {e}",
                    path.display()
                )
            })?;
            (bytes, openmp_enabled)
        }
    };
    let op_profile_meta = if target_cfg.profile_ops {
        crate::codegen::profiler::collect_module_profiled_ops(module)
    } else {
        Vec::new()
    };
    match CompiledNativeLib::load(
        &bytes,
        &sym,
        openmp_enabled,
        crate::codegen::ARTIFACT_SESSION_ABI_VERSION,
        arena_f32_len,
        op_profile_meta.clone(),
    ) {
        Ok(lib) => Ok((lib, openmp_enabled)),
        Err(first_err) => {
            if let Some(origin) = cache_origin {
                let cache = DiskArtifactCache::new(&origin.cache_root);
                let cached_path = cache.artifact_path(&origin.key, "so");
                let _ = cache.evict(&origin.key, "so");
                eprintln!(
                    "warning: failed to load cached shared library `{}` ({first_err}); \
                     evicting entry and recompiling once from source",
                    cached_path.display()
                );
                let fresh = crate::codegen::targets::recompile_shared_lib_cached(
                    module, target_cfg, cache_dir, no_cache,
                )
                .map_err(|e| e.to_string())?;
                let (fresh_bytes, fresh_omp) = match fresh {
                    CompiledArtifact::InMemory {
                        bytes,
                        openmp_enabled,
                    } => (bytes, openmp_enabled),
                    CompiledArtifact::CachedPath {
                        path,
                        openmp_enabled,
                    } => {
                        let bytes = read_regular_file_bounded(&path, None).map_err(|e| {
                            format!(
                                "Failed to read recompiled shared library `{}`: {e}",
                                path.display()
                            )
                        })?;
                        (bytes, openmp_enabled)
                    }
                };
                Ok((
                    CompiledNativeLib::load(
                        &fresh_bytes,
                        &sym,
                        fresh_omp,
                        crate::codegen::ARTIFACT_SESSION_ABI_VERSION,
                        arena_f32_len,
                        op_profile_meta,
                    )?,
                    fresh_omp,
                ))
            } else {
                Err(first_err)
            }
        }
    }
}

fn artifact_spec_from_session(spec: SessionTensorSpec) -> ArtifactTensorSpec {
    ArtifactTensorSpec {
        name: spec.name,
        shape: spec.shape,
        dtype: spec.dtype,
        dtype_code: spec.dtype_code,
        num_elements: spec.num_elements,
        byte_len: spec.byte_len,
    }
}

fn session_spec_from_artifact(spec: ArtifactTensorSpec) -> SessionTensorSpec {
    let dims = spec.shape.iter().copied().map(Dim::Static).collect();
    SessionTensorSpec {
        name: spec.name,
        shape: spec.shape,
        dims,
        dtype: spec.dtype,
        dtype_code: spec.dtype_code,
        num_elements: spec.num_elements,
        byte_len: spec.byte_len,
    }
}

fn validate_compiled_specs_dtypes(
    inputs: &[SessionTensorSpec],
    outputs: &[SessionTensorSpec],
) -> Result<(), String> {
    for (idx, spec) in inputs.iter().enumerate() {
        let dtype = CastForgeDType::from_raw(spec.dtype_code)?;
        if !dtype.is_supported_in_session() {
            return Err(format!(
                "Unsupported dtype `{}` for compiled session input {idx} (`{}`)",
                spec.dtype, spec.name
            ));
        }
    }
    for (idx, spec) in outputs.iter().enumerate() {
        let dtype = CastForgeDType::from_raw(spec.dtype_code)?;
        if !dtype.is_supported_in_session() {
            return Err(format!(
                "Unsupported dtype `{}` for compiled session output {idx} (`{}`)",
                spec.dtype, spec.name
            ));
        }
    }
    if outputs.is_empty() {
        return Err(
            "Compiled execution mode requires at least 1 function output, got 0".to_string(),
        );
    }
    Ok(())
}

fn validate_compiled_specs(
    inputs: &[SessionTensorSpec],
    outputs: &[SessionTensorSpec],
) -> Result<(), String> {
    for (idx, spec) in inputs.iter().enumerate() {
        if spec.shape.iter().any(|&d| d < 0) {
            return Err(format!(
                "Compiled execution mode requires static shapes; input {idx} (`{}`) \
                 has dynamic shape {:?}",
                spec.name, spec.shape
            ));
        }
    }
    for (idx, spec) in outputs.iter().enumerate() {
        if spec.shape.iter().any(|&d| d < 0) {
            return Err(format!(
                "Compiled execution mode requires static shapes; output {idx} (`{}`) \
                 has dynamic shape {:?}",
                spec.name, spec.shape
            ));
        }
    }
    validate_compiled_specs_dtypes(inputs, outputs)
}

fn validate_interpreter_specs_dtypes(
    inputs: &[SessionTensorSpec],
    outputs: &[SessionTensorSpec],
    allow_lossy_narrowing: bool,
) -> Result<(), String> {
    if allow_lossy_narrowing {
        return Ok(());
    }
    for (idx, spec) in inputs.iter().enumerate() {
        let dtype = CastForgeDType::from_raw(spec.dtype_code)?;
        if dtype == CastForgeDType::F64 {
            return Err(format!(
                "Interpreter input {idx} (`{}`) has dtype `f64`, which cannot be evaluated \
                 without precision loss in f32 interpreter mode (f32 has 24-bit significand \
                 precision). {LOSSY_NARROWING_REMEDIATION}",
                spec.name
            ));
        }
    }
    for (idx, spec) in outputs.iter().enumerate() {
        let dtype = CastForgeDType::from_raw(spec.dtype_code)?;
        if dtype == CastForgeDType::F64 {
            return Err(format!(
                "Interpreter output {idx} (`{}`) has dtype `f64`, which cannot be evaluated \
                 without precision loss in f32 interpreter mode (f32 has 24-bit significand \
                 precision). {LOSSY_NARROWING_REMEDIATION}",
                spec.name
            ));
        }
    }
    Ok(())
}

fn validate_wgpu_specs_dtypes(
    inputs: &[SessionTensorSpec],
    outputs: &[SessionTensorSpec],
    allow_lossy_narrowing: bool,
) -> Result<(), String> {
    for (idx, spec) in inputs.iter().enumerate() {
        let dtype = CastForgeDType::from_raw(spec.dtype_code)?;
        if !dtype.is_supported_in_session() {
            return Err(format!(
                "Unsupported dtype `{}` for wgpu session input {idx} (`{}`)",
                spec.dtype, spec.name
            ));
        }
        if dtype == CastForgeDType::F64 && !allow_lossy_narrowing {
            return Err(format!(
                "Wgpu input {idx} (`{}`) has dtype `f64`, which requires lossy narrowing to \
                 WGSL `f32` storage (f32 has 24-bit significand precision). \
                 {LOSSY_NARROWING_REMEDIATION}",
                spec.name
            ));
        }
    }
    for (idx, spec) in outputs.iter().enumerate() {
        let dtype = CastForgeDType::from_raw(spec.dtype_code)?;
        if !dtype.is_supported_in_session() {
            return Err(format!(
                "Unsupported dtype `{}` for wgpu session output {idx} (`{}`)",
                spec.dtype, spec.name
            ));
        }
        if dtype == CastForgeDType::F64 && !allow_lossy_narrowing {
            return Err(format!(
                "Wgpu output {idx} (`{}`) has dtype `f64`, which requires lossy narrowing \
                 through WGSL `f32` storage (f32 has 24-bit significand precision). \
                 {LOSSY_NARROWING_REMEDIATION}",
                spec.name
            ));
        }
    }
    if outputs.is_empty() {
        return Err("Wgpu execution mode requires at least 1 function output, got 0".to_string());
    }
    Ok(())
}

fn validate_wgpu_specs(
    inputs: &[SessionTensorSpec],
    outputs: &[SessionTensorSpec],
    allow_lossy_narrowing: bool,
) -> Result<(), String> {
    for (idx, spec) in inputs.iter().enumerate() {
        if spec.shape.iter().any(|&d| d < 0) {
            return Err(format!(
                "Wgpu execution mode requires static shapes; input {idx} (`{}`) \
                 has dynamic shape {:?}",
                spec.name, spec.shape
            ));
        }
    }
    for (idx, spec) in outputs.iter().enumerate() {
        if spec.shape.iter().any(|&d| d < 0) {
            return Err(format!(
                "Wgpu execution mode requires static shapes; output {idx} (`{}`) \
                 has dynamic shape {:?}",
                spec.name, spec.shape
            ));
        }
    }
    validate_wgpu_specs_dtypes(inputs, outputs, allow_lossy_narrowing)
}

/// Creates a reusable inference session by parsing `input_mlir`, optionally loading `.safetensors`
/// weights (`weights_path`), optionally applying `pipeline_spec`, and optionally compiling a
/// native shared library when `config_json` requests `"execution_mode": "compiled"`.
///
/// # Safety
///
/// - `input_mlir` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `func_name`, `pipeline_spec`, `weights_path`, and `config_json` may be null or valid UTF-8
///   C strings.
/// - `out_session` must be a valid non-null pointer to `*mut CastForgeSession`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_session_create(
    input_mlir: *const c_char,
    func_name: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    config_json: *const c_char,
    out_session: *mut *mut CastForgeSession,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_session);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_session_create",
        &[out_session.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe {
            session_create_inner(
                input_mlir,
                func_name,
                pipeline_spec,
                weights_path,
                config_json,
                out_session,
            )
        },
    )
}

/// Creates a reusable inference session directly from a model file or directory (`mlir`,
/// `mlirbc`, `onnx`, `onnx-json`, `gguf`, `safetensors`, or `hf_config`), optionally loading
/// extra `.safetensors` weights (`weights_path`), optionally applying `pipeline_spec`, and
/// optionally compiling a native shared library when `config_json` requests
/// `"execution_mode": "compiled"`.
///
/// # Safety
///
/// - `input_path` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `format`, `func_name`, `pipeline_spec`, `weights_path`, and `config_json` may be null or
///   valid UTF-8 C strings.
/// - `out_session` must be a valid non-null pointer to `*mut CastForgeSession`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_session_create_from_file(
    input_path: *const c_char,
    format: *const c_char,
    func_name: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    config_json: *const c_char,
    out_session: *mut *mut CastForgeSession,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_session);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_session_create_from_file",
        &[out_session.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe {
            session_create_from_file_inner(
                input_path,
                format,
                func_name,
                pipeline_spec,
                weights_path,
                config_json,
                out_session,
            )
        },
    )
}

/// Creates a reusable inference session directly from an in-memory serialized model byte buffer,
/// auto-detecting the format when `format` is null or empty (`ML\xefR` bytecode, `GGUF`,
/// SafeTensors, UTF-8 MLIR text, ONNX-JSON / HF config JSON, or binary ONNX protobuf).
///
/// # Safety
///
/// - `data` must be a valid non-null pointer to at least `data_len` readable bytes
///   (`data_len > 0`).
/// - `format`, `func_name`, `pipeline_spec`, `weights_path`, and `config_json` may be null or
///   valid UTF-8 C strings.
/// - `out_session` must be a valid non-null pointer to `*mut CastForgeSession`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_session_create_from_bytes(
    data: *const u8,
    data_len: usize,
    format: *const c_char,
    func_name: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    config_json: *const c_char,
    out_session: *mut *mut CastForgeSession,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_session);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_session_create_from_bytes",
        &[out_session.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe {
            session_create_from_bytes_inner(
                data,
                data_len,
                format,
                func_name,
                pipeline_spec,
                weights_path,
                config_json,
                out_session,
            )
        },
    )
}

/// Creates a compiled inference session directly from a precompiled native shared library
/// (`lib_path`) and its companion JSON metadata sidecar (`metadata_path`, or
/// `<lib_path>.castforge.json` when null or empty), without parsing MLIR or invoking a compiler.
///
/// # Safety
///
/// - `lib_path` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `metadata_path` may be null or a valid UTF-8 C string.
/// - `out_session` must be a valid non-null pointer to `*mut CastForgeSession`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_session_create_from_lib(
    lib_path: *const c_char,
    metadata_path: *const c_char,
    out_session: *mut *mut CastForgeSession,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_session);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_session_create_from_lib",
        &[out_session.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe {
            session_create_from_lib_inner(
                "castforge_session_create_from_lib",
                lib_path,
                metadata_path,
                std::ptr::null(),
                out_session,
            )
        },
    )
}

/// Creates a compiled inference session directly from a precompiled native shared library
/// (`lib_path`), its companion JSON metadata sidecar (`metadata_path`, or
/// `<lib_path>.castforge.json` when null or empty), and an optional JSON runtime configuration
/// (`config_json`, e.g. `{"intra_op_num_threads": 4}`), without parsing MLIR or invoking a
/// compiler.
///
/// # Safety
///
/// - `lib_path` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `metadata_path` and `config_json` may be null or valid UTF-8 C strings.
/// - `out_session` must be a valid non-null pointer to `*mut CastForgeSession`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_session_create_from_lib_with_config(
    lib_path: *const c_char,
    metadata_path: *const c_char,
    config_json: *const c_char,
    out_session: *mut *mut CastForgeSession,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_session);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_session_create_from_lib_with_config",
        &[out_session.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe {
            session_create_from_lib_inner(
                "castforge_session_create_from_lib_with_config",
                lib_path,
                metadata_path,
                config_json,
                out_session,
            )
        },
    )
}

/// Destroys a [`CastForgeSession`] created by [`castforge_session_create`] or
/// [`castforge_session_create_from_lib`], freeing cached IR, weights, and any loaded native
/// shared library and temporary files. Safe to call with null.
///
/// # Safety
///
/// `session` must be either null or a pointer previously returned by [`castforge_session_create`]
/// that has not yet been destroyed.
pub unsafe extern "C" fn castforge_session_destroy(session: *mut CastForgeSession) {
    if !session.is_null() {
        unsafe {
            drop(Box::from_raw(session));
        }
    }
}

/// Ends session profiling, writes collected Chrome Trace Event Format JSON to a timestamped
/// file using the session's `profile_file_prefix`, disables further profiling on `session`, and
/// writes the output file path to `*out_profile_path`.
///
/// # Safety
///
/// - `session` must be a valid non-null pointer to a live [`CastForgeSession`].
/// - `out_profile_path` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_session_end_profiling(
    session: *const CastForgeSession,
    out_profile_path: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_profile_path);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_session_end_profiling",
        &[out_profile_path.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe { session_end_profiling_inner(session, out_profile_path) },
    )
}

/// Serializes metadata for `session` (function name, execution mode, input/output tensor specs)
/// as JSON into `*out_metadata_json`.
///
/// # Safety
///
/// - `session` must be a valid non-null pointer to a live [`CastForgeSession`].
/// - `out_metadata_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_session_metadata(
    session: *const CastForgeSession,
    out_metadata_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_metadata_json);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_session_metadata",
        &[out_metadata_json.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe { session_metadata_inner(session, out_metadata_json) },
    )
}

/// Executes `session` with `num_inputs` contiguous [`CastForgeTensor`] descriptors and writes an
/// owned array of `*out_num_outputs` output [`CastForgeTensor`] descriptors to `*out_outputs`.
///
/// # Safety
///
/// - `session` must be a valid non-null pointer to a live [`CastForgeSession`].
/// - If `num_inputs > 0`, `inputs` must point to `num_inputs` valid [`CastForgeTensor`] structs
///   whose `data` and `shape` buffers remain readable for the duration of this call.
/// - `out_outputs` and `out_num_outputs` must be valid non-null pointers.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_session_run(
    session: *const CastForgeSession,
    inputs: *const CastForgeTensor,
    num_inputs: usize,
    out_outputs: *mut *mut CastForgeTensor,
    out_num_outputs: *mut usize,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_outputs);
        if !out_num_outputs.is_null() {
            *out_num_outputs = 0;
        }
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_session_run",
        &[
            out_outputs.cast::<()>(),
            out_num_outputs.cast::<()>(),
            out_error.cast::<()>(),
        ],
        out_error,
        || unsafe { session_run_inner(session, inputs, num_inputs, out_outputs, out_num_outputs) },
    )
}

/// Executes a prepared [`CastForgeSession`] on contiguous binary [`CastForgeTensor`] inputs and
/// writes outputs directly into caller-owned [`CastForgeTensor`] buffers.
///
/// # Safety
///
/// - `session` must be a valid non-null pointer to a live [`CastForgeSession`].
/// - If `num_inputs > 0`, `inputs` must point to `num_inputs` valid [`CastForgeTensor`] structs
///   whose `data` and `shape` buffers remain readable for the duration of this call.
/// - If `num_outputs > 0`, `outputs` must point to `num_outputs` valid [`CastForgeTensor`] structs
///   whose `shape` buffers remain readable and whose non-empty `data` buffers are writable and
///   mutually non-overlapping for the duration of this call.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
pub unsafe extern "C" fn castforge_session_run_into(
    session: *const CastForgeSession,
    inputs: *const CastForgeTensor,
    num_inputs: usize,
    outputs: *mut CastForgeTensor,
    num_outputs: usize,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_session_run_into",
        &[out_error.cast::<()>()],
        out_error,
        || unsafe {
            session_run_into_inner(session, inputs, num_inputs, outputs, num_outputs, out_error)
        },
    )
}

/// Enumerates live host `wgpu` compute adapters and writes a JSON object (`{"devices": [...]}`)
/// containing canonical URIs, backend names, device types, and compute limits into
/// `*out_devices_json`.
///
/// # Safety
///
/// - `out_devices_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_list_devices(
    out_devices_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_devices_json);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_list_devices",
        &[out_devices_json.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe { list_devices_inner(out_devices_json) },
    )
}

unsafe fn list_devices_inner(out_devices_json: *mut *mut c_char) -> Result<(), FfiError> {
    if out_devices_json.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_list_devices",
        ));
    }
    let devices = crate::codegen::list_wgpu_devices()
        .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Device))?;
    let payload = serde_json::json!({ "devices": devices });
    let json = serde_json::to_string(&payload).map_err(|e| FfiError::runtime(e.to_string()))?;
    unsafe { write_c_string(out_devices_json, &json) };
    Ok(())
}

fn is_compiled_provider_available() -> bool {
    cfg!(unix) && crate::codegen::disk_cache::try_compiler_version_fingerprint("cc").is_some()
}

fn is_wgpu_provider_available() -> bool {
    #[cfg(feature = "gpu-wgpu")]
    {
        crate::codegen::list_wgpu_devices().is_ok_and(|devices| !devices.is_empty())
    }
    #[cfg(not(feature = "gpu-wgpu"))]
    {
        false
    }
}

fn available_providers_list() -> Vec<&'static str> {
    let mut providers = Vec::with_capacity(3);
    if is_wgpu_provider_available() {
        providers.push(ExecutionMode::Wgpu.as_str());
    }
    if is_compiled_provider_available() {
        providers.push(ExecutionMode::Compiled.as_str());
    }
    providers.push(ExecutionMode::Interpreter.as_str());
    providers
}

/// Enumerates available execution providers on this host and writes a JSON array of provider
/// names (e.g. `["wgpu","compiled","interpreter"]`) into `*out_providers_json`.
///
/// `"wgpu"` is included only when built with `--features gpu-wgpu` and a live adapter exists;
/// `"compiled"` is included when native compilation is ready; `"interpreter"` is always included.
/// Never fails with a missing-feature error when `gpu-wgpu` is disabled.
///
/// # Safety
///
/// - `out_providers_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_available_providers(
    out_providers_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_providers_json);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_available_providers",
        &[out_providers_json.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe { available_providers_inner(out_providers_json) },
    )
}

unsafe fn available_providers_inner(out_providers_json: *mut *mut c_char) -> Result<(), FfiError> {
    if out_providers_json.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_available_providers",
        ));
    }
    let providers = available_providers_list();
    let json = serde_json::to_string(&providers).map_err(|e| FfiError::runtime(e.to_string()))?;
    unsafe { write_c_string(out_providers_json, &json) };
    Ok(())
}

/// Frees an owned [`CastForgeTensor`] array and its inner `data` and `shape` buffers returned by
/// [`castforge_session_run`]. Safe to call with null or `num_tensors == 0`.
///
/// # Safety
///
/// `tensors` must be either null or a pointer previously returned by [`castforge_session_run`]
/// with the exact matching `num_tensors`, and must not have been freed already.
pub unsafe extern "C" fn castforge_free_tensors(tensors: *mut CastForgeTensor, num_tensors: usize) {
    if tensors.is_null() || num_tensors == 0 {
        return;
    }
    let slice_ptr = std::ptr::slice_from_raw_parts_mut(tensors, num_tensors);
    let boxed = unsafe { Box::from_raw(slice_ptr) };
    for tensor in &boxed {
        if !tensor.data.is_null() && tensor.byte_len > 0 {
            let data_ptr = std::ptr::slice_from_raw_parts_mut(tensor.data, tensor.byte_len);
            unsafe {
                drop(Box::from_raw(data_ptr));
            }
        }
        if !tensor.shape.is_null() && tensor.rank > 0 {
            let shape_ptr = std::ptr::slice_from_raw_parts_mut(tensor.shape, tensor.rank);
            unsafe {
                drop(Box::from_raw(shape_ptr));
            }
        }
    }
    drop(boxed);
}

enum PreparedProviderBackend {
    Interpreter,
    CompiledStatic {
        compiled_lib: CompiledNativeLib,
        openmp_enabled: bool,
        intra_op_num_threads: Option<usize>,
    },
    CompiledDynamic {
        openmp_enabled: bool,
        intra_op_num_threads: Option<usize>,
    },
    WgpuStatic {
        wgpu_executor: Box<crate::codegen::WgpuExecutor>,
    },
    WgpuDynamic {
        device_uri: String,
        adapter_name: String,
    },
}

fn resolve_dynamic_wgpu_adapter_metadata(
    devices: &[crate::codegen::WgpuDeviceInfo],
    wgpu_device: &crate::codegen::WgpuDeviceOptions,
) -> Result<(String, String), FfiError> {
    let selected = crate::codegen::select_adapter_from_list(devices, wgpu_device)
        .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Device))?;
    let device_uri = selected.uri.clone();
    let adapter_name = format!("{} ({})", selected.name, selected.backend);
    Ok((device_uri, adapter_name))
}

fn try_prepare_provider(
    provider: &ProviderSpec,
    module: &Module,
    function_name: &str,
    inputs: &[SessionTensorSpec],
    outputs: &[SessionTensorSpec],
    is_dynamic: bool,
) -> Result<PreparedProviderBackend, FfiError> {
    match provider.mode {
        ExecutionMode::Compiled => {
            if is_dynamic {
                validate_compiled_specs_dtypes(inputs, outputs).map_err(FfiError::unsupported)?;
                if !is_compiled_provider_available() {
                    return Err(FfiError::unsupported(
                        "Compiled execution provider is unavailable: host C compiler `cc` not \
                         found or unsupported platform",
                    ));
                }
                let omp = provider.target_cfg.uses_openmp_parallel();
                let threads = if omp {
                    provider.target_cfg.intra_op_num_threads
                } else {
                    Some(1)
                };
                Ok(PreparedProviderBackend::CompiledDynamic {
                    openmp_enabled: omp,
                    intra_op_num_threads: threads,
                })
            } else {
                validate_compiled_specs(inputs, outputs).map_err(FfiError::unsupported)?;
                let (loaded, effective_openmp) = compile_and_load_native_lib(
                    module,
                    function_name,
                    &provider.target_cfg,
                    provider.cache_dir.as_deref(),
                    provider.no_cache,
                )
                .map_err(FfiError::compile)?;
                let effective_threads = if effective_openmp {
                    provider.target_cfg.intra_op_num_threads
                } else {
                    Some(1)
                };
                Ok(PreparedProviderBackend::CompiledStatic {
                    compiled_lib: loaded,
                    openmp_enabled: effective_openmp,
                    intra_op_num_threads: effective_threads,
                })
            }
        }
        ExecutionMode::Wgpu => {
            if is_dynamic {
                validate_wgpu_specs_dtypes(inputs, outputs, provider.allow_lossy_narrowing)
                    .map_err(FfiError::unsupported)?;
                let devices = crate::codegen::list_wgpu_devices()
                    .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Device))?;
                let (device_uri, adapter_name) =
                    resolve_dynamic_wgpu_adapter_metadata(&devices, &provider.wgpu_device)?;
                Ok(PreparedProviderBackend::WgpuDynamic {
                    device_uri,
                    adapter_name,
                })
            } else {
                validate_wgpu_specs(inputs, outputs, provider.allow_lossy_narrowing)
                    .map_err(FfiError::unsupported)?;
                let exec = crate::codegen::WgpuExecutor::compile_with_device(
                    module,
                    &provider.target_cfg,
                    Some(function_name),
                    &provider.wgpu_device,
                )
                .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Device))?;
                validate_wgpu_storage_compatibility(
                    inputs,
                    outputs,
                    exec.plan(),
                    provider.allow_lossy_narrowing,
                )
                .map_err(FfiError::unsupported)?;
                Ok(PreparedProviderBackend::WgpuStatic {
                    wgpu_executor: Box::new(exec),
                })
            }
        }
        ExecutionMode::Interpreter => {
            validate_interpreter_specs_dtypes(inputs, outputs, provider.allow_lossy_narrowing)
                .map_err(FfiError::unsupported)?;
            Ok(PreparedProviderBackend::Interpreter)
        }
    }
}

unsafe fn build_session_from_module(
    mut module: Module,
    fn_opt: Option<&str>,
    parsed_cfg: ParsedSessionConfig,
    out_session: *mut *mut CastForgeSession,
) -> Result<(), FfiError> {
    let ParsedSessionConfig {
        mode,
        providers,
        target_cfg,
        cache_dir,
        no_cache,
        wgpu_device,
        free_dim_overrides,
        shape_cache_size,
        allow_lossy_narrowing,
        enable_profiling,
        profile_file_prefix,
        profile_max_spans,
    } = parsed_cfg;
    let providers = providers.unwrap_or_else(|| {
        vec![ProviderSpec {
            mode,
            target_cfg,
            cache_dir,
            no_cache,
            wgpu_device,
            shape_cache_size,
            allow_lossy_narrowing,
            raw_options: serde_json::Map::new(),
        }]
    });

    if !free_dim_overrides.is_empty() {
        apply_shape_overrides(&mut module, &free_dim_overrides)
            .map_err(FfiError::invalid_argument)?;
    }

    let (fn_id, function_name) = resolve_target_func(&module, fn_opt)?;
    let (inputs, outputs) =
        extract_function_specs(&module, fn_id).map_err(FfiError::invalid_model)?;

    for (idx, spec) in inputs.iter().enumerate() {
        let dtype = CastForgeDType::from_raw(spec.dtype_code).map_err(FfiError::invalid_model)?;
        if !dtype.is_supported_in_session() {
            return Err(FfiError::unsupported(format!(
                "Unsupported dtype `{}` for session input {idx} (`{}`): \
                 FP8, I4/U4, and quantized tensors are not supported by CastForgeSession",
                spec.dtype, spec.name
            )));
        }
    }
    for (idx, spec) in outputs.iter().enumerate() {
        let dtype = CastForgeDType::from_raw(spec.dtype_code).map_err(FfiError::invalid_model)?;
        if !dtype.is_supported_in_session() {
            return Err(FfiError::unsupported(format!(
                "Unsupported dtype `{}` for session output {idx} (`{}`): \
                 FP8, I4/U4, and quantized tensors are not supported by CastForgeSession",
                spec.dtype, spec.name
            )));
        }
    }

    let is_dynamic = has_dynamic_dims(&inputs, &outputs);
    let mut errors: Vec<(&'static str, FfiError)> = Vec::new();
    let mut selected: Option<(ProviderSpec, PreparedProviderBackend)> = None;

    for provider in providers {
        match try_prepare_provider(
            &provider,
            &module,
            &function_name,
            &inputs,
            &outputs,
            is_dynamic,
        ) {
            Ok(backend) => {
                selected = Some((provider, backend));
                break;
            }
            Err(err) => {
                errors.push((provider.mode.as_str(), err));
            }
        }
    }

    let Some((chosen, backend)) = selected else {
        if errors.len() == 1
            && let Some((_, err)) = errors.pop()
        {
            return Err(err);
        }
        let summary = errors
            .into_iter()
            .map(|(name, err)| format!("[{name}]: {}", err.message))
            .collect::<Vec<_>>()
            .join("; ");
        return Err(FfiError::runtime(format!(
            "All requested execution providers failed: {summary}"
        )));
    };

    let provider_fallbacks: Vec<ProviderFallbackRecord> = errors
        .into_iter()
        .map(|(provider, err)| ProviderFallbackRecord {
            provider: provider.to_string(),
            status: err.status.name().to_string(),
            status_code: err.status.as_i32(),
            error: err.message,
        })
        .collect();

    let execution_mode = chosen.mode;
    let allow_lossy_narrowing = chosen.allow_lossy_narrowing;
    let active_provider_options = chosen.raw_options;
    let mut compiled_lib = None;
    let mut wgpu_executor = None;
    let mut dynamic_wgpu_device_uri = None;
    let mut dynamic_wgpu_adapter_name = None;
    let mut shape_jit = None;
    let mut interpreter_state = None;
    let openmp_enabled;
    let intra_op_num_threads;

    match backend {
        PreparedProviderBackend::Interpreter => {
            openmp_enabled = false;
            intra_op_num_threads = Some(1);
            interpreter_state = Some((module, fn_id));
        }
        PreparedProviderBackend::CompiledStatic {
            compiled_lib: lib,
            openmp_enabled: omp,
            intra_op_num_threads: threads,
        } => {
            openmp_enabled = omp;
            intra_op_num_threads = threads;
            compiled_lib = Some(lib);
        }
        PreparedProviderBackend::CompiledDynamic {
            openmp_enabled: omp,
            intra_op_num_threads: threads,
        } => {
            openmp_enabled = omp;
            intra_op_num_threads = threads;
            shape_jit = Some(ShapeJitState::new(
                module,
                fn_id,
                chosen.target_cfg,
                chosen.cache_dir,
                chosen.no_cache,
                chosen.wgpu_device,
                free_dim_overrides,
                chosen.shape_cache_size,
            ));
        }
        PreparedProviderBackend::WgpuStatic {
            wgpu_executor: exec,
        } => {
            openmp_enabled = false;
            intra_op_num_threads = None;
            wgpu_executor = Some(*exec);
        }
        PreparedProviderBackend::WgpuDynamic {
            device_uri,
            adapter_name,
        } => {
            openmp_enabled = false;
            intra_op_num_threads = None;
            dynamic_wgpu_device_uri = Some(device_uri);
            dynamic_wgpu_adapter_name = Some(adapter_name);
            shape_jit = Some(ShapeJitState::new(
                module,
                fn_id,
                chosen.target_cfg,
                chosen.cache_dir,
                chosen.no_cache,
                chosen.wgpu_device,
                free_dim_overrides,
                chosen.shape_cache_size,
            ));
        }
    }

    let profiling =
        enable_profiling.then(|| SessionProfilerState::new(profile_file_prefix, profile_max_spans));

    let session = Box::new(CastForgeSession {
        interpreter_state,
        function_name,
        execution_mode,
        active_provider_options,
        provider_fallbacks,
        allow_lossy_narrowing,
        openmp_enabled,
        intra_op_num_threads,
        inputs,
        outputs,
        compiled_lib,
        wgpu_executor,
        dynamic_wgpu_device_uri,
        dynamic_wgpu_adapter_name,
        shape_jit,
        profiling,
    });
    unsafe {
        *out_session = Box::into_raw(session);
    }
    Ok(())
}

struct RawSessionOptions {
    format: *const c_char,
    func_name: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    config_json: *const c_char,
}

/// Parses optional FFI C-string session arguments, decodes `config_json`, invokes `load_module`,
/// finalizes weights with [`WeightLoadMode::EagerSingleFile`], and builds the resulting
/// [`CastForgeSession`].
///
/// # Safety
///
/// - Each pointer in `opts` (`format`, `func_name`, `pipeline_spec`, `weights_path`,
///   `config_json`) must be either null or a valid NUL-terminated C string readable for the
///   duration of this call.
/// - `out_session` must be a valid non-null writable pointer to `*mut CastForgeSession`.
unsafe fn create_session_with_loader<F>(
    opts: &RawSessionOptions,
    out_session: *mut *mut CastForgeSession,
    load_module: F,
) -> Result<(), FfiError>
where
    F: FnOnce(Option<&str>) -> Result<Module, FfiError>,
{
    let fmt_opt = unsafe { read_optional_c_str(opts.format, "format") }?
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let fn_opt = unsafe { read_optional_c_str(opts.func_name, "func_name") }?
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let spec = unsafe { read_optional_c_str(opts.pipeline_spec, "pipeline_spec") }?
        .unwrap_or("")
        .trim();
    let weights = unsafe { read_optional_c_str(opts.weights_path, "weights_path") }?
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let cfg_str = unsafe { read_optional_c_str(opts.config_json, "config_json") }?
        .unwrap_or("")
        .trim();

    let parsed_cfg = parse_session_config(cfg_str).map_err(FfiError::invalid_argument)?;
    let module = load_module(fmt_opt)?;
    let mut module = finalize_loaded_module(module, weights, "", WeightLoadMode::EagerSingleFile)?;
    if !parsed_cfg.free_dim_overrides.is_empty() {
        apply_shape_overrides(&mut module, &parsed_cfg.free_dim_overrides)
            .map_err(FfiError::invalid_argument)?;
    }
    if !spec.is_empty() {
        let mut pm = build_pass_manager(spec)?;
        pm.run(&mut module)
            .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Compile))?;
    }
    unsafe { build_session_from_module(module, fn_opt, parsed_cfg, out_session) }
}

unsafe fn session_create_inner(
    input_mlir: *const c_char,
    func_name: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    config_json: *const c_char,
    out_session: *mut *mut CastForgeSession,
) -> Result<(), FfiError> {
    if input_mlir.is_null() || out_session.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_session_create",
        ));
    }
    let src = unsafe { read_required_c_str(input_mlir, "input_mlir") }?;
    let opts = RawSessionOptions {
        format: std::ptr::null(),
        func_name,
        pipeline_spec,
        weights_path,
        config_json,
    };
    unsafe {
        create_session_with_loader(&opts, out_session, |_fmt| {
            parse_mlir(src).map_err(FfiError::from)
        })
    }
}

unsafe fn session_create_from_file_inner(
    input_path: *const c_char,
    format: *const c_char,
    func_name: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    config_json: *const c_char,
    out_session: *mut *mut CastForgeSession,
) -> Result<(), FfiError> {
    if input_path.is_null() || out_session.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_session_create_from_file",
        ));
    }
    let path_str = unsafe { read_required_c_str(input_path, "input_path") }?.trim();
    if path_str.is_empty() {
        return Err(FfiError::invalid_argument("input_path must not be empty"));
    }
    let opts = RawSessionOptions {
        format,
        func_name,
        pipeline_spec,
        weights_path,
        config_json,
    };
    unsafe {
        create_session_with_loader(&opts, out_session, |fmt_opt| {
            load_module_from_file(Path::new(path_str), fmt_opt)
        })
    }
}

#[expect(clippy::too_many_arguments)]
unsafe fn session_create_from_bytes_inner(
    data: *const u8,
    data_len: usize,
    format: *const c_char,
    func_name: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    config_json: *const c_char,
    out_session: *mut *mut CastForgeSession,
) -> Result<(), FfiError> {
    if data.is_null() || out_session.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_session_create_from_bytes",
        ));
    }
    if data_len == 0 {
        return Err(FfiError::invalid_argument(
            "Empty byte buffer passed to castforge_session_create_from_bytes",
        ));
    }
    if data_len > isize::MAX as usize {
        return Err(FfiError::invalid_argument(
            "Invalid byte buffer length passed to castforge_session_create_from_bytes",
        ));
    }
    let bytes = unsafe { std::slice::from_raw_parts(data, data_len) };
    let opts = RawSessionOptions {
        format,
        func_name,
        pipeline_spec,
        weights_path,
        config_json,
    };
    unsafe {
        create_session_with_loader(&opts, out_session, |fmt_opt| {
            load_module_from_bytes(bytes, fmt_opt)
        })
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct PrecompiledSessionConfigJson {
    intra_op_num_threads: Option<usize>,
    enable_profiling: Option<bool>,
    profile_file_prefix: Option<String>,
    profile_max_spans: Option<usize>,
}

fn parse_precompiled_session_config(
    config_json: Option<&str>,
) -> Result<(Option<usize>, bool, String, usize), FfiError> {
    let Some(raw) = config_json.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((
            None,
            false,
            DEFAULT_PROFILE_FILE_PREFIX.to_string(),
            DEFAULT_PROFILE_MAX_SPANS,
        ));
    };
    let parsed = serde_json::from_str::<PrecompiledSessionConfigJson>(raw)
        .map_err(|e| FfiError::invalid_argument(format!("Invalid config_json: {e}")))?;
    let enable_profiling = parsed.enable_profiling.unwrap_or(false);
    let prefix = match parsed.profile_file_prefix {
        Some(raw_prefix) => validate_profile_file_prefix(&raw_prefix, enable_profiling)
            .map_err(FfiError::invalid_argument)?,
        None => DEFAULT_PROFILE_FILE_PREFIX.to_string(),
    };
    let profile_max_spans = match parsed.profile_max_spans {
        None => DEFAULT_PROFILE_MAX_SPANS,
        Some(0) => {
            return Err(FfiError::invalid_argument(
                "Invalid `profile_max_spans` in config_json: expected integer >= 1, got 0",
            ));
        }
        Some(n) => n,
    };
    Ok((
        parsed.intra_op_num_threads,
        enable_profiling,
        prefix,
        profile_max_spans,
    ))
}

unsafe fn session_create_from_lib_inner(
    api_name: &str,
    lib_path: *const c_char,
    metadata_path: *const c_char,
    config_json: *const c_char,
    out_session: *mut *mut CastForgeSession,
) -> Result<(), FfiError> {
    if lib_path.is_null() || out_session.is_null() {
        return Err(FfiError::invalid_argument(format!(
            "Null pointer passed to {api_name}"
        )));
    }
    let lib_str = unsafe { read_required_c_str(lib_path, "lib_path") }?.trim();
    if lib_str.is_empty() {
        return Err(FfiError::invalid_argument(format!(
            "Empty `lib_path` passed to {api_name}"
        )));
    }
    let meta_opt = unsafe { read_optional_c_str(metadata_path, "metadata_path") }?
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(Path::new);
    let cfg_str = unsafe { read_optional_c_str(config_json, "config_json") }?;
    let (intra_op_num_threads, enable_profiling, profile_file_prefix, profile_max_spans) =
        parse_precompiled_session_config(cfg_str)?;
    let session = CastForgeSession::from_precompiled_lib_with_profiling_ffi(
        Path::new(lib_str),
        meta_opt,
        intra_op_num_threads,
        enable_profiling,
        profile_file_prefix,
        profile_max_spans,
    )?;
    unsafe {
        *out_session = Box::into_raw(Box::new(session));
    }
    Ok(())
}

unsafe fn session_end_profiling_inner(
    session: *const CastForgeSession,
    out_profile_path: *mut *mut c_char,
) -> Result<(), FfiError> {
    if session.is_null() || out_profile_path.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_session_end_profiling",
        ));
    }
    let sess = unsafe { &*session };
    let path = sess.end_profiling_ffi()?;
    unsafe { write_c_string(out_profile_path, &path) };
    Ok(())
}

unsafe fn session_metadata_inner(
    session: *const CastForgeSession,
    out_metadata_json: *mut *mut c_char,
) -> Result<(), FfiError> {
    if session.is_null() || out_metadata_json.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_session_metadata",
        ));
    }
    let sess = unsafe { &*session };
    let active_provider = sess.execution_mode.as_str().to_string();
    let mut provider_options = IndexMap::with_capacity(1);
    provider_options.insert(
        active_provider.clone(),
        serde_json::Value::Object(sess.active_provider_options.clone()),
    );
    let meta = SessionMetadata {
        function: sess.function_name.clone(),
        execution_mode: active_provider.clone(),
        providers: vec![active_provider],
        provider_options,
        provider_fallbacks: sess.provider_fallbacks.clone(),
        openmp_enabled: sess.openmp_enabled,
        intra_op_num_threads: sess.intra_op_num_threads,
        inputs: sess.inputs.clone(),
        outputs: sess.outputs.clone(),
        device_uri: sess
            .wgpu_executor
            .as_ref()
            .map(|e| e.device_uri().to_string())
            .or_else(|| sess.dynamic_wgpu_device_uri.clone()),
        adapter_name: sess
            .wgpu_executor
            .as_ref()
            .map(|e| e.adapter_name().to_string())
            .or_else(|| sess.dynamic_wgpu_adapter_name.clone()),
    };
    let json = serde_json::to_string(&meta).map_err(|e| FfiError::runtime(e.to_string()))?;
    unsafe { write_c_string(out_metadata_json, &json) };
    Ok(())
}

fn classify_tensor_conv_err(msg: String) -> FfiError {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("unsupported") || lower.contains("lossy") {
        FfiError::unsupported(msg)
    } else {
        FfiError::invalid_argument(msg)
    }
}

unsafe fn session_run_inner(
    session: *const CastForgeSession,
    inputs: *const CastForgeTensor,
    num_inputs: usize,
    out_outputs: *mut *mut CastForgeTensor,
    out_num_outputs: *mut usize,
) -> Result<(), FfiError> {
    if session.is_null() || out_outputs.is_null() || out_num_outputs.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_session_run",
        ));
    }
    if num_inputs > 0 && inputs.is_null() {
        return Err(FfiError::invalid_argument(
            "Null inputs pointer with non-zero num_inputs",
        ));
    }
    let sess = unsafe { &*session };
    if num_inputs != sess.inputs.len() {
        return Err(FfiError::invalid_argument(format!(
            "Expected {} input tensor(s) for `@{}` but got {}",
            sess.inputs.len(),
            sess.function_name,
            num_inputs
        )));
    }

    let input_slice: &[CastForgeTensor] = if num_inputs == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(inputs, num_inputs) }
    };

    let mut validated_inputs: Vec<(&[u8], &[i64], CastForgeDType)> = Vec::with_capacity(num_inputs);
    for (idx, (tensor, spec)) in input_slice.iter().zip(sess.inputs.iter()).enumerate() {
        let (bytes, actual_shape, dtype) = unsafe {
            validate_input_tensor(idx, tensor, spec).map_err(FfiError::invalid_argument)?
        };
        validated_inputs.push((bytes, actual_shape, dtype));
    }

    let sym_bindings =
        bind_symbolic_input_dims(validated_inputs.iter().map(|(_, s, _)| *s), &sess.inputs)
            .map_err(FfiError::invalid_argument)?;

    let owned_outputs: Vec<CastForgeTensor> = match sess.execution_mode {
        ExecutionMode::Interpreter => {
            let f32_outputs = sess.eval_interpreter_f32(
                validated_inputs
                    .iter()
                    .map(|(bytes, _, dtype)| (*bytes, *dtype)),
            )?;
            let mut staged_outputs = Vec::with_capacity(f32_outputs.len());
            for (idx, (vals, spec)) in f32_outputs.iter().zip(sess.outputs.iter()).enumerate() {
                let dtype =
                    CastForgeDType::from_raw(spec.dtype_code).map_err(FfiError::invalid_model)?;
                let resolved_shape = resolve_output_shape(spec, vals.len(), &sym_bindings)
                    .map_err(FfiError::runtime)?;
                let raw_bytes =
                    f32_slice_to_bytes(vals, dtype, sess.allow_lossy_narrowing, idx, &spec.name)
                        .map_err(classify_tensor_conv_err)?;
                staged_outputs.push((raw_bytes, resolved_shape, dtype));
            }
            staged_outputs
                .into_iter()
                .map(|(raw_bytes, resolved_shape, dtype)| {
                    build_owned_tensor(raw_bytes, &resolved_shape, dtype)
                })
                .collect()
        }
        ExecutionMode::Compiled => {
            let input_shapes: Vec<&[i64]> = validated_inputs.iter().map(|(_, s, _)| *s).collect();
            let target = sess.resolve_compiled_target(&input_shapes, &sym_bindings)?;
            let raws =
                sess.invoke_compiled_maybe_profiled(target.lib(), target.outputs(), || {
                    invoke_compiled_raw_with_lib(
                        target.lib(),
                        target.outputs(),
                        &validated_inputs,
                        sess.effective_runtime_num_threads_i32(),
                    )
                })?;
            raws.into_iter()
                .zip(target.outputs().iter())
                .map(|((dtype, bytes), spec)| build_owned_tensor(bytes, &spec.shape, dtype))
                .collect()
        }
        ExecutionMode::Wgpu => {
            let input_shapes: Vec<&[i64]> = validated_inputs.iter().map(|(_, s, _)| *s).collect();
            let target = sess.resolve_wgpu_target(&input_shapes, &sym_bindings)?;
            invoke_wgpu_with_executor(
                target.executor(),
                &sess.inputs,
                target.outputs(),
                &validated_inputs,
                sess.allow_lossy_narrowing,
                sess.profiling.as_ref(),
            )
            .map_err(FfiError::device)?
        }
    };

    let out_count = owned_outputs.len();
    let out_arr_ptr = if out_count == 0 {
        std::ptr::null_mut()
    } else {
        Box::into_raw(owned_outputs.into_boxed_slice()).cast::<CastForgeTensor>()
    };
    unsafe {
        *out_outputs = out_arr_ptr;
        *out_num_outputs = out_count;
    }
    Ok(())
}

const FAST_STACK_TENSOR_CAP: usize = 16;

fn ptr_byte_range(data: *const u8, byte_len: usize) -> Option<(usize, usize)> {
    if byte_len == 0 {
        None
    } else {
        let start = data.addr();
        Some((start, start.saturating_add(byte_len)))
    }
}

fn bind_symbolic_input_dims<'a, 'b>(
    input_shapes: impl IntoIterator<Item = &'b [i64]>,
    specs: &'a [SessionTensorSpec],
) -> Result<HashMap<&'a str, i64>, String> {
    let mut sym_bindings: HashMap<&'a str, i64> = HashMap::new();
    for (idx, (actual_shape, spec)) in input_shapes.into_iter().zip(specs.iter()).enumerate() {
        for (dim_idx, (dim, &actual)) in spec.dims.iter().zip(actual_shape.iter()).enumerate() {
            if let Dim::Symbolic(sym) = dim {
                if let Some(&prev) = sym_bindings.get(sym.as_str()) {
                    if prev != actual {
                        return Err(format!(
                            "Input {idx} (`{}`) symbolic dimension `{sym}` at axis {dim_idx} \
                             mismatch: previously bound to {prev}, got {actual}",
                            spec.name
                        ));
                    }
                } else {
                    sym_bindings.insert(sym.as_str(), actual);
                }
            }
        }
    }
    Ok(sym_bindings)
}

#[derive(Clone, Copy)]
struct RawInputTensor<'a> {
    data: *const u8,
    byte_len: usize,
    shape: &'a [i64],
    dtype: CastForgeDType,
}

impl<'a> RawInputTensor<'a> {
    fn byte_range(&self) -> Option<(usize, usize)> {
        ptr_byte_range(self.data, self.byte_len)
    }

    unsafe fn as_bytes(&self) -> &[u8] {
        unsafe { (*self).into_bytes() }
    }

    unsafe fn into_bytes(self) -> &'a [u8] {
        if self.byte_len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.data, self.byte_len) }
        }
    }
}

#[derive(Clone, Copy)]
struct RawOutputTensor<'a> {
    data: *mut u8,
    byte_len: usize,
    shape: &'a [i64],
    dtype: CastForgeDType,
}

impl RawOutputTensor<'_> {
    fn byte_range(&self) -> Option<(usize, usize)> {
        ptr_byte_range(self.data.cast_const(), self.byte_len)
    }

    unsafe fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.byte_len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.data, self.byte_len) }
        }
    }
}

struct ValidatedRawTensor<'a> {
    data: *mut u8,
    byte_len: usize,
    shape: &'a [i64],
    dtype: CastForgeDType,
}

unsafe fn validate_tensor_raw<'a>(
    role: &str,
    idx: usize,
    tensor: &'a CastForgeTensor,
    spec: &SessionTensorSpec,
    sym_bindings: Option<&HashMap<&str, i64>>,
) -> Result<ValidatedRawTensor<'a>, String> {
    let dtype = CastForgeDType::from_raw(tensor.dtype)?;
    let expected_dtype = CastForgeDType::from_raw(spec.dtype_code)?;
    if dtype != expected_dtype {
        return Err(format!(
            "{role} {idx} (`{}`) dtype mismatch: expected `{}` ({}), got `{}` ({})",
            spec.name,
            expected_dtype.as_str(),
            spec.dtype_code,
            dtype.as_str(),
            tensor.dtype
        ));
    }
    if tensor.rank != spec.shape.len() {
        return Err(format!(
            "{role} {idx} (`{}`) rank mismatch: expected rank {} (shape {:?}), got rank {}",
            spec.name,
            spec.shape.len(),
            spec.shape,
            tensor.rank
        ));
    }
    let actual_shape: &'a [i64] = if tensor.rank == 0 {
        &[]
    } else if tensor.shape.is_null() {
        return Err(format!(
            "{role} {idx} (`{}`) has null shape pointer with rank {}",
            spec.name, tensor.rank
        ));
    } else {
        unsafe { std::slice::from_raw_parts(tensor.shape, tensor.rank) }
    };

    let mut actual_elems: usize = 1;
    for (dim_idx, (&got, dim)) in actual_shape.iter().zip(spec.dims.iter()).enumerate() {
        if got < 0 {
            return Err(format!(
                "{role} {idx} (`{}`) has negative dimension {got} at axis {dim_idx}",
                spec.name
            ));
        }
        match dim {
            Dim::Static(expected) if got != *expected => {
                return Err(format!(
                    "{role} {idx} (`{}`) shape mismatch: expected {:?}, got {:?}",
                    spec.name, spec.shape, actual_shape
                ));
            }
            Dim::Symbolic(sym) => {
                if let Some(bindings) = sym_bindings
                    && let Some(&bound) = bindings.get(sym.as_str())
                    && got != bound
                {
                    return Err(format!(
                        "{role} {idx} (`{}`) symbolic dimension `{sym}` at axis {dim_idx} \
                         mismatch: expected {bound}, got {got}",
                        spec.name
                    ));
                }
            }
            Dim::Static(_) | Dim::Dynamic => {}
        }
        let d = usize::try_from(got)
            .map_err(|_| format!("{role} {idx} dimension {got} overflows usize"))?;
        actual_elems = actual_elems
            .checked_mul(d)
            .ok_or_else(|| format!("{role} {idx} (`{}`) element count overflow", spec.name))?;
    }

    let expected_bytes = actual_elems
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| format!("{role} {idx} (`{}`) byte length overflow", spec.name))?;
    if tensor.byte_len != expected_bytes {
        return Err(format!(
            "{role} {idx} (`{}`) byte length mismatch: expected {expected_bytes} bytes, got {}",
            spec.name, tensor.byte_len
        ));
    }
    if tensor.byte_len > isize::MAX as usize {
        return Err(format!(
            "{role} {idx} (`{}`) byte length {} exceeds platform limit",
            spec.name, tensor.byte_len
        ));
    }
    if tensor.byte_len > 0 && tensor.data.is_null() {
        return Err(format!(
            "{role} {idx} (`{}`) has null data pointer with byte_len {}",
            spec.name, tensor.byte_len
        ));
    }
    Ok(ValidatedRawTensor {
        data: tensor.data,
        byte_len: tensor.byte_len,
        shape: actual_shape,
        dtype,
    })
}

unsafe fn validate_input_tensor_raw<'a>(
    idx: usize,
    tensor: &'a CastForgeTensor,
    spec: &SessionTensorSpec,
) -> Result<RawInputTensor<'a>, String> {
    let raw = unsafe { validate_tensor_raw("Input", idx, tensor, spec, None)? };
    Ok(RawInputTensor {
        data: raw.data.cast_const(),
        byte_len: raw.byte_len,
        shape: raw.shape,
        dtype: raw.dtype,
    })
}

unsafe fn validate_output_tensor_raw<'a>(
    idx: usize,
    tensor: &'a CastForgeTensor,
    spec: &SessionTensorSpec,
    sym_bindings: &HashMap<&str, i64>,
) -> Result<RawOutputTensor<'a>, String> {
    let raw = unsafe { validate_tensor_raw("Output", idx, tensor, spec, Some(sym_bindings))? };
    Ok(RawOutputTensor {
        data: raw.data,
        byte_len: raw.byte_len,
        shape: raw.shape,
        dtype: raw.dtype,
    })
}

fn check_disjoint_outputs(
    outputs: &[RawOutputTensor<'_>],
    specs: &[SessionTensorSpec],
) -> Result<(), String> {
    if outputs.len() <= 1 {
        return Ok(());
    }
    if outputs.len() <= SORTED_OVERLAP_THRESHOLD {
        for i in 0..outputs.len() {
            let Some(ri) = outputs[i].byte_range() else {
                continue;
            };
            for j in (i + 1)..outputs.len() {
                let Some(rj) = outputs[j].byte_range() else {
                    continue;
                };
                if byte_ranges_overlap(ri, rj) {
                    return Err(format!(
                        "Output {i} (`{}`) and output {j} (`{}`) buffers overlap in memory",
                        specs[i].name, specs[j].name
                    ));
                }
            }
        }
        return Ok(());
    }

    let mut ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(outputs.len());
    for (idx, out) in outputs.iter().enumerate() {
        if let Some((start, end)) = out.byte_range() {
            ranges.push((start, end, idx));
        }
    }
    ranges.sort_unstable_by_key(|&(start, _, idx)| (start, idx));
    let mut prev: Option<(usize, usize)> = None;
    for &(start, end, idx) in &ranges {
        if let Some((prev_end, prev_idx)) = prev
            && start < prev_end
        {
            let (first, second) = if prev_idx < idx {
                (prev_idx, idx)
            } else {
                (idx, prev_idx)
            };
            return Err(format!(
                "Output {first} (`{}`) and output {second} (`{}`) buffers overlap in memory",
                specs[first].name, specs[second].name
            ));
        }
        prev = Some((end, idx));
    }
    Ok(())
}

fn validate_outputs_against_concrete_specs(
    outputs: &[RawOutputTensor<'_>],
    specs: &[SessionTensorSpec],
) -> Result<(), String> {
    if outputs.len() != specs.len() {
        return Err(format!(
            "Output count mismatch: expected {}, got {}",
            specs.len(),
            outputs.len()
        ));
    }
    for (idx, (out, spec)) in outputs.iter().zip(specs.iter()).enumerate() {
        if out.shape != spec.shape.as_slice() {
            return Err(format!(
                "Output {idx} (`{}`) shape mismatch: expected {:?}, got {:?}",
                spec.name, spec.shape, out.shape
            ));
        }
        if out.byte_len != spec.byte_len {
            return Err(format!(
                "Output {idx} (`{}`) byte length mismatch: expected {} bytes, got {}",
                spec.name, spec.byte_len, out.byte_len
            ));
        }
    }
    Ok(())
}

fn copy_staged_words_to_output(words: &[u64], out: &mut RawOutputTensor<'_>) {
    let elem_size = out.dtype.byte_size();
    let dst = unsafe { out.as_bytes_mut() };
    let mut offset = 0usize;
    let total = dst.len();
    for &word in words {
        if offset >= total {
            break;
        }
        let raw = word.to_ne_bytes();
        let take = (total - offset).min(8);
        dst[offset..offset + take].copy_from_slice(&raw[..take]);
        offset += take;
    }
    if !cfg!(target_endian = "little") && elem_size > 1 {
        for chunk in dst.chunks_exact_mut(elem_size) {
            chunk.reverse();
        }
    }
}

fn check_out_error_disjoint_from_outputs(
    out_error: *mut *mut c_char,
    outputs: *mut CastForgeTensor,
    num_outputs: usize,
    raw_outputs: &[RawOutputTensor<'_>],
    specs: &[SessionTensorSpec],
) -> Result<(), String> {
    if out_error.is_null() {
        return Ok(());
    }
    let err_start = out_error.addr();
    let Some(err_end) = err_start.checked_add(size_of::<*mut c_char>()) else {
        return Err("out_error pointer range overflow".to_string());
    };
    let err_range = (err_start, err_end);
    if num_outputs > 0 && !outputs.is_null() {
        let desc_start = outputs.addr();
        let desc_bytes = num_outputs
            .checked_mul(size_of::<CastForgeTensor>())
            .ok_or_else(|| "outputs descriptor array byte length overflow".to_string())?;
        let Some(desc_end) = desc_start.checked_add(desc_bytes) else {
            return Err("outputs descriptor array pointer range overflow".to_string());
        };
        if byte_ranges_overlap(err_range, (desc_start, desc_end)) {
            return Err("out_error pointer overlaps the outputs descriptor array".to_string());
        }
    }
    for (idx, out) in raw_outputs.iter().enumerate() {
        if let Some(out_range) = out.byte_range()
            && byte_ranges_overlap(err_range, out_range)
        {
            return Err(format!(
                "out_error pointer overlaps output {idx} (`{}`) buffer in memory",
                specs[idx].name
            ));
        }
    }
    Ok(())
}

fn invoke_compiled_into_with_lib(
    lib: &CompiledNativeLib,
    out_specs: &[SessionTensorSpec],
    inputs: &[RawInputTensor<'_>],
    outputs: &mut [RawOutputTensor<'_>],
    intra_op_num_threads: i32,
) -> Result<(), String> {
    if out_specs.is_empty() {
        return Err("Compiled session has no output specification".to_string());
    }
    validate_outputs_against_concrete_specs(outputs, out_specs)?;
    for (idx, spec) in out_specs.iter().enumerate() {
        let out_dtype = CastForgeDType::from_raw(spec.dtype_code)?;
        if !out_dtype.is_supported_in_session() {
            return Err(format!(
                "Unsupported dtype `{}` for compiled session output #{idx} (`{}`)",
                spec.dtype, spec.name
            ));
        }
    }

    let num_inputs = inputs.len();
    let num_outputs = outputs.len();
    let mut staged_inputs: Vec<(usize, Vec<u64>)> = Vec::new();
    let mut staged_outputs: Vec<(usize, Vec<u64>)> = Vec::new();

    if num_inputs <= FAST_STACK_TENSOR_CAP && num_outputs <= FAST_STACK_TENSOR_CAP {
        let dummy_ins = [0u64; FAST_STACK_TENSOR_CAP];
        let mut input_ptrs = [std::ptr::null::<c_void>(); FAST_STACK_TENSOR_CAP];
        let mut direct_in_ranges = [(0usize, 0usize); FAST_STACK_TENSOR_CAP];
        let mut direct_in_count = 0usize;

        for (idx, input) in inputs.iter().enumerate() {
            let Some(in_range) = input.byte_range() else {
                input_ptrs[idx] = std::ptr::from_ref(&dummy_ins[idx]).cast::<c_void>();
                continue;
            };
            // SAFETY: No `&mut [u8]` output slices exist yet.
            let bytes = unsafe { input.as_bytes() };
            let overlaps_output = outputs
                .iter()
                .filter_map(RawOutputTensor::byte_range)
                .any(|out_range| byte_ranges_overlap(in_range, out_range));
            let overlaps_direct_in = direct_in_ranges[..direct_in_count]
                .iter()
                .any(|&prev| byte_ranges_overlap(prev, in_range));
            if !overlaps_output && !overlaps_direct_in && input_can_use_direct(bytes, input.dtype) {
                input_ptrs[idx] = input.data.cast::<c_void>();
                direct_in_ranges[direct_in_count] = in_range;
                direct_in_count += 1;
            } else {
                staged_inputs.push((idx, stage_native_input_bytes(bytes, input.dtype)?));
            }
        }
        for (idx, words) in &staged_inputs {
            input_ptrs[*idx] = words.as_ptr().cast::<c_void>();
        }

        let mut dummy_outs = [0u64; FAST_STACK_TENSOR_CAP];
        let mut output_ptrs = [std::ptr::null_mut::<c_void>(); FAST_STACK_TENSOR_CAP];
        stage_native_output_pointers(
            outputs,
            &mut dummy_outs[..num_outputs],
            &mut output_ptrs[..num_outputs],
            &mut staged_outputs,
        );

        // SAFETY: All `input_ptrs`, `output_ptrs`, and any checked-out `pooled_arena` are aligned,
        // non-overlapping, and sized to match the validated compiled kernel signature.
        let mut pooled_arena = lib.checkout_arena();
        unsafe {
            lib.invoke(
                &input_ptrs[..num_inputs],
                &output_ptrs[..num_outputs],
                intra_op_num_threads,
                pooled_arena.as_mut().map(PooledArenaGuard::as_mut_slice),
            )?;
        }
    } else {
        let dummy_ins = vec![0u64; num_inputs];
        let mut input_ptrs = vec![std::ptr::null::<c_void>(); num_inputs];
        let mut direct_in_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(num_inputs);
        let mut stage_flags = vec![false; num_inputs];

        for (idx, input) in inputs.iter().enumerate() {
            let Some(in_range) = input.byte_range() else {
                continue;
            };
            // SAFETY: No `&mut [u8]` output slices exist yet.
            let bytes = unsafe { input.as_bytes() };
            let overlaps_output = outputs
                .iter()
                .filter_map(RawOutputTensor::byte_range)
                .any(|out_range| byte_ranges_overlap(in_range, out_range));
            if !overlaps_output && input_can_use_direct(bytes, input.dtype) {
                direct_in_ranges.push((in_range.0, in_range.1, idx));
            } else {
                stage_flags[idx] = true;
            }
        }
        mark_sorted_overlapping_indices(&mut direct_in_ranges, &mut stage_flags);

        for (idx, input) in inputs.iter().enumerate() {
            if input.byte_len == 0 {
                input_ptrs[idx] = std::ptr::from_ref(&dummy_ins[idx]).cast::<c_void>();
            } else if stage_flags[idx] {
                let bytes = unsafe { input.as_bytes() };
                staged_inputs.push((idx, stage_native_input_bytes(bytes, input.dtype)?));
            } else {
                input_ptrs[idx] = input.data.cast::<c_void>();
            }
        }
        for (idx, words) in &staged_inputs {
            input_ptrs[*idx] = words.as_ptr().cast::<c_void>();
        }

        let mut dummy_outs = vec![0u64; num_outputs];
        let mut output_ptrs = vec![std::ptr::null_mut::<c_void>(); num_outputs];
        stage_native_output_pointers(
            outputs,
            &mut dummy_outs,
            &mut output_ptrs,
            &mut staged_outputs,
        );

        // SAFETY: All `input_ptrs`, `output_ptrs`, and any checked-out `pooled_arena` are aligned,
        // non-overlapping, and sized to match the validated compiled kernel signature.
        let mut pooled_arena = lib.checkout_arena();
        unsafe {
            lib.invoke(
                &input_ptrs,
                &output_ptrs,
                intra_op_num_threads,
                pooled_arena.as_mut().map(PooledArenaGuard::as_mut_slice),
            )?;
        }
    }

    for (idx, words) in &staged_outputs {
        copy_staged_words_to_output(words, &mut outputs[*idx]);
    }
    Ok(())
}

fn stage_native_output_pointers(
    outputs: &[RawOutputTensor<'_>],
    dummy_outs: &mut [u64],
    output_ptrs: &mut [*mut c_void],
    staged_outputs: &mut Vec<(usize, Vec<u64>)>,
) {
    debug_assert_eq!(outputs.len(), dummy_outs.len());
    debug_assert_eq!(outputs.len(), output_ptrs.len());
    for (idx, out) in outputs.iter().enumerate() {
        if out.byte_len == 0 {
            output_ptrs[idx] = std::ptr::from_mut(&mut dummy_outs[idx]).cast::<c_void>();
        } else if (cfg!(target_endian = "little") || out.dtype.byte_size() == 1)
            && out.data.addr().is_multiple_of(out.dtype.c_alignment())
        {
            output_ptrs[idx] = out.data.cast::<c_void>();
        } else {
            staged_outputs.push((idx, vec![0u64; out.byte_len.div_ceil(8)]));
        }
    }
    for (idx, words) in staged_outputs {
        output_ptrs[*idx] = words.as_mut_ptr().cast::<c_void>();
    }
}

fn invoke_wgpu_into_with_executor(
    executor: &crate::codegen::WgpuExecutor,
    in_specs: &[SessionTensorSpec],
    out_specs: &[SessionTensorSpec],
    inputs: &[RawInputTensor<'_>],
    outputs: &mut [RawOutputTensor<'_>],
    allow_lossy_narrowing: bool,
    profiling: Option<&SessionProfilerState>,
) -> Result<(), String> {
    let plan = executor.plan();
    // SAFETY: No `&mut [u8]` output slices exist yet; any input overlapping `outputs` is copied
    // into owned storage inside `prepare_wgpu_inputs`.
    let marshaled_inputs = prepare_wgpu_inputs(
        plan,
        in_specs,
        out_specs,
        inputs.iter().map(|raw_in| {
            (
                unsafe { raw_in.as_bytes() },
                raw_in.dtype,
                raw_in.byte_range(),
            )
        }),
        Some(outputs),
        allow_lossy_narrowing,
    )?;

    let raw_input_slices: Vec<&[u8]> = marshaled_inputs.iter().map(Cow::as_ref).collect();
    let mut written = 0usize;
    let mut on_output = |idx: usize, raw_bytes: &[u8], storage_type: WgslStorageType| {
        let out_spec = out_specs.get(idx).ok_or_else(|| {
            anyhow::anyhow!(
                "Wgpu executor returned output index {idx} out of bounds for {} output(s)",
                out_specs.len()
            )
        })?;
        let raw_out = outputs.get_mut(idx).ok_or_else(|| {
            anyhow::anyhow!("Wgpu executor output index {idx} out of bounds for caller outputs")
        })?;
        // SAFETY: Distinct outputs were validated non-overlapping and any input aliasing an
        // output was copied into owned storage above.
        let out_dtype = raw_out.dtype;
        let dst = unsafe { raw_out.as_bytes_mut() };
        unmarshal_wgsl_bytes_into_host(
            raw_bytes,
            dst,
            out_dtype,
            storage_type,
            idx,
            &out_spec.name,
        )
        .map_err(anyhow::Error::msg)?;
        written += 1;
        Ok(())
    };
    if let Some(prof) = profiling.filter(|p| p.is_active()) {
        let run_start = Instant::now();
        let records = executor
            .execute_raw_bytes_profiled_with(&raw_input_slices, &mut on_output)
            .map_err(|e| e.to_string())?;
        let spans = trace_spans_from_records(&records, "wgpu");
        prof.record_spans_at(run_start, spans);
    } else {
        executor
            .execute_raw_bytes_with(&raw_input_slices, &mut on_output)
            .map_err(|e| e.to_string())?;
    }
    if written != out_specs.len() {
        return Err(format!(
            "Wgpu executor returned {written} output(s), expected {}",
            out_specs.len()
        ));
    }
    Ok(())
}

unsafe fn session_run_into_inner(
    session: *const CastForgeSession,
    inputs: *const CastForgeTensor,
    num_inputs: usize,
    outputs: *mut CastForgeTensor,
    num_outputs: usize,
    out_error: *mut *mut c_char,
) -> Result<(), FfiError> {
    if session.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_session_run_into",
        ));
    }
    if num_inputs > 0 && inputs.is_null() {
        return Err(FfiError::invalid_argument(
            "Null inputs pointer with non-zero num_inputs",
        ));
    }
    if num_outputs > 0 && outputs.is_null() {
        return Err(FfiError::invalid_argument(
            "Null outputs pointer with non-zero num_outputs",
        ));
    }
    let sess = unsafe { &*session };
    if num_inputs != sess.inputs.len() {
        return Err(FfiError::invalid_argument(format!(
            "Expected {} input tensor(s) for `@{}` but got {}",
            sess.inputs.len(),
            sess.function_name,
            num_inputs
        )));
    }
    if num_outputs != sess.outputs.len() {
        return Err(FfiError::invalid_argument(format!(
            "Expected {} output tensor(s) for `@{}` but got {}",
            sess.outputs.len(),
            sess.function_name,
            num_outputs
        )));
    }

    let input_slice: &[CastForgeTensor] = if num_inputs == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(inputs, num_inputs) }
    };
    let output_slice: &[CastForgeTensor] = if num_outputs == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(outputs, num_outputs) }
    };

    // Fast zero-allocation path for static compiled sessions with small tensor counts.
    if sess.execution_mode == ExecutionMode::Compiled
        && !sess.is_profiling_active()
        && let Some(lib) = sess.compiled_lib.as_ref()
        && num_inputs <= FAST_STACK_TENSOR_CAP
        && num_outputs <= FAST_STACK_TENSOR_CAP
    {
        let empty_sym: HashMap<&str, i64> = HashMap::new();
        let mut raw_inputs = [RawInputTensor {
            data: std::ptr::null(),
            byte_len: 0,
            shape: &[],
            dtype: CastForgeDType::F32,
        }; FAST_STACK_TENSOR_CAP];
        for (idx, (tensor, spec)) in input_slice.iter().zip(sess.inputs.iter()).enumerate() {
            raw_inputs[idx] = unsafe {
                validate_input_tensor_raw(idx, tensor, spec).map_err(FfiError::invalid_argument)?
            };
        }
        let mut raw_outputs = [RawOutputTensor {
            data: std::ptr::null_mut(),
            byte_len: 0,
            shape: &[],
            dtype: CastForgeDType::F32,
        }; FAST_STACK_TENSOR_CAP];
        for (idx, (tensor, spec)) in output_slice.iter().zip(sess.outputs.iter()).enumerate() {
            raw_outputs[idx] = unsafe {
                validate_output_tensor_raw(idx, tensor, spec, &empty_sym)
                    .map_err(FfiError::invalid_argument)?
            };
        }
        check_disjoint_outputs(&raw_outputs[..num_outputs], &sess.outputs)
            .map_err(FfiError::invalid_argument)?;
        check_out_error_disjoint_from_outputs(
            out_error,
            outputs,
            num_outputs,
            &raw_outputs[..num_outputs],
            &sess.outputs,
        )
        .map_err(FfiError::invalid_argument)?;
        return invoke_compiled_into_with_lib(
            lib,
            &sess.outputs,
            &raw_inputs[..num_inputs],
            &mut raw_outputs[..num_outputs],
            sess.effective_runtime_num_threads_i32(),
        )
        .map_err(FfiError::runtime);
    }

    let mut raw_inputs: Vec<RawInputTensor<'_>> = Vec::with_capacity(num_inputs);
    for (idx, (tensor, spec)) in input_slice.iter().zip(sess.inputs.iter()).enumerate() {
        raw_inputs.push(unsafe {
            validate_input_tensor_raw(idx, tensor, spec).map_err(FfiError::invalid_argument)?
        });
    }

    let sym_bindings = bind_symbolic_input_dims(raw_inputs.iter().map(|i| i.shape), &sess.inputs)
        .map_err(FfiError::invalid_argument)?;

    let mut raw_outputs: Vec<RawOutputTensor<'_>> = Vec::with_capacity(num_outputs);
    for (idx, (tensor, spec)) in output_slice.iter().zip(sess.outputs.iter()).enumerate() {
        raw_outputs.push(unsafe {
            validate_output_tensor_raw(idx, tensor, spec, &sym_bindings)
                .map_err(FfiError::invalid_argument)?
        });
    }
    check_disjoint_outputs(&raw_outputs, &sess.outputs).map_err(FfiError::invalid_argument)?;
    check_out_error_disjoint_from_outputs(
        out_error,
        outputs,
        num_outputs,
        &raw_outputs,
        &sess.outputs,
    )
    .map_err(FfiError::invalid_argument)?;

    match sess.execution_mode {
        ExecutionMode::Interpreter => {
            // SAFETY: No `&mut [u8]` output slices exist yet; borrowed input slices do not
            // outlive `eval_interpreter_f32`.
            let f32_outputs = sess.eval_interpreter_f32(
                raw_inputs
                    .iter()
                    .map(|raw_in| (unsafe { raw_in.as_bytes() }, raw_in.dtype)),
            )?;
            for (idx, ((vals, spec), raw_out)) in f32_outputs
                .iter()
                .zip(sess.outputs.iter())
                .zip(raw_outputs.iter())
                .enumerate()
            {
                let resolved_shape = resolve_output_shape(spec, vals.len(), &sym_bindings)
                    .map_err(FfiError::runtime)?;
                if raw_out.shape != resolved_shape.as_slice() {
                    return Err(FfiError::invalid_argument(format!(
                        "Output {idx} (`{}`) shape mismatch: expected {:?}, got {:?}",
                        spec.name, resolved_shape, raw_out.shape
                    )));
                }
                let expected_bytes = vals
                    .len()
                    .checked_mul(raw_out.dtype.byte_size())
                    .ok_or_else(|| {
                        FfiError::invalid_argument(format!(
                            "Output {idx} (`{}`) byte length overflow",
                            spec.name
                        ))
                    })?;
                if raw_out.byte_len != expected_bytes {
                    return Err(FfiError::invalid_argument(format!(
                        "Output {idx} (`{}`) byte length mismatch: expected {expected_bytes} \
                         bytes, got {}",
                        spec.name, raw_out.byte_len
                    )));
                }
                validate_f32_slice_for_dtype(
                    vals,
                    raw_out.dtype,
                    sess.allow_lossy_narrowing,
                    idx,
                    &spec.name,
                )
                .map_err(classify_tensor_conv_err)?;
            }
            for (idx, ((vals, spec), raw_out)) in f32_outputs
                .iter()
                .zip(sess.outputs.iter())
                .zip(raw_outputs.iter_mut())
                .enumerate()
            {
                // SAFETY: Distinct outputs were validated non-overlapping and no input borrows
                // remain alive.
                let out_dtype = raw_out.dtype;
                let dst = unsafe { raw_out.as_bytes_mut() };
                f32_slice_to_bytes_into(
                    vals,
                    dst,
                    out_dtype,
                    sess.allow_lossy_narrowing,
                    idx,
                    &spec.name,
                )
                .map_err(classify_tensor_conv_err)?;
            }
            Ok(())
        }
        ExecutionMode::Compiled => {
            let input_shapes: Vec<&[i64]> = raw_inputs.iter().map(|i| i.shape).collect();
            let target = sess.resolve_compiled_target(&input_shapes, &sym_bindings)?;
            sess.invoke_compiled_maybe_profiled(target.lib(), target.outputs(), || {
                invoke_compiled_into_with_lib(
                    target.lib(),
                    target.outputs(),
                    &raw_inputs,
                    &mut raw_outputs,
                    sess.effective_runtime_num_threads_i32(),
                )
            })
        }
        ExecutionMode::Wgpu => {
            let input_shapes: Vec<&[i64]> = raw_inputs.iter().map(|i| i.shape).collect();
            let target = sess.resolve_wgpu_target(&input_shapes, &sym_bindings)?;
            invoke_wgpu_into_with_executor(
                target.executor(),
                &sess.inputs,
                target.outputs(),
                &raw_inputs,
                &mut raw_outputs,
                sess.allow_lossy_narrowing,
                sess.profiling.as_ref(),
            )
            .map_err(FfiError::device)
        }
    }
}

fn parse_provider_name(raw: &str) -> Result<ExecutionMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "interpreter" | "eval" | "reference" => Ok(ExecutionMode::Interpreter),
        "compiled" | "native" | "jit" => Ok(ExecutionMode::Compiled),
        "wgpu" | "wgsl" => Ok(ExecutionMode::Wgpu),
        other => Err(format!(
            "Unknown execution provider `{other}` \
             (expected one of: `interpreter`, `compiled`, `wgpu`)"
        )),
    }
}

struct BaseProviderDefaults<'a> {
    target_map: &'a serde_json::Map<String, serde_json::Value>,
    target_cfg: &'a TargetConfig,
    cache_dir: &'a Option<PathBuf>,
    no_cache: bool,
    device: &'a Option<String>,
    allow_cpu_fallback: bool,
    shape_cache_size: usize,
    allow_lossy_narrowing: bool,
}

fn parse_provider_entry(
    entry: serde_json::Value,
    idx: usize,
    defaults: &BaseProviderDefaults<'_>,
) -> Result<ProviderSpec, String> {
    let (mode, mut opts_map) = match entry {
        serde_json::Value::String(s) => (parse_provider_name(&s)?, serde_json::Map::new()),
        serde_json::Value::Object(mut map) => {
            let name_val = map.remove("name").ok_or_else(|| {
                format!(
                    "Invalid `providers[{idx}]` in config_json: object entry must include a \
                     string `name` field"
                )
            })?;
            let serde_json::Value::String(name_str) = name_val else {
                return Err(format!(
                    "Invalid `providers[{idx}].name` in config_json: expected string"
                ));
            };
            let mode = parse_provider_name(&name_str)?;
            let opts_map = match map.remove("options") {
                None | Some(serde_json::Value::Null) => serde_json::Map::new(),
                Some(serde_json::Value::Object(o)) => o,
                Some(_) => {
                    return Err(format!(
                        "Invalid `providers[{idx}].options` in config_json: expected JSON object"
                    ));
                }
            };
            if let Some(extra_key) = map.keys().next() {
                return Err(format!(
                    "Unknown field `{extra_key}` in `providers[{idx}]` \
                     (expected only `name` and optional `options`)"
                ));
            }
            (mode, opts_map)
        }
        _ => {
            return Err(format!(
                "Invalid `providers[{idx}]` in config_json: expected provider name string or \
                 `{{\"name\": ..., \"options\": ...}}` object"
            ));
        }
    };

    let raw_options = opts_map.clone();
    if opts_map.is_empty() {
        return Ok(ProviderSpec {
            mode,
            target_cfg: *defaults.target_cfg,
            cache_dir: defaults.cache_dir.clone(),
            no_cache: defaults.no_cache,
            wgpu_device: crate::codegen::WgpuDeviceOptions {
                device: defaults.device.clone(),
                allow_cpu_fallback: defaults.allow_cpu_fallback,
            },
            shape_cache_size: defaults.shape_cache_size,
            allow_lossy_narrowing: defaults.allow_lossy_narrowing,
            raw_options,
        });
    }

    let cache_dir = match opts_map.remove("cache_dir") {
        None => defaults.cache_dir.clone(),
        Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        }
        Some(_) => {
            return Err(format!(
                "Invalid `cache_dir` in `providers[{idx}].options`: expected string"
            ));
        }
    };

    let no_cache = match opts_map.remove("no_cache") {
        None => defaults.no_cache,
        Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => b,
        Some(_) => {
            return Err(format!(
                "Invalid `no_cache` in `providers[{idx}].options`: expected boolean"
            ));
        }
    };
    if no_cache && cache_dir.is_some() {
        return Err(format!(
            "Invalid `providers[{idx}].options`: `no_cache` and `cache_dir` cannot both be set"
        ));
    }

    let device = match opts_map.remove("device") {
        None => defaults.device.clone(),
        Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        Some(_) => {
            return Err(format!(
                "Invalid `device` in `providers[{idx}].options`: expected string"
            ));
        }
    };

    let allow_cpu_fallback = match opts_map.remove("allow_cpu_fallback") {
        None => defaults.allow_cpu_fallback,
        Some(serde_json::Value::Null) => true,
        Some(serde_json::Value::Bool(b)) => b,
        Some(_) => {
            return Err(format!(
                "Invalid `allow_cpu_fallback` in `providers[{idx}].options`: expected boolean"
            ));
        }
    };

    let shape_cache_size = match opts_map.remove("shape_cache_size") {
        None => defaults.shape_cache_size,
        Some(serde_json::Value::Null) => DEFAULT_SHAPE_CACHE_SIZE,
        Some(v) => {
            let Some(n) = v.as_u64().and_then(|u| usize::try_from(u).ok()) else {
                return Err(format!(
                    "Invalid `shape_cache_size` in `providers[{idx}].options`: expected integer \
                     in 1..={MAX_SHAPE_CACHE_SIZE}"
                ));
            };
            if n == 0 || n > MAX_SHAPE_CACHE_SIZE {
                return Err(format!(
                    "Invalid `shape_cache_size` in `providers[{idx}].options`: expected integer \
                     in 1..={MAX_SHAPE_CACHE_SIZE}, got {n}"
                ));
            }
            n
        }
    };

    let allow_lossy_narrowing = match opts_map.remove("allow_lossy_narrowing") {
        None => defaults.allow_lossy_narrowing,
        Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => b,
        Some(_) => {
            return Err(format!(
                "Invalid `allow_lossy_narrowing` in `providers[{idx}].options`: expected boolean"
            ));
        }
    };

    let target_cfg = if opts_map.is_empty() {
        *defaults.target_cfg
    } else {
        let mut merged = defaults.target_map.clone();
        for (k, v) in opts_map {
            merged.insert(k, v);
        }
        let merged_json =
            serde_json::to_string(&serde_json::Value::Object(merged)).map_err(|e| e.to_string())?;
        resolve_target_config(&merged_json).map_err(|e| e.message)?
    };

    Ok(ProviderSpec {
        mode,
        target_cfg,
        cache_dir,
        no_cache,
        wgpu_device: crate::codegen::WgpuDeviceOptions {
            device,
            allow_cpu_fallback,
        },
        shape_cache_size,
        allow_lossy_narrowing,
        raw_options,
    })
}

fn parse_session_config(cfg_str: &str) -> Result<ParsedSessionConfig, String> {
    if cfg_str.is_empty() {
        return Ok(ParsedSessionConfig {
            mode: ExecutionMode::Interpreter,
            providers: None,
            target_cfg: TargetConfig::default(),
            cache_dir: None,
            no_cache: false,
            wgpu_device: crate::codegen::WgpuDeviceOptions::default(),
            free_dim_overrides: IndexMap::new(),
            shape_cache_size: DEFAULT_SHAPE_CACHE_SIZE,
            allow_lossy_narrowing: false,
            enable_profiling: false,
            profile_file_prefix: DEFAULT_PROFILE_FILE_PREFIX.to_string(),
            profile_max_spans: DEFAULT_PROFILE_MAX_SPANS,
        });
    }
    let mut val: serde_json::Value =
        serde_json::from_str(cfg_str).map_err(|e| format!("Invalid config_json: {e}"))?;
    let obj = val
        .as_object_mut()
        .ok_or_else(|| "Invalid config_json: expected JSON object".to_string())?;

    let raw_mode = match obj.remove("execution_mode") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "" | "interpreter" | "eval" | "reference" => Some(ExecutionMode::Interpreter),
            "compiled" | "native" | "jit" => Some(ExecutionMode::Compiled),
            "wgpu" | "wgsl" => Some(ExecutionMode::Wgpu),
            other => {
                return Err(format!(
                    "Unknown execution_mode `{other}` \
                     (expected: `interpreter`, `compiled`, or `wgpu`)"
                ));
            }
        },
        Some(_) => {
            return Err("Invalid `execution_mode` in config_json: expected string".to_string());
        }
    };

    let raw_providers = obj.remove("providers");
    if let (Some(mode), Some(prov_val)) = (raw_mode, raw_providers.as_ref())
        && !prov_val.is_null()
        && mode != ExecutionMode::Interpreter
    {
        return Err(format!(
            "Invalid session config: non-default `execution_mode` (`{}`) and `providers` \
             cannot both be set",
            mode.as_str()
        ));
    }

    let cache_dir = match obj.remove("cache_dir") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        }
        Some(_) => {
            return Err("Invalid `cache_dir` in config_json: expected string".to_string());
        }
    };

    let no_cache = match obj.remove("no_cache") {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => b,
        Some(_) => {
            return Err("Invalid `no_cache` in config_json: expected boolean".to_string());
        }
    };
    if no_cache && cache_dir.is_some() {
        return Err(
            "Invalid session config: `no_cache` and `cache_dir` cannot both be set".to_string(),
        );
    }

    let device = match obj.remove("device") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }
        Some(_) => {
            return Err("Invalid `device` in config_json: expected string".to_string());
        }
    };

    let allow_cpu_fallback = match obj.remove("allow_cpu_fallback") {
        None | Some(serde_json::Value::Null) => true,
        Some(serde_json::Value::Bool(b)) => b,
        Some(_) => {
            return Err(
                "Invalid `allow_cpu_fallback` in config_json: expected boolean".to_string(),
            );
        }
    };

    let free_dim_overrides = match obj.remove("free_dim_overrides") {
        None | Some(serde_json::Value::Null) => IndexMap::new(),
        Some(serde_json::Value::Object(map)) => {
            let mut overrides = IndexMap::with_capacity(map.len());
            for (dim_name, dim_val) in map {
                let trimmed = dim_name.trim();
                if trimmed.is_empty() {
                    return Err("Invalid `free_dim_overrides` in config_json: \
                         dimension name must not be empty"
                        .to_string());
                }
                let Some(n) = dim_val.as_i64() else {
                    return Err(format!(
                        "Invalid `free_dim_overrides` for dimension `{trimmed}`: \
                         expected positive integer (> 0)"
                    ));
                };
                if n <= 0 {
                    return Err(format!(
                        "Invalid `free_dim_overrides` for dimension `{trimmed}`: \
                         expected positive integer (> 0), got {n}"
                    ));
                }
                overrides.insert(trimmed.to_string(), n);
            }
            overrides
        }
        Some(_) => {
            return Err(
                "Invalid `free_dim_overrides` in config_json: expected JSON object \
                 mapping dimension names to positive integers"
                    .to_string(),
            );
        }
    };

    let shape_cache_size = match obj.remove("shape_cache_size") {
        None | Some(serde_json::Value::Null) => DEFAULT_SHAPE_CACHE_SIZE,
        Some(v) => {
            let Some(n) = v.as_u64().and_then(|u| usize::try_from(u).ok()) else {
                return Err(format!(
                    "Invalid `shape_cache_size` in config_json: expected integer in \
                     1..={MAX_SHAPE_CACHE_SIZE}"
                ));
            };
            if n == 0 || n > MAX_SHAPE_CACHE_SIZE {
                return Err(format!(
                    "Invalid `shape_cache_size` in config_json: expected integer in \
                     1..={MAX_SHAPE_CACHE_SIZE}, got {n}"
                ));
            }
            n
        }
    };

    let allow_lossy_narrowing = match obj.remove("allow_lossy_narrowing") {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => b,
        Some(_) => {
            return Err(
                "Invalid `allow_lossy_narrowing` in config_json: expected boolean".to_string(),
            );
        }
    };

    let enable_profiling = match obj.remove("enable_profiling") {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => b,
        Some(_) => {
            return Err("Invalid `enable_profiling` in config_json: expected boolean".to_string());
        }
    };

    let profile_file_prefix = match obj.remove("profile_file_prefix") {
        None | Some(serde_json::Value::Null) => DEFAULT_PROFILE_FILE_PREFIX.to_string(),
        Some(serde_json::Value::String(s)) => validate_profile_file_prefix(&s, enable_profiling)?,
        Some(_) => {
            return Err(
                "Invalid `profile_file_prefix` in config_json: expected string".to_string(),
            );
        }
    };

    let profile_max_spans = match obj.remove("profile_max_spans") {
        None | Some(serde_json::Value::Null) => DEFAULT_PROFILE_MAX_SPANS,
        Some(v) => {
            let Some(n) = v.as_u64().and_then(|u| usize::try_from(u).ok()) else {
                return Err(
                    "Invalid `profile_max_spans` in config_json: expected integer >= 1".to_string(),
                );
            };
            if n == 0 {
                return Err(
                    "Invalid `profile_max_spans` in config_json: expected integer >= 1, got 0"
                        .to_string(),
                );
            }
            n
        }
    };

    let explicit_profile_ops = obj.get("profile_ops").is_some_and(|v| !v.is_null());
    let target_map = obj.clone();
    let mut target_cfg = if target_map.is_empty() {
        TargetConfig::default()
    } else {
        let rem = serde_json::to_string(&val).map_err(|e| e.to_string())?;
        resolve_target_config(&rem).map_err(|e| e.message)?
    };
    if enable_profiling && !explicit_profile_ops {
        target_cfg.profile_ops = true;
    }

    let providers = match raw_providers {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Array(entries)) => {
            if entries.is_empty() {
                return Err("Invalid `providers` in config_json: must not be empty \
                     (expected one or more of: `interpreter`, `compiled`, `wgpu`)"
                    .to_string());
            }
            let defaults = BaseProviderDefaults {
                target_map: &target_map,
                target_cfg: &target_cfg,
                cache_dir: &cache_dir,
                no_cache,
                device: &device,
                allow_cpu_fallback,
                shape_cache_size,
                allow_lossy_narrowing,
            };
            let mut parsed_providers = Vec::with_capacity(entries.len());
            for (idx, entry) in entries.into_iter().enumerate() {
                parsed_providers.push(parse_provider_entry(entry, idx, &defaults)?);
            }
            Some(parsed_providers)
        }
        Some(_) => {
            return Err(
                "Invalid `providers` in config_json: expected non-empty array of provider names \
                 or `{\"name\": ..., \"options\": ...}` objects"
                    .to_string(),
            );
        }
    };

    let mode = providers
        .as_ref()
        .and_then(|list| list.first().map(|p| p.mode))
        .unwrap_or_else(|| raw_mode.unwrap_or(ExecutionMode::Interpreter));
    Ok(ParsedSessionConfig {
        mode,
        providers,
        target_cfg,
        cache_dir,
        no_cache,
        wgpu_device: crate::codegen::WgpuDeviceOptions {
            device,
            allow_cpu_fallback,
        },
        free_dim_overrides,
        shape_cache_size,
        allow_lossy_narrowing,
        enable_profiling,
        profile_file_prefix,
        profile_max_spans,
    })
}

fn extract_function_specs(
    module: &Module,
    fn_id: OpId,
) -> Result<(Vec<SessionTensorSpec>, Vec<SessionTensorSpec>), String> {
    let fn_op = &module.ops[fn_id];
    let reg_id = *fn_op
        .regions
        .first()
        .ok_or_else(|| "Target function has no body region".to_string())?;
    let blk_id = *module.regions[reg_id]
        .blocks
        .first()
        .ok_or_else(|| "Target function has no entry block".to_string())?;
    let block = &module.blocks[blk_id];

    let mut inputs = Vec::with_capacity(block.arguments.len());
    for (idx, &arg_id) in block.arguments.iter().enumerate() {
        let val = &module.values[arg_id];
        let name = val
            .ssa_name
            .clone()
            .unwrap_or_else(|| format!("input_{idx}"));
        inputs.push(spec_from_ir_type(name, &val.ty)?);
    }

    let mut outputs = Vec::new();
    for &op_id in &block.ops {
        let op = &module.ops[op_id];
        if op.is_op("func", "return") || op.is_op("stablehlo", "return") {
            for (idx, &ret_val) in op.operands.iter().enumerate() {
                let val = &module.values[ret_val];
                outputs.push(spec_from_ir_type(format!("output_{idx}"), &val.ty)?);
            }
            break;
        }
    }
    Ok((inputs, outputs))
}

fn spec_from_ir_type(name: String, ty: &Type) -> Result<SessionTensorSpec, String> {
    match ty {
        Type::Tensor(t) => {
            let dtype = CastForgeDType::from_ir(&t.dtype);
            let mut shape = Vec::with_capacity(t.shape.len());
            let mut num_elements: usize = 1;
            let mut is_static = true;
            for dim in &t.shape {
                match dim {
                    Dim::Static(n) if *n >= 0 => {
                        shape.push(*n);
                        let dim_usize = usize::try_from(*n)
                            .map_err(|_| format!("Dimension {n} overflows usize"))?;
                        num_elements = num_elements
                            .checked_mul(dim_usize)
                            .ok_or_else(|| format!("Tensor `{name}` element count overflow"))?;
                    }
                    Dim::Static(n) => {
                        return Err(format!("Tensor `{name}` has negative dimension {n}"));
                    }
                    Dim::Dynamic | Dim::Symbolic(_) => {
                        shape.push(-1);
                        is_static = false;
                    }
                }
            }
            let elem_count = if is_static { num_elements } else { 0 };
            let byte_len = elem_count
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| format!("Tensor `{name}` byte length overflow"))?;
            Ok(SessionTensorSpec {
                name,
                shape,
                dims: t.shape.clone(),
                dtype: dtype.as_str().to_string(),
                dtype_code: dtype as i32,
                num_elements: elem_count,
                byte_len,
            })
        }
        Type::Scalar(d) => {
            let dtype = CastForgeDType::from_ir(d);
            Ok(SessionTensorSpec {
                name,
                shape: Vec::new(),
                dims: Vec::new(),
                dtype: dtype.as_str().to_string(),
                dtype_code: dtype as i32,
                num_elements: 1,
                byte_len: dtype.byte_size(),
            })
        }
        other => Err(format!(
            "Unsupported tensor type `{other}` for session parameter `{name}`"
        )),
    }
}

unsafe fn validate_input_tensor<'a>(
    idx: usize,
    tensor: &'a CastForgeTensor,
    spec: &SessionTensorSpec,
) -> Result<(&'a [u8], &'a [i64], CastForgeDType), String> {
    let raw = unsafe { validate_input_tensor_raw(idx, tensor, spec)? };
    let bytes = unsafe { raw.into_bytes() };
    Ok((bytes, raw.shape, raw.dtype))
}

fn resolve_output_shape(
    spec: &SessionTensorSpec,
    elem_count: usize,
    sym_bindings: &HashMap<&str, i64>,
) -> Result<Vec<i64>, String> {
    let mut resolved = Vec::with_capacity(spec.dims.len());
    let mut unresolved_axes = Vec::new();
    for (axis, dim) in spec.dims.iter().enumerate() {
        match dim {
            Dim::Static(n) => resolved.push(*n),
            Dim::Symbolic(sym) => {
                if let Some(&bound) = sym_bindings.get(sym.as_str()) {
                    resolved.push(bound);
                } else {
                    resolved.push(-1);
                    unresolved_axes.push(axis);
                }
            }
            Dim::Dynamic => {
                resolved.push(-1);
                unresolved_axes.push(axis);
            }
        }
    }

    match unresolved_axes.as_slice() {
        [] => {
            let mut expected_elems: usize = 1;
            for &d in &resolved {
                let d_usize = usize::try_from(d)
                    .map_err(|_| format!("Output `{}` has invalid dimension {d}", spec.name))?;
                expected_elems = expected_elems.checked_mul(d_usize).ok_or_else(|| {
                    format!("Output `{}` resolved element count overflow", spec.name)
                })?;
            }
            if expected_elems != elem_count {
                return Err(format!(
                    "Output `{}` element count mismatch: resolved shape {:?} expects \
                     {expected_elems} elements, got {elem_count}",
                    spec.name, resolved
                ));
            }
            Ok(resolved)
        }
        &[dyn_axis] => {
            let mut known_prod: usize = 1;
            for (axis, &d) in resolved.iter().enumerate() {
                if axis == dyn_axis {
                    continue;
                }
                let d_usize = usize::try_from(d)
                    .map_err(|_| format!("Output `{}` has invalid dimension {d}", spec.name))?;
                known_prod = known_prod
                    .checked_mul(d_usize)
                    .ok_or_else(|| format!("Output `{}` known axes product overflow", spec.name))?;
            }
            if known_prod == 0 {
                return Err(format!(
                    "Cannot infer dynamic dimension at axis {dyn_axis} for output `{}` \
                     with zero-sized known axes in shape {:?}",
                    spec.name, resolved
                ));
            }
            if !elem_count.is_multiple_of(known_prod) {
                return Err(format!(
                    "Cannot infer dynamic output `{}` shape {:?}: element count {elem_count} \
                     is not divisible by known axes product {known_prod}",
                    spec.name, resolved
                ));
            }
            let inferred = elem_count / known_prod;
            resolved[dyn_axis] = i64::try_from(inferred).map_err(|_| {
                format!(
                    "Output `{}` inferred dimension {inferred} overflows i64",
                    spec.name
                )
            })?;
            Ok(resolved)
        }
        many => Err(format!(
            "Cannot unambiguously resolve output `{}` shape {:?} with {} unresolved dynamic \
             dimensions",
            spec.name,
            resolved,
            many.len()
        )),
    }
}

enum CompiledInput<'a> {
    Empty,
    Direct(&'a [u8]),
    Staged(Vec<u64>),
}

impl CompiledInput<'_> {
    fn as_kernel_ptr(&self, dummy: &u64) -> *const c_void {
        match self {
            Self::Empty => std::ptr::from_ref(dummy).cast::<c_void>(),
            Self::Direct(bytes) => bytes.as_ptr().cast::<c_void>(),
            Self::Staged(buf) => buf.as_ptr().cast::<c_void>(),
        }
    }
}

enum CompiledOutput {
    Empty,
    Direct(Vec<u8>),
    Staged { words: Vec<u64>, byte_len: usize },
}

impl CompiledOutput {
    fn as_kernel_ptr(&mut self, dummy: &mut u64) -> *mut c_void {
        match self {
            Self::Empty => std::ptr::from_mut(dummy).cast::<c_void>(),
            Self::Direct(bytes) => bytes.as_mut_ptr().cast::<c_void>(),
            Self::Staged { words, .. } => words.as_mut_ptr().cast::<c_void>(),
        }
    }

    fn copy_staged_bytes_into(&self, dtype: CastForgeDType, dst: &mut Vec<u8>) {
        if let Self::Staged { words, byte_len } = self {
            dst.clear();
            let elem_size = dtype.byte_size();
            let mut remaining = *byte_len;
            for &word in words {
                if remaining == 0 {
                    break;
                }
                let raw = word.to_ne_bytes();
                let take = remaining.min(8);
                dst.extend_from_slice(&raw[..take]);
                remaining -= take;
            }
            if !cfg!(target_endian = "little") && elem_size > 1 {
                for chunk in dst.chunks_exact_mut(elem_size) {
                    chunk.reverse();
                }
            }
        }
    }

    fn into_bytes(self, dtype: CastForgeDType) -> Vec<u8> {
        match self {
            Self::Empty => Vec::new(),
            Self::Direct(bytes) => bytes,
            Self::Staged { words, byte_len } => {
                let raw =
                    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), byte_len) };
                if cfg!(target_endian = "little") || dtype.byte_size() == 1 {
                    raw.to_vec()
                } else {
                    swap_endian_elements(raw, dtype.byte_size())
                }
            }
        }
    }
}

fn prepare_compiled_output(byte_len: usize, dtype: CastForgeDType) -> CompiledOutput {
    if byte_len == 0 {
        return CompiledOutput::Empty;
    }
    if cfg!(target_endian = "little") || dtype.byte_size() == 1 {
        let mut bytes = vec![0u8; byte_len];
        if bytes
            .as_mut_ptr()
            .addr()
            .is_multiple_of(dtype.c_alignment())
        {
            return CompiledOutput::Direct(bytes);
        }
    }
    CompiledOutput::Staged {
        words: vec![0u64; byte_len.div_ceil(8)],
        byte_len,
    }
}

fn swap_endian_elements(bytes: &[u8], elem_size: usize) -> Vec<u8> {
    let mut out = bytes.to_vec();
    if elem_size > 1 {
        for chunk in out.chunks_exact_mut(elem_size) {
            chunk.reverse();
        }
    }
    out
}

fn stage_native_input_bytes_into(
    bytes: &[u8],
    dtype: CastForgeDType,
    words: &mut Vec<u64>,
) -> Result<(), String> {
    let elem_size = dtype.byte_size();
    if !bytes.len().is_multiple_of(elem_size) {
        return Err(format!(
            "Buffer length {} is not a multiple of {} byte element size",
            bytes.len(),
            elem_size
        ));
    }
    let word_count = bytes.len().div_ceil(8);
    words.resize(word_count, 0);
    for (word, chunk) in words.iter_mut().zip(bytes.chunks(8)) {
        let mut buf = [0u8; 8];
        if dtype == CastForgeDType::I1 {
            for (d, &b) in buf.iter_mut().zip(chunk.iter()) {
                *d = u8::from(b != 0);
            }
        } else if cfg!(target_endian = "little") || elem_size == 1 {
            buf[..chunk.len()].copy_from_slice(chunk);
        } else {
            for (d, src) in buf[..chunk.len()]
                .chunks_exact_mut(elem_size)
                .zip(chunk.chunks_exact(elem_size))
            {
                d.copy_from_slice(src);
                d.reverse();
            }
        }
        *word = u64::from_ne_bytes(buf);
    }
    Ok(())
}

fn stage_native_input_bytes(bytes: &[u8], dtype: CastForgeDType) -> Result<Vec<u64>, String> {
    let mut words = Vec::with_capacity(bytes.len().div_ceil(8));
    stage_native_input_bytes_into(bytes, dtype, &mut words)?;
    Ok(words)
}

const SORTED_OVERLAP_THRESHOLD: usize = 8;

fn byte_ranges_overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

fn input_can_use_direct(bytes: &[u8], dtype: CastForgeDType) -> bool {
    let bool_canonical = dtype != CastForgeDType::I1 || bytes.iter().all(|&b| b <= 1);
    (cfg!(target_endian = "little") || dtype.byte_size() == 1)
        && bytes.as_ptr().addr().is_multiple_of(dtype.c_alignment())
        && bool_canonical
}

fn mark_sorted_overlapping_indices(ranges: &mut [(usize, usize, usize)], stage_flags: &mut [bool]) {
    ranges.sort_unstable_by_key(|&(start, _, idx)| (start, idx));
    let mut max_end: Option<usize> = None;
    for &(start, end, idx) in ranges.iter() {
        if let Some(prev_end) = max_end
            && start < prev_end
        {
            stage_flags[idx] = true;
        } else {
            max_end = Some(end);
        }
    }
}

fn prepare_workspace_inputs<B: AsRef<[u8]>>(
    inputs: &[B],
    workspace: &mut CompiledExecutionWorkspace,
) -> Result<(), String> {
    let num_inputs = inputs.len();
    workspace.input_ptrs.clear();
    if num_inputs == 0 {
        return Ok(());
    }

    if num_inputs == 1 {
        let bytes = inputs[0].as_ref();
        let dtype = workspace.input_sigs[0].dtype;
        let ptr = if bytes.is_empty() {
            std::ptr::from_ref(&workspace.dummy_ins[0]).cast::<c_void>()
        } else if input_can_use_direct(bytes, dtype) {
            bytes.as_ptr().cast::<c_void>()
        } else {
            stage_native_input_bytes_into(bytes, dtype, &mut workspace.input_staging[0])?;
            workspace.input_staging[0].as_ptr().cast::<c_void>()
        };
        workspace.input_ptrs.push(ptr);
        return Ok(());
    }

    workspace.overlap_ranges.clear();
    workspace.stage_flags.fill(false);

    if num_inputs <= SORTED_OVERLAP_THRESHOLD {
        for (idx, buf) in inputs.iter().enumerate() {
            let bytes = buf.as_ref();
            let dtype = workspace.input_sigs[idx].dtype;
            if bytes.is_empty() {
                continue;
            }
            if !input_can_use_direct(bytes, dtype) {
                workspace.stage_flags[idx] = true;
                continue;
            }
            let start = bytes.as_ptr().addr();
            let end = start.saturating_add(bytes.len());
            let overlaps = workspace
                .overlap_ranges
                .iter()
                .any(|&(prev_start, prev_end, _)| {
                    byte_ranges_overlap((prev_start, prev_end), (start, end))
                });
            if overlaps {
                workspace.stage_flags[idx] = true;
            } else {
                workspace.overlap_ranges.push((start, end, idx));
            }
        }
    } else {
        for (idx, buf) in inputs.iter().enumerate() {
            let bytes = buf.as_ref();
            let dtype = workspace.input_sigs[idx].dtype;
            if bytes.is_empty() {
                continue;
            }
            if input_can_use_direct(bytes, dtype) {
                let start = bytes.as_ptr().addr();
                let end = start.saturating_add(bytes.len());
                workspace.overlap_ranges.push((start, end, idx));
            } else {
                workspace.stage_flags[idx] = true;
            }
        }
        mark_sorted_overlapping_indices(&mut workspace.overlap_ranges, &mut workspace.stage_flags);
    }

    for (idx, buf) in inputs.iter().enumerate() {
        let bytes = buf.as_ref();
        let dtype = workspace.input_sigs[idx].dtype;
        let ptr = if bytes.is_empty() {
            std::ptr::from_ref(&workspace.dummy_ins[idx]).cast::<c_void>()
        } else if workspace.stage_flags[idx] {
            stage_native_input_bytes_into(bytes, dtype, &mut workspace.input_staging[idx])?;
            workspace.input_staging[idx].as_ptr().cast::<c_void>()
        } else {
            bytes.as_ptr().cast::<c_void>()
        };
        workspace.input_ptrs.push(ptr);
    }
    Ok(())
}

fn prepare_compiled_inputs<'a>(
    validated_inputs: &[(&'a [u8], &[i64], CastForgeDType)],
) -> Result<Vec<CompiledInput<'a>>, String> {
    let num_inputs = validated_inputs.len();
    let mut prepared = Vec::with_capacity(num_inputs);
    if num_inputs == 0 {
        return Ok(prepared);
    }

    if num_inputs == 1 {
        let (bytes, _, dtype) = validated_inputs[0];
        if bytes.is_empty() {
            prepared.push(CompiledInput::Empty);
        } else if input_can_use_direct(bytes, dtype) {
            prepared.push(CompiledInput::Direct(bytes));
        } else {
            prepared.push(CompiledInput::Staged(stage_native_input_bytes(
                bytes, dtype,
            )?));
        }
        return Ok(prepared);
    }

    if num_inputs <= SORTED_OVERLAP_THRESHOLD {
        for &(bytes, _, dtype) in validated_inputs {
            if bytes.is_empty() {
                prepared.push(CompiledInput::Empty);
                continue;
            }
            if input_can_use_direct(bytes, dtype) {
                let start = bytes.as_ptr().addr();
                let end = start.saturating_add(bytes.len());
                let range = (start, end);
                let overlaps_direct = prepared.iter().any(|existing| match existing {
                    CompiledInput::Direct(prev) => {
                        let prev_start = prev.as_ptr().addr();
                        let prev_end = prev_start.saturating_add(prev.len());
                        byte_ranges_overlap((prev_start, prev_end), range)
                    }
                    CompiledInput::Empty | CompiledInput::Staged(_) => false,
                });
                if !overlaps_direct {
                    prepared.push(CompiledInput::Direct(bytes));
                    continue;
                }
            }
            prepared.push(CompiledInput::Staged(stage_native_input_bytes(
                bytes, dtype,
            )?));
        }
        return Ok(prepared);
    }

    let mut direct_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(num_inputs);
    let mut stage_flags = vec![false; num_inputs];
    for (idx, &(bytes, _, dtype)) in validated_inputs.iter().enumerate() {
        if bytes.is_empty() {
            continue;
        }
        if input_can_use_direct(bytes, dtype) {
            let start = bytes.as_ptr().addr();
            let end = start.saturating_add(bytes.len());
            direct_ranges.push((start, end, idx));
        } else {
            stage_flags[idx] = true;
        }
    }
    mark_sorted_overlapping_indices(&mut direct_ranges, &mut stage_flags);

    for (idx, &(bytes, _, dtype)) in validated_inputs.iter().enumerate() {
        if bytes.is_empty() {
            prepared.push(CompiledInput::Empty);
        } else if stage_flags[idx] {
            prepared.push(CompiledInput::Staged(stage_native_input_bytes(
                bytes, dtype,
            )?));
        } else {
            prepared.push(CompiledInput::Direct(bytes));
        }
    }
    Ok(prepared)
}

fn build_owned_tensor(data: Vec<u8>, shape: &[i64], dtype: CastForgeDType) -> CastForgeTensor {
    let byte_len = data.len();
    let data_ptr = if byte_len == 0 {
        std::ptr::null_mut()
    } else {
        Box::into_raw(data.into_boxed_slice()).cast::<u8>()
    };
    let rank = shape.len();
    let shape_ptr = if rank == 0 {
        std::ptr::null_mut()
    } else {
        Box::into_raw(shape.to_vec().into_boxed_slice()).cast::<i64>()
    };
    CastForgeTensor {
        data: data_ptr,
        byte_len,
        shape: shape_ptr,
        rank,
        dtype: dtype as i32,
    }
}

fn wgsl_storage_type_label(storage_type: WgslStorageType) -> &'static str {
    match storage_type {
        WgslStorageType::F32 => "f32",
        WgslStorageType::I32 => "i32",
        WgslStorageType::U32 => "u32",
    }
}

fn is_wgsl_storage_compatible(dtype: CastForgeDType, storage_type: WgslStorageType) -> bool {
    matches!(
        (dtype, storage_type),
        (
            CastForgeDType::F32 | CastForgeDType::F16 | CastForgeDType::BF16 | CastForgeDType::F64,
            WgslStorageType::F32,
        ) | (
            CastForgeDType::I8
                | CastForgeDType::I16
                | CastForgeDType::I32
                | CastForgeDType::I64
                | CastForgeDType::Index,
            WgslStorageType::I32,
        ) | (
            CastForgeDType::I1
                | CastForgeDType::U8
                | CastForgeDType::U16
                | CastForgeDType::U32
                | CastForgeDType::U64,
            WgslStorageType::U32,
        )
    )
}

fn validate_wgpu_storage_compatibility(
    inputs: &[SessionTensorSpec],
    outputs: &[SessionTensorSpec],
    plan: &crate::codegen::WgslKernelDispatchPlan,
    allow_lossy_narrowing: bool,
) -> Result<(), String> {
    for binding in &plan.bindings {
        match binding.kind {
            WgslBindingKind::Input { param_index } => {
                if let Some(spec) = inputs.get(param_index) {
                    let dtype = CastForgeDType::from_raw(spec.dtype_code)?;
                    if !is_wgsl_storage_compatible(dtype, binding.storage_type) {
                        return Err(format!(
                            "Wgpu input {param_index} (`{}`) with dtype `{}` cannot be marshaled \
                             to WGSL `{}` storage",
                            spec.name,
                            dtype.as_str(),
                            wgsl_storage_type_label(binding.storage_type)
                        ));
                    }
                    if dtype == CastForgeDType::F64
                        && binding.storage_type == WgslStorageType::F32
                        && !allow_lossy_narrowing
                    {
                        return Err(format!(
                            "Wgpu input {param_index} (`{}`) with dtype `f64` requires lossy \
                             narrowing to WGSL `f32` storage (f32 has 24-bit significand \
                             precision). {LOSSY_NARROWING_REMEDIATION}",
                            spec.name
                        ));
                    }
                }
            }
            WgslBindingKind::Output { output_index } => {
                if let Some(spec) = outputs.get(output_index) {
                    let dtype = CastForgeDType::from_raw(spec.dtype_code)?;
                    if !is_wgsl_storage_compatible(dtype, binding.storage_type) {
                        return Err(format!(
                            "Wgpu output {output_index} (`{}`) with dtype `{}` cannot be \
                             unmarshaled from WGSL `{}` storage",
                            spec.name,
                            dtype.as_str(),
                            wgsl_storage_type_label(binding.storage_type)
                        ));
                    }
                    if dtype == CastForgeDType::F64
                        && binding.storage_type == WgslStorageType::F32
                        && !allow_lossy_narrowing
                    {
                        return Err(format!(
                            "Wgpu output {output_index} (`{}`) with dtype `f64` requires lossy \
                             narrowing through WGSL `f32` storage (f32 has 24-bit significand \
                             precision). {LOSSY_NARROWING_REMEDIATION}",
                            spec.name
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn marshal_host_bytes_to_wgsl<'a>(
    bytes: &'a [u8],
    dtype: CastForgeDType,
    storage_type: WgslStorageType,
    input_idx: usize,
    input_name: &str,
    allow_lossy_narrowing: bool,
) -> Result<Cow<'a, [u8]>, String> {
    let elem_size = dtype.byte_size();
    if !bytes.len().is_multiple_of(elem_size) {
        return Err(format!(
            "Wgpu input {input_idx} (`{input_name}`) with dtype `{}` has byte length {} \
             not divisible by {elem_size}",
            dtype.as_str(),
            bytes.len()
        ));
    }
    let count = bytes.len() / elem_size;
    let wgsl_byte_len = count.checked_mul(storage_type.byte_size()).ok_or_else(|| {
        format!(
            "Wgpu input {input_idx} (`{input_name}`) element count {count} overflows storage \
             byte size"
        )
    })?;

    match (dtype, storage_type) {
        (CastForgeDType::F32, WgslStorageType::F32)
        | (CastForgeDType::I32, WgslStorageType::I32)
        | (CastForgeDType::U32, WgslStorageType::U32) => Ok(Cow::Borrowed(bytes)),
        (CastForgeDType::I1, WgslStorageType::U32) => {
            let mut out = Vec::with_capacity(wgsl_byte_len);
            for &b in bytes {
                out.extend_from_slice(&u32::from(b != 0).to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        (CastForgeDType::I8, WgslStorageType::I32) => {
            let mut out = Vec::with_capacity(wgsl_byte_len);
            for &b in bytes {
                out.extend_from_slice(&i32::from(b as i8).to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        (CastForgeDType::I16, WgslStorageType::I32) => {
            let mut out = Vec::with_capacity(wgsl_byte_len);
            for &chunk in bytes.as_chunks::<2>().0 {
                out.extend_from_slice(&i32::from(i16::from_le_bytes(chunk)).to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        (CastForgeDType::U8, WgslStorageType::U32) => {
            let mut out = Vec::with_capacity(wgsl_byte_len);
            for &b in bytes {
                out.extend_from_slice(&u32::from(b).to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        (CastForgeDType::U16, WgslStorageType::U32) => {
            let mut out = Vec::with_capacity(wgsl_byte_len);
            for &chunk in bytes.as_chunks::<2>().0 {
                out.extend_from_slice(&u32::from(u16::from_le_bytes(chunk)).to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        (CastForgeDType::I64 | CastForgeDType::Index, WgslStorageType::I32) => {
            let mut out = Vec::with_capacity(wgsl_byte_len);
            for (elem_idx, &chunk) in bytes.as_chunks::<8>().0.iter().enumerate() {
                let v = i64::from_le_bytes(chunk);
                let narrowed = i32::try_from(v).map_err(|_| {
                    format!(
                        "Wgpu input {input_idx} (`{input_name}`) with dtype `{}` element \
                         {elem_idx} value {v} is outside 32-bit signed integer range \
                         ({}..={})",
                        dtype.as_str(),
                        i32::MIN,
                        i32::MAX
                    )
                })?;
                out.extend_from_slice(&narrowed.to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        (CastForgeDType::U64, WgslStorageType::U32) => {
            let mut out = Vec::with_capacity(wgsl_byte_len);
            for (elem_idx, &chunk) in bytes.as_chunks::<8>().0.iter().enumerate() {
                let v = u64::from_le_bytes(chunk);
                let narrowed = u32::try_from(v).map_err(|_| {
                    format!(
                        "Wgpu input {input_idx} (`{input_name}`) with dtype `{}` element \
                         {elem_idx} value {v} exceeds 32-bit unsigned integer range \
                         (0..={})",
                        dtype.as_str(),
                        u32::MAX
                    )
                })?;
                out.extend_from_slice(&narrowed.to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        (CastForgeDType::F16, WgslStorageType::F32) => {
            let mut out = Vec::with_capacity(wgsl_byte_len);
            for &chunk in bytes.as_chunks::<2>().0 {
                let v = f16_bits_to_f32(u16::from_le_bytes(chunk));
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        (CastForgeDType::BF16, WgslStorageType::F32) => {
            let mut out = Vec::with_capacity(wgsl_byte_len);
            for &chunk in bytes.as_chunks::<2>().0 {
                let bits = u32::from(u16::from_le_bytes(chunk)) << 16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        (CastForgeDType::F64, WgslStorageType::F32) => {
            if !allow_lossy_narrowing {
                return Err(format!(
                    "Wgpu input {input_idx} (`{input_name}`) with dtype `f64` requires lossy \
                     narrowing to WGSL `f32` storage (f32 has 24-bit significand precision). \
                     {LOSSY_NARROWING_REMEDIATION}"
                ));
            }
            let mut out = Vec::with_capacity(wgsl_byte_len);
            for &chunk in bytes.as_chunks::<8>().0 {
                let v = f64::from_le_bytes(chunk) as f32;
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }
        _ => Err(format!(
            "Unsupported Wgpu input marshaling for input {input_idx} (`{input_name}`): host \
             dtype `{}` cannot be marshaled to WGSL `{}` storage",
            dtype.as_str(),
            wgsl_storage_type_label(storage_type)
        )),
    }
}

fn wgsl_unmarshal_host_byte_len(
    raw_len: usize,
    dtype: CastForgeDType,
    storage_type: WgslStorageType,
    output_idx: usize,
    output_name: &str,
) -> Result<usize, String> {
    let storage_elem_size = storage_type.byte_size();
    if !raw_len.is_multiple_of(storage_elem_size) {
        return Err(format!(
            "Wgpu output {output_idx} (`{output_name}`) raw storage byte length {raw_len} is not \
             divisible by {storage_elem_size}"
        ));
    }
    let count = raw_len / storage_elem_size;
    count.checked_mul(dtype.byte_size()).ok_or_else(|| {
        format!(
            "Wgpu output {output_idx} (`{output_name}`) element count {count} overflows host \
             byte size"
        )
    })
}

fn wgsl_unmarshal_supported(dtype: CastForgeDType, storage_type: WgslStorageType) -> bool {
    matches!(
        (dtype, storage_type),
        (
            CastForgeDType::F32 | CastForgeDType::F16 | CastForgeDType::BF16 | CastForgeDType::F64,
            WgslStorageType::F32,
        ) | (
            CastForgeDType::I8
                | CastForgeDType::I16
                | CastForgeDType::I32
                | CastForgeDType::I64
                | CastForgeDType::Index,
            WgslStorageType::I32,
        ) | (
            CastForgeDType::I1
                | CastForgeDType::U8
                | CastForgeDType::U16
                | CastForgeDType::U32
                | CastForgeDType::U64,
            WgslStorageType::U32,
        )
    )
}

fn unsupported_wgsl_unmarshal_error(
    dtype: CastForgeDType,
    storage_type: WgslStorageType,
    output_idx: usize,
    output_name: &str,
) -> String {
    format!(
        "Unsupported Wgpu output unmarshaling for output {output_idx} (`{output_name}`): \
         WGSL `{}` storage cannot be unmarshaled to host dtype `{}`",
        wgsl_storage_type_label(storage_type),
        dtype.as_str()
    )
}

fn unmarshal_wgsl_bytes_to_host(
    raw_bytes: Vec<u8>,
    dtype: CastForgeDType,
    storage_type: WgslStorageType,
    output_idx: usize,
    output_name: &str,
) -> Result<Vec<u8>, String> {
    let host_byte_len = wgsl_unmarshal_host_byte_len(
        raw_bytes.len(),
        dtype,
        storage_type,
        output_idx,
        output_name,
    )?;

    if matches!(
        (dtype, storage_type),
        (CastForgeDType::F32, WgslStorageType::F32)
            | (CastForgeDType::I32, WgslStorageType::I32)
            | (CastForgeDType::U32, WgslStorageType::U32)
    ) {
        return Ok(raw_bytes);
    }

    if !wgsl_unmarshal_supported(dtype, storage_type) {
        return Err(unsupported_wgsl_unmarshal_error(
            dtype,
            storage_type,
            output_idx,
            output_name,
        ));
    }

    let mut out = vec![0u8; host_byte_len];
    unmarshal_wgsl_bytes_into_host(
        &raw_bytes,
        &mut out,
        dtype,
        storage_type,
        output_idx,
        output_name,
    )?;
    Ok(out)
}

fn unmarshal_wgsl_bytes_into_host(
    raw_bytes: &[u8],
    dst: &mut [u8],
    dtype: CastForgeDType,
    storage_type: WgslStorageType,
    output_idx: usize,
    output_name: &str,
) -> Result<(), String> {
    let host_byte_len = wgsl_unmarshal_host_byte_len(
        raw_bytes.len(),
        dtype,
        storage_type,
        output_idx,
        output_name,
    )?;
    if dst.len() != host_byte_len {
        return Err(format!(
            "Wgpu output {output_idx} (`{output_name}`) destination byte length mismatch: \
             expected {host_byte_len} bytes, got {}",
            dst.len()
        ));
    }

    match (dtype, storage_type) {
        (CastForgeDType::F32, WgslStorageType::F32)
        | (CastForgeDType::I32, WgslStorageType::I32)
        | (CastForgeDType::U32, WgslStorageType::U32) => {
            dst.copy_from_slice(raw_bytes);
            Ok(())
        }
        (CastForgeDType::I1, WgslStorageType::U32) => {
            for (d, &chunk) in dst.iter_mut().zip(raw_bytes.as_chunks::<4>().0) {
                *d = u8::from(u32::from_le_bytes(chunk) != 0);
            }
            Ok(())
        }
        (CastForgeDType::I8, WgslStorageType::I32) => {
            for (d, &chunk) in dst.iter_mut().zip(raw_bytes.as_chunks::<4>().0) {
                *d = (i32::from_le_bytes(chunk) as i8) as u8;
            }
            Ok(())
        }
        (CastForgeDType::I16, WgslStorageType::I32) => {
            for (d, &chunk) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(raw_bytes.as_chunks::<4>().0)
            {
                let v = i32::from_le_bytes(chunk) as i16;
                *d = v.to_le_bytes();
            }
            Ok(())
        }
        (CastForgeDType::U8, WgslStorageType::U32) => {
            for (d, &chunk) in dst.iter_mut().zip(raw_bytes.as_chunks::<4>().0) {
                *d = u32::from_le_bytes(chunk) as u8;
            }
            Ok(())
        }
        (CastForgeDType::U16, WgslStorageType::U32) => {
            for (d, &chunk) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(raw_bytes.as_chunks::<4>().0)
            {
                let v = u32::from_le_bytes(chunk) as u16;
                *d = v.to_le_bytes();
            }
            Ok(())
        }
        (CastForgeDType::I64 | CastForgeDType::Index, WgslStorageType::I32) => {
            for (d, &chunk) in dst
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(raw_bytes.as_chunks::<4>().0)
            {
                let v = i64::from(i32::from_le_bytes(chunk));
                *d = v.to_le_bytes();
            }
            Ok(())
        }
        (CastForgeDType::U64, WgslStorageType::U32) => {
            for (d, &chunk) in dst
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(raw_bytes.as_chunks::<4>().0)
            {
                let v = u64::from(u32::from_le_bytes(chunk));
                *d = v.to_le_bytes();
            }
            Ok(())
        }
        (CastForgeDType::F16, WgslStorageType::F32) => {
            for (d, &chunk) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(raw_bytes.as_chunks::<4>().0)
            {
                let bits = f32_to_f16_bits(f32::from_le_bytes(chunk));
                *d = bits.to_le_bytes();
            }
            Ok(())
        }
        (CastForgeDType::BF16, WgslStorageType::F32) => {
            for (d, &chunk) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(raw_bytes.as_chunks::<4>().0)
            {
                let bits = crate::ir::f32_to_bf16_bits(f32::from_le_bytes(chunk));
                *d = bits.to_le_bytes();
            }
            Ok(())
        }
        (CastForgeDType::F64, WgslStorageType::F32) => {
            for (d, &chunk) in dst
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(raw_bytes.as_chunks::<4>().0)
            {
                let v = f64::from(f32::from_le_bytes(chunk));
                *d = v.to_le_bytes();
            }
            Ok(())
        }
        _ => Err(unsupported_wgsl_unmarshal_error(
            dtype,
            storage_type,
            output_idx,
            output_name,
        )),
    }
}

fn bytes_to_f32_vec(
    bytes: &[u8],
    dtype: CastForgeDType,
    allow_lossy_narrowing: bool,
    input_idx: usize,
    input_name: &str,
) -> Result<Vec<f32>, String> {
    let elem_size = dtype.byte_size();
    if !bytes.len().is_multiple_of(elem_size) {
        return Err(format!(
            "Buffer length {} is not a multiple of {} byte element size",
            bytes.len(),
            elem_size
        ));
    }
    let count = bytes.len() / elem_size;
    let mut out: Vec<f32> = Vec::with_capacity(count);
    match dtype {
        CastForgeDType::F32 => {
            #[cfg(target_endian = "little")]
            {
                if count > 0 {
                    // SAFETY: `out` has capacity >= `count`, `bytes.len() == count * 4`,
                    // `bytes` and `out` do not overlap, and all `count` elements are
                    // initialized before `set_len(count)`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr(),
                            out.as_mut_ptr().cast::<u8>(),
                            bytes.len(),
                        );
                        out.set_len(count);
                    }
                }
            }
            #[cfg(not(target_endian = "little"))]
            {
                for &chunk in bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(chunk));
                }
            }
        }
        CastForgeDType::F64 => {
            if !allow_lossy_narrowing {
                return Err(format!(
                    "Interpreter input {input_idx} (`{input_name}`) has dtype `f64`, which \
                     cannot be narrowed to `f32` without precision loss (f32 has 24-bit \
                     significand precision). {LOSSY_NARROWING_REMEDIATION}"
                ));
            }
            for &chunk in bytes.as_chunks::<8>().0 {
                out.push(f64::from_le_bytes(chunk) as f32);
            }
        }
        CastForgeDType::F16 => {
            for &chunk in bytes.as_chunks::<2>().0 {
                out.push(f16_bits_to_f32(u16::from_le_bytes(chunk)));
            }
        }
        CastForgeDType::BF16 => {
            for &chunk in bytes.as_chunks::<2>().0 {
                out.push(f32::from_bits(u32::from(u16::from_le_bytes(chunk)) << 16));
            }
        }
        CastForgeDType::I1 => {
            for &b in bytes {
                out.push(if b != 0 { 1.0 } else { 0.0 });
            }
        }
        CastForgeDType::I8 => {
            for &b in bytes {
                out.push(f32::from(b as i8));
            }
        }
        CastForgeDType::I16 => {
            for &chunk in bytes.as_chunks::<2>().0 {
                out.push(f32::from(i16::from_le_bytes(chunk)));
            }
        }
        CastForgeDType::I32 => {
            for (elem_idx, &chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let v = i32::from_le_bytes(chunk);
                if !allow_lossy_narrowing
                    && !(F32_MIN_EXACT_INT_I32..=F32_MAX_EXACT_INT_I32).contains(&v)
                {
                    return Err(format!(
                        "Interpreter input {input_idx} (`{input_name}`) with dtype `i32` \
                         element {elem_idx} value {v} exceeds exact f32 24-bit integer range \
                         ({F32_MIN_EXACT_INT_I32}..={F32_MAX_EXACT_INT_I32}). \
                         {LOSSY_NARROWING_REMEDIATION}"
                    ));
                }
                out.push(v as f32);
            }
        }
        CastForgeDType::I64 | CastForgeDType::Index => {
            for (elem_idx, &chunk) in bytes.as_chunks::<8>().0.iter().enumerate() {
                let v = i64::from_le_bytes(chunk);
                if !allow_lossy_narrowing
                    && !(F32_MIN_EXACT_INT_I64..=F32_MAX_EXACT_INT_I64).contains(&v)
                {
                    return Err(format!(
                        "Interpreter input {input_idx} (`{input_name}`) with dtype `{}` \
                         element {elem_idx} value {v} exceeds exact f32 24-bit integer range \
                         ({F32_MIN_EXACT_INT_I64}..={F32_MAX_EXACT_INT_I64}). \
                         {LOSSY_NARROWING_REMEDIATION}",
                        dtype.as_str()
                    ));
                }
                out.push(v as f32);
            }
        }
        CastForgeDType::U8 => {
            for &b in bytes {
                out.push(f32::from(b));
            }
        }
        CastForgeDType::I4
        | CastForgeDType::U4
        | CastForgeDType::F8E4M3FN
        | CastForgeDType::F8E5M2
        | CastForgeDType::QuantUniform => {
            return Err(format!(
                "Unsupported dtype `{}` in bytes_to_f32_vec",
                dtype.as_str()
            ));
        }
        CastForgeDType::U16 => {
            for &chunk in bytes.as_chunks::<2>().0 {
                out.push(f32::from(u16::from_le_bytes(chunk)));
            }
        }
        CastForgeDType::U32 => {
            for (elem_idx, &chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let v = u32::from_le_bytes(chunk);
                if !allow_lossy_narrowing && v > F32_MAX_EXACT_INT_U32 {
                    return Err(format!(
                        "Interpreter input {input_idx} (`{input_name}`) with dtype `ui32` \
                         element {elem_idx} value {v} exceeds exact f32 24-bit unsigned integer \
                         range (0..={F32_MAX_EXACT_INT_U32}). {LOSSY_NARROWING_REMEDIATION}"
                    ));
                }
                out.push(v as f32);
            }
        }
        CastForgeDType::U64 => {
            for (elem_idx, &chunk) in bytes.as_chunks::<8>().0.iter().enumerate() {
                let v = u64::from_le_bytes(chunk);
                if !allow_lossy_narrowing && v > F32_MAX_EXACT_INT_U64 {
                    return Err(format!(
                        "Interpreter input {input_idx} (`{input_name}`) with dtype `ui64` \
                         element {elem_idx} value {v} exceeds exact f32 24-bit unsigned integer \
                         range (0..={F32_MAX_EXACT_INT_U64}). {LOSSY_NARROWING_REMEDIATION}"
                    ));
                }
                out.push(v as f32);
            }
        }
    }
    Ok(out)
}

fn validate_f32_slice_for_dtype(
    values: &[f32],
    dtype: CastForgeDType,
    allow_lossy_narrowing: bool,
    output_idx: usize,
    output_name: &str,
) -> Result<(), String> {
    match dtype {
        CastForgeDType::F64 => {
            if !allow_lossy_narrowing {
                return Err(format!(
                    "Interpreter output {output_idx} (`{output_name}`) has dtype `f64`, which \
                     cannot be reconstructed from `f32` evaluation without precision loss (f32 \
                     has 24-bit significand precision). {LOSSY_NARROWING_REMEDIATION}"
                ));
            }
        }
        CastForgeDType::I32 => {
            if !allow_lossy_narrowing {
                for (elem_idx, &v) in values.iter().enumerate() {
                    if !v.is_finite()
                        || !(F32_MIN_EXACT_INT_F32..=F32_MAX_EXACT_INT_F32).contains(&v)
                    {
                        return Err(format!(
                            "Interpreter output {output_idx} (`{output_name}`) with dtype `i32` \
                             element {elem_idx} value {v} is non-finite or exceeds exact f32 \
                             24-bit integer range \
                             ({F32_MIN_EXACT_INT_I32}..={F32_MAX_EXACT_INT_I32}). \
                             {LOSSY_NARROWING_REMEDIATION}"
                        ));
                    }
                }
            }
        }
        CastForgeDType::I64 | CastForgeDType::Index => {
            if !allow_lossy_narrowing {
                for (elem_idx, &v) in values.iter().enumerate() {
                    if !v.is_finite()
                        || !(F32_MIN_EXACT_INT_F32..=F32_MAX_EXACT_INT_F32).contains(&v)
                    {
                        return Err(format!(
                            "Interpreter output {output_idx} (`{output_name}`) with dtype `{}` \
                             element {elem_idx} value {v} is non-finite or exceeds exact f32 \
                             24-bit integer range \
                             ({F32_MIN_EXACT_INT_I64}..={F32_MAX_EXACT_INT_I64}). \
                             {LOSSY_NARROWING_REMEDIATION}",
                            dtype.as_str()
                        ));
                    }
                }
            }
        }
        CastForgeDType::U32 => {
            if !allow_lossy_narrowing {
                for (elem_idx, &v) in values.iter().enumerate() {
                    if !v.is_finite() || !(0.0..=F32_MAX_EXACT_INT_F32).contains(&v) {
                        return Err(format!(
                            "Interpreter output {output_idx} (`{output_name}`) with dtype `ui32` \
                             element {elem_idx} value {v} is non-finite or outside exact f32 \
                             24-bit unsigned integer range (0..={F32_MAX_EXACT_INT_U32}). \
                             {LOSSY_NARROWING_REMEDIATION}"
                        ));
                    }
                }
            }
        }
        CastForgeDType::U64 => {
            if !allow_lossy_narrowing {
                for (elem_idx, &v) in values.iter().enumerate() {
                    if !v.is_finite() || !(0.0..=F32_MAX_EXACT_INT_F32).contains(&v) {
                        return Err(format!(
                            "Interpreter output {output_idx} (`{output_name}`) with dtype `ui64` \
                             element {elem_idx} value {v} is non-finite or outside exact f32 \
                             24-bit unsigned integer range (0..={F32_MAX_EXACT_INT_U64}). \
                             {LOSSY_NARROWING_REMEDIATION}"
                        ));
                    }
                }
            }
        }
        CastForgeDType::I4
        | CastForgeDType::U4
        | CastForgeDType::F8E4M3FN
        | CastForgeDType::F8E5M2
        | CastForgeDType::QuantUniform => {
            return Err(format!(
                "Unsupported dtype `{}` in f32_slice_to_bytes",
                dtype.as_str()
            ));
        }
        CastForgeDType::F32
        | CastForgeDType::F16
        | CastForgeDType::BF16
        | CastForgeDType::I1
        | CastForgeDType::I8
        | CastForgeDType::I16
        | CastForgeDType::U8
        | CastForgeDType::U16 => {}
    }
    Ok(())
}

fn f32_slice_to_bytes_into(
    values: &[f32],
    dst: &mut [u8],
    dtype: CastForgeDType,
    allow_lossy_narrowing: bool,
    output_idx: usize,
    output_name: &str,
) -> Result<(), String> {
    let expected_bytes = values
        .len()
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| format!("Output {output_idx} (`{output_name}`) byte length overflow"))?;
    if dst.len() != expected_bytes {
        return Err(format!(
            "Output {output_idx} (`{output_name}`) destination byte length mismatch: expected \
             {expected_bytes} bytes, got {}",
            dst.len()
        ));
    }
    validate_f32_slice_for_dtype(
        values,
        dtype,
        allow_lossy_narrowing,
        output_idx,
        output_name,
    )?;
    match dtype {
        CastForgeDType::F32 => {
            #[cfg(target_endian = "little")]
            {
                if !dst.is_empty() {
                    // SAFETY: `values` is a valid slice of initialized `f32` values spanning
                    // `dst.len()` bytes, and `dst` does not overlap `values`.
                    let src = unsafe {
                        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), dst.len())
                    };
                    dst.copy_from_slice(src);
                }
            }
            #[cfg(not(target_endian = "little"))]
            {
                for (d, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(values.iter()) {
                    *d = v.to_le_bytes();
                }
            }
        }
        CastForgeDType::F64 => {
            for (d, &v) in dst.as_chunks_mut::<8>().0.iter_mut().zip(values.iter()) {
                *d = f64::from(v).to_le_bytes();
            }
        }
        CastForgeDType::F16 => {
            for (d, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(values.iter()) {
                *d = f32_to_f16_bits(v).to_le_bytes();
            }
        }
        CastForgeDType::BF16 => {
            for (d, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(values.iter()) {
                let bits = (v.to_bits() >> 16) as u16;
                *d = bits.to_le_bytes();
            }
        }
        CastForgeDType::I1 => {
            for (d, &v) in dst.iter_mut().zip(values.iter()) {
                *d = u8::from(v != 0.0);
            }
        }
        CastForgeDType::I8 => {
            for (d, &v) in dst.iter_mut().zip(values.iter()) {
                *d = (v.round().clamp(-128.0, 127.0) as i8) as u8;
            }
        }
        CastForgeDType::I16 => {
            for (d, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(values.iter()) {
                let iv = v.round().clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
                *d = iv.to_le_bytes();
            }
        }
        CastForgeDType::I32 => {
            for (d, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(values.iter()) {
                *d = (v.round() as i32).to_le_bytes();
            }
        }
        CastForgeDType::I64 | CastForgeDType::Index => {
            for (d, &v) in dst.as_chunks_mut::<8>().0.iter_mut().zip(values.iter()) {
                *d = (v.round() as i64).to_le_bytes();
            }
        }
        CastForgeDType::U8 => {
            for (d, &v) in dst.iter_mut().zip(values.iter()) {
                *d = v.round().clamp(0.0, 255.0) as u8;
            }
        }
        CastForgeDType::I4
        | CastForgeDType::U4
        | CastForgeDType::F8E4M3FN
        | CastForgeDType::F8E5M2
        | CastForgeDType::QuantUniform => {
            return Err(format!(
                "Unsupported dtype `{}` in f32_slice_to_bytes",
                dtype.as_str()
            ));
        }
        CastForgeDType::U16 => {
            for (d, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(values.iter()) {
                let uv = v.round().clamp(0.0, f32::from(u16::MAX)) as u16;
                *d = uv.to_le_bytes();
            }
        }
        CastForgeDType::U32 => {
            for (d, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(values.iter()) {
                *d = (v.round().max(0.0) as u32).to_le_bytes();
            }
        }
        CastForgeDType::U64 => {
            for (d, &v) in dst.as_chunks_mut::<8>().0.iter_mut().zip(values.iter()) {
                *d = (v.round().max(0.0) as u64).to_le_bytes();
            }
        }
    }
    Ok(())
}

fn f32_slice_to_bytes(
    values: &[f32],
    dtype: CastForgeDType,
    allow_lossy_narrowing: bool,
    output_idx: usize,
    output_name: &str,
) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; values.len() * dtype.byte_size()];
    f32_slice_to_bytes_into(
        values,
        &mut out,
        dtype,
        allow_lossy_narrowing,
        output_idx,
        output_name,
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::castforge_free_string;
    use crate::ir::{TensorEntry, TensorStore, TensorType};
    use std::sync::atomic::AtomicUsize;

    static SESSION_TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_weights_path(suffix: &str) -> PathBuf {
        let id = SESSION_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "castforge_session_test_{}_{}_{}",
            std::process::id(),
            id,
            suffix
        ))
    }

    fn take_c_string(ptr: *mut c_char) -> String {
        assert!(!ptr.is_null());
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .expect("utf8 output")
            .to_string();
        unsafe { castforge_free_string(ptr) };
        s
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    }

    fn read_f32_tensor(tensor: &CastForgeTensor) -> Vec<f32> {
        assert_eq!(tensor.dtype, CastForgeDType::F32 as i32);
        let slice = unsafe { std::slice::from_raw_parts(tensor.data, tensor.byte_len) };
        slice
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    #[test]
    fn test_session_interpreter_and_compiled_2d_4d_and_cached_weights() {
        let mlir_2d = CString::new(
            "module @wadd {\n  func.func @forward(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {\n    \
             %w = stablehlo.constant dense_resource<bias> : tensor<2x3xf32>\n    \
             %y = stablehlo.add %x, %w : tensor<2x3xf32>\n    \
             func.return %y : tensor<2x3xf32>\n  }\n}\n",
        )
        .expect("mlir cstr");

        let weights_path = temp_weights_path("bias.safetensors");
        let mut store = TensorStore::new();
        let ty = TensorType::static_shape(&[2, 3], DType::F32);
        store.insert(TensorEntry::from_f32(
            "bias",
            ty,
            vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        ));
        store
            .save_safetensors_file(&weights_path)
            .expect("save weights");
        let w_cstr = CString::new(weights_path.to_string_lossy().as_ref()).expect("w_cstr");

        for mode_json in [
            r#"{"execution_mode":"interpreter"}"#,
            r#"{"execution_mode":"compiled"}"#,
        ] {
            let cfg_cstr = CString::new(mode_json).expect("cfg");
            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_create(
                    mlir_2d.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    w_cstr.as_ptr(),
                    cfg_cstr.as_ptr(),
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_eq!(rc, 0, "create failed for {mode_json}");
            assert!(!sess.is_null());
            assert!(err.is_null());

            // Check metadata
            let mut meta_ptr: *mut c_char = std::ptr::null_mut();
            let mut meta_err: *mut c_char = std::ptr::null_mut();
            let rc_meta =
                unsafe { castforge_session_metadata(sess, &raw mut meta_ptr, &raw mut meta_err) };
            assert_eq!(rc_meta, 0);
            assert!(meta_err.is_null());
            let meta_val: serde_json::Value =
                serde_json::from_str(&take_c_string(meta_ptr)).expect("meta json");
            assert_eq!(meta_val["function"], "forward");
            assert_eq!(meta_val["inputs"][0]["shape"], serde_json::json!([2, 3]));
            assert_eq!(meta_val["outputs"][0]["shape"], serde_json::json!([2, 3]));
            assert_eq!(meta_val["outputs"][0]["dtype"], "f32");

            // Run twice with binary tensor inputs
            let mut in_bytes = f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            let mut in_shape: [i64; 2] = [2, 3];
            let in_tensor = CastForgeTensor {
                data: in_bytes.as_mut_ptr(),
                byte_len: in_bytes.len(),
                shape: in_shape.as_mut_ptr(),
                rank: 2,
                dtype: CastForgeDType::F32 as i32,
            };
            for _ in 0..2 {
                let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
                let mut out_len: usize = 0;
                let mut run_err: *mut c_char = std::ptr::null_mut();
                let rc_run = unsafe {
                    castforge_session_run(
                        sess,
                        &raw const in_tensor,
                        1,
                        &raw mut out_ptr,
                        &raw mut out_len,
                        &raw mut run_err,
                    )
                };
                assert_eq!(rc_run, 0);
                assert!(run_err.is_null());
                assert_eq!(out_len, 1);
                let out_slice = unsafe { std::slice::from_raw_parts(out_ptr, out_len) };
                assert_eq!(out_slice[0].rank, 2);
                let out_shape = unsafe { std::slice::from_raw_parts(out_slice[0].shape, 2) };
                assert_eq!(out_shape, &[2, 3]);
                assert_eq!(
                    read_f32_tensor(&out_slice[0]),
                    vec![11.0, 22.0, 33.0, 44.0, 55.0, 66.0]
                );
                unsafe { castforge_free_tensors(out_ptr, out_len) };
            }

            unsafe { castforge_session_destroy(sess) };
        }
        let _ = std::fs::remove_file(&weights_path);
        unsafe {
            castforge_session_destroy(std::ptr::null_mut());
            castforge_free_tensors(std::ptr::null_mut(), 0);
        }
    }

    #[test]
    fn test_session_guards_null_aliasing_and_shape_mismatch() {
        let mlir = CString::new(
            "module @m {\n  func.func @add(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>) \
             -> tensor<2x2xf32> {\n    %c = stablehlo.add %a, %b : tensor<2x2xf32>\n    \
             func.return %c : tensor<2x2xf32>\n  }\n}\n",
        )
        .expect("mlir");

        // Null input_mlir
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc_null = unsafe {
            castforge_session_create(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_ne!(rc_null, 0);
        assert!(sess.is_null());
        assert!(!err.is_null());
        unsafe { castforge_free_string(err) };

        // Aliasing output pointers on create
        let mut alias_slot: *mut c_char = std::ptr::null_mut();
        let alias_err_ptr: *mut *mut c_char = &raw mut alias_slot;
        let rc_alias = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                alias_err_ptr.cast::<*mut CastForgeSession>(),
                alias_err_ptr,
            )
        };
        assert_ne!(rc_alias, 0);
        let msg = take_c_string(alias_slot);
        assert!(msg.contains("Aliasing"));

        // Create valid session
        let mut valid_sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut create_err: *mut c_char = std::ptr::null_mut();
        let rc_ok = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut valid_sess,
                &raw mut create_err,
            )
        };
        assert_eq!(rc_ok, 0);
        assert!(create_err.is_null());

        // Aliasing on metadata
        let mut meta_alias: *mut c_char = std::ptr::null_mut();
        let meta_alias_ptr: *mut *mut c_char = &raw mut meta_alias;
        let rc_meta_alias =
            unsafe { castforge_session_metadata(valid_sess, meta_alias_ptr, meta_alias_ptr) };
        assert_ne!(rc_meta_alias, 0);
        assert!(take_c_string(meta_alias).contains("Aliasing"));

        // Aliasing on run
        let mut run_alias: *mut c_char = std::ptr::null_mut();
        let run_alias_ptr: *mut *mut c_char = &raw mut run_alias;
        let mut out_count: usize = 0;
        let rc_run_alias = unsafe {
            castforge_session_run(
                valid_sess,
                std::ptr::null(),
                0,
                run_alias_ptr.cast::<*mut CastForgeTensor>(),
                &raw mut out_count,
                run_alias_ptr,
            )
        };
        assert_ne!(rc_run_alias, 0);
        assert!(take_c_string(run_alias).contains("Aliasing"));

        // Wrong input shape (4x1 instead of 2x2)
        let mut data_a = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let mut data_b = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let mut bad_shape: [i64; 2] = [4, 1];
        let mut good_shape: [i64; 2] = [2, 2];
        let bad_inputs = [
            CastForgeTensor {
                data: data_a.as_mut_ptr(),
                byte_len: data_a.len(),
                shape: bad_shape.as_mut_ptr(),
                rank: 2,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: data_b.as_mut_ptr(),
                byte_len: data_b.len(),
                shape: good_shape.as_mut_ptr(),
                rank: 2,
                dtype: CastForgeDType::F32 as i32,
            },
        ];
        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_len: usize = 99;
        let mut shape_err: *mut c_char = std::ptr::null_mut();
        let rc_shape = unsafe {
            castforge_session_run(
                valid_sess,
                bad_inputs.as_ptr(),
                bad_inputs.len(),
                &raw mut out_ptr,
                &raw mut out_len,
                &raw mut shape_err,
            )
        };
        assert_ne!(rc_shape, 0);
        assert!(out_ptr.is_null());
        assert_eq!(out_len, 0);
        assert!(take_c_string(shape_err).contains("shape mismatch"));

        // Wrong dtype (I32 instead of F32)
        let bad_dtype_inputs = [
            CastForgeTensor {
                data: data_a.as_mut_ptr(),
                byte_len: data_a.len(),
                shape: good_shape.as_mut_ptr(),
                rank: 2,
                dtype: CastForgeDType::I32 as i32,
            },
            CastForgeTensor {
                data: data_b.as_mut_ptr(),
                byte_len: data_b.len(),
                shape: good_shape.as_mut_ptr(),
                rank: 2,
                dtype: CastForgeDType::F32 as i32,
            },
        ];
        let mut dtype_err: *mut c_char = std::ptr::null_mut();
        let rc_dtype = unsafe {
            castforge_session_run(
                valid_sess,
                bad_dtype_inputs.as_ptr(),
                bad_dtype_inputs.len(),
                &raw mut out_ptr,
                &raw mut out_len,
                &raw mut dtype_err,
            )
        };
        assert_ne!(rc_dtype, 0);
        assert!(take_c_string(dtype_err).contains("dtype mismatch"));

        unsafe { castforge_session_destroy(valid_sess) };
    }

    #[test]
    fn test_session_compiled_unaligned_aliased_non_f32_and_dynamic_rejection() {
        // 1. Dynamic shape succeeds in compiled mode via shape-specialized JIT cache
        let dyn_mlir = CString::new(
            "module @dyn {\n\
               func.func @f(%x: tensor<?x4xf32>) -> tensor<?x4xf32> {\n\
                 func.return %x : tensor<?x4xf32>\n\
               }\n\
             }\n",
        )
        .expect("dyn mlir");
        let compiled_cfg = CString::new(r#"{"execution_mode":"compiled"}"#).expect("cfg");
        let mut dyn_sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut dyn_err: *mut c_char = std::ptr::null_mut();
        let rc_dyn = unsafe {
            castforge_session_create(
                dyn_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                compiled_cfg.as_ptr(),
                &raw mut dyn_sess,
                &raw mut dyn_err,
            )
        };
        assert_eq!(
            rc_dyn,
            0,
            "compiled mode should accept dynamic shapes via JIT cache: {}",
            take_c_string(dyn_err)
        );
        assert!(!dyn_sess.is_null());
        unsafe { castforge_session_destroy(dyn_sess) };

        // 2. Unaligned + aliased input pointers in compiled mode
        let add_mlir = CString::new(
            "module @add_mod {\n\
               func.func @add_fn(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
                 %c = stablehlo.add %a, %b : tensor<4xf32>\n\
                 func.return %c : tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("add mlir");
        let mut add_sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc_create = unsafe {
            castforge_session_create(
                add_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                compiled_cfg.as_ptr(),
                &raw mut add_sess,
                &raw mut err,
            )
        };
        assert_eq!(rc_create, 0, "create failed: {}", take_c_string(err));
        assert!(!add_sess.is_null());

        let vals = [1.0_f32, 2.5, -3.0, 4.25];
        let mut padded = vec![0xAAu8; 1 + vals.len() * 4];
        for (i, v) in vals.iter().enumerate() {
            padded[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        let unaligned_ptr = unsafe { padded.as_mut_ptr().add(1) };
        let mut shape = [4_i64];
        let aliased_inputs = [
            CastForgeTensor {
                data: unaligned_ptr,
                byte_len: vals.len() * 4,
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: unaligned_ptr,
                byte_len: vals.len() * 4,
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
        ];
        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_len: usize = 0;
        let rc_run = unsafe {
            castforge_session_run(
                add_sess,
                aliased_inputs.as_ptr(),
                aliased_inputs.len(),
                &raw mut out_ptr,
                &raw mut out_len,
                &raw mut err,
            )
        };
        assert_eq!(rc_run, 0, "run failed: {}", take_c_string(err));
        assert_eq!(out_len, 1);
        let out_bytes = unsafe {
            let t = &*out_ptr;
            std::slice::from_raw_parts(t.data, t.byte_len).to_vec()
        };
        let got: Vec<f32> = out_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(got, vec![2.0, 5.0, -6.0, 8.5]);
        unsafe {
            castforge_free_tensors(out_ptr, out_len);
            castforge_session_destroy(add_sess);
        }

        // 3. Non-f32 dtype (i8) works in both compiled mode and interpreter mode
        let i8_mlir = CString::new(
            "module @i8_mod {\n\
               func.func @add_i8(%a: tensor<4xi8>, %b: tensor<4xi8>) -> tensor<4xi8> {\n\
                 %c = stablehlo.add %a, %b : tensor<4xi8>\n\
                 func.return %c : tensor<4xi8>\n\
               }\n\
             }\n",
        )
        .expect("i8 mlir");
        let mut i8_compiled_sess: *mut CastForgeSession = std::ptr::null_mut();
        let rc_i8_compiled = unsafe {
            castforge_session_create(
                i8_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                compiled_cfg.as_ptr(),
                &raw mut i8_compiled_sess,
                &raw mut err,
            )
        };
        assert_eq!(
            rc_i8_compiled,
            0,
            "compiled mode must accept native i8 tensors: {}",
            take_c_string(err)
        );
        assert!(!i8_compiled_sess.is_null());

        let mut i8_sess: *mut CastForgeSession = std::ptr::null_mut();
        let rc_i8 = unsafe {
            castforge_session_create(
                i8_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut i8_sess,
                &raw mut err,
            )
        };
        assert_eq!(
            rc_i8,
            0,
            "i8 interpreter create failed: {}",
            take_c_string(err)
        );
        let mut a_i8 = [10i8 as u8, 20i8 as u8, (-5i8) as u8, 7i8 as u8];
        let mut b_i8 = [1i8 as u8, 2i8 as u8, 10i8 as u8, (-3i8) as u8];
        let i8_inputs = [
            CastForgeTensor {
                data: a_i8.as_mut_ptr(),
                byte_len: a_i8.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::I8 as i32,
            },
            CastForgeTensor {
                data: b_i8.as_mut_ptr(),
                byte_len: b_i8.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::I8 as i32,
            },
        ];
        let mut i8_comp_out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut i8_comp_out_len: usize = 0;
        let rc_i8_comp_run = unsafe {
            castforge_session_run(
                i8_compiled_sess,
                i8_inputs.as_ptr(),
                i8_inputs.len(),
                &raw mut i8_comp_out_ptr,
                &raw mut i8_comp_out_len,
                &raw mut err,
            )
        };
        assert_eq!(
            rc_i8_comp_run,
            0,
            "i8 compiled run failed: {}",
            take_c_string(err)
        );
        assert_eq!(i8_comp_out_len, 1);
        let i8_comp_got: Vec<i8> = unsafe {
            let t = &*i8_comp_out_ptr;
            assert_eq!(t.dtype, CastForgeDType::I8 as i32);
            std::slice::from_raw_parts(t.data, t.byte_len)
                .iter()
                .map(|&b| b as i8)
                .collect()
        };
        assert_eq!(i8_comp_got, vec![11i8, 22, 5, 4]);
        unsafe {
            castforge_free_tensors(i8_comp_out_ptr, i8_comp_out_len);
            castforge_session_destroy(i8_compiled_sess);
        }
        let mut i8_out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut i8_out_len: usize = 0;
        let rc_i8_run = unsafe {
            castforge_session_run(
                i8_sess,
                i8_inputs.as_ptr(),
                i8_inputs.len(),
                &raw mut i8_out_ptr,
                &raw mut i8_out_len,
                &raw mut err,
            )
        };
        assert_eq!(rc_i8_run, 0, "i8 run failed: {}", take_c_string(err));
        assert_eq!(i8_out_len, 1);
        let i8_out_bytes = unsafe {
            let t = &*i8_out_ptr;
            assert_eq!(t.dtype, CastForgeDType::I8 as i32);
            assert_eq!(t.byte_len, 4);
            std::slice::from_raw_parts(t.data, t.byte_len).to_vec()
        };
        let i8_got: Vec<i8> = i8_out_bytes.into_iter().map(|b| b as i8).collect();
        assert_eq!(i8_got, vec![11, 22, 5, 4]);
        unsafe {
            castforge_free_tensors(i8_out_ptr, i8_out_len);
            castforge_session_destroy(i8_sess);
        }
    }

    #[test]
    fn test_session_create_rejects_unsupported_dtypes() {
        let cases = [
            (
                "module @m {\n  func.func @f(%x: tensor<4xf8E4M3FN>) -> tensor<4xf32> {\n    \
                 %c = stablehlo.constant dense<1.0> : tensor<4xf32>\n    \
                 func.return %c : tensor<4xf32>\n  }\n}\n",
                "f8E4M3FN",
                "x",
            ),
            (
                "module @m {\n  func.func @f(%x: tensor<4xf32>) -> tensor<4xf8E5M2> {\n    \
                 %y = stablehlo.convert %x : (tensor<4xf32>) -> tensor<4xf8E5M2>\n    \
                 func.return %y : tensor<4xf8E5M2>\n  }\n}\n",
                "f8E5M2",
                "output_0",
            ),
            (
                "module @m {\n  func.func @f(%x: tensor<4xi4>) -> tensor<4xi4> {\n    \
                 func.return %x : tensor<4xi4>\n  }\n}\n",
                "i4",
                "x",
            ),
            (
                "module @m {\n  func.func @f(%q: tensor<4x!quant.uniform<i8:f32, 0.5:0>>) \
                 -> tensor<4xf32> {\n    \
                 %y = stablehlo.uniform_dequantize %q : \
                 (tensor<4x!quant.uniform<i8:f32, 0.5:0>>) -> tensor<4xf32>\n    \
                 func.return %y : tensor<4xf32>\n  }\n}\n",
                "quant_uniform",
                "q",
            ),
        ];

        for (src, expected_dtype, expected_param) in cases {
            let mlir = CString::new(src).expect("mlir cstr");
            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_create(
                    mlir.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_eq!(
                rc,
                CastForgeStatus::Unsupported.as_i32(),
                "expected CASTFORGE_ERR_UNSUPPORTED for {expected_dtype}"
            );
            assert!(sess.is_null());
            let msg = take_c_string(err);
            assert!(
                msg.contains(expected_dtype),
                "error should mention dtype `{expected_dtype}`, got: {msg}"
            );
            assert!(
                msg.contains(expected_param),
                "error should mention param `{expected_param}`, got: {msg}"
            );
        }
    }

    #[test]
    fn test_bytes_f32_roundtrip_and_unsupported_dtype_errors() {
        for unsupported in [
            CastForgeDType::F8E4M3FN,
            CastForgeDType::F8E5M2,
            CastForgeDType::I4,
            CastForgeDType::U4,
            CastForgeDType::QuantUniform,
        ] {
            let err_in = bytes_to_f32_vec(&[0x3c, 0x40], unsupported, false, 0, "x")
                .expect_err("bytes_to_f32_vec must reject unsupported dtype");
            assert!(err_in.contains(unsupported.as_str()));

            let err_out = f32_slice_to_bytes(&[1.0, 2.0], unsupported, false, 0, "y")
                .expect_err("f32_slice_to_bytes must reject unsupported dtype");
            assert!(err_out.contains(unsupported.as_str()));
        }

        let cases: &[(CastForgeDType, &[f32])] = &[
            (CastForgeDType::F32, &[-2.5, 0.0, 3.25]),
            (CastForgeDType::F64, &[-2.5, 0.0, 3.25]),
            (CastForgeDType::F16, &[-2.0, 0.0, 1.5]),
            (CastForgeDType::BF16, &[-2.0, 0.0, 1.5]),
            (CastForgeDType::I1, &[0.0, 1.0, 0.0]),
            (CastForgeDType::I8, &[-12.0, 0.0, 42.0]),
            (CastForgeDType::I16, &[-1024.0, 0.0, 2048.0]),
            (CastForgeDType::I32, &[-100_000.0, 0.0, 100_000.0]),
            (CastForgeDType::I64, &[-100_000.0, 0.0, 100_000.0]),
            (CastForgeDType::U8, &[0.0, 7.0, 255.0]),
            (CastForgeDType::U16, &[0.0, 512.0, 65535.0]),
            (CastForgeDType::U32, &[0.0, 1024.0, 1_000_000.0]),
            (CastForgeDType::U64, &[0.0, 1024.0, 1_000_000.0]),
            (CastForgeDType::Index, &[-5.0, 0.0, 99.0]),
        ];

        for &(dtype, vals) in cases {
            let allow_lossy = dtype == CastForgeDType::F64;
            let encoded = f32_slice_to_bytes(vals, dtype, allow_lossy, 0, "out")
                .expect("encode supported dtype");
            assert_eq!(encoded.len(), vals.len() * dtype.byte_size());
            let decoded = bytes_to_f32_vec(&encoded, dtype, allow_lossy, 0, "in")
                .expect("decode supported dtype");
            assert_eq!(decoded, vals, "round-trip mismatch for {dtype:?}");
        }
    }

    #[test]
    fn test_session_dynamic_and_symbolic_output_shape_resolution() {
        // 1. Dynamic single-axis tensor<?x4xf32>
        let dyn_mlir = CString::new(
            "module @dyn {\n\
               func.func @neg_dyn(%x: tensor<?x4xf32>) -> tensor<?x4xf32> {\n\
                 %y = stablehlo.negate %x : tensor<?x4xf32>\n\
                 func.return %y : tensor<?x4xf32>\n\
               }\n\
             }\n",
        )
        .expect("dyn mlir");
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                dyn_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "create failed: {}", take_c_string(err));

        let vals: Vec<f32> = (1..=12).map(|v| v as f32).collect();
        let mut in_bytes = f32_bytes(&vals);
        let mut in_shape: [i64; 2] = [3, 4];
        let in_tensor = CastForgeTensor {
            data: in_bytes.as_mut_ptr(),
            byte_len: in_bytes.len(),
            shape: in_shape.as_mut_ptr(),
            rank: 2,
            dtype: CastForgeDType::F32 as i32,
        };
        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_len: usize = 0;
        let rc_run = unsafe {
            castforge_session_run(
                sess,
                &raw const in_tensor,
                1,
                &raw mut out_ptr,
                &raw mut out_len,
                &raw mut err,
            )
        };
        assert_eq!(rc_run, 0, "run failed: {}", take_c_string(err));
        assert_eq!(out_len, 1);
        let out_t = unsafe { &*out_ptr };
        assert_eq!(out_t.rank, 2);
        let out_shape = unsafe { std::slice::from_raw_parts(out_t.shape, out_t.rank) };
        assert_eq!(out_shape, &[3, 4]);
        let expected: Vec<f32> = vals.iter().map(|v| -v).collect();
        assert_eq!(read_f32_tensor(out_t), expected);
        unsafe {
            castforge_free_tensors(out_ptr, out_len);
            castforge_session_destroy(sess);
        }

        // 2. Symbolic dimensions tensor<Nx4xf32> and multi-symbolic tensor<NxMxf32>
        for (src, shape_in) in [
            (
                "module @sym1 {\n\
                   func.func @id(%x: tensor<Nx4xf32>) -> tensor<Nx4xf32> {\n\
                     func.return %x : tensor<Nx4xf32>\n\
                   }\n\
                 }\n",
                [2_i64, 4],
            ),
            (
                "module @sym2 {\n\
                   func.func @id(%x: tensor<NxMxf32>) -> tensor<NxMxf32> {\n\
                     func.return %x : tensor<NxMxf32>\n\
                   }\n\
                 }\n",
                [2_i64, 3],
            ),
        ] {
            let mlir = CString::new(src).expect("sym mlir");
            let mut sym_sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut sym_err: *mut c_char = std::ptr::null_mut();
            let rc_s = unsafe {
                castforge_session_create(
                    mlir.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &raw mut sym_sess,
                    &raw mut sym_err,
                )
            };
            assert_eq!(rc_s, 0, "sym create failed: {}", take_c_string(sym_err));

            let n_elems = (shape_in[0] * shape_in[1]) as usize;
            let s_vals: Vec<f32> = (0..n_elems).map(|i| i as f32).collect();
            let mut s_bytes = f32_bytes(&s_vals);
            let mut s_shape = shape_in;
            let s_in = CastForgeTensor {
                data: s_bytes.as_mut_ptr(),
                byte_len: s_bytes.len(),
                shape: s_shape.as_mut_ptr(),
                rank: 2,
                dtype: CastForgeDType::F32 as i32,
            };
            let mut s_out: *mut CastForgeTensor = std::ptr::null_mut();
            let mut s_out_len: usize = 0;
            let rc_r = unsafe {
                castforge_session_run(
                    sym_sess,
                    &raw const s_in,
                    1,
                    &raw mut s_out,
                    &raw mut s_out_len,
                    &raw mut sym_err,
                )
            };
            assert_eq!(rc_r, 0, "sym run failed: {}", take_c_string(sym_err));
            let t = unsafe { &*s_out };
            let got_shape = unsafe { std::slice::from_raw_parts(t.shape, t.rank) };
            assert_eq!(got_shape, &shape_in);
            assert_eq!(read_f32_tensor(t), s_vals);
            unsafe {
                castforge_free_tensors(s_out, s_out_len);
                castforge_session_destroy(sym_sess);
            }
        }
    }

    #[test]
    fn test_session_ambiguous_and_indivisible_dynamic_outputs_fail() {
        // Ambiguous multi-dynamic output tensor<?x?xf32> must return CASTFORGE_ERR
        let ambig_mlir = CString::new(
            "module @ambig {\n\
               func.func @id(%x: tensor<?x?xf32>) -> tensor<?x?xf32> {\n\
                 func.return %x : tensor<?x?xf32>\n\
               }\n\
             }\n",
        )
        .expect("ambig mlir");
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                ambig_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "create failed: {}", take_c_string(err));

        let mut in_bytes = f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mut in_shape: [i64; 2] = [2, 3];
        let in_tensor = CastForgeTensor {
            data: in_bytes.as_mut_ptr(),
            byte_len: in_bytes.len(),
            shape: in_shape.as_mut_ptr(),
            rank: 2,
            dtype: CastForgeDType::F32 as i32,
        };
        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_len: usize = 0;
        let rc_run = unsafe {
            castforge_session_run(
                sess,
                &raw const in_tensor,
                1,
                &raw mut out_ptr,
                &raw mut out_len,
                &raw mut err,
            )
        };
        assert_eq!(
            rc_run,
            CastForgeStatus::Runtime.as_i32(),
            "ambiguous multi-dynamic output must fail"
        );
        assert!(out_ptr.is_null());
        assert_eq!(out_len, 0);
        let msg = take_c_string(err);
        assert!(
            msg.contains("unresolved dynamic"),
            "unexpected error: {msg}"
        );
        unsafe { castforge_session_destroy(sess) };

        // Indivisible dynamic element count and zero-sized known axis in resolve_output_shape
        let spec_div = SessionTensorSpec {
            name: "output_0".to_string(),
            shape: vec![-1, 4],
            dims: vec![Dim::Dynamic, Dim::Static(4)],
            dtype: "f32".to_string(),
            dtype_code: CastForgeDType::F32 as i32,
            num_elements: 0,
            byte_len: 0,
        };
        let err_div = resolve_output_shape(&spec_div, 6, &HashMap::new())
            .expect_err("indivisible element count must fail");
        assert!(err_div.contains("not divisible"));

        let spec_zero = SessionTensorSpec {
            name: "output_0".to_string(),
            shape: vec![-1, 0],
            dims: vec![Dim::Dynamic, Dim::Static(0)],
            dtype: "f32".to_string(),
            dtype_code: CastForgeDType::F32 as i32,
            num_elements: 0,
            byte_len: 0,
        };
        let err_zero = resolve_output_shape(&spec_zero, 0, &HashMap::new())
            .expect_err("zero-sized known axis with dynamic dim must fail");
        assert!(err_zero.contains("zero-sized"));
    }

    #[test]
    fn test_session_symbolic_dim_mismatch_across_inputs_errors() {
        let mlir = CString::new(
            "module @sym_mismatch {\n  \
             func.func @add(%a: tensor<\"B\"x2xf32>, %b: tensor<\"B\"x2xf32>) \
             -> tensor<\"B\"x2xf32> {\n    \
             %y = stablehlo.add %a, %b : tensor<\"B\"x2xf32>\n    \
             func.return %y : tensor<\"B\"x2xf32>\n  }\n}\n",
        )
        .expect("mlir cstr");

        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "create failed: {}", take_c_string(err));
        assert!(!sess.is_null());

        let mut a_bytes = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let mut a_shape: [i64; 2] = [2, 2];
        let mut b_bytes = f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mut b_shape: [i64; 2] = [3, 2];
        let inputs = [
            CastForgeTensor {
                data: a_bytes.as_mut_ptr(),
                byte_len: a_bytes.len(),
                shape: a_shape.as_mut_ptr(),
                rank: 2,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: b_bytes.as_mut_ptr(),
                byte_len: b_bytes.len(),
                shape: b_shape.as_mut_ptr(),
                rank: 2,
                dtype: CastForgeDType::F32 as i32,
            },
        ];
        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_len: usize = 0;
        let mut run_err: *mut c_char = std::ptr::null_mut();
        let rc_run = unsafe {
            castforge_session_run(
                sess,
                inputs.as_ptr(),
                inputs.len(),
                &raw mut out_ptr,
                &raw mut out_len,
                &raw mut run_err,
            )
        };
        assert_eq!(
            rc_run,
            CastForgeStatus::InvalidArgument.as_i32(),
            "expected symbolic dim mismatch error"
        );
        assert!(out_ptr.is_null());
        assert_eq!(out_len, 0);
        let msg = take_c_string(run_err);
        assert!(
            msg.contains("symbolic dimension") && msg.contains("mismatch"),
            "unexpected mismatch error: {msg}"
        );
        unsafe { castforge_session_destroy(sess) };
    }

    #[test]
    fn test_session_single_file_weights_survive_temp_file_deletion() {
        let mlir = CString::new(
            "module @cached_w {\n  func.func @add_bias(%x: tensor<4xf32>) -> tensor<4xf32> {\n    \
             %w = stablehlo.constant dense_resource<bias> : tensor<4xf32>\n    \
             %y = stablehlo.add %x, %w : tensor<4xf32>\n    \
             func.return %y : tensor<4xf32>\n  }\n}\n",
        )
        .expect("mlir cstr");

        let weights_path = temp_weights_path("ephemeral_bias.safetensors");
        let mut store = TensorStore::new();
        let ty = TensorType::static_shape(&[4], DType::F32);
        store.insert(TensorEntry::from_f32(
            "bias",
            ty,
            vec![5.0, 10.0, 15.0, 20.0],
        ));
        store
            .save_safetensors_file(&weights_path)
            .expect("save weights");
        let w_cstr = CString::new(weights_path.to_string_lossy().as_ref()).expect("w_cstr");

        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                w_cstr.as_ptr(),
                std::ptr::null(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0);
        assert!(err.is_null());
        assert!(!sess.is_null());

        // Delete the temporary .safetensors file before running inference.
        std::fs::remove_file(&weights_path).expect("remove temp weights");
        assert!(!weights_path.exists());

        let mut in_bytes = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let mut in_shape: [i64; 1] = [4];
        let in_tensor = CastForgeTensor {
            data: in_bytes.as_mut_ptr(),
            byte_len: in_bytes.len(),
            shape: in_shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        };
        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_len: usize = 0;
        let mut run_err: *mut c_char = std::ptr::null_mut();
        let rc_run = unsafe {
            castforge_session_run(
                sess,
                &raw const in_tensor,
                1,
                &raw mut out_ptr,
                &raw mut out_len,
                &raw mut run_err,
            )
        };
        assert_eq!(rc_run, 0);
        assert!(run_err.is_null());
        assert_eq!(out_len, 1);
        let out_slice = unsafe { std::slice::from_raw_parts(out_ptr, out_len) };
        assert_eq!(read_f32_tensor(&out_slice[0]), vec![6.0, 12.0, 18.0, 24.0]);

        unsafe {
            castforge_free_tensors(out_ptr, out_len);
            castforge_session_destroy(sess);
        }
    }

    #[test]
    fn test_session_intra_op_num_threads_config_and_compiled_execution() {
        let parsed2 =
            parse_session_config(r#"{"execution_mode": "compiled", "intra_op_num_threads": 2}"#)
                .expect("valid session config");
        assert_eq!(parsed2.mode, ExecutionMode::Compiled);
        assert!(parsed2.target_cfg.parallel);
        assert_eq!(parsed2.target_cfg.intra_op_num_threads, Some(2));

        let parsed1 =
            parse_session_config(r#"{"execution_mode": "compiled", "intra_op_num_threads": 1}"#)
                .expect("single-thread session config");
        assert!(!parsed1.target_cfg.parallel);
        assert_eq!(parsed1.target_cfg.intra_op_num_threads, Some(1));

        let err0 = parse_session_config(r#"{"intra_op_num_threads": 0}"#)
            .expect_err("zero threads must fail");
        assert!(err0.contains("Invalid intra-op thread count 0"), "{err0}");

        let mlir = CString::new(
            "module @sess_thr {\n  func.func @gemm(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> \
             tensor<4x4xf32> {\n    %c = stablehlo.dot_general %a, %b, \
             contracting_dims = [1] x [0] : (tensor<4x4xf32>, tensor<4x4xf32>) -> \
             tensor<4x4xf32>\n    func.return %c : tensor<4x4xf32>\n  }\n}\n",
        )
        .expect("mlir");

        for cfg_json in [
            r#"{"execution_mode": "compiled", "intra_op_num_threads": 1}"#,
            r#"{"execution_mode": "compiled", "intra_op_num_threads": 2}"#,
        ] {
            let cfg_c = CString::new(cfg_json).expect("cfg");
            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_create(
                    mlir.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg_c.as_ptr(),
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_eq!(rc, 0, "failed for {cfg_json}");
            assert!(err.is_null());
            assert!(!sess.is_null());

            // Identity * [1..16] = [1..16]
            let mut a_bytes = f32_bytes(&[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]);
            let b_vals: Vec<f32> = (1..=16).map(|i| i as f32).collect();
            let mut b_bytes = f32_bytes(&b_vals);
            let mut shape: [i64; 2] = [4, 4];
            let inputs = [
                CastForgeTensor {
                    data: a_bytes.as_mut_ptr(),
                    byte_len: a_bytes.len(),
                    shape: shape.as_mut_ptr(),
                    rank: 2,
                    dtype: CastForgeDType::F32 as i32,
                },
                CastForgeTensor {
                    data: b_bytes.as_mut_ptr(),
                    byte_len: b_bytes.len(),
                    shape: shape.as_mut_ptr(),
                    rank: 2,
                    dtype: CastForgeDType::F32 as i32,
                },
            ];
            let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
            let mut out_len: usize = 0;
            let mut run_err: *mut c_char = std::ptr::null_mut();
            let rc_run = unsafe {
                castforge_session_run(
                    sess,
                    inputs.as_ptr(),
                    inputs.len(),
                    &raw mut out_ptr,
                    &raw mut out_len,
                    &raw mut run_err,
                )
            };
            assert_eq!(rc_run, 0);
            assert!(run_err.is_null());
            assert_eq!(out_len, 1);
            let out_slice = unsafe { std::slice::from_raw_parts(out_ptr, out_len) };
            assert_eq!(read_f32_tensor(&out_slice[0]), b_vals);
            unsafe {
                castforge_free_tensors(out_ptr, out_len);
                castforge_session_destroy(sess);
            }
        }
    }

    #[test]
    fn test_prepare_compiled_inputs_aligned_unaligned_aliased_empty_and_non_f32() {
        let shape = [4_i64];
        let a_vals = [1.0_f32, 2.0, 3.0, 4.0];
        let b_vals = [10.0_f32, 20.0, 30.0, 40.0];
        let a_bytes = unsafe {
            std::slice::from_raw_parts(a_vals.as_ptr().cast::<u8>(), size_of_val(&a_vals))
        };
        let b_bytes = unsafe {
            std::slice::from_raw_parts(b_vals.as_ptr().cast::<u8>(), size_of_val(&b_vals))
        };

        // 1. Aligned, non-aliasing f32 inputs take the zero-copy Direct path on little-endian.
        let prepared = prepare_compiled_inputs(&[
            (a_bytes, &shape, CastForgeDType::F32),
            (b_bytes, &shape, CastForgeDType::F32),
        ])
        .expect("prepare aligned inputs");
        assert_eq!(prepared.len(), 2);
        let dummies = [0u64; 8];
        if cfg!(target_endian = "little") {
            assert!(matches!(prepared[0], CompiledInput::Direct(_)));
            assert!(matches!(prepared[1], CompiledInput::Direct(_)));
            assert_eq!(
                prepared[0].as_kernel_ptr(&dummies[0]),
                a_bytes.as_ptr().cast::<c_void>()
            );
            assert_eq!(
                prepared[1].as_kernel_ptr(&dummies[1]),
                b_bytes.as_ptr().cast::<c_void>()
            );
        }

        // 2. Unaligned f32 input falls back to an 8-byte-aligned Staged buffer.
        let mut padded = vec![0xCCu8; 1 + a_bytes.len()];
        padded[1..].copy_from_slice(a_bytes);
        let unaligned = &padded[1..];
        assert!(!unaligned.as_ptr().cast::<f32>().is_aligned());
        let prep_unaligned = prepare_compiled_inputs(&[(unaligned, &shape, CastForgeDType::F32)])
            .expect("prepare unaligned");
        assert!(matches!(prep_unaligned[0], CompiledInput::Staged(_)));
        let unaligned_ptr = prep_unaligned[0].as_kernel_ptr(&dummies[0]);
        assert_ne!(unaligned_ptr, unaligned.as_ptr().cast::<c_void>());
        assert!(unaligned_ptr.cast::<f32>().is_aligned());
        let staged_f32 = unsafe { std::slice::from_raw_parts(unaligned_ptr.cast::<f32>(), 4) };
        assert_eq!(staged_f32, &a_vals);

        // 3. Exact aliased aligned inputs: first stays Direct, second is Staged.
        let prep_exact_alias = prepare_compiled_inputs(&[
            (a_bytes, &shape, CastForgeDType::F32),
            (a_bytes, &shape, CastForgeDType::F32),
        ])
        .expect("prepare exact alias");
        if cfg!(target_endian = "little") {
            assert!(matches!(prep_exact_alias[0], CompiledInput::Direct(_)));
        }
        assert!(matches!(prep_exact_alias[1], CompiledInput::Staged(_)));
        let alias_ptr = prep_exact_alias[1].as_kernel_ptr(&dummies[1]);
        assert_ne!(prep_exact_alias[0].as_kernel_ptr(&dummies[0]), alias_ptr);
        let alias_f32 = unsafe { std::slice::from_raw_parts(alias_ptr.cast::<f32>(), 4) };
        assert_eq!(alias_f32, &a_vals);

        // 4. Partially overlapping vs adjacent slices of the same aligned buffer.
        let combined = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let combined_bytes = unsafe {
            std::slice::from_raw_parts(combined.as_ptr().cast::<u8>(), size_of_val(&combined))
        };
        let slice_0_4 = &combined_bytes[0..16];
        let slice_2_6 = &combined_bytes[8..24];
        let slice_4_8 = &combined_bytes[16..32];

        let prep_partial = prepare_compiled_inputs(&[
            (slice_0_4, &shape, CastForgeDType::F32),
            (slice_2_6, &shape, CastForgeDType::F32),
        ])
        .expect("prepare partial overlap");
        if cfg!(target_endian = "little") {
            assert!(matches!(prep_partial[0], CompiledInput::Direct(_)));
        }
        assert!(matches!(prep_partial[1], CompiledInput::Staged(_)));
        let partial_f32 = unsafe {
            std::slice::from_raw_parts(prep_partial[1].as_kernel_ptr(&dummies[1]).cast::<f32>(), 4)
        };
        assert_eq!(partial_f32, &[3.0, 4.0, 5.0, 6.0]);

        let prep_adjacent = prepare_compiled_inputs(&[
            (slice_0_4, &shape, CastForgeDType::F32),
            (slice_4_8, &shape, CastForgeDType::F32),
        ])
        .expect("prepare adjacent");
        if cfg!(target_endian = "little") {
            assert!(matches!(prep_adjacent[0], CompiledInput::Direct(_)));
            assert!(matches!(prep_adjacent[1], CompiledInput::Direct(_)));
        }

        // 5. Zero-element tensors use Empty without staging and get distinct aligned pointers.
        let zero_shape = [0_i64];
        let prep_empty = prepare_compiled_inputs(&[
            (&[], &zero_shape, CastForgeDType::F32),
            (&[], &zero_shape, CastForgeDType::F32),
        ])
        .expect("prepare empty");
        assert!(matches!(prep_empty[0], CompiledInput::Empty));
        assert!(matches!(prep_empty[1], CompiledInput::Empty));
        let p0 = prep_empty[0].as_kernel_ptr(&dummies[0]);
        let p1 = prep_empty[1].as_kernel_ptr(&dummies[1]);
        assert!(!p0.is_null() && !p1.is_null());
        assert_ne!(p0, p1);
        assert!(p0.cast::<f32>().is_aligned() && p1.cast::<f32>().is_aligned());

        // 6. Native non-F32 types: aligned i8 stays Direct; non-canonical i1 stages to 0/1.
        let i8_raw = [1i8 as u8, (-2i8) as u8, 3i8 as u8, 4i8 as u8];
        let prep_i8 = prepare_compiled_inputs(&[(&i8_raw, &shape, CastForgeDType::I8)])
            .expect("prepare native i8");
        assert!(matches!(prep_i8[0], CompiledInput::Direct(_)));

        let non_canon_bool = [0u8, 2u8, 1u8, 255u8];
        let prep_bool = prepare_compiled_inputs(&[(&non_canon_bool, &shape, CastForgeDType::I1)])
            .expect("prepare non-canonical bool");
        assert!(matches!(prep_bool[0], CompiledInput::Staged(_)));
        let staged_bool = unsafe {
            std::slice::from_raw_parts(prep_bool[0].as_kernel_ptr(&dummies[0]).cast::<u8>(), 4)
        };
        assert_eq!(staged_bool, &[0u8, 1u8, 1u8, 1u8]);
    }

    #[test]
    fn test_compiled_session_run_aligned_partial_overlap_and_bulk_f32_copy() {
        // Bulk f32 conversion roundtrip with empty, aligned, and unaligned buffers.
        let empty_in =
            bytes_to_f32_vec(&[], CastForgeDType::F32, false, 0, "x").expect("empty bytes_to_f32");
        assert!(empty_in.is_empty());
        let empty_out = f32_slice_to_bytes(&[], CastForgeDType::F32, false, 0, "y")
            .expect("empty f32_to_bytes");
        assert!(empty_out.is_empty());

        let special = [
            -0.0_f32,
            0.0,
            1.5,
            -42.25,
            f32::MIN,
            f32::MAX,
            f32::MIN_POSITIVE,
        ];
        let encoded = f32_slice_to_bytes(&special, CastForgeDType::F32, false, 0, "y")
            .expect("encode special");
        let mut padded = vec![0x5Au8; 1 + encoded.len()];
        padded[1..].copy_from_slice(&encoded);
        let decoded = bytes_to_f32_vec(&padded[1..], CastForgeDType::F32, false, 0, "x")
            .expect("decode unaligned");
        for (got, exp) in decoded.iter().zip(special.iter()) {
            assert_eq!(got.to_bits(), exp.to_bits());
        }

        // End-to-end compiled session with aligned non-aliasing and partially overlapping slices.
        let add_mlir = CString::new(
            "module @add_mod {\n\
               func.func @add_fn(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
                 %c = stablehlo.add %a, %b : tensor<4xf32>\n\
                 func.return %c : tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("add mlir");
        let cfg = CString::new(r#"{"execution_mode":"compiled"}"#).expect("cfg");
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                add_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "create failed: {}", take_c_string(err));

        let mut buf = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut shape = [4_i64];
        let base_ptr = buf.as_mut_ptr().cast::<u8>();

        // Partially overlapping: buf[0..4] + buf[2..6] = [4, 6, 8, 10]
        let overlap_inputs = [
            CastForgeTensor {
                data: base_ptr,
                byte_len: 16,
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: unsafe { base_ptr.add(8) },
                byte_len: 16,
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
        ];
        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_len: usize = 0;
        let rc_run = unsafe {
            castforge_session_run(
                sess,
                overlap_inputs.as_ptr(),
                overlap_inputs.len(),
                &raw mut out_ptr,
                &raw mut out_len,
                &raw mut err,
            )
        };
        assert_eq!(rc_run, 0, "overlap run failed: {}", take_c_string(err));
        assert_eq!(out_len, 1);
        let out_t = unsafe { &*out_ptr };
        assert_eq!(read_f32_tensor(out_t), vec![4.0, 6.0, 8.0, 10.0]);
        unsafe { castforge_free_tensors(out_ptr, out_len) };

        // Aligned non-aliasing: [1, 2, 3, 4] + [10, 20, 30, 40] = [11, 22, 33, 44]
        let mut rhs = [10.0_f32, 20.0, 30.0, 40.0];
        let aligned_inputs = [
            CastForgeTensor {
                data: base_ptr,
                byte_len: 16,
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: rhs.as_mut_ptr().cast::<u8>(),
                byte_len: 16,
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
        ];
        let rc_aligned = unsafe {
            castforge_session_run(
                sess,
                aligned_inputs.as_ptr(),
                aligned_inputs.len(),
                &raw mut out_ptr,
                &raw mut out_len,
                &raw mut err,
            )
        };
        assert_eq!(rc_aligned, 0, "aligned run failed: {}", take_c_string(err));
        assert_eq!(out_len, 1);
        let out_t2 = unsafe { &*out_ptr };
        assert_eq!(read_f32_tensor(out_t2), vec![11.0, 22.0, 33.0, 44.0]);
        unsafe { castforge_free_tensors(out_ptr, out_len) };

        // Unaligned f32 input pointer: [1, 2, 3, 4] + [10, 20, 30, 40] = [11, 22, 33, 44]
        let lhs_bytes = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let mut unaligned_lhs = vec![0xAAu8; 1 + lhs_bytes.len()];
        unaligned_lhs[1..17].copy_from_slice(&lhs_bytes);
        assert!(!unaligned_lhs[1..].as_ptr().cast::<f32>().is_aligned());
        let unaligned_inputs = [
            CastForgeTensor {
                data: unaligned_lhs[1..].as_mut_ptr(),
                byte_len: 16,
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: rhs.as_mut_ptr().cast::<u8>(),
                byte_len: 16,
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
        ];
        let rc_unaligned = unsafe {
            castforge_session_run(
                sess,
                unaligned_inputs.as_ptr(),
                unaligned_inputs.len(),
                &raw mut out_ptr,
                &raw mut out_len,
                &raw mut err,
            )
        };
        assert_eq!(
            rc_unaligned,
            0,
            "unaligned run failed: {}",
            take_c_string(err)
        );
        assert_eq!(out_len, 1);
        let out_t3 = unsafe { &*out_ptr };
        assert_eq!(read_f32_tensor(out_t3), vec![11.0, 22.0, 33.0, 44.0]);
        unsafe {
            castforge_free_tensors(out_ptr, out_len);
            castforge_session_destroy(sess);
        }
    }

    #[test]
    fn test_wgpu_session_rejects_unsupported_dtypes_and_accepts_typed_io() {
        let cfg = CString::new(r#"{"execution_mode":"wgpu"}"#).expect("cfg");
        // Verify unsupported session dtypes (e.g., i4, f8E4M3FN) are rejected before GPU compile.
        let unsupported_input_cases = [
            (
                "i4",
                "module @m { func.func @f(%a: tensor<4xi4>, %b: tensor<4xi4>) -> tensor<4xi4> \
                 { %c = stablehlo.add %a, %b : tensor<4xi4> func.return %c : tensor<4xi4> } }",
            ),
            (
                "f8E4M3FN",
                "module @m { func.func @f(%a: tensor<4xf8E4M3FN>, %b: tensor<4xf8E4M3FN>) -> \
                 tensor<4xf8E4M3FN> { %c = stablehlo.add %a, %b : tensor<4xf8E4M3FN> \
                 func.return %c : tensor<4xf8E4M3FN> } }",
            ),
        ];
        for (dtype_label, mlir) in unsupported_input_cases {
            let mlir_c = CString::new(mlir).expect("mlir");
            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_create(
                    mlir_c.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg.as_ptr(),
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_ne!(rc, 0, "expected {dtype_label} input to be rejected");
            assert!(sess.is_null());
            let msg = take_c_string(err);
            assert!(msg.contains("input 0"), "missing input index: {msg}");
            assert!(msg.contains("a"), "missing tensor name: {msg}");
            assert!(msg.contains(dtype_label), "missing dtype: {msg}");
        }

        let unsupported_output_cases = [
            (
                "i4",
                "module @m { func.func @f(%x: tensor<4xf32>) -> tensor<4xi4> \
                 { %y = stablehlo.convert %x : (tensor<4xf32>) -> tensor<4xi4> \
                 func.return %y : tensor<4xi4> } }",
            ),
            (
                "f8E4M3FN",
                "module @m { func.func @f(%x: tensor<4xf32>) -> tensor<4xf8E4M3FN> \
                 { %y = stablehlo.convert %x : (tensor<4xf32>) -> tensor<4xf8E4M3FN> \
                 func.return %y : tensor<4xf8E4M3FN> } }",
            ),
        ];
        for (dtype_label, mlir) in unsupported_output_cases {
            let mlir_c = CString::new(mlir).expect("mlir");
            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_create(
                    mlir_c.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg.as_ptr(),
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_ne!(rc, 0, "expected {dtype_label} output to be rejected");
            assert!(sess.is_null());
            let msg = take_c_string(err);
            assert!(msg.contains("output 0"), "missing output index: {msg}");
            assert!(msg.contains("output_0"), "missing output name: {msg}");
            assert!(msg.contains(dtype_label), "missing dtype: {msg}");
        }

        // Verify supported non-f32 dtypes (i32, ui32, i64) pass validation and create
        // wgpu sessions by default, while f64 requires allow_lossy_narrowing: true.
        #[cfg(feature = "gpu-wgpu")]
        {
            let supported_cases = [
                "module @m { func.func @f(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> \
                 { %c = stablehlo.add %a, %b : tensor<4xi32> func.return %c : tensor<4xi32> } }",
                "module @m { func.func @f(%a: tensor<4xui32>, %b: tensor<4xui32>) -> \
                 tensor<4xui32> { %c = stablehlo.add %a, %b : tensor<4xui32> \
                 func.return %c : tensor<4xui32> } }",
                "module @m { func.func @f(%a: tensor<4xi64>, %b: tensor<4xi64>) -> tensor<4xi64> \
                 { %c = stablehlo.add %a, %b : tensor<4xi64> func.return %c : tensor<4xi64> } }",
                "module @m { func.func @f(%x: tensor<4xf32>) -> tensor<4xi32> \
                 { %y = stablehlo.convert %x : (tensor<4xf32>) -> tensor<4xi32> \
                 func.return %y : tensor<4xi32> } }",
            ];
            for mlir in supported_cases {
                let mlir_c = CString::new(mlir).expect("mlir");
                let mut sess: *mut CastForgeSession = std::ptr::null_mut();
                let mut err: *mut c_char = std::ptr::null_mut();
                let rc = unsafe {
                    castforge_session_create(
                        mlir_c.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        cfg.as_ptr(),
                        &raw mut sess,
                        &raw mut err,
                    )
                };
                assert_eq!(
                    rc, 0,
                    "expected wgpu session creation to succeed for: {mlir}"
                );
                assert!(!sess.is_null());
                unsafe { castforge_session_destroy(sess) };
            }

            let f64_mlir = CString::new(
                "module @m { func.func @f(%a: tensor<4xf64>, %b: tensor<4xf64>) -> tensor<4xf64> \
                 { %c = stablehlo.add %a, %b : tensor<4xf64> func.return %c : tensor<4xf64> } }",
            )
            .expect("f64 mlir");
            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc_default = unsafe {
                castforge_session_create(
                    f64_mlir.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg.as_ptr(),
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_ne!(rc_default, 0, "wgpu f64 must be rejected by default");
            assert!(sess.is_null());
            let msg = take_c_string(err);
            assert!(msg.contains("f64"), "got: {msg}");
            assert!(msg.contains("allow_lossy_narrowing"), "got: {msg}");

            let opt_in_cfg =
                CString::new(r#"{"execution_mode":"wgpu","allow_lossy_narrowing":true}"#)
                    .expect("opt-in cfg");
            let rc_opt_in = unsafe {
                castforge_session_create(
                    f64_mlir.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    opt_in_cfg.as_ptr(),
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_eq!(rc_opt_in, 0, "wgpu f64 must succeed with opt-in");
            assert!(!sess.is_null());
            unsafe { castforge_session_destroy(sess) };
        }
    }

    #[test]
    fn test_session_create_from_file_formats_and_inference() {
        let dir = create_secure_temp_dir("cf_sess_file").expect("temp dir");
        let add_src = concat!(
            "module @add_mod {\n",
            "  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %c = stablehlo.add %a, %b : tensor<4xf32>\n",
            "    func.return %c : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let add_mod = parse_mlir(add_src).expect("parse add");

        let mlir_path = dir.join("add.mlir");
        std::fs::write(&mlir_path, add_src).expect("write mlir");

        let mlirbc_path = dir.join("add.mlirbc");
        let mlirbc_bytes = crate::ir::write_mlir_bytecode(&add_mod).expect("write mlirbc");
        std::fs::write(&mlirbc_path, &mlirbc_bytes).expect("write mlirbc file");

        let onnx_path = dir.join("add.onnx");
        crate::ir::export_onnx_binary_file(&add_mod, &onnx_path).expect("export onnx");

        let onnx_json_path = dir.join("add.onnx.json");
        crate::ir::export_onnx_file(&add_mod, &onnx_json_path).expect("export onnx.json");

        for path in [&mlir_path, &mlirbc_path, &onnx_path, &onnx_json_path] {
            let p_c = CString::new(path.to_string_lossy().as_ref()).expect("path cstr");
            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_create_from_file(
                    p_c.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_eq!(
                rc,
                0,
                "from_file failed for {}: {}",
                path.display(),
                take_c_string(err)
            );
            assert!(!sess.is_null());

            let mut a = [1.0_f32, 2.0, 3.0, 4.0];
            let mut b = [10.0_f32, 20.0, 30.0, 40.0];
            let mut shape = [4_i64];
            let inputs = [
                CastForgeTensor {
                    data: a.as_mut_ptr().cast::<u8>(),
                    byte_len: 16,
                    shape: shape.as_mut_ptr(),
                    rank: 1,
                    dtype: CastForgeDType::F32 as i32,
                },
                CastForgeTensor {
                    data: b.as_mut_ptr().cast::<u8>(),
                    byte_len: 16,
                    shape: shape.as_mut_ptr(),
                    rank: 1,
                    dtype: CastForgeDType::F32 as i32,
                },
            ];
            let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
            let mut out_len: usize = 0;
            let rc_run = unsafe {
                castforge_session_run(
                    sess,
                    inputs.as_ptr(),
                    inputs.len(),
                    &raw mut out_ptr,
                    &raw mut out_len,
                    &raw mut err,
                )
            };
            assert_eq!(rc_run, 0, "run failed: {}", take_c_string(err));
            assert_eq!(out_len, 1);
            let out_t = unsafe { &*out_ptr };
            assert_eq!(read_f32_tensor(out_t), vec![11.0, 22.0, 33.0, 44.0]);
            unsafe {
                castforge_free_tensors(out_ptr, out_len);
                castforge_session_destroy(sess);
            }
        }

        // GGUF file session creation
        let w_src = concat!(
            "module @w_mod {\n",
            "  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %w = stablehlo.constant dense<2.0> : tensor<4xf32>\n",
            "    %y = stablehlo.add %x, %w : tensor<4xf32>\n",
            "    func.return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let w_mod = parse_mlir(w_src).expect("parse w_mod");
        let gguf_path = dir.join("model.gguf");
        crate::ir::export_gguf_file(&w_mod, &gguf_path).expect("export gguf");
        let gguf_c = CString::new(gguf_path.to_string_lossy().as_ref()).expect("gguf cstr");
        let mut gguf_sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut gguf_err: *mut c_char = std::ptr::null_mut();
        let rc_gguf = unsafe {
            castforge_session_create_from_file(
                gguf_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut gguf_sess,
                &raw mut gguf_err,
            )
        };
        assert_eq!(
            rc_gguf,
            0,
            "gguf from_file failed: {}",
            take_c_string(gguf_err)
        );
        assert!(!gguf_sess.is_null());
        unsafe { castforge_session_destroy(gguf_sess) };

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_session_create_from_bytes_autodetect_and_errors() {
        let add_src = concat!(
            "module @add_mod {\n",
            "  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %c = stablehlo.add %a, %b : tensor<4xf32>\n",
            "    func.return %c : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let add_mod = parse_mlir(add_src).expect("parse add");
        let mlirbc_bytes = crate::ir::write_mlir_bytecode(&add_mod).expect("write mlirbc");
        let onnx_bytes = crate::ir::export_onnx_bytes(&add_mod).expect("export onnx bytes");

        let w_src = concat!(
            "module @w_mod {\n",
            "  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %w = stablehlo.constant dense<2.0> : tensor<4xf32>\n",
            "    %y = stablehlo.add %x, %w : tensor<4xf32>\n",
            "    func.return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let w_mod = parse_mlir(w_src).expect("parse w_mod");
        let gguf_bytes = crate::ir::export_gguf_bytes(&w_mod).expect("export gguf bytes");

        // Auto-detect MLIR text, MLIRBC, and ONNX binary bytes + run inference
        for (label, buf, fmt) in [
            ("mlir_auto", add_src.as_bytes(), None),
            ("mlirbc_auto", mlirbc_bytes.as_slice(), None),
            ("onnx_auto", onnx_bytes.as_slice(), None),
            ("onnx_explicit", onnx_bytes.as_slice(), Some("onnx")),
        ] {
            let fmt_c = fmt.map(|f| CString::new(f).expect("fmt"));
            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_create_from_bytes(
                    buf.as_ptr(),
                    buf.len(),
                    fmt_c.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_eq!(rc, 0, "from_bytes `{label}` failed: {}", take_c_string(err));
            assert!(!sess.is_null());

            let mut a = [2.0_f32, 4.0, 6.0, 8.0];
            let mut b = [1.0_f32, 1.0, 1.0, 1.0];
            let mut shape = [4_i64];
            let inputs = [
                CastForgeTensor {
                    data: a.as_mut_ptr().cast::<u8>(),
                    byte_len: 16,
                    shape: shape.as_mut_ptr(),
                    rank: 1,
                    dtype: CastForgeDType::F32 as i32,
                },
                CastForgeTensor {
                    data: b.as_mut_ptr().cast::<u8>(),
                    byte_len: 16,
                    shape: shape.as_mut_ptr(),
                    rank: 1,
                    dtype: CastForgeDType::F32 as i32,
                },
            ];
            let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
            let mut out_len: usize = 0;
            let rc_run = unsafe {
                castforge_session_run(
                    sess,
                    inputs.as_ptr(),
                    inputs.len(),
                    &raw mut out_ptr,
                    &raw mut out_len,
                    &raw mut err,
                )
            };
            assert_eq!(rc_run, 0, "run `{label}` failed: {}", take_c_string(err));
            assert_eq!(out_len, 1);
            let out_t = unsafe { &*out_ptr };
            assert_eq!(read_f32_tensor(out_t), vec![3.0, 5.0, 7.0, 9.0]);
            unsafe {
                castforge_free_tensors(out_ptr, out_len);
                castforge_session_destroy(sess);
            }
        }

        // Auto-detect GGUF bytes
        let mut gguf_sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut gguf_err: *mut c_char = std::ptr::null_mut();
        let rc_gguf = unsafe {
            castforge_session_create_from_bytes(
                gguf_bytes.as_ptr(),
                gguf_bytes.len(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut gguf_sess,
                &raw mut gguf_err,
            )
        };
        assert_eq!(
            rc_gguf,
            0,
            "gguf from_bytes failed: {}",
            take_c_string(gguf_err)
        );
        unsafe { castforge_session_destroy(gguf_sess) };

        // Error handling: null pointers, zero-length buffer, unrecognized bytes, missing file
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc_null_file = unsafe {
            castforge_session_create_from_file(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc_null_file, CastForgeStatus::InvalidArgument.as_i32());
        assert!(sess.is_null());
        assert!(take_c_string(err).contains("Null pointer"));

        let missing_c = CString::new("/nonexistent/castforge_missing.onnx").expect("missing");
        let rc_missing = unsafe {
            castforge_session_create_from_file(
                missing_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc_missing, CastForgeStatus::NotFound.as_i32());
        assert!(sess.is_null());
        assert!(!take_c_string(err).is_empty());

        let rc_null_bytes = unsafe {
            castforge_session_create_from_bytes(
                std::ptr::null(),
                4,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc_null_bytes, CastForgeStatus::InvalidArgument.as_i32());
        assert!(take_c_string(err).contains("Null pointer"));

        let dummy = [1_u8, 2, 3, 4];
        let rc_zero = unsafe {
            castforge_session_create_from_bytes(
                dummy.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc_zero, CastForgeStatus::InvalidArgument.as_i32());
        assert!(take_c_string(err).contains("Empty byte buffer"));

        let garbage = b"\x00\xff\xfe\xfdnot a valid model";
        let rc_garbage = unsafe {
            castforge_session_create_from_bytes(
                garbage.as_ptr(),
                garbage.len(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc_garbage, CastForgeStatus::InvalidModel.as_i32());
        assert!(take_c_string(err).contains("Unable to auto-detect model format"));
    }

    #[test]
    fn test_parse_session_config_wgpu_device_and_cpu_fallback() {
        let def = parse_session_config("").expect("empty config");
        assert_eq!(def.mode, ExecutionMode::Interpreter);
        assert_eq!(def.wgpu_device.device, None);
        assert!(def.wgpu_device.allow_cpu_fallback);

        let parsed = parse_session_config(
            r#"{"execution_mode": "wgpu", "device": "vulkan://1", "allow_cpu_fallback": false}"#,
        )
        .expect("wgpu device config");
        assert_eq!(parsed.mode, ExecutionMode::Wgpu);
        assert_eq!(parsed.wgpu_device.device.as_deref(), Some("vulkan://1"));
        assert!(!parsed.wgpu_device.allow_cpu_fallback);

        let trimmed = parse_session_config(
            r#"{"execution_mode": "wgpu", "device": "  ", "allow_cpu_fallback": null}"#,
        )
        .expect("blank device config");
        assert_eq!(trimmed.wgpu_device.device, None);
        assert!(trimmed.wgpu_device.allow_cpu_fallback);

        let bad_device = parse_session_config(r#"{"execution_mode": "wgpu", "device": 42}"#)
            .expect_err("non-string device must fail");
        assert!(
            bad_device.contains("Invalid `device` in config_json"),
            "{bad_device}"
        );

        let bad_fallback =
            parse_session_config(r#"{"execution_mode": "wgpu", "allow_cpu_fallback": "no"}"#)
                .expect_err("non-bool allow_cpu_fallback must fail");
        assert!(
            bad_fallback.contains("Invalid `allow_cpu_fallback` in config_json"),
            "{bad_fallback}"
        );
    }

    #[test]
    fn test_compiled_session_multi_output_mixed_dtypes_matches_interpreter() {
        let mlir = CString::new(
            "module @multi_dtype_mod {\n\
               func.func @forward(\n\
                 %a: tensor<4xi64>,\n\
                 %b: tensor<4xf16>,\n\
                 %c: tensor<4xbf16>,\n\
                 %d: tensor<4xi1>,\n\
                 %e: tensor<4xf32>\n\
               ) -> (tensor<4xi64>, tensor<4xf16>, tensor<4xbf16>, \
                     tensor<4xi1>, tensor<4xf32>) {\n\
                 %o0 = stablehlo.add %a, %a : tensor<4xi64>\n\
                 %o1 = stablehlo.add %b, %b : tensor<4xf16>\n\
                 %o2 = stablehlo.add %c, %c : tensor<4xbf16>\n\
                 %sq = stablehlo.multiply %e, %e : tensor<4xf32>\n\
                 %o4 = stablehlo.select %d, %sq, %e \
                   : (tensor<4xi1>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>\n\
                 func.return %o0, %o1, %o2, %d, %o4 \
                   : tensor<4xi64>, tensor<4xf16>, tensor<4xbf16>, \
                     tensor<4xi1>, tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mixed dtype mlir");

        let cache_dir = std::env::temp_dir().join(format!(
            "castforge_multi_dtype_cache_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cache_dir);
        let compiled_cfg = CString::new(
            serde_json::json!({
                "execution_mode": "compiled",
                "cache_dir": cache_dir.to_string_lossy(),
            })
            .to_string(),
        )
        .expect("compiled cfg");

        let mut i64_bytes: Vec<u8> = [10_i64, -25_i64, 1_000_000_000_i64, 0_i64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut f16_bytes: Vec<u8> = [1.0_f32, -2.5_f32, 0.5_f32, 4.0_f32]
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        let mut bf16_bytes: Vec<u8> = [1.5_f32, -3.0_f32, 0.25_f32, 8.0_f32]
            .iter()
            .flat_map(|&v| crate::ir::f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        // Include non-canonical non-zero byte (2u8) to verify i1 canonicalization.
        let mut i1_bytes: Vec<u8> = vec![0u8, 1u8, 2u8, 0u8];
        let mut f32_in_bytes: Vec<u8> = [1.5_f32, -2.0_f32, 3.25_f32, 0.5_f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut shape = [4_i64];

        let inputs = [
            CastForgeTensor {
                data: i64_bytes.as_mut_ptr(),
                byte_len: i64_bytes.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::I64 as i32,
            },
            CastForgeTensor {
                data: f16_bytes.as_mut_ptr(),
                byte_len: f16_bytes.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F16 as i32,
            },
            CastForgeTensor {
                data: bf16_bytes.as_mut_ptr(),
                byte_len: bf16_bytes.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::BF16 as i32,
            },
            CastForgeTensor {
                data: i1_bytes.as_mut_ptr(),
                byte_len: i1_bytes.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::I1 as i32,
            },
            CastForgeTensor {
                data: f32_in_bytes.as_mut_ptr(),
                byte_len: f32_in_bytes.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
        ];

        let run_mode = |cfg_ptr: *const c_char| -> Vec<(i32, Vec<i64>, Vec<u8>)> {
            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc_create = unsafe {
                castforge_session_create(
                    mlir.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg_ptr,
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_eq!(rc_create, 0, "create failed: {}", take_c_string(err));
            assert!(!sess.is_null());

            let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
            let mut out_len: usize = 0;
            let rc_run = unsafe {
                castforge_session_run(
                    sess,
                    inputs.as_ptr(),
                    inputs.len(),
                    &raw mut out_ptr,
                    &raw mut out_len,
                    &raw mut err,
                )
            };
            assert_eq!(rc_run, 0, "run failed: {}", take_c_string(err));
            assert_eq!(out_len, 5);

            let mut results = Vec::with_capacity(out_len);
            for i in 0..out_len {
                let t = unsafe { &*out_ptr.add(i) };
                let t_shape = unsafe { std::slice::from_raw_parts(t.shape, t.rank).to_vec() };
                let t_bytes = unsafe { std::slice::from_raw_parts(t.data, t.byte_len).to_vec() };
                results.push((t.dtype, t_shape, t_bytes));
            }
            unsafe {
                castforge_free_tensors(out_ptr, out_len);
                castforge_session_destroy(sess);
            }
            results
        };

        let interp_opt_in_cfg =
            CString::new(r#"{"allow_lossy_narrowing":true}"#).expect("interp opt-in cfg");
        let interp_out = run_mode(interp_opt_in_cfg.as_ptr());
        let compiled_cold = run_mode(compiled_cfg.as_ptr());
        let compiled_cached = run_mode(compiled_cfg.as_ptr());

        assert_eq!(compiled_cold, interp_out);
        assert_eq!(compiled_cached, interp_out);
        assert_eq!(compiled_cold[0].0, CastForgeDType::I64 as i32);
        assert_eq!(compiled_cold[1].0, CastForgeDType::F16 as i32);
        assert_eq!(compiled_cold[2].0, CastForgeDType::BF16 as i32);
        assert_eq!(compiled_cold[3].0, CastForgeDType::I1 as i32);
        assert_eq!(compiled_cold[3].2, vec![0u8, 1u8, 1u8, 0u8]);
        assert_eq!(compiled_cold[4].0, CastForgeDType::F32 as i32);

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_compiled_session_high_arity_inputs_and_multi_outputs() {
        let mlir = CString::new(
            "module @high_arity_mod {\n\
               func.func @forward(\n\
                 %x0: tensor<4xf32>, %x1: tensor<4xf32>, %x2: tensor<4xf32>,\n\
                 %x3: tensor<4xf32>, %x4: tensor<4xf32>, %x5: tensor<4xf32>,\n\
                 %x6: tensor<4xf32>, %x7: tensor<4xf32>, %x8: tensor<4xf32>,\n\
                 %x9: tensor<4xf32>, %x10: tensor<4xf32>, %x11: tensor<4xf32>\n\
               ) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {\n\
                 %s0 = stablehlo.add %x0, %x1 : tensor<4xf32>\n\
                 %s1 = stablehlo.add %s0, %x2 : tensor<4xf32>\n\
                 %s2 = stablehlo.add %s1, %x3 : tensor<4xf32>\n\
                 %s3 = stablehlo.add %s2, %x4 : tensor<4xf32>\n\
                 %s4 = stablehlo.add %s3, %x5 : tensor<4xf32>\n\
                 %s5 = stablehlo.add %x6, %x7 : tensor<4xf32>\n\
                 %s6 = stablehlo.add %s5, %x8 : tensor<4xf32>\n\
                 %s7 = stablehlo.add %s6, %x9 : tensor<4xf32>\n\
                 %s8 = stablehlo.add %s7, %x10 : tensor<4xf32>\n\
                 %s9 = stablehlo.add %s8, %x11 : tensor<4xf32>\n\
                 func.return %s4, %s9, %x11 \
                   : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("high arity mlir");

        let compiled_cfg = CString::new(r#"{"execution_mode":"compiled"}"#).expect("cfg");
        let mut shape = [4_i64];
        let mut buffers: Vec<Vec<u8>> = (0..12)
            .map(|i| {
                let base = (i + 1) as f32;
                f32_bytes(&[base, base + 0.5, base - 0.25, base * 2.0])
            })
            .collect();
        let inputs: Vec<CastForgeTensor> = buffers
            .iter_mut()
            .map(|buf| CastForgeTensor {
                data: buf.as_mut_ptr(),
                byte_len: buf.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            })
            .collect();

        let run_mode = |cfg_ptr: *const c_char| -> Vec<Vec<f32>> {
            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc_create = unsafe {
                castforge_session_create(
                    mlir.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg_ptr,
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_eq!(rc_create, 0, "create failed: {}", take_c_string(err));
            let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
            let mut out_len: usize = 0;
            let rc_run = unsafe {
                castforge_session_run(
                    sess,
                    inputs.as_ptr(),
                    inputs.len(),
                    &raw mut out_ptr,
                    &raw mut out_len,
                    &raw mut err,
                )
            };
            assert_eq!(rc_run, 0, "run failed: {}", take_c_string(err));
            assert_eq!(out_len, 3);
            let outs = (0..out_len)
                .map(|i| read_f32_tensor(unsafe { &*out_ptr.add(i) }))
                .collect();
            unsafe {
                castforge_free_tensors(out_ptr, out_len);
                castforge_session_destroy(sess);
            }
            outs
        };

        let interp_out = run_mode(std::ptr::null());
        let compiled_out = run_mode(compiled_cfg.as_ptr());
        assert_eq!(compiled_out, interp_out);
    }

    #[test]
    fn test_run_f32_rejects_multi_output_and_non_f32_compiled_sessions() {
        let cfg = CString::new(r#"{"execution_mode":"compiled"}"#).expect("cfg");

        let multi_mlir = CString::new(
            "module @m {\n\
               func.func @f(%a: tensor<4xf32>, %b: tensor<4xf32>) \
                 -> (tensor<4xf32>, tensor<4xf32>) {\n\
                 %s = stablehlo.add %a, %b : tensor<4xf32>\n\
                 %d = stablehlo.subtract %a, %b : tensor<4xf32>\n\
                 func.return %s, %d : tensor<4xf32>, tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("multi mlir");
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                multi_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "multi create failed: {}", take_c_string(err));
        let res = unsafe { &*sess }.run_f32(&[vec![1.0; 4], vec![2.0; 4]]);
        let msg = res.expect_err("run_f32 must reject multi-output compiled session");
        assert!(msg.contains("single-output"), "unexpected msg: {msg}");
        assert!(
            !msg.contains("castforge serve"),
            "run_f32 error must not mention castforge serve: {msg}"
        );
        // run_typed executes multi-output compiled session safely
        let a_bytes: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let b_bytes: Vec<u8> = [10.0_f32, 20.0, 30.0, 40.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let typed_outs = unsafe { &*sess }
            .run_typed(&[a_bytes, b_bytes])
            .expect("run_typed multi-output");
        assert_eq!(typed_outs.len(), 2);
        assert_eq!(typed_outs[0].dtype, CastForgeDType::F32);
        assert_eq!(
            typed_outs[0].to_f32_vec().expect("out0"),
            vec![11.0, 22.0, 33.0, 44.0]
        );
        assert_eq!(
            typed_outs[1].to_f32_vec().expect("out1"),
            vec![-9.0, -18.0, -27.0, -36.0]
        );
        unsafe { castforge_session_destroy(sess) };

        let i32_mlir = CString::new(
            "module @m {\n\
               func.func @f(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {\n\
                 %s = stablehlo.add %a, %b : tensor<4xi32>\n\
                 func.return %s : tensor<4xi32>\n\
               }\n\
             }\n",
        )
        .expect("i32 mlir");
        let mut sess_i32: *mut CastForgeSession = std::ptr::null_mut();
        let rc_i32 = unsafe {
            castforge_session_create(
                i32_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut sess_i32,
                &raw mut err,
            )
        };
        assert_eq!(rc_i32, 0, "i32 create failed: {}", take_c_string(err));
        let res_i32 = unsafe { &*sess_i32 }.run_f32(&[vec![1.0; 4], vec![2.0; 4]]);
        let msg_i32 = res_i32.expect_err("run_f32 must reject non-f32 compiled session");
        assert!(msg_i32.contains("only f32"), "unexpected msg: {msg_i32}");
        assert!(
            !msg_i32.contains("castforge serve"),
            "run_f32 error must not mention castforge serve: {msg_i32}"
        );
        let i32_a: Vec<u8> = [1_i32, -2, 30, 400]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let i32_b: Vec<u8> = [10_i32, 20, -5, 600]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let i32_outs = unsafe { &*sess_i32 }
            .run_typed(&[i32_a, i32_b])
            .expect("run_typed i32");
        assert_eq!(i32_outs.len(), 1);
        assert_eq!(i32_outs[0].dtype, CastForgeDType::I32);
        let got_i32: Vec<i32> = i32_outs[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        assert_eq!(got_i32, vec![11, 18, 25, 1000]);
        unsafe { castforge_session_destroy(sess_i32) };
    }

    #[test]
    fn test_session_create_invalid_utf8_option_error_order() {
        let bad_utf8: [u8; 2] = [0xFF, 0x00];
        let bad_ptr = bad_utf8.as_ptr().cast::<c_char>();
        let mlir = CString::new("module @m {}").expect("mlir");
        let path = CString::new("/nonexistent/model.mlir").expect("path");
        let bytes = b"module @m {}";

        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();

        // castforge_session_create_from_bytes: format -> func_name -> pipeline_spec
        // -> weights_path -> config_json
        let bytes_cases = [
            ("format", bad_ptr, bad_ptr, bad_ptr, bad_ptr, bad_ptr),
            (
                "func_name",
                std::ptr::null(),
                bad_ptr,
                bad_ptr,
                bad_ptr,
                bad_ptr,
            ),
            (
                "pipeline_spec",
                std::ptr::null(),
                std::ptr::null(),
                bad_ptr,
                bad_ptr,
                bad_ptr,
            ),
            (
                "weights_path",
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                bad_ptr,
                bad_ptr,
            ),
            (
                "config_json",
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                bad_ptr,
            ),
        ];
        for (expected_field, fmt, func, spec, weights, cfg) in bytes_cases {
            let rc = unsafe {
                castforge_session_create_from_bytes(
                    bytes.as_ptr(),
                    bytes.len(),
                    fmt,
                    func,
                    spec,
                    weights,
                    cfg,
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_eq!(rc, CastForgeStatus::InvalidArgument.as_i32());
            assert!(sess.is_null());
            let msg = take_c_string(err);
            assert!(
                msg.contains(&format!("Invalid UTF-8 in {expected_field}")),
                "from_bytes expected `{expected_field}` error, got: {msg}"
            );
        }

        // castforge_session_create_from_file: format -> func_name -> config_json
        let file_cases = [
            ("format", bad_ptr, bad_ptr, bad_ptr),
            ("func_name", std::ptr::null(), bad_ptr, bad_ptr),
            ("config_json", std::ptr::null(), std::ptr::null(), bad_ptr),
        ];
        for (expected_field, fmt, func, cfg) in file_cases {
            let rc = unsafe {
                castforge_session_create_from_file(
                    path.as_ptr(),
                    fmt,
                    func,
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg,
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_eq!(rc, CastForgeStatus::InvalidArgument.as_i32());
            assert!(sess.is_null());
            let msg = take_c_string(err);
            assert!(
                msg.contains(&format!("Invalid UTF-8 in {expected_field}")),
                "from_file expected `{expected_field}` error, got: {msg}"
            );
        }

        // castforge_session_create: func_name -> config_json (format is always null)
        let create_cases = [
            ("func_name", bad_ptr, bad_ptr),
            ("config_json", std::ptr::null(), bad_ptr),
        ];
        for (expected_field, func, cfg) in create_cases {
            let rc = unsafe {
                castforge_session_create(
                    mlir.as_ptr(),
                    func,
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg,
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_eq!(rc, CastForgeStatus::InvalidArgument.as_i32());
            assert!(sess.is_null());
            let msg = take_c_string(err);
            assert!(
                msg.contains(&format!("Invalid UTF-8 in {expected_field}")),
                "session_create expected `{expected_field}` error, got: {msg}"
            );
        }
    }

    #[test]
    fn test_validate_wgpu_specs_accepts_all_session_supported_dtypes() {
        let supported = [
            CastForgeDType::I1,
            CastForgeDType::I8,
            CastForgeDType::U8,
            CastForgeDType::I16,
            CastForgeDType::U16,
            CastForgeDType::I32,
            CastForgeDType::U32,
            CastForgeDType::I64,
            CastForgeDType::U64,
            CastForgeDType::Index,
            CastForgeDType::F16,
            CastForgeDType::BF16,
            CastForgeDType::F32,
            CastForgeDType::F64,
        ];
        for dtype in supported {
            let spec = SessionTensorSpec {
                name: format!("t_{}", dtype.as_str()),
                shape: vec![4],
                dims: vec![Dim::Static(4)],
                dtype: dtype.as_str().to_string(),
                dtype_code: dtype as i32,
                num_elements: 4,
                byte_len: 4 * dtype.byte_size(),
            };
            if dtype == CastForgeDType::F64 {
                let f64_err = validate_wgpu_specs(
                    std::slice::from_ref(&spec),
                    std::slice::from_ref(&spec),
                    false,
                )
                .expect_err("F64 should be rejected by default in validate_wgpu_specs");
                assert!(f64_err.contains("f64"), "got: {f64_err}");
                assert!(f64_err.contains("allow_lossy_narrowing"), "got: {f64_err}");
                validate_wgpu_specs(
                    std::slice::from_ref(&spec),
                    std::slice::from_ref(&spec),
                    true,
                )
                .expect("F64 should pass validate_wgpu_specs with allow_lossy_narrowing");
            } else {
                validate_wgpu_specs(
                    std::slice::from_ref(&spec),
                    std::slice::from_ref(&spec),
                    false,
                )
                .expect("supported dtype should pass validate_wgpu_specs");
            }
        }

        // Unsupported dtype (I4) is rejected.
        let bad_spec = SessionTensorSpec {
            name: "bad".to_string(),
            shape: vec![4],
            dims: vec![Dim::Static(4)],
            dtype: CastForgeDType::I4.as_str().to_string(),
            dtype_code: CastForgeDType::I4 as i32,
            num_elements: 4,
            byte_len: 4,
        };
        let err = validate_wgpu_specs(
            std::slice::from_ref(&bad_spec),
            std::slice::from_ref(&bad_spec),
            false,
        )
        .expect_err("I4 should be rejected");
        assert!(err.contains("Unsupported dtype"), "got: {err}");

        // Dynamic shapes and empty outputs remain rejected.
        let dyn_spec = SessionTensorSpec {
            name: "dyn".to_string(),
            shape: vec![-1],
            dims: vec![Dim::Dynamic],
            dtype: "f32".to_string(),
            dtype_code: CastForgeDType::F32 as i32,
            num_elements: 0,
            byte_len: 0,
        };
        let dyn_err = validate_wgpu_specs(
            std::slice::from_ref(&dyn_spec),
            std::slice::from_ref(&dyn_spec),
            false,
        )
        .expect_err("dynamic shape should be rejected");
        assert!(dyn_err.contains("static shapes"), "got: {dyn_err}");

        let ok_spec = SessionTensorSpec {
            name: "ok".to_string(),
            shape: vec![4],
            dims: vec![Dim::Static(4)],
            dtype: "f32".to_string(),
            dtype_code: CastForgeDType::F32 as i32,
            num_elements: 4,
            byte_len: 16,
        };
        let empty_out_err = validate_wgpu_specs(&[ok_spec], &[], false)
            .expect_err("empty outputs should be rejected");
        assert!(empty_out_err.contains("at least 1"), "got: {empty_out_err}");
    }

    #[test]
    fn test_wgpu_typed_byte_marshaling_roundtrips_and_range_checks() {
        // Direct-copy types preserve exact 32-bit values above 2^24 and borrow on upload.
        let i32_vals = [16_777_217_i32, i32::MAX - 1, i32::MIN + 1, -16_777_219];
        let i32_bytes: Vec<u8> = i32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let i32_wgsl = marshal_host_bytes_to_wgsl(
            &i32_bytes,
            CastForgeDType::I32,
            WgslStorageType::I32,
            0,
            "x",
            false,
        )
        .expect("marshal i32");
        assert!(matches!(i32_wgsl, Cow::Borrowed(_)));
        let i32_back = unmarshal_wgsl_bytes_to_host(
            i32_wgsl.into_owned(),
            CastForgeDType::I32,
            WgslStorageType::I32,
            0,
            "y",
        )
        .expect("unmarshal i32");
        assert_eq!(i32_back, i32_bytes);

        let u32_vals = [16_777_217_u32, u32::MAX - 1, 0, 1 << 30 | 3];
        let u32_bytes: Vec<u8> = u32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let u32_wgsl = marshal_host_bytes_to_wgsl(
            &u32_bytes,
            CastForgeDType::U32,
            WgslStorageType::U32,
            0,
            "x",
            false,
        )
        .expect("marshal u32");
        assert!(matches!(u32_wgsl, Cow::Borrowed(_)));
        let u32_back = unmarshal_wgsl_bytes_to_host(
            u32_wgsl.into_owned(),
            CastForgeDType::U32,
            WgslStorageType::U32,
            0,
            "y",
        )
        .expect("unmarshal u32");
        assert_eq!(u32_back, u32_bytes);

        // I1 canonicalizes non-zero bytes to 1u32 and decodes non-zero u32 words to 1u8.
        let i1_wgsl = marshal_host_bytes_to_wgsl(
            &[0u8, 1u8, 7u8, 255u8],
            CastForgeDType::I1,
            WgslStorageType::U32,
            0,
            "mask",
            false,
        )
        .expect("marshal i1");
        let expected_i1_wgsl: Vec<u8> = [0u32, 1u32, 1u32, 1u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(i1_wgsl.as_ref(), expected_i1_wgsl.as_slice());
        let i1_back = unmarshal_wgsl_bytes_to_host(
            [0u32, 1u32, 42u32, 0u32]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            CastForgeDType::I1,
            WgslStorageType::U32,
            0,
            "out_mask",
        )
        .expect("unmarshal i1");
        assert_eq!(i1_back, vec![0u8, 1u8, 1u8, 0u8]);

        // Sign-extension for i8/i16 and zero-extension for u8/u16.
        let i8_bytes = [(-128_i8) as u8, (-1_i8) as u8, 0, 127];
        let i8_wgsl = marshal_host_bytes_to_wgsl(
            &i8_bytes,
            CastForgeDType::I8,
            WgslStorageType::I32,
            0,
            "i8",
            false,
        )
        .expect("marshal i8");
        let i8_words: Vec<i32> = i8_wgsl
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        assert_eq!(i8_words, vec![-128, -1, 0, 127]);
        assert_eq!(
            unmarshal_wgsl_bytes_to_host(
                i8_wgsl.into_owned(),
                CastForgeDType::I8,
                WgslStorageType::I32,
                0,
                "i8",
            )
            .expect("unmarshal i8"),
            i8_bytes
        );

        let u16_vals = [0_u16, 255, 65_535];
        let u16_bytes: Vec<u8> = u16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let u16_wgsl = marshal_host_bytes_to_wgsl(
            &u16_bytes,
            CastForgeDType::U16,
            WgslStorageType::U32,
            0,
            "u16",
            false,
        )
        .expect("marshal u16");
        let u16_words: Vec<u32> = u16_wgsl
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert_eq!(u16_words, vec![0, 255, 65_535]);
        assert_eq!(
            unmarshal_wgsl_bytes_to_host(
                u16_wgsl.into_owned(),
                CastForgeDType::U16,
                WgslStorageType::U32,
                0,
                "u16",
            )
            .expect("unmarshal u16"),
            u16_bytes
        );

        // Checked narrowing for i64, index, and u64 stays active even with allow_lossy_narrowing.
        let i64_oob: Vec<u8> = [0_i64, i64::from(i32::MAX) + 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let i64_err = marshal_host_bytes_to_wgsl(
            &i64_oob,
            CastForgeDType::I64,
            WgslStorageType::I32,
            2,
            "token_ids",
            true,
        )
        .expect_err("out-of-range i64 must fail");
        assert!(i64_err.contains("input 2"), "got: {i64_err}");
        assert!(i64_err.contains("i64"), "got: {i64_err}");

        let idx_oob: Vec<u8> = [i64::from(i32::MIN) - 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let idx_err = marshal_host_bytes_to_wgsl(
            &idx_oob,
            CastForgeDType::Index,
            WgslStorageType::I32,
            1,
            "idx",
            true,
        )
        .expect_err("out-of-range index must fail");
        assert!(idx_err.contains("input 1"), "got: {idx_err}");
        assert!(idx_err.contains("index"), "got: {idx_err}");

        let u64_oob: Vec<u8> = [u64::from(u32::MAX) + 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u64_err = marshal_host_bytes_to_wgsl(
            &u64_oob,
            CastForgeDType::U64,
            WgslStorageType::U32,
            3,
            "u64_in",
            true,
        )
        .expect_err("out-of-range u64 must fail");
        assert!(u64_err.contains("input 3"), "got: {u64_err}");
        assert!(u64_err.contains("ui64"), "got: {u64_err}");

        // F16 and BF16 round-trip through f32 storage without opt-in; F64 requires opt-in.
        let f16_in: Vec<u8> = [1.5_f32, -2.25_f32, 0.0_f32]
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect();
        let f16_wgsl = marshal_host_bytes_to_wgsl(
            &f16_in,
            CastForgeDType::F16,
            WgslStorageType::F32,
            0,
            "h",
            false,
        )
        .expect("marshal f16");
        let f16_back = unmarshal_wgsl_bytes_to_host(
            f16_wgsl.into_owned(),
            CastForgeDType::F16,
            WgslStorageType::F32,
            0,
            "h",
        )
        .expect("unmarshal f16");
        assert_eq!(f16_back, f16_in);

        let bf16_in: Vec<u8> = [1.5_f32, -3.0_f32, 0.25_f32]
            .iter()
            .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let bf16_wgsl = marshal_host_bytes_to_wgsl(
            &bf16_in,
            CastForgeDType::BF16,
            WgslStorageType::F32,
            0,
            "bf",
            false,
        )
        .expect("marshal bf16");
        let bf16_back = unmarshal_wgsl_bytes_to_host(
            bf16_wgsl.into_owned(),
            CastForgeDType::BF16,
            WgslStorageType::F32,
            0,
            "bf",
        )
        .expect("unmarshal bf16");
        assert_eq!(bf16_back, bf16_in);

        let f64_in: Vec<u8> = [1.5_f64, -2.25_f64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f64_err = marshal_host_bytes_to_wgsl(
            &f64_in,
            CastForgeDType::F64,
            WgslStorageType::F32,
            0,
            "d",
            false,
        )
        .expect_err("marshal f64 must fail without allow_lossy_narrowing");
        assert!(
            f64_err.contains("input 0") && f64_err.contains("`d`"),
            "got: {f64_err}"
        );
        assert!(f64_err.contains("f64"), "got: {f64_err}");
        assert!(
            f64_err.contains("execution_mode: \"compiled\""),
            "got: {f64_err}"
        );
        assert!(
            f64_err.contains("allow_lossy_narrowing: true"),
            "got: {f64_err}"
        );

        let f64_wgsl = marshal_host_bytes_to_wgsl(
            &f64_in,
            CastForgeDType::F64,
            WgslStorageType::F32,
            0,
            "d",
            true,
        )
        .expect("marshal f64 with opt-in");
        let f64_back = unmarshal_wgsl_bytes_to_host(
            f64_wgsl.into_owned(),
            CastForgeDType::F64,
            WgslStorageType::F32,
            0,
            "d",
        )
        .expect("unmarshal f64");
        assert_eq!(f64_back, f64_in);
    }

    #[test]
    fn test_build_session_drops_ir_for_compiled_and_retains_for_interpreter() {
        let mlir = CString::new(
            "module @m {\n\
               func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
                 %s = stablehlo.add %a, %b : tensor<4xf32>\n\
                 func.return %s : tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir");

        let mut interp_sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc_interp = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut interp_sess,
                &raw mut err,
            )
        };
        assert_eq!(rc_interp, 0, "interp create failed: {}", take_c_string(err));
        assert!(unsafe { &*interp_sess }.interpreter_state.is_some());
        assert!(
            unsafe { &*interp_sess }
                .create_compiled_workspace()
                .is_err()
        );
        unsafe { castforge_session_destroy(interp_sess) };

        let compiled_cfg = CString::new(r#"{"execution_mode":"compiled"}"#).expect("cfg");
        let mut compiled_sess: *mut CastForgeSession = std::ptr::null_mut();
        let rc_compiled = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                compiled_cfg.as_ptr(),
                &raw mut compiled_sess,
                &raw mut err,
            )
        };
        assert_eq!(
            rc_compiled,
            0,
            "compiled create failed: {}",
            take_c_string(err)
        );
        assert!(unsafe { &*compiled_sess }.interpreter_state.is_none());
        unsafe { castforge_session_destroy(compiled_sess) };

        #[cfg(feature = "gpu-wgpu")]
        {
            let wgpu_cfg = CString::new(r#"{"execution_mode":"wgpu"}"#).expect("wgpu cfg");
            let mut wgpu_sess: *mut CastForgeSession = std::ptr::null_mut();
            let rc_wgpu = unsafe {
                castforge_session_create(
                    mlir.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    wgpu_cfg.as_ptr(),
                    &raw mut wgpu_sess,
                    &raw mut err,
                )
            };
            if rc_wgpu == 0 {
                assert!(unsafe { &*wgpu_sess }.interpreter_state.is_none());
                unsafe { castforge_session_destroy(wgpu_sess) };
            } else {
                let _ = take_c_string(err);
            }
        }
    }

    #[test]
    fn test_compiled_workspace_reuses_buffers_matches_run_typed_and_validates_signature() {
        let cfg = CString::new(r#"{"execution_mode":"compiled"}"#).expect("cfg");
        let multi_mlir = CString::new(
            "module @m {\n\
               func.func @add_sub(%a: tensor<4xf32>, %b: tensor<4xf32>) \
                 -> (tensor<4xf32>, tensor<4xf32>) {\n\
                 %s = stablehlo.add %a, %b : tensor<4xf32>\n\
                 %d = stablehlo.subtract %a, %b : tensor<4xf32>\n\
                 func.return %s, %d : tensor<4xf32>, tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("multi mlir");

        let mut sess_ptr: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                multi_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut sess_ptr,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "create failed: {}", take_c_string(err));
        let sess = unsafe { &*sess_ptr };

        let mut ws = sess
            .create_compiled_workspace()
            .expect("create compiled workspace");
        assert_eq!(ws.num_outputs(), 2);
        assert_eq!(ws.output_dtype(0), Some(CastForgeDType::F32));
        assert_eq!(ws.output_dtype(1), Some(CastForgeDType::F32));
        assert_eq!(ws.output_dtype(2), None);

        let ptr0_before = ws.output_bytes(0).expect("out0").as_ptr();
        let ptr1_before = ws.output_bytes(1).expect("out1").as_ptr();
        let cap0_before = match &ws.outputs[0] {
            CompiledOutput::Direct(v) => v.capacity(),
            CompiledOutput::Staged { words, .. } => words.capacity(),
            CompiledOutput::Empty => 0,
        };
        let cap1_before = match &ws.outputs[1] {
            CompiledOutput::Direct(v) => v.capacity(),
            CompiledOutput::Staged { words, .. } => words.capacity(),
            CompiledOutput::Empty => 0,
        };

        let cases = [
            ([1.0_f32, 2.0, 3.0, 4.0], [10.0_f32, 20.0, 30.0, 40.0]),
            ([-5.0_f32, 0.5, 7.25, 100.0], [2.0_f32, -1.5, 0.75, 50.0]),
            ([0.0_f32, 0.0, 0.0, 0.0], [3.0_f32, 4.0, 5.0, 6.0]),
        ];
        for (a_vals, b_vals) in cases {
            let a_bytes = f32_bytes(&a_vals);
            let b_bytes = f32_bytes(&b_vals);
            let expected = sess
                .run_typed(&[&a_bytes, &b_bytes])
                .expect("run_typed reference");
            let raw_bytes = sess
                .run_typed_bytes(&[&a_bytes, &b_bytes])
                .expect("run_typed_bytes");
            assert_eq!(raw_bytes.len(), 2);
            assert_eq!(raw_bytes[0], expected[0].bytes);
            assert_eq!(raw_bytes[1], expected[1].bytes);

            sess.run_typed_with_workspace(&[&a_bytes, &b_bytes], &mut ws)
                .expect("run_typed_with_workspace");
            assert_eq!(ws.output_bytes(0).expect("ws out0"), expected[0].bytes);
            assert_eq!(ws.output_bytes(1).expect("ws out1"), expected[1].bytes);
            assert_eq!(
                ws.output_to_f32_vec(0).expect("ws f32 0"),
                expected[0].to_f32_vec().expect("ref f32 0")
            );
            assert_eq!(
                ws.output_to_f32_vec(1).expect("ws f32 1"),
                expected[1].to_f32_vec().expect("ref f32 1")
            );
            // Verify zero output buffer reallocations across repeated calls.
            assert_eq!(ws.output_bytes(0).expect("out0").as_ptr(), ptr0_before);
            assert_eq!(ws.output_bytes(1).expect("out1").as_ptr(), ptr1_before);
            let cap0_after = match &ws.outputs[0] {
                CompiledOutput::Direct(v) => v.capacity(),
                CompiledOutput::Staged { words, .. } => words.capacity(),
                CompiledOutput::Empty => 0,
            };
            let cap1_after = match &ws.outputs[1] {
                CompiledOutput::Direct(v) => v.capacity(),
                CompiledOutput::Staged { words, .. } => words.capacity(),
                CompiledOutput::Empty => 0,
            };
            assert_eq!(cap0_after, cap0_before);
            assert_eq!(cap1_after, cap1_before);
        }

        // Verify aliased input buffers in workspace path match run_typed.
        let same_bytes = f32_bytes(&[3.0, 6.0, 9.0, 12.0]);
        let expected_alias = sess
            .run_typed(&[same_bytes.as_slice(), same_bytes.as_slice()])
            .expect("run_typed aliased");
        sess.run_typed_with_workspace(&[same_bytes.as_slice(), same_bytes.as_slice()], &mut ws)
            .expect("workspace aliased");
        assert_eq!(
            ws.output_bytes(0).expect("alias out0"),
            expected_alias[0].bytes
        );
        assert_eq!(
            ws.output_bytes(1).expect("alias out1"),
            expected_alias[1].bytes
        );

        // Verify signature validation rejects incompatible workspaces.
        let other_mlir = CString::new(
            "module @m {\n\
               func.func @add_i32(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {\n\
                 %s = stablehlo.add %a, %b : tensor<4xi32>\n\
                 func.return %s : tensor<4xi32>\n\
               }\n\
             }\n",
        )
        .expect("other mlir");
        let mut other_sess_ptr: *mut CastForgeSession = std::ptr::null_mut();
        let rc_other = unsafe {
            castforge_session_create(
                other_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut other_sess_ptr,
                &raw mut err,
            )
        };
        assert_eq!(rc_other, 0, "other create failed: {}", take_c_string(err));
        let other_sess = unsafe { &*other_sess_ptr };
        let mut other_ws = other_sess
            .create_compiled_workspace()
            .expect("other workspace");
        let mismatch_err = sess
            .run_typed_with_workspace(
                &[same_bytes.as_slice(), same_bytes.as_slice()],
                &mut other_ws,
            )
            .expect_err("mismatched workspace must be rejected");
        assert!(
            mismatch_err.contains("signature mismatch"),
            "unexpected mismatch error: {mismatch_err}"
        );

        unsafe {
            castforge_session_destroy(other_sess_ptr);
            castforge_session_destroy(sess_ptr);
        }
    }

    #[test]
    fn test_compiled_workspace_send_and_ptr_clearing_on_early_error() {
        let mlir = CString::new(
            "module @m {\n\
               func.func @add_f32(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
                 %s = stablehlo.add %a, %b : tensor<4xf32>\n\
                 func.return %s : tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir");
        let cfg = CString::new(r#"{"execution_mode":"compiled"}"#).expect("cfg");
        let mut sess_ptr: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut sess_ptr,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "create failed: {}", take_c_string(err));
        let sess = Arc::new(unsafe { *Box::from_raw(sess_ptr) });

        let ws = sess
            .create_compiled_workspace()
            .expect("create compiled workspace");
        assert!(ws.input_ptrs.is_empty());
        assert!(ws.output_ptrs.is_empty());

        // Move workspace across threads, run inference, and move it back.
        let sess_worker = Arc::clone(&sess);
        let a = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let b = f32_bytes(&[10.0, 20.0, 30.0, 40.0]);
        let expected = sess.run_typed_bytes(&[&a, &b]).expect("run_typed_bytes");

        let mut ws = std::thread::spawn(move || {
            let mut ws = ws;
            sess_worker
                .run_typed_with_workspace(&[&a, &b], &mut ws)
                .expect("run_typed_with_workspace on worker thread");
            assert!(ws.input_ptrs.is_empty());
            assert!(ws.output_ptrs.is_empty());
            assert_eq!(ws.output_bytes(0).expect("out0"), expected[0].as_slice());
            ws
        })
        .join()
        .expect("worker thread join");

        // Pre-populate pointer vectors and trigger early errors to verify RAII cleanup.
        ws.input_ptrs.push(std::ptr::null());
        ws.output_ptrs.push(std::ptr::null_mut());
        let bad_arity = sess
            .run_typed_with_workspace(&[f32_bytes(&[1.0, 2.0, 3.0, 4.0])], &mut ws)
            .expect_err("wrong input count must fail");
        assert!(bad_arity.contains("Expected 2 input tensor(s)"));
        assert!(ws.input_ptrs.is_empty());
        assert!(ws.output_ptrs.is_empty());

        ws.input_ptrs.push(std::ptr::null());
        ws.output_ptrs.push(std::ptr::null_mut());
        let bad_len = sess
            .run_typed_with_workspace(&[vec![0u8; 4], vec![0u8; 16]], &mut ws)
            .expect_err("wrong byte length must fail");
        assert!(bad_len.contains("byte length mismatch"));
        assert!(ws.input_ptrs.is_empty());
        assert!(ws.output_ptrs.is_empty());
    }

    #[test]
    fn test_prepare_compiled_inputs_sorted_overlap_for_large_input_lists() {
        let shape = [2_i64];
        // Backing buffer of 64 f32s (256 bytes, 4-byte aligned).
        let backing: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let backing_bytes =
            unsafe { std::slice::from_raw_parts(backing.as_ptr().cast::<u8>(), backing.len() * 4) };

        // Construct 14 inputs (> SORTED_OVERLAP_THRESHOLD = 8) with:
        // - disjoint slices
        // - adjacent slices
        // - exact alias
        // - partial overlap
        // - containment overlap (wide slice containing narrower slice)
        let mut inputs: Vec<(&[u8], &[i64], CastForgeDType)> = Vec::new();
        // 0..8: 8 disjoint/adjacent 8-byte slices at offsets 0, 8, 16, ..., 56.
        for i in 0..8 {
            let off = i * 8;
            inputs.push((&backing_bytes[off..off + 8], &shape, CastForgeDType::F32));
        }
        // 8: exact alias of input 2 ([16..24]).
        inputs.push((&backing_bytes[16..24], &shape, CastForgeDType::F32));
        // 9: partial overlap with input 4 & 5 ([36..44]).
        inputs.push((&backing_bytes[36..44], &shape, CastForgeDType::F32));
        // 10: disjoint slice at [64..72].
        inputs.push((&backing_bytes[64..72], &shape, CastForgeDType::F32));
        // 11: wide slice [80..120] (10 f32s).
        let wide_shape = [10_i64];
        inputs.push((&backing_bytes[80..120], &wide_shape, CastForgeDType::F32));
        // 12: contained inside input 11 ([96..104]).
        inputs.push((&backing_bytes[96..104], &shape, CastForgeDType::F32));
        // 13: adjacent to input 11 ([120..128]).
        inputs.push((&backing_bytes[120..128], &shape, CastForgeDType::F32));

        let prepared = prepare_compiled_inputs(&inputs).expect("prepare large inputs");
        assert_eq!(prepared.len(), 14);

        // Verify no two Direct inputs overlap in address space.
        let direct_ranges: Vec<(usize, usize)> = prepared
            .iter()
            .filter_map(|p| match p {
                CompiledInput::Direct(b) => {
                    let s = b.as_ptr().addr();
                    Some((s, s + b.len()))
                }
                CompiledInput::Empty | CompiledInput::Staged(_) => None,
            })
            .collect();
        for i in 0..direct_ranges.len() {
            for j in (i + 1)..direct_ranges.len() {
                assert!(
                    !byte_ranges_overlap(direct_ranges[i], direct_ranges[j]),
                    "direct ranges {:?} and {:?} must not overlap",
                    direct_ranges[i],
                    direct_ranges[j]
                );
            }
        }

        // Exact alias (8), partial overlap (9), and contained slice (12) must be Staged.
        assert!(matches!(prepared[8], CompiledInput::Staged(_)));
        assert!(matches!(prepared[9], CompiledInput::Staged(_)));
        assert!(matches!(prepared[12], CompiledInput::Staged(_)));
        if cfg!(target_endian = "little") {
            assert!(matches!(prepared[0], CompiledInput::Direct(_)));
            assert!(matches!(prepared[10], CompiledInput::Direct(_)));
            assert!(matches!(prepared[11], CompiledInput::Direct(_)));
            assert!(matches!(prepared[13], CompiledInput::Direct(_)));
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_from_precompiled_lib_stages_in_private_temp_dir_and_rejects_symlink_or_tamper() {
        use std::os::unix::fs::PermissionsExt;

        let dir = create_secure_temp_dir("cf_precompiled_stage").expect("temp dir");
        let mlir = "module {\n\
            func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {\n\
                %c = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>\n\
                %r = stablehlo.add %arg0, %c : tensor<2xf32>\n\
                return %r : tensor<2xf32>\n\
            }\n\
        }\n";
        let module = parse_mlir(mlir).expect("parse mlir");
        let cfg = TargetConfig::default();
        let so_bytes =
            crate::codegen::compile_shared_lib(&module, &cfg).expect("compile shared lib");
        let lib_path = dir.join("kernel.so");
        std::fs::write(&lib_path, &so_bytes).expect("write kernel.so");

        let meta = ArtifactMetadata {
            abi_version: crate::ffi::CASTFORGE_ABI_VERSION,
            session_abi_version: crate::codegen::ARTIFACT_SESSION_ABI_VERSION,
            host_triple: current_host_triple(),
            function: "main".to_string(),
            symbol: "main".to_string(),
            lib_sha256: crate::codegen::sha256_hex(&so_bytes),
            inputs: vec![ArtifactTensorSpec {
                name: "arg0".to_string(),
                shape: vec![2],
                dtype: "f32".to_string(),
                dtype_code: CastForgeDType::F32 as i32,
                num_elements: 2,
                byte_len: 8,
            }],
            outputs: vec![ArtifactTensorSpec {
                name: "out0".to_string(),
                shape: vec![2],
                dtype: "f32".to_string(),
                dtype_code: CastForgeDType::F32 as i32,
                num_elements: 2,
                byte_len: 8,
            }],
            openmp_enabled: false,
            intra_op_num_threads: Some(1),
            arena_f32_len: 0,
            op_profile_meta: Vec::new(),
        };
        let sidecar = sidecar_path_for_lib(&lib_path);
        std::fs::write(
            &sidecar,
            serde_json::to_string_pretty(&meta).expect("serialize meta"),
        )
        .expect("write sidecar");

        // 1. Valid precompiled library is staged into a private 0o700 temp directory.
        let session =
            CastForgeSession::from_precompiled_lib(&lib_path, None).expect("load precompiled");
        let staging_dir = session
            .compiled_lib
            .as_ref()
            .and_then(|l| l.temp_dir.clone())
            .expect("from_precompiled_lib must stage into a private temp_dir");
        assert_ne!(staging_dir, dir);
        let dir_mode = std::fs::metadata(&staging_dir)
            .expect("stat staging dir")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700, "staging temp_dir must be 0o700");
        let staged_so = staging_dir.join("libcastforge_session_kernel.so");
        let file_mode = std::fs::metadata(&staged_so)
            .expect("stat staged so")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(file_mode, 0o700, "staged .so must be 0o700");
        let out = session
            .run_f32(&[vec![10.0, 20.0]])
            .expect("run precompiled");
        assert_eq!(out, vec![11.0, 22.0]);
        drop(session);
        assert!(
            !staging_dir.exists(),
            "staging temp_dir must be removed on Drop"
        );

        // 2. Symlinked .so is rejected before SHA-256 / dlopen.
        let link_path = dir.join("symlinked.so");
        std::os::unix::fs::symlink(&lib_path, &link_path).expect("create symlink");
        std::fs::copy(&sidecar, sidecar_path_for_lib(&link_path)).expect("copy sidecar");
        let Err(sym_err) = CastForgeSession::from_precompiled_lib(&link_path, None) else {
            panic!("symlinked precompiled .so must be rejected");
        };
        assert!(
            sym_err.contains("non-regular or symlinked"),
            "expected symlink rejection, got: {sym_err}"
        );

        // 3. Tampered .so fails integrity check before staging/dlopen.
        let tampered_path = dir.join("tampered.so");
        let mut tampered_bytes = so_bytes;
        if let Some(last) = tampered_bytes.last_mut() {
            *last ^= 0xff;
        }
        std::fs::write(&tampered_path, &tampered_bytes).expect("write tampered.so");
        std::fs::copy(&sidecar, sidecar_path_for_lib(&tampered_path)).expect("copy sidecar");
        let Err(tamper_err) = CastForgeSession::from_precompiled_lib(&tampered_path, None) else {
            panic!("tampered precompiled .so must be rejected");
        };
        assert!(
            tamper_err.contains("integrity mismatch"),
            "expected integrity mismatch, got: {tamper_err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_cached_shared_lib_session_stages_in_private_temp_dir_and_rejects_symlink() {
        use std::os::unix::fs::PermissionsExt;

        let dir = create_secure_temp_dir("cf_cached_so_stage").expect("temp dir");
        let cache_dir = dir.join("cache");
        let mlir = "module {\n\
            func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {\n\
                %c = stablehlo.constant dense<[3.0, 4.0]> : tensor<2xf32>\n\
                %r = stablehlo.add %arg0, %c : tensor<2xf32>\n\
                return %r : tensor<2xf32>\n\
            }\n\
        }\n";
        let make_cfg = || ParsedSessionConfig {
            mode: ExecutionMode::Compiled,
            providers: None,
            target_cfg: TargetConfig::default(),
            cache_dir: Some(cache_dir.clone()),
            no_cache: false,
            wgpu_device: crate::codegen::WgpuDeviceOptions::default(),
            free_dim_overrides: IndexMap::new(),
            shape_cache_size: DEFAULT_SHAPE_CACHE_SIZE,
            allow_lossy_narrowing: false,
            enable_profiling: false,
            profile_file_prefix: DEFAULT_PROFILE_FILE_PREFIX.to_string(),
            profile_max_spans: DEFAULT_PROFILE_MAX_SPANS,
        };

        // Cold session populates the cache and stages into a private 0o700 temp dir.
        let module1 = parse_mlir(mlir).expect("parse mlir");
        let mut raw1: *mut CastForgeSession = std::ptr::null_mut();
        unsafe {
            build_session_from_module(module1, None, make_cfg(), &raw mut raw1)
                .expect("cold cached session");
        }
        let sess1 = unsafe { Box::from_raw(raw1) };
        let cold_dir = sess1
            .compiled_lib
            .as_ref()
            .and_then(|l| l.temp_dir.clone())
            .expect("cold session must stage in private temp_dir");
        assert!(!cold_dir.starts_with(&cache_dir));
        assert_eq!(
            std::fs::metadata(&cold_dir)
                .expect("stat cold staging dir")
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        assert_eq!(
            sess1.run_f32(&[vec![1.0, 2.0]]).expect("run cold"),
            vec![4.0, 6.0]
        );
        drop(sess1);

        // Warm cache hit also stages into a private 0o700 temp dir (never dlopen cache path).
        let module2 = parse_mlir(mlir).expect("parse mlir");
        let mut raw2: *mut CastForgeSession = std::ptr::null_mut();
        unsafe {
            build_session_from_module(module2, None, make_cfg(), &raw mut raw2)
                .expect("warm cached session");
        }
        let sess2 = unsafe { Box::from_raw(raw2) };
        let warm_dir = sess2
            .compiled_lib
            .as_ref()
            .and_then(|l| l.temp_dir.clone())
            .expect("warm session must stage in private temp_dir");
        assert!(!warm_dir.starts_with(&cache_dir));
        assert_eq!(
            std::fs::metadata(&warm_dir)
                .expect("stat warm staging dir")
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        assert_eq!(
            sess2.run_f32(&[vec![5.0, 6.0]]).expect("run warm"),
            vec![8.0, 10.0]
        );
        drop(sess2);

        // Replacing cached .so with a symlink must be rejected.
        let cached_so = std::fs::read_dir(&cache_dir)
            .expect("read cache dir")
            .filter_map(|e| e.ok().map(|x| x.path()))
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("so"))
            .expect("cached .so must exist");
        let external = dir.join("external.so");
        std::fs::rename(&cached_so, &external).expect("move cached .so out");
        std::os::unix::fs::symlink(&external, &cached_so).expect("symlink cached .so");

        let module3 = parse_mlir(mlir).expect("parse mlir");
        let mut raw3: *mut CastForgeSession = std::ptr::null_mut();
        let sym_err =
            match unsafe { build_session_from_module(module3, None, make_cfg(), &raw mut raw3) } {
                Ok(()) => {
                    unsafe {
                        drop(Box::from_raw(raw3));
                    }
                    panic!("symlinked cached .so must be rejected");
                }
                Err(e) => e,
            };
        assert!(
            sym_err.message.contains("non-regular or symlinked"),
            "expected symlink rejection, got: {sym_err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_parse_session_config_free_dim_overrides_and_cache_size() {
        let cfg = parse_session_config(
            r#"{
                "execution_mode": "compiled",
                "free_dim_overrides": {"batch": 4, "seq": 128},
                "shape_cache_size": 8
            }"#,
        )
        .expect("valid session config with overrides");
        assert_eq!(cfg.mode, ExecutionMode::Compiled);
        assert_eq!(cfg.free_dim_overrides.get("batch"), Some(&4));
        assert_eq!(cfg.free_dim_overrides.get("seq"), Some(&128));
        assert_eq!(cfg.shape_cache_size, 8);

        let cfg_default = parse_session_config(r#"{}"#).expect("default config");
        assert_eq!(cfg_default.shape_cache_size, DEFAULT_SHAPE_CACHE_SIZE);

        // Zero and negative override values must fail naming the offending dimension
        let zero_err = parse_session_config(r#"{"free_dim_overrides": {"batch": 0}}"#)
            .expect_err("zero override must fail");
        assert!(
            zero_err.contains("batch") && zero_err.contains("positive"),
            "unexpected zero override error: {zero_err}"
        );
        let neg_err = parse_session_config(r#"{"free_dim_overrides": {"seq": -4}}"#)
            .expect_err("negative override must fail");
        assert!(
            neg_err.contains("seq") && neg_err.contains("-4"),
            "unexpected negative override error: {neg_err}"
        );
        let bad_type_err = parse_session_config(r#"{"free_dim_overrides": {"batch": "4"}}"#)
            .expect_err("string override must fail");
        assert!(bad_type_err.contains("batch"));

        let zero_cache = parse_session_config(r#"{"shape_cache_size": 0}"#)
            .expect_err("zero shape_cache_size must fail");
        assert!(zero_cache.contains("shape_cache_size"));

        let over_max_cache = parse_session_config(r#"{"shape_cache_size": 257}"#)
            .expect_err("over-max shape_cache_size must fail");
        assert!(over_max_cache.contains("shape_cache_size"));
        assert!(over_max_cache.contains("256"));
    }

    fn run_session_f32_2in(
        sess: *const CastForgeSession,
        shape: &[i64],
        a: &[f32],
        b: &[f32],
    ) -> Result<(Vec<i64>, Vec<f32>), String> {
        let mut a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut shape_a = shape.to_vec();
        let mut shape_b = shape.to_vec();
        let inputs = [
            CastForgeTensor {
                data: a_bytes.as_mut_ptr(),
                byte_len: a_bytes.len(),
                shape: shape_a.as_mut_ptr(),
                rank: shape_a.len(),
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: b_bytes.as_mut_ptr(),
                byte_len: b_bytes.len(),
                shape: shape_b.as_mut_ptr(),
                rank: shape_b.len(),
                dtype: CastForgeDType::F32 as i32,
            },
        ];
        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_count: usize = 0;
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_run(
                sess,
                inputs.as_ptr(),
                inputs.len(),
                &raw mut out_ptr,
                &raw mut out_count,
                &raw mut err,
            )
        };
        if rc != 0 {
            return Err(take_c_string(err));
        }
        assert_eq!(out_count, 1);
        let out_slice = unsafe { std::slice::from_raw_parts(out_ptr, out_count) };
        let out_shape =
            unsafe { std::slice::from_raw_parts(out_slice[0].shape, out_slice[0].rank).to_vec() };
        let out_bytes = unsafe {
            std::slice::from_raw_parts(out_slice[0].data, out_slice[0].byte_len).to_vec()
        };
        unsafe { castforge_free_tensors(out_ptr, out_count) };
        let out_vals = bytes_to_f32_vec(&out_bytes, CastForgeDType::F32, false, 0, "out")?;
        Ok((out_shape, out_vals))
    }

    #[test]
    fn test_compiled_session_free_dim_overrides_eager_and_shape_mismatch() {
        let mlir = CString::new(
            "module @sym_add {\n\
               func.func @add(%a: tensor<batchxseqx4xf32>, %b: tensor<batchxseqx4xf32>) \
                   -> tensor<batchxseqx4xf32> {\n\
                 %c = stablehlo.add %a, %b : tensor<batchxseqx4xf32>\n\
                 func.return %c : tensor<batchxseqx4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir");
        let pipeline = CString::new("O3").expect("pipeline");
        let cfg = CString::new(
            r#"{"execution_mode":"compiled","free_dim_overrides":{"batch":2,"seq":3}}"#,
        )
        .expect("cfg");
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                pipeline.as_ptr(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "create failed: {}", take_c_string(err));
        assert!(!sess.is_null());

        // Eagerly compiled static session has no shape_jit cache and drops IR.
        let sess_ref = unsafe { &*sess };
        assert!(sess_ref.shape_cache_stats().is_none());
        assert!(sess_ref.interpreter_state.is_none());
        assert_eq!(sess_ref.input_specs_summary()[0].1, vec![2, 3, 4]);
        assert_eq!(sess_ref.output_specs_summary()[0].1, vec![2, 3, 4]);

        let a: Vec<f32> = (0..24).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..24).map(|i| (i as f32) + 1.0).collect();
        let (out_shape, out_vals) =
            run_session_f32_2in(sess, &[2, 3, 4], &a, &b).expect("run matching shape");
        assert_eq!(out_shape, vec![2, 3, 4]);
        for i in 0..24 {
            assert!((out_vals[i] - (a[i] + b[i])).abs() < 1e-5);
        }

        // Mismatched runtime shape is rejected cleanly.
        let bad_a = vec![1.0_f32; 4 * 3 * 4];
        let bad_b = vec![2.0_f32; 4 * 3 * 4];
        let mismatch = run_session_f32_2in(sess, &[4, 3, 4], &bad_a, &bad_b)
            .expect_err("mismatched shape must fail");
        assert!(
            mismatch.contains("shape mismatch"),
            "expected shape mismatch error, got: {mismatch}"
        );

        unsafe { castforge_session_destroy(sess) };
    }

    #[test]
    fn test_compiled_session_dynamic_jit_cache_multi_shape_hit_lru_eviction_and_onnx() {
        let mlir_str = "module @sym_add {\n\
               func.func @add(%a: tensor<batchxseqx4xf32>, %b: tensor<batchxseqx4xf32>) \
                   -> tensor<batchxseqx4xf32> {\n\
                 %c = stablehlo.add %a, %b : tensor<batchxseqx4xf32>\n\
                 func.return %c : tensor<batchxseqx4xf32>\n\
               }\n\
             }\n";
        let mlir = CString::new(mlir_str).expect("mlir");
        let jit_cfg =
            CString::new(r#"{"execution_mode":"compiled","shape_cache_size":2}"#).expect("cfg");

        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                castforge_session_create(
                    mlir.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    jit_cfg.as_ptr(),
                    &raw mut sess,
                    &raw mut err,
                )
            },
            0,
            "jit create failed: {}",
            take_c_string(err)
        );
        assert!(unsafe { &*sess }.interpreter_state.is_none());

        let run_interp_ref = |shape: &[i64], a: &[f32], b: &[f32]| -> Vec<f32> {
            let cfg_s = format!(
                "{{\"execution_mode\":\"interpreter\",\
                 \"free_dim_overrides\":{{\"batch\":{},\"seq\":{}}}}}",
                shape[0], shape[1]
            );
            let cfg_c = CString::new(cfg_s).expect("interp cfg");
            let mut isess: *mut CastForgeSession = std::ptr::null_mut();
            let mut ierr: *mut c_char = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    castforge_session_create(
                        mlir.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        cfg_c.as_ptr(),
                        &raw mut isess,
                        &raw mut ierr,
                    )
                },
                0,
                "interp create failed: {}",
                take_c_string(ierr)
            );
            let (_, vals) = run_session_f32_2in(isess, shape, a, b).expect("interp run");
            unsafe { castforge_session_destroy(isess) };
            vals
        };

        let sess_ref = unsafe { &*sess };
        assert_eq!(
            sess_ref.shape_cache_stats(),
            Some(ShapeCacheStats {
                len: 0,
                capacity: 2,
                hits: 0,
                misses: 0,
                evictions: 0,
            })
        );

        let shapes = [[2_i64, 3, 4], [3, 2, 4], [4, 1, 4]];
        let make_inputs = |s: &[i64]| {
            let n = (s[0] * s[1] * s[2]) as usize;
            let a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 + 1.0).collect();
            let b: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 2.0).collect();
            (a, b)
        };

        // 1. First shape -> miss
        let (a0, b0) = make_inputs(&shapes[0]);
        let (sh0, out0) = run_session_f32_2in(sess, &shapes[0], &a0, &b0).expect("run 0");
        let ref0 = run_interp_ref(&shapes[0], &a0, &b0);
        assert_eq!(sh0, shapes[0]);
        assert_eq!(out0, ref0);
        let st1 = sess_ref.shape_cache_stats().expect("stats");
        assert_eq!((st1.len, st1.hits, st1.misses, st1.evictions), (1, 0, 1, 0));

        // 2. Repeat first shape -> cache hit (zero recompilation)
        let (sh0_hit, out0_hit) =
            run_session_f32_2in(sess, &shapes[0], &a0, &b0).expect("run 0 hit");
        assert_eq!(sh0_hit, shapes[0]);
        assert_eq!(out0_hit, ref0);
        let st2 = sess_ref.shape_cache_stats().expect("stats");
        assert_eq!((st2.len, st2.hits, st2.misses, st2.evictions), (1, 1, 1, 0));

        // 3. Second distinct shape -> miss, fills cache to capacity 2
        let (a1, b1) = make_inputs(&shapes[1]);
        let (sh1, out1) = run_session_f32_2in(sess, &shapes[1], &a1, &b1).expect("run 1");
        let ref1 = run_interp_ref(&shapes[1], &a1, &b1);
        assert_eq!(sh1, shapes[1]);
        assert_eq!(out1, ref1);
        let st3 = sess_ref.shape_cache_stats().expect("stats");
        assert_eq!((st3.len, st3.hits, st3.misses, st3.evictions), (2, 1, 2, 0));

        // 4. Third distinct shape -> miss + LRU eviction of shapes[0]
        let (a2, b2) = make_inputs(&shapes[2]);
        let (sh2, out2) = run_session_f32_2in(sess, &shapes[2], &a2, &b2).expect("run 2");
        let ref2 = run_interp_ref(&shapes[2], &a2, &b2);
        assert_eq!(sh2, shapes[2]);
        assert_eq!(out2, ref2);
        let st4 = sess_ref.shape_cache_stats().expect("stats");
        assert_eq!((st4.len, st4.hits, st4.misses, st4.evictions), (2, 1, 3, 1));

        // 5. shapes[1] is still resident (hit), shapes[0] was evicted (miss + eviction)
        let (_, out1_hit) = run_session_f32_2in(sess, &shapes[1], &a1, &b1).expect("run 1 hit");
        assert_eq!(out1_hit, ref1);
        let st5 = sess_ref.shape_cache_stats().expect("stats");
        assert_eq!((st5.len, st5.hits, st5.misses, st5.evictions), (2, 2, 3, 1));

        let (_, out0_reload) =
            run_session_f32_2in(sess, &shapes[0], &a0, &b0).expect("run 0 reload");
        assert_eq!(out0_reload, ref0);
        let st6 = sess_ref.shape_cache_stats().expect("stats");
        assert_eq!((st6.len, st6.hits, st6.misses, st6.evictions), (2, 2, 4, 2));

        unsafe {
            castforge_session_destroy(sess);
        }

        // 6. Unmodified binary ONNX model with symbolic batch/seq dims via overrides and JIT cache
        let parsed = parse_mlir(mlir_str).expect("parse mlir");
        let onnx_bytes = crate::ir::export_onnx_bytes(&parsed).expect("export onnx");
        let onnx_fmt = CString::new("onnx").expect("onnx");
        let onnx_override_cfg = CString::new(
            r#"{"execution_mode":"compiled","free_dim_overrides":{"batch":2,"seq":3}}"#,
        )
        .expect("onnx override cfg");
        let mut onnx_sess: *mut CastForgeSession = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                castforge_session_create_from_bytes(
                    onnx_bytes.as_ptr(),
                    onnx_bytes.len(),
                    onnx_fmt.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    onnx_override_cfg.as_ptr(),
                    &raw mut onnx_sess,
                    &raw mut err,
                )
            },
            0,
            "onnx create with overrides failed: {}",
            take_c_string(err)
        );
        let (onnx_sh, onnx_out) =
            run_session_f32_2in(onnx_sess, &shapes[0], &a0, &b0).expect("onnx run");
        assert_eq!(onnx_sh, shapes[0]);
        assert_eq!(onnx_out, ref0);
        unsafe { castforge_session_destroy(onnx_sess) };
    }

    #[test]
    fn test_compiled_session_dynamic_jit_concurrent_runs() {
        #[derive(Clone, Copy)]
        struct SendSess(*const CastForgeSession);
        // SAFETY: CastForgeSession uses interior synchronization for shape JIT caching.
        unsafe impl Send for SendSess {}
        unsafe impl Sync for SendSess {}

        let mlir = CString::new(
            "module @sym_conc {\n\
               func.func @add(%a: tensor<batchx4xf32>, %b: tensor<batchx4xf32>) \
                   -> tensor<batchx4xf32> {\n\
                 %c = stablehlo.add %a, %b : tensor<batchx4xf32>\n\
                 func.return %c : tensor<batchx4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir");
        let cfg = CString::new(r#"{"execution_mode":"compiled","shape_cache_size":4}"#).expect("c");
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                castforge_session_create(
                    mlir.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg.as_ptr(),
                    &raw mut sess,
                    &raw mut err,
                )
            },
            0,
            "create failed: {}",
            take_c_string(err)
        );

        let shared = SendSess(sess);
        let handles: Vec<_> = (0..4)
            .map(|tid| {
                std::thread::spawn(move || {
                    let sess_handle = shared;
                    for iter in 0..4 {
                        let batch = i64::from((tid + iter) % 3 + 1);
                        let n = (batch * 4) as usize;
                        let a = vec![(tid + 1) as f32; n];
                        let b = vec![(iter + 2) as f32; n];
                        let (sh, out) = run_session_f32_2in(sess_handle.0, &[batch, 4], &a, &b)
                            .expect("concurrent run");
                        assert_eq!(sh, vec![batch, 4]);
                        let expected = (tid + 1 + iter + 2) as f32;
                        for &v in &out {
                            assert!((v - expected).abs() < 1e-5);
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("thread join");
        }
        let stats = unsafe { &*sess }.shape_cache_stats().expect("stats");
        assert_eq!(stats.len, 3);
        assert_eq!(stats.misses, 3);
        assert_eq!(stats.hits, 13);
        assert_eq!(stats.evictions, 0);
        unsafe { castforge_session_destroy(sess) };
    }

    #[test]
    fn test_build_artifact_metadata_with_overrides() {
        let mlir = "module @dyn_meta {\n\
               func.func @f(%x: tensor<batchxseqx4xf32>) -> tensor<batchxseqx4xf32> {\n\
                 %y = stablehlo.add %x, %x : tensor<batchxseqx4xf32>\n\
                 func.return %y : tensor<batchxseqx4xf32>\n\
               }\n\
             }\n";
        let module = parse_mlir(mlir).expect("parse");
        let err = build_artifact_metadata(&module, None, None).expect_err("dynamic must fail");
        assert!(err.contains("requires static shapes"));

        let mut overrides = IndexMap::new();
        overrides.insert("batch".to_string(), 2);
        overrides.insert("seq".to_string(), 5);
        let meta = build_artifact_metadata_with_overrides(&module, None, None, &overrides)
            .expect("overrides metadata");
        assert_eq!(meta.inputs[0].shape, vec![2, 5, 4]);
        assert_eq!(meta.outputs[0].shape, vec![2, 5, 4]);

        let mut bad = IndexMap::new();
        bad.insert("seq".to_string(), 0);
        let bad_err = build_artifact_metadata_with_overrides(&module, None, None, &bad)
            .expect_err("zero override must fail");
        assert!(bad_err.contains("seq"));
    }

    #[test]
    fn test_ffi_f16_rounding_subnormals_and_overflow_match_ir() {
        // Round-to-nearest-even midpoint ties, subnormals, and finite overflow boundaries.
        let one_plus_half_ulp = 1.0_f32 + 2.0_f32.powi(-11);
        let one_plus_three_half_ulps = 1.0_f32 + 3.0 * 2.0_f32.powi(-11);
        let min_subnormal = 2.0_f32.powi(-24);
        let half_min_subnormal = 0.5 * min_subnormal;
        let one_half_min_subnormal = 1.5 * min_subnormal;
        let two_half_min_subnormal = 2.5 * min_subnormal;
        let max_subnormal = f16_bits_to_f32(0x03ff);

        let samples = [
            one_plus_half_ulp,
            -one_plus_half_ulp,
            one_plus_three_half_ulps,
            -one_plus_three_half_ulps,
            half_min_subnormal,
            min_subnormal,
            one_half_min_subnormal,
            two_half_min_subnormal,
            max_subnormal,
            65504.0_f32,
            65519.0_f32,
            65520.0_f32,
            -65520.0_f32,
        ];
        let expected_bits: Vec<u16> = samples.iter().map(|&v| f32_to_f16_bits(v)).collect();
        // Verify specific IEEE 754 round-to-nearest-even bit patterns.
        assert_eq!(expected_bits[0], 0x3c00); // 1.0 + 2^-11 -> ties to even (1.0)
        assert_eq!(expected_bits[1], 0xbc00); // -(1.0 + 2^-11) -> ties to even (-1.0)
        assert_eq!(expected_bits[2], 0x3c02); // 1.0 + 3*2^-11 -> ties to even (1.0 + 2^-9)
        assert_eq!(expected_bits[3], 0xbc02); // -(1.0 + 3*2^-11) -> ties to even
        assert_eq!(expected_bits[4], 0x0000); // 0.5 * 2^-24 -> ties to even (0.0)
        assert_eq!(expected_bits[5], 0x0001); // 2^-24 -> smallest subnormal
        assert_eq!(expected_bits[6], 0x0002); // 1.5 * 2^-24 -> ties to even (2 * 2^-24)
        assert_eq!(expected_bits[7], 0x0002); // 2.5 * 2^-24 -> ties to even (2 * 2^-24)
        assert_eq!(expected_bits[8], 0x03ff); // max subnormal
        assert_eq!(expected_bits[9], 0x7bff); // max finite f16 (65504.0)
        assert_eq!(expected_bits[10], 0x7bff); // 65519.0 rounds to 65504.0
        assert_eq!(expected_bits[11], 0x7c00); // 65520.0 ties to +inf
        assert_eq!(expected_bits[12], 0xfc00); // -65520.0 ties to -inf

        let expected_bytes: Vec<u8> = expected_bits
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect();

        // Check f32_slice_to_bytes -> bytes_to_f32_vec.
        let encoded = f32_slice_to_bytes(&samples, CastForgeDType::F16, true, 0, "f16_out")
            .expect("encode f16");
        assert_eq!(encoded, expected_bytes);
        let decoded =
            bytes_to_f32_vec(&encoded, CastForgeDType::F16, true, 0, "f16_in").expect("decode f16");
        let expected_f32: Vec<f32> = expected_bits
            .iter()
            .map(|&bits| f16_bits_to_f32(bits))
            .collect();
        assert_eq!(decoded.len(), expected_f32.len());
        for (actual, expect) in decoded.iter().zip(expected_f32.iter()) {
            assert_eq!(actual.to_bits(), expect.to_bits());
        }

        // Check WGSL unmarshal (f32 -> f16) and marshal (f16 -> f32).
        let wgsl_f32_bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let host_f16 = unmarshal_wgsl_bytes_to_host(
            wgsl_f32_bytes,
            CastForgeDType::F16,
            WgslStorageType::F32,
            0,
            "f16_out",
        )
        .expect("unmarshal f16");
        assert_eq!(host_f16, expected_bytes);

        let marshaled_wgsl = marshal_host_bytes_to_wgsl(
            &host_f16,
            CastForgeDType::F16,
            WgslStorageType::F32,
            0,
            "f16_in",
            true,
        )
        .expect("marshal f16");
        let expected_wgsl_bytes: Vec<u8> =
            expected_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(marshaled_wgsl.as_ref(), expected_wgsl_bytes.as_slice());
    }

    #[test]
    fn test_parse_session_config_allow_lossy_narrowing() {
        let def = parse_session_config("").expect("empty config");
        assert!(!def.allow_lossy_narrowing);

        let omitted =
            parse_session_config(r#"{"execution_mode": "interpreter"}"#).expect("omitted");
        assert!(!omitted.allow_lossy_narrowing);

        let null_val = parse_session_config(r#"{"allow_lossy_narrowing": null}"#).expect("null");
        assert!(!null_val.allow_lossy_narrowing);

        let enabled = parse_session_config(r#"{"allow_lossy_narrowing": true}"#).expect("true");
        assert!(enabled.allow_lossy_narrowing);

        let disabled = parse_session_config(r#"{"allow_lossy_narrowing": false}"#).expect("false");
        assert!(!disabled.allow_lossy_narrowing);

        let bad = parse_session_config(r#"{"allow_lossy_narrowing": "yes"}"#)
            .expect_err("non-bool allow_lossy_narrowing must fail");
        assert!(
            bad.contains("Invalid `allow_lossy_narrowing` in config_json"),
            "got: {bad}"
        );
    }

    #[test]
    fn test_exactness_guards_bytes_to_f32_and_f32_to_bytes_boundaries() {
        // Signed 32/64-bit integer exact boundary: +/-16_777_216 passes; +/-16_777_217 fails.
        let i64_exact: Vec<u8> = [0_i64, 16_777_216, -16_777_216]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        for dtype in [CastForgeDType::I64, CastForgeDType::Index] {
            let decoded = bytes_to_f32_vec(&i64_exact, dtype, false, 1, "ids")
                .expect("exact i64/index boundary must succeed");
            assert_eq!(decoded, vec![0.0, 16_777_216.0, -16_777_216.0]);

            for bad_val in [16_777_217_i64, -16_777_217_i64, i64::MAX, i64::MIN] {
                let bytes: Vec<u8> = [0_i64, bad_val]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let err = bytes_to_f32_vec(&bytes, dtype, false, 1, "ids")
                    .expect_err("out-of-exact-range i64/index must fail");
                assert!(
                    err.contains("input 1") && err.contains("`ids`"),
                    "got: {err}"
                );
                assert!(err.contains("element 1"), "got: {err}");
                assert!(err.contains(&bad_val.to_string()), "got: {err}");
                assert!(err.contains(dtype.as_str()), "got: {err}");
                assert!(err.contains("execution_mode: \"compiled\""), "got: {err}");
                assert!(err.contains("allow_lossy_narrowing: true"), "got: {err}");

                // Opt-in succeeds with lossy narrowing.
                let opt = bytes_to_f32_vec(&bytes, dtype, true, 1, "ids")
                    .expect("opt-in must allow narrowing");
                assert_eq!(opt[1], bad_val as f32);
            }
        }

        let i32_exact: Vec<u8> = [16_777_216_i32, -16_777_216]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            bytes_to_f32_vec(&i32_exact, CastForgeDType::I32, false, 0, "x").expect("i32 exact"),
            vec![16_777_216.0, -16_777_216.0]
        );
        let i32_oob: Vec<u8> = [16_777_217_i32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let i32_err = bytes_to_f32_vec(&i32_oob, CastForgeDType::I32, false, 2, "counts")
            .expect_err("16_777_217 i32 must fail");
        assert!(
            i32_err.contains("input 2") && i32_err.contains("`counts`"),
            "got: {i32_err}"
        );
        assert!(
            i32_err.contains("element 0") && i32_err.contains("16777217"),
            "got: {i32_err}"
        );
        assert!(
            i32_err.contains("execution_mode: \"compiled\""),
            "got: {i32_err}"
        );
        assert!(
            i32_err.contains("allow_lossy_narrowing: true"),
            "got: {i32_err}"
        );

        // Unsigned 32/64-bit integer exact boundary: 16_777_216 passes; 16_777_217 fails.
        let u32_exact: Vec<u8> = [0_u32, 16_777_216]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            bytes_to_f32_vec(&u32_exact, CastForgeDType::U32, false, 0, "u").expect("u32 exact"),
            vec![0.0, 16_777_216.0]
        );
        let u32_oob: Vec<u8> = [16_777_217_u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u32_err = bytes_to_f32_vec(&u32_oob, CastForgeDType::U32, false, 0, "u32_in")
            .expect_err("16_777_217 u32 must fail");
        assert!(
            u32_err.contains("16777217") && u32_err.contains("ui32"),
            "got: {u32_err}"
        );

        let u64_exact: Vec<u8> = [0_u64, 16_777_216]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            bytes_to_f32_vec(&u64_exact, CastForgeDType::U64, false, 0, "u").expect("u64 exact"),
            vec![0.0, 16_777_216.0]
        );
        let u64_oob: Vec<u8> = [16_777_217_u64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u64_err = bytes_to_f32_vec(&u64_oob, CastForgeDType::U64, false, 3, "u64_in")
            .expect_err("16_777_217 u64 must fail");
        assert!(
            u64_err.contains("input 3") && u64_err.contains("`u64_in`"),
            "got: {u64_err}"
        );
        assert!(
            u64_err.contains("16777217") && u64_err.contains("ui64"),
            "got: {u64_err}"
        );

        // F64 input/output rejected when allow_lossy_narrowing is false.
        let f64_bytes = 1.5_f64.to_le_bytes();
        let f64_in_err = bytes_to_f32_vec(&f64_bytes, CastForgeDType::F64, false, 0, "weights")
            .expect_err("f64 input must fail by default");
        assert!(
            f64_in_err.contains("`weights`") && f64_in_err.contains("f64"),
            "got: {f64_in_err}"
        );
        assert!(
            f64_in_err.contains("execution_mode: \"compiled\""),
            "got: {f64_in_err}"
        );
        assert!(
            f64_in_err.contains("allow_lossy_narrowing: true"),
            "got: {f64_in_err}"
        );

        let f64_out_err = f32_slice_to_bytes(&[1.5], CastForgeDType::F64, false, 0, "out_0")
            .expect_err("f64 output must fail by default");
        assert!(
            f64_out_err.contains("`out_0`") && f64_out_err.contains("f64"),
            "got: {f64_out_err}"
        );
        assert!(
            f64_out_err.contains("allow_lossy_narrowing: true"),
            "got: {f64_out_err}"
        );

        // Output exactness checks: non-finite, out-of-range, and negative unsigned fail by default.
        for dtype in [
            CastForgeDType::I32,
            CastForgeDType::I64,
            CastForgeDType::Index,
        ] {
            f32_slice_to_bytes(&[-16_777_216.0, 16_777_216.0], dtype, false, 0, "y")
                .expect("exact signed output boundary must succeed");
            for bad in [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                16_777_218.0,
                -16_777_218.0,
            ] {
                let err = f32_slice_to_bytes(&[0.0, bad], dtype, false, 0, "y")
                    .expect_err("non-finite or out-of-range signed output must fail");
                assert!(
                    err.contains("output 0") && err.contains("`y`"),
                    "got: {err}"
                );
                assert!(err.contains("element 1"), "got: {err}");
                assert!(err.contains("allow_lossy_narrowing: true"), "got: {err}");
            }
            f32_slice_to_bytes(&[16_777_218.0], dtype, true, 0, "y")
                .expect("opt-in signed output must succeed");
        }
        for dtype in [CastForgeDType::U32, CastForgeDType::U64] {
            f32_slice_to_bytes(&[0.0, 16_777_216.0], dtype, false, 0, "uy")
                .expect("exact unsigned output boundary must succeed");
            for bad in [f32::NAN, f32::INFINITY, -1.0, 16_777_218.0] {
                let err = f32_slice_to_bytes(&[bad], dtype, false, 1, "uy")
                    .expect_err("non-finite, negative, or out-of-range unsigned output must fail");
                assert!(
                    err.contains("output 1") && err.contains("`uy`"),
                    "got: {err}"
                );
                assert!(err.contains("allow_lossy_narrowing: true"), "got: {err}");
            }
            f32_slice_to_bytes(&[-1.0, 16_777_218.0], dtype, true, 1, "uy")
                .expect("opt-in unsigned output must succeed");
        }
    }

    #[test]
    fn test_interpreter_session_f64_and_i64_exactness_and_opt_in() {
        // 1. Default interpreter session rejects f64 at creation; opt-in and compiled succeed.
        let f64_mlir = CString::new(
            "module @f64_mod {\n\
               func.func @add(%a: tensor<2xf64>, %b: tensor<2xf64>) -> tensor<2xf64> {\n\
                 %c = stablehlo.add %a, %b : tensor<2xf64>\n\
                 func.return %c : tensor<2xf64>\n\
               }\n\
             }\n",
        )
        .expect("f64 mlir");

        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc_default = unsafe {
            castforge_session_create(
                f64_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_ne!(rc_default, 0, "default interpreter must reject f64");
        assert!(sess.is_null());
        let f64_msg = take_c_string(err);
        assert!(f64_msg.contains("f64"), "got: {f64_msg}");
        assert!(
            f64_msg.contains("execution_mode: \"compiled\""),
            "got: {f64_msg}"
        );
        assert!(
            f64_msg.contains("allow_lossy_narrowing: true"),
            "got: {f64_msg}"
        );

        // Opt-in interpreter session succeeds for f64.
        let opt_in_cfg = CString::new(r#"{"allow_lossy_narrowing":true}"#).expect("cfg");
        let rc_opt = unsafe {
            castforge_session_create(
                f64_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                opt_in_cfg.as_ptr(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc_opt, 0, "opt-in f64 failed: {}", take_c_string(err));
        unsafe { castforge_session_destroy(sess) };
        sess = std::ptr::null_mut();

        // 2. Default interpreter session allows exact i64 (16_777_216) and rejects 16_777_217.
        let i64_mlir = CString::new(
            "module @i64_mod {\n\
               func.func @id(%x: tensor<2xi64>) -> tensor<2xi64> {\n\
                 func.return %x : tensor<2xi64>\n\
               }\n\
             }\n",
        )
        .expect("i64 mlir");
        let rc_i64 = unsafe {
            castforge_session_create(
                i64_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc_i64, 0, "i64 create failed: {}", take_c_string(err));

        let mut exact_bytes: Vec<u8> = [16_777_216_i64, -16_777_216]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut shape = [2_i64];
        let exact_in = CastForgeTensor {
            data: exact_bytes.as_mut_ptr(),
            byte_len: exact_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::I64 as i32,
        };
        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_count: usize = 0;
        let rc_ok = unsafe {
            castforge_session_run(
                sess,
                &raw const exact_in,
                1,
                &raw mut out_ptr,
                &raw mut out_count,
                &raw mut err,
            )
        };
        assert_eq!(
            rc_ok,
            0,
            "exact boundary run failed: {}",
            take_c_string(err)
        );
        unsafe { castforge_free_tensors(out_ptr, out_count) };

        let mut oob_bytes: Vec<u8> = [16_777_216_i64, 16_777_217]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let oob_in = CastForgeTensor {
            data: oob_bytes.as_mut_ptr(),
            byte_len: oob_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::I64 as i32,
        };
        let rc_oob = unsafe {
            castforge_session_run(
                sess,
                &raw const oob_in,
                1,
                &raw mut out_ptr,
                &raw mut out_count,
                &raw mut err,
            )
        };
        assert_ne!(
            rc_oob, 0,
            "16_777_217 must be rejected in default interpreter"
        );
        let oob_msg = take_c_string(err);
        assert!(
            oob_msg.contains("input 0") && oob_msg.contains("element 1"),
            "got: {oob_msg}"
        );
        assert!(oob_msg.contains("16777217"), "got: {oob_msg}");
        assert!(
            oob_msg.contains("execution_mode: \"compiled\""),
            "got: {oob_msg}"
        );
        assert!(
            oob_msg.contains("allow_lossy_narrowing: true"),
            "got: {oob_msg}"
        );
        unsafe { castforge_session_destroy(sess) };
        sess = std::ptr::null_mut();

        // 3. Opt-in interpreter session allows 16_777_217.
        let rc_opt_i64 = unsafe {
            castforge_session_create(
                i64_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                opt_in_cfg.as_ptr(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(
            rc_opt_i64,
            0,
            "opt-in i64 create failed: {}",
            take_c_string(err)
        );
        let rc_opt_run = unsafe {
            castforge_session_run(
                sess,
                &raw const oob_in,
                1,
                &raw mut out_ptr,
                &raw mut out_count,
                &raw mut err,
            )
        };
        assert_eq!(
            rc_opt_run,
            0,
            "opt-in i64 run failed: {}",
            take_c_string(err)
        );
        unsafe {
            castforge_free_tensors(out_ptr, out_count);
            castforge_session_destroy(sess);
        }

        // 4. Compiled session preserves exact 64-bit values without opt-in.
        let compiled_cfg = CString::new(r#"{"execution_mode":"compiled"}"#).expect("cfg");
        let mut comp_sess: *mut CastForgeSession = std::ptr::null_mut();
        let rc_comp = unsafe {
            castforge_session_create(
                i64_mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                compiled_cfg.as_ptr(),
                &raw mut comp_sess,
                &raw mut err,
            )
        };
        assert_eq!(
            rc_comp,
            0,
            "compiled i64 create failed: {}",
            take_c_string(err)
        );
        let rc_comp_run = unsafe {
            castforge_session_run(
                comp_sess,
                &raw const oob_in,
                1,
                &raw mut out_ptr,
                &raw mut out_count,
                &raw mut err,
            )
        };
        assert_eq!(
            rc_comp_run,
            0,
            "compiled i64 run failed: {}",
            take_c_string(err)
        );
        let out_slice = unsafe { std::slice::from_raw_parts(out_ptr, out_count) };
        let out_raw =
            unsafe { std::slice::from_raw_parts(out_slice[0].data, out_slice[0].byte_len) };
        let got_i64: Vec<i64> = out_raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c))
            .collect();
        assert_eq!(got_i64, vec![16_777_216, 16_777_217]);
        unsafe {
            castforge_free_tensors(out_ptr, out_count);
            castforge_session_destroy(comp_sess);
        }
    }

    #[test]
    fn test_validate_wgpu_storage_compatibility_guards_f64() {
        let f64_spec = SessionTensorSpec {
            name: "weights".to_string(),
            shape: vec![4],
            dims: vec![Dim::Static(4)],
            dtype: "f64".to_string(),
            dtype_code: CastForgeDType::F64 as i32,
            num_elements: 4,
            byte_len: 32,
        };
        let plan = crate::codegen::WgslKernelDispatchPlan {
            kernel_name: "main".to_string(),
            group: 0,
            workgroup_size: 64,
            bindings: vec![
                crate::codegen::WgslBindingDesc {
                    group: 0,
                    binding: 0,
                    name: "weights".to_string(),
                    kind: WgslBindingKind::Input { param_index: 0 },
                    storage_type: WgslStorageType::F32,
                    elem_count: 4,
                    byte_size: 16,
                    read_only: true,
                    needs_zero_init: false,
                },
                crate::codegen::WgslBindingDesc {
                    group: 0,
                    binding: 1,
                    name: "out_0".to_string(),
                    kind: WgslBindingKind::Output { output_index: 0 },
                    storage_type: WgslStorageType::F32,
                    elem_count: 4,
                    byte_size: 16,
                    read_only: false,
                    needs_zero_init: false,
                },
            ],
            arena_elems: 0,
            non_arena_workspaces: vec![],
            const_buffer_data: vec![],
            outputs: vec![],
            stages: vec![],
        };
        let err = validate_wgpu_storage_compatibility(
            std::slice::from_ref(&f64_spec),
            std::slice::from_ref(&f64_spec),
            &plan,
            false,
        )
        .expect_err("wgpu f64 storage narrowing must fail by default");
        assert!(
            err.contains("input 0") && err.contains("`weights`"),
            "got: {err}"
        );
        assert!(err.contains("f64") && err.contains("f32"), "got: {err}");
        assert!(err.contains("execution_mode: \"compiled\""), "got: {err}");
        assert!(err.contains("allow_lossy_narrowing: true"), "got: {err}");

        let f32_spec = SessionTensorSpec {
            name: "x".to_string(),
            shape: vec![4],
            dims: vec![Dim::Static(4)],
            dtype: "f32".to_string(),
            dtype_code: CastForgeDType::F32 as i32,
            num_elements: 4,
            byte_len: 16,
        };
        let out_err = validate_wgpu_storage_compatibility(
            std::slice::from_ref(&f32_spec),
            std::slice::from_ref(&f64_spec),
            &plan,
            false,
        )
        .expect_err("wgpu f64 output narrowing must fail by default");
        assert!(
            out_err.contains("output 0") && out_err.contains("`weights`"),
            "got: {out_err}"
        );
        assert!(
            out_err.contains("allow_lossy_narrowing: true"),
            "got: {out_err}"
        );

        validate_wgpu_storage_compatibility(
            std::slice::from_ref(&f64_spec),
            std::slice::from_ref(&f64_spec),
            &plan,
            true,
        )
        .expect("wgpu f64 storage narrowing must succeed with opt-in");
    }

    fn take_err(ptr: *mut c_char) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        unsafe { castforge_free_string(ptr) };
        Some(s)
    }

    #[test]
    fn test_session_profiling_config_validation() {
        let def = parse_session_config("").expect("empty config");
        assert!(!def.enable_profiling);
        assert!(!def.target_cfg.profile_ops);
        assert_eq!(def.profile_file_prefix, DEFAULT_PROFILE_FILE_PREFIX);
        assert_eq!(def.profile_max_spans, DEFAULT_PROFILE_MAX_SPANS);

        let ok = parse_session_config(
            r#"{"enable_profiling": true, "profile_file_prefix": "my_run_trace"}"#,
        )
        .expect("valid profiling config");
        assert!(ok.enable_profiling);
        assert!(
            ok.target_cfg.profile_ops,
            "enable_profiling=true should default profile_ops to true"
        );
        assert_eq!(ok.profile_file_prefix, "my_run_trace");

        let opt_out = parse_session_config(
            r#"{"enable_profiling": true, "profile_ops": false, "profile_max_spans": 64}"#,
        )
        .expect("explicit profile_ops=false config");
        assert!(opt_out.enable_profiling);
        assert!(!opt_out.target_cfg.profile_ops);
        assert_eq!(opt_out.profile_max_spans, 64);

        // Missing parent dir is allowed when profiling is disabled.
        let disabled_missing = parse_session_config(
            r#"{"enable_profiling": false, "profile_file_prefix": "/nonexistent_cf_dir_999/p"}"#,
        )
        .expect("disabled profiling should not check parent dir");
        assert!(!disabled_missing.enable_profiling);
        assert!(!disabled_missing.target_cfg.profile_ops);

        let bad_max = parse_session_config(r#"{"profile_max_spans": 0}"#)
            .expect_err("zero profile_max_spans must fail");
        assert!(bad_max.contains("profile_max_spans"), "got: {bad_max}");

        let bad_max_type = parse_session_config(r#"{"profile_max_spans": "100"}"#)
            .expect_err("non-int profile_max_spans must fail");
        assert!(
            bad_max_type.contains("profile_max_spans"),
            "got: {bad_max_type}"
        );

        let bad_flag = parse_session_config(r#"{"enable_profiling": "yes"}"#)
            .expect_err("non-bool enable_profiling must fail");
        assert!(bad_flag.contains("enable_profiling"), "got: {bad_flag}");

        let bad_prefix_type = parse_session_config(r#"{"profile_file_prefix": 123}"#)
            .expect_err("non-string profile_file_prefix must fail");
        assert!(
            bad_prefix_type.contains("profile_file_prefix"),
            "got: {bad_prefix_type}"
        );

        let empty_prefix = parse_session_config(r#"{"profile_file_prefix": "   "}"#)
            .expect_err("empty profile_file_prefix must fail");
        assert!(
            empty_prefix.contains("must not be empty"),
            "got: {empty_prefix}"
        );

        let nul_prefix = parse_session_config("{\"profile_file_prefix\": \"bad\\u0000name\"}")
            .expect_err("NUL in profile_file_prefix must fail");
        assert!(nul_prefix.contains("NUL bytes"), "got: {nul_prefix}");

        let dir_only = parse_session_config(r#"{"profile_file_prefix": "/tmp/"}"#)
            .expect_err("trailing slash prefix must fail");
        assert!(dir_only.contains("file name prefix"), "got: {dir_only}");
    }

    #[test]
    fn test_session_profiling_interpreter_and_end_profiling_lifecycle() {
        let dir = create_secure_temp_dir("cf_prof_interp").expect("temp dir");
        let prefix = dir.join("interp_prof");
        let mlir = CString::new(
            "module {\n\
               func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
                 %s = stablehlo.add %a, %b : tensor<4xf32>\n\
                 %p = stablehlo.multiply %s, %b : tensor<4xf32>\n\
                 func.return %p : tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir cstr");
        let cfg = CString::new(
            serde_json::json!({
                "execution_mode": "interpreter",
                "enable_profiling": true,
                "profile_file_prefix": prefix.to_string_lossy(),
            })
            .to_string(),
        )
        .expect("cfg cstr");

        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "create failed: {:?}", take_err(err));
        assert!(!sess.is_null());

        let mut a_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut b_bytes: Vec<u8> = [2.0f32, 3.0, 4.0, 5.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut shape = [4i64];
        let inputs = [
            CastForgeTensor {
                data: a_bytes.as_mut_ptr(),
                byte_len: a_bytes.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: b_bytes.as_mut_ptr(),
                byte_len: b_bytes.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
        ];

        // First run via castforge_session_run.
        let mut outs: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_count = 0usize;
        let rc_run = unsafe {
            castforge_session_run(
                sess,
                inputs.as_ptr(),
                inputs.len(),
                &raw mut outs,
                &raw mut out_count,
                &raw mut err,
            )
        };
        assert_eq!(rc_run, 0, "run failed: {:?}", take_err(err));
        assert_eq!(out_count, 1);
        unsafe { castforge_free_tensors(outs, out_count) };

        // Second run via castforge_session_run_into.
        let mut out_buf = vec![0u8; 16];
        let mut out_shape = [4i64];
        let mut out_tensor = CastForgeTensor {
            data: out_buf.as_mut_ptr(),
            byte_len: out_buf.len(),
            shape: out_shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        };
        let rc_into = unsafe {
            castforge_session_run_into(
                sess,
                inputs.as_ptr(),
                inputs.len(),
                &raw mut out_tensor,
                1,
                &raw mut err,
            )
        };
        assert_eq!(rc_into, 0, "run_into failed: {:?}", take_err(err));

        // End profiling and validate Chrome Trace JSON.
        let mut path_ptr: *mut c_char = std::ptr::null_mut();
        let rc_end =
            unsafe { castforge_session_end_profiling(sess, &raw mut path_ptr, &raw mut err) };
        assert_eq!(rc_end, 0, "end_profiling failed: {:?}", take_err(err));
        let trace_path = take_err(path_ptr).expect("non-null trace path");
        assert!(
            trace_path.starts_with(&prefix.to_string_lossy().to_string())
                && trace_path.ends_with(".json"),
            "unexpected trace path: {trace_path}"
        );
        let raw_json = std::fs::read_to_string(&trace_path).expect("read chrome trace");
        let parsed: serde_json::Value =
            serde_json::from_str(&raw_json).expect("valid Chrome Trace JSON");
        assert_eq!(parsed["displayTimeUnit"], "ns");
        let events = parsed["traceEvents"].as_array().expect("traceEvents array");
        assert!(
            events.len() >= 4,
            "expected >= 4 op spans across 2 runs, got {}",
            events.len()
        );
        let names: Vec<&str> = events.iter().filter_map(|e| e["name"].as_str()).collect();
        assert!(names.contains(&"stablehlo.add"), "names: {names:?}");
        assert!(names.contains(&"stablehlo.multiply"), "names: {names:?}");

        // Second call to end_profiling must return an error.
        let mut path_ptr2: *mut c_char = std::ptr::null_mut();
        let rc_end2 =
            unsafe { castforge_session_end_profiling(sess, &raw mut path_ptr2, &raw mut err) };
        assert_ne!(rc_end2, 0);
        assert!(path_ptr2.is_null());
        let err2 = take_err(err).expect("second end_profiling error");
        assert!(err2.contains("already ended"), "got: {err2}");

        // Subsequent runs still succeed with profiling disabled.
        let rc_after = unsafe {
            castforge_session_run_into(
                sess,
                inputs.as_ptr(),
                inputs.len(),
                &raw mut out_tensor,
                1,
                &raw mut err,
            )
        };
        assert_eq!(rc_after, 0, "post-end run failed: {:?}", take_err(err));

        unsafe { castforge_session_destroy(sess) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_session_profiling_errors_unprofiled_and_bad_parent_dir() {
        let mlir = CString::new(
            "module {\n\
               func.func @main(%a: tensor<2xf32>) -> tensor<2xf32> {\n\
                 %r = stablehlo.add %a, %a : tensor<2xf32>\n\
                 func.return %r : tensor<2xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir cstr");

        // Unprofiled session rejects end_profiling.
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "create failed: {:?}", take_err(err));
        let mut path_ptr: *mut c_char = std::ptr::null_mut();
        let rc_end =
            unsafe { castforge_session_end_profiling(sess, &raw mut path_ptr, &raw mut err) };
        assert_ne!(rc_end, 0);
        let msg = take_err(err).expect("unprofiled error");
        assert!(msg.contains("not enabled"), "got: {msg}");
        unsafe { castforge_session_destroy(sess) };

        // Missing parent directory fails immediately during session creation.
        let bad_cfg = CString::new(
            r#"{"enable_profiling": true, "profile_file_prefix": "/nonexistent_cf_dir_999/prof"}"#,
        )
        .expect("bad cfg");
        let mut sess2: *mut CastForgeSession = std::ptr::null_mut();
        let rc2 = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                bad_cfg.as_ptr(),
                &raw mut sess2,
                &raw mut err,
            )
        };
        assert_ne!(rc2, 0, "expected session_create to reject missing dir");
        assert!(sess2.is_null());
        let msg2 = take_err(err).expect("bad dir error");
        assert!(msg2.contains("does not exist"), "got: {msg2}");

        // Parent path pointing to a regular file fails immediately during session creation.
        let dir = create_secure_temp_dir("cf_prof_bad_parent").expect("temp dir");
        let file_path = dir.join("not_a_dir");
        std::fs::write(&file_path, b"x").expect("write file");
        let bad_file_cfg = CString::new(
            serde_json::json!({
                "enable_profiling": true,
                "profile_file_prefix": file_path.join("prof").to_string_lossy(),
            })
            .to_string(),
        )
        .expect("bad file cfg");
        let mut sess_file: *mut CastForgeSession = std::ptr::null_mut();
        let rc_file = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                bad_file_cfg.as_ptr(),
                &raw mut sess_file,
                &raw mut err,
            )
        };
        assert_ne!(rc_file, 0, "expected session_create to reject file parent");
        let msg_file = take_err(err).expect("file parent error");
        assert!(msg_file.contains("is not a directory"), "got: {msg_file}");

        // Deleting a valid parent directory after creation still fails cleanly on end_profiling.
        let vanishing_dir = dir.join("vanishing");
        std::fs::create_dir(&vanishing_dir).expect("create vanishing dir");
        let vanish_cfg = CString::new(
            serde_json::json!({
                "enable_profiling": true,
                "profile_file_prefix": vanishing_dir.join("prof").to_string_lossy(),
            })
            .to_string(),
        )
        .expect("vanish cfg");
        let mut sess3: *mut CastForgeSession = std::ptr::null_mut();
        let rc3 = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                vanish_cfg.as_ptr(),
                &raw mut sess3,
                &raw mut err,
            )
        };
        assert_eq!(rc3, 0, "create3 failed: {:?}", take_err(err));
        std::fs::remove_dir(&vanishing_dir).expect("remove vanishing dir");
        let rc_end3 =
            unsafe { castforge_session_end_profiling(sess3, &raw mut path_ptr, &raw mut err) };
        assert_ne!(rc_end3, 0);
        let msg3 = take_err(err).expect("vanished dir error");
        assert!(msg3.contains("does not exist"), "got: {msg3}");
        unsafe { castforge_session_destroy(sess3) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_session_profiling_compiled_fallback_and_profile_ops() {
        let dir = create_secure_temp_dir("cf_prof_compiled").expect("temp dir");
        let mlir = CString::new(
            "module {\n\
               func.func @add_mul(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
                 %s = stablehlo.add %a, %b : tensor<4xf32>\n\
                 %p = stablehlo.multiply %s, %b : tensor<4xf32>\n\
                 func.return %p : tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir cstr");

        for profile_ops_opt in [None, Some(false), Some(true)] {
            let prefix = dir.join(match profile_ops_opt {
                None => "compiled_default",
                Some(true) => "compiled_ops",
                Some(false) => "compiled_fallback",
            });
            let mut cfg_map = serde_json::Map::new();
            cfg_map.insert("execution_mode".to_string(), serde_json::json!("compiled"));
            cfg_map.insert("no_cache".to_string(), serde_json::json!(true));
            cfg_map.insert("enable_profiling".to_string(), serde_json::json!(true));
            cfg_map.insert(
                "profile_file_prefix".to_string(),
                serde_json::json!(prefix.to_string_lossy()),
            );
            if let Some(flag) = profile_ops_opt {
                cfg_map.insert("profile_ops".to_string(), serde_json::json!(flag));
            }
            let cfg =
                CString::new(serde_json::Value::Object(cfg_map).to_string()).expect("cfg cstr");
            let expect_ops = profile_ops_opt.unwrap_or(true);

            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_create(
                    mlir.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg.as_ptr(),
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_eq!(rc, 0, "compiled create failed: {:?}", take_err(err));

            let mut a_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let mut b_bytes: Vec<u8> = [2.0f32, 2.0, 2.0, 2.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let mut shape = [4i64];
            let inputs = [
                CastForgeTensor {
                    data: a_bytes.as_mut_ptr(),
                    byte_len: a_bytes.len(),
                    shape: shape.as_mut_ptr(),
                    rank: 1,
                    dtype: CastForgeDType::F32 as i32,
                },
                CastForgeTensor {
                    data: b_bytes.as_mut_ptr(),
                    byte_len: b_bytes.len(),
                    shape: shape.as_mut_ptr(),
                    rank: 1,
                    dtype: CastForgeDType::F32 as i32,
                },
            ];
            let mut outs: *mut CastForgeTensor = std::ptr::null_mut();
            let mut out_count = 0usize;
            let rc_run = unsafe {
                castforge_session_run(
                    sess,
                    inputs.as_ptr(),
                    inputs.len(),
                    &raw mut outs,
                    &raw mut out_count,
                    &raw mut err,
                )
            };
            assert_eq!(rc_run, 0, "compiled run failed: {:?}", take_err(err));
            unsafe { castforge_free_tensors(outs, out_count) };

            let mut path_ptr: *mut c_char = std::ptr::null_mut();
            let rc_end =
                unsafe { castforge_session_end_profiling(sess, &raw mut path_ptr, &raw mut err) };
            assert_eq!(
                rc_end,
                0,
                "compiled end_profiling failed: {:?}",
                take_err(err)
            );
            let trace_path = take_err(path_ptr).expect("trace path");
            let parsed: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&trace_path).expect("read trace"))
                    .expect("parse trace json");
            let events = parsed["traceEvents"].as_array().expect("traceEvents");
            let names: Vec<&str> = events.iter().filter_map(|e| e["name"].as_str()).collect();
            assert!(
                names.contains(&"add_mul"),
                "missing whole-run span: {names:?}"
            );
            if expect_ops {
                assert!(
                    names.contains(&"stablehlo.add") && names.contains(&"stablehlo.multiply"),
                    "expected per-op spans when profile_ops is enabled, got: {names:?}"
                );
                let parent = events
                    .iter()
                    .find(|e| e["name"].as_str() == Some("add_mul"))
                    .expect("parent span");
                let p_ts = parent["ts"].as_f64().expect("parent ts");
                let p_dur = parent["dur"].as_f64().expect("parent dur");
                for child in events
                    .iter()
                    .filter(|e| e["name"].as_str() != Some("add_mul"))
                {
                    let c_ts = child["ts"].as_f64().expect("child ts");
                    let c_dur = child["dur"].as_f64().expect("child dur");
                    assert!(c_ts >= p_ts, "child ts {c_ts} precedes parent ts {p_ts}");
                    assert!(
                        c_ts + c_dur <= p_ts + p_dur + 1e-9,
                        "child end {} exceeds parent end {}",
                        c_ts + c_dur,
                        p_ts + p_dur
                    );
                }
            } else {
                assert_eq!(events.len(), 1, "expected 1 whole-run fallback span");
            }
            unsafe { castforge_session_destroy(sess) };
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_session_profiling_concurrent_threads() {
        let dir = create_secure_temp_dir("cf_prof_concurrent").expect("temp dir");
        let prefix = dir.join("concurrent_prof");
        let mlir = CString::new(
            "module {\n\
               func.func @main(%a: tensor<4xf32>) -> tensor<4xf32> {\n\
                 %r = stablehlo.add %a, %a : tensor<4xf32>\n\
                 func.return %r : tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir cstr");
        let cfg = CString::new(
            serde_json::json!({
                "execution_mode": "interpreter",
                "enable_profiling": true,
                "profile_file_prefix": prefix.to_string_lossy(),
            })
            .to_string(),
        )
        .expect("cfg cstr");

        let mut sess_raw: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut sess_raw,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "create failed: {:?}", take_err(err));
        let sess_addr = sess_raw as usize;

        let num_threads = 4usize;
        let iters_per_thread = 5usize;
        let mut handles = Vec::with_capacity(num_threads);
        for t in 0..num_threads {
            handles.push(std::thread::spawn(move || {
                let sess_ptr = sess_addr as *const CastForgeSession;
                for i in 0..iters_per_thread {
                    let base = (t * 10 + i) as f32;
                    let mut a_bytes: Vec<u8> = [base, base + 1.0, base + 2.0, base + 3.0]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    let mut shape = [4i64];
                    let input = CastForgeTensor {
                        data: a_bytes.as_mut_ptr(),
                        byte_len: a_bytes.len(),
                        shape: shape.as_mut_ptr(),
                        rank: 1,
                        dtype: CastForgeDType::F32 as i32,
                    };
                    let mut outs: *mut CastForgeTensor = std::ptr::null_mut();
                    let mut out_count = 0usize;
                    let mut thread_err: *mut c_char = std::ptr::null_mut();
                    let rc_run = unsafe {
                        castforge_session_run(
                            sess_ptr,
                            &raw const input,
                            1,
                            &raw mut outs,
                            &raw mut out_count,
                            &raw mut thread_err,
                        )
                    };
                    assert_eq!(rc_run, 0, "thread run failed: {:?}", take_err(thread_err));
                    assert_eq!(out_count, 1);
                    unsafe { castforge_free_tensors(outs, out_count) };
                }
            }));
        }
        for h in handles {
            h.join().expect("worker thread panicked");
        }

        let mut path_ptr: *mut c_char = std::ptr::null_mut();
        let rc_end =
            unsafe { castforge_session_end_profiling(sess_raw, &raw mut path_ptr, &raw mut err) };
        assert_eq!(rc_end, 0, "end_profiling failed: {:?}", take_err(err));
        let trace_path = take_err(path_ptr).expect("trace path");
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&trace_path).expect("read trace"))
                .expect("parse trace json");
        let events = parsed["traceEvents"].as_array().expect("traceEvents");
        assert_eq!(events.len(), num_threads * iters_per_thread);
        let expected_pid = u64::from(std::process::id());
        let mut seen_tids = std::collections::HashSet::new();
        for ev in events {
            assert_eq!(ev["pid"].as_u64(), Some(expected_pid));
            if let Some(tid) = ev["tid"].as_u64() {
                seen_tids.insert(tid);
            }
        }
        assert_eq!(
            seen_tids.len(),
            num_threads,
            "expected {num_threads} distinct tid tracks, got {seen_tids:?}"
        );

        unsafe { castforge_session_destroy(sess_raw) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_session_profiling_workspace_records_spans() {
        let dir = create_secure_temp_dir("cf_prof_workspace").expect("temp dir");
        let prefix = dir.join("workspace_prof");
        let mlir = CString::new(
            "module {\n\
               func.func @add_mul(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
                 %s = stablehlo.add %a, %b : tensor<4xf32>\n\
                 %p = stablehlo.multiply %s, %b : tensor<4xf32>\n\
                 func.return %p : tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir cstr");
        let cfg = CString::new(
            serde_json::json!({
                "execution_mode": "compiled",
                "no_cache": true,
                "enable_profiling": true,
                "profile_file_prefix": prefix.to_string_lossy(),
            })
            .to_string(),
        )
        .expect("cfg cstr");

        let mut sess_raw: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut sess_raw,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "create failed: {:?}", take_err(err));
        let sess = unsafe { &*sess_raw };
        let mut ws = sess.create_compiled_workspace().expect("create workspace");
        let a_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = [2.0f32, 3.0, 4.0, 5.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        sess.run_typed_with_workspace(&[a_bytes.as_slice(), b_bytes.as_slice()], &mut ws)
            .expect("profiled workspace run");
        let out_bytes = ws.output_bytes(0).expect("output 0");
        let out_vals: Vec<f32> = out_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(out_vals, vec![6.0, 15.0, 28.0, 45.0]);

        let trace_path = sess.end_profiling().expect("end_profiling");
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&trace_path).expect("read trace"))
                .expect("parse trace");
        let events = parsed["traceEvents"].as_array().expect("traceEvents");
        let names: Vec<&str> = events.iter().filter_map(|e| e["name"].as_str()).collect();
        assert!(names.contains(&"add_mul"), "missing fn span: {names:?}");
        assert!(
            names.contains(&"stablehlo.add") && names.contains(&"stablehlo.multiply"),
            "missing op spans from workspace run: {names:?}"
        );

        // Unprofiled workspace fast path after end_profiling still succeeds.
        sess.run_typed_with_workspace(&[a_bytes.as_slice(), b_bytes.as_slice()], &mut ws)
            .expect("post-profiling workspace run");

        unsafe { castforge_session_destroy(sess_raw) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_session_profiling_precompiled_sidecar_op_meta_and_legacy_fallback() {
        let dir = create_secure_temp_dir("cf_prof_precompiled_meta").expect("temp dir");
        let mlir_src = "module {\n\
           func.func @add_mul(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
             %s = stablehlo.add %a, %b : tensor<4xf32>\n\
             %p = stablehlo.multiply %s, %b : tensor<4xf32>\n\
             func.return %p : tensor<4xf32>\n\
           }\n\
         }\n";
        let module = parse_mlir(mlir_src).expect("parse mlir");
        let target_cfg = TargetConfig::default().with_profile_ops(true);
        let so_bytes =
            crate::codegen::compile_shared_lib(&module, &target_cfg).expect("compile so");
        let lib_path = dir.join("add_mul.so");
        std::fs::write(&lib_path, &so_bytes).expect("write so");

        let mut meta =
            build_artifact_metadata_with_config(&module, Some("add_mul"), None, &target_cfg)
                .expect("build metadata with profile_ops");
        assert_eq!(meta.op_profile_meta.len(), 2);
        meta.lib_sha256 = crate::codegen::sha256_hex(&so_bytes);
        let sidecar_path = sidecar_path_for_lib(&lib_path);
        std::fs::write(
            &sidecar_path,
            serde_json::to_string_pretty(&meta).expect("serialize sidecar"),
        )
        .expect("write sidecar");

        let lib_cstr = CString::new(lib_path.to_string_lossy().as_bytes()).expect("lib cstr");

        // Missing parent dir fails immediately on precompiled session creation.
        let bad_cfg = CString::new(
            r#"{"enable_profiling": true, "profile_file_prefix": "/nonexistent_cf_dir_999/pre"}"#,
        )
        .expect("bad cfg");
        let mut bad_sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc_bad = unsafe {
            castforge_session_create_from_lib_with_config(
                lib_cstr.as_ptr(),
                std::ptr::null(),
                bad_cfg.as_ptr(),
                &raw mut bad_sess,
                &raw mut err,
            )
        };
        assert_ne!(rc_bad, 0);
        let bad_msg = take_err(err).expect("bad dir error");
        assert!(bad_msg.contains("does not exist"), "got: {bad_msg}");

        // 1. Sidecar with op_profile_meta records named ops with result, shape, and dtype.
        let prefix1 = dir.join("precompiled_named");
        let cfg1 = CString::new(
            serde_json::json!({
                "enable_profiling": true,
                "profile_file_prefix": prefix1.to_string_lossy(),
            })
            .to_string(),
        )
        .expect("cfg1");
        let mut sess1_raw: *mut CastForgeSession = std::ptr::null_mut();
        let rc1 = unsafe {
            castforge_session_create_from_lib_with_config(
                lib_cstr.as_ptr(),
                std::ptr::null(),
                cfg1.as_ptr(),
                &raw mut sess1_raw,
                &raw mut err,
            )
        };
        assert_eq!(rc1, 0, "create_from_lib failed: {:?}", take_err(err));
        let sess1 = unsafe { &*sess1_raw };
        let mut ws1 = sess1.create_compiled_workspace().expect("ws1");
        let a_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = [2.0f32, 2.0, 2.0, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        sess1
            .run_typed_with_workspace(&[a_bytes.as_slice(), b_bytes.as_slice()], &mut ws1)
            .expect("precompiled workspace run");
        let trace1 = sess1.end_profiling().expect("end_profiling 1");
        let doc1: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&trace1).expect("read trace1"))
                .expect("parse trace1");
        let events1 = doc1["traceEvents"].as_array().expect("events1");
        let add_ev = events1
            .iter()
            .find(|e| e["name"].as_str() == Some("stablehlo.add"))
            .expect("named stablehlo.add event");
        assert_eq!(add_ev["args"]["result"].as_str(), Some("%s"));
        assert_eq!(add_ev["args"]["shape"].as_str(), Some("4"));
        assert_eq!(add_ev["args"]["dtype"].as_str(), Some("f32"));
        assert!(
            events1
                .iter()
                .any(|e| e["name"].as_str() == Some("stablehlo.multiply"))
        );
        unsafe { castforge_session_destroy(sess1_raw) };

        // 2. Legacy sidecar without op_profile_meta loads cleanly and falls back to op_{idx}.
        let mut sidecar_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&sidecar_path).expect("read sidecar"))
                .expect("parse sidecar");
        sidecar_json
            .as_object_mut()
            .expect("sidecar obj")
            .remove("op_profile_meta");
        std::fs::write(
            &sidecar_path,
            serde_json::to_string_pretty(&sidecar_json).expect("legacy json"),
        )
        .expect("write legacy sidecar");

        let prefix2 = dir.join("precompiled_legacy");
        let cfg2 = CString::new(
            serde_json::json!({
                "enable_profiling": true,
                "profile_file_prefix": prefix2.to_string_lossy(),
            })
            .to_string(),
        )
        .expect("cfg2");
        let mut sess2_raw: *mut CastForgeSession = std::ptr::null_mut();
        let rc2 = unsafe {
            castforge_session_create_from_lib_with_config(
                lib_cstr.as_ptr(),
                std::ptr::null(),
                cfg2.as_ptr(),
                &raw mut sess2_raw,
                &raw mut err,
            )
        };
        assert_eq!(rc2, 0, "legacy create_from_lib failed: {:?}", take_err(err));
        let sess2 = unsafe { &*sess2_raw };
        let mut ws2 = sess2.create_compiled_workspace().expect("ws2");
        sess2
            .run_typed_with_workspace(&[a_bytes.as_slice(), b_bytes.as_slice()], &mut ws2)
            .expect("legacy workspace run");
        let trace2 = sess2.end_profiling().expect("end_profiling 2");
        let doc2: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&trace2).expect("read trace2"))
                .expect("parse trace2");
        let names2: Vec<&str> = doc2["traceEvents"]
            .as_array()
            .expect("events2")
            .iter()
            .filter_map(|e| e["name"].as_str())
            .collect();
        assert!(
            names2.contains(&"op_0"),
            "expected op_0 fallback: {names2:?}"
        );
        assert!(
            names2.contains(&"op_1"),
            "expected op_1 fallback: {names2:?}"
        );
        unsafe { castforge_session_destroy(sess2_raw) };

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_session_profiling_child_span_clamping_and_max_spans_cap() {
        let dir = create_secure_temp_dir("cf_prof_clamp_cap").expect("temp dir");
        let prefix = dir.join("clamp_cap");
        let state = SessionProfilerState::new(prefix.to_string_lossy().into_owned(), 4);
        let start = Instant::now();

        let oversized_children = vec![
            TraceSpan {
                name: "op_over".to_string(),
                cat: "compiled".to_string(),
                ts_us: 8.0,
                dur_us: 20.0,
                result_name: "%0".to_string(),
                shape: "4".to_string(),
                dtype: "f32".to_string(),
                calls: 1,
                timing_source: None,
                pid: None,
                tid: None,
            },
            TraceSpan {
                name: "op_past_end".to_string(),
                cat: "compiled".to_string(),
                ts_us: 25.0,
                dur_us: 5.0,
                result_name: "%1".to_string(),
                shape: "4".to_string(),
                dtype: "f32".to_string(),
                calls: 1,
                timing_source: None,
                pid: None,
                tid: None,
            },
            TraceSpan {
                name: "op_neg".to_string(),
                cat: "compiled".to_string(),
                ts_us: -3.0,
                dur_us: 15.0,
                result_name: "%2".to_string(),
                shape: "4".to_string(),
                dtype: "f32".to_string(),
                calls: 1,
                timing_source: None,
                pid: None,
                tid: None,
            },
            TraceSpan {
                name: "op_dropped".to_string(),
                cat: "compiled".to_string(),
                ts_us: 1.0,
                dur_us: 1.0,
                result_name: "%3".to_string(),
                shape: "4".to_string(),
                dtype: "f32".to_string(),
                calls: 1,
                timing_source: None,
                pid: None,
                tid: None,
            },
        ];
        // Parent + 4 children = 5 spans, cap = 4 -> 1 dropped span.
        state.record_compiled_run(start, 10.0, "fn_test", &[], oversized_children);
        assert_eq!(state.dropped_spans(), 1);

        // Recording another batch beyond cap increments dropped_spans without growing memory.
        state.record_compiled_run(start, 5.0, "fn_extra", &[], Vec::new());
        assert_eq!(state.dropped_spans(), 2);

        let path = state.end_and_write("compiled").expect("end_and_write");
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("read trace"))
                .expect("parse trace");
        let events = doc["traceEvents"].as_array().expect("traceEvents");
        assert_eq!(events.len(), 4);
        assert_eq!(doc["otherData"]["truncated"], true);
        assert_eq!(doc["otherData"]["dropped_spans"], 2);
        assert_eq!(doc["otherData"]["max_spans"], 4);

        let parent = &events[0];
        let p_ts = parent["ts"].as_f64().expect("p_ts");
        let p_dur = parent["dur"].as_f64().expect("p_dur");
        assert!((p_dur - 10.0).abs() < 1e-9);
        for child in &events[1..] {
            let c_ts = child["ts"].as_f64().expect("c_ts");
            let c_dur = child["dur"].as_f64().expect("c_dur");
            assert!(c_ts >= p_ts, "child ts {c_ts} < parent ts {p_ts}");
            assert!(
                c_ts + c_dur <= p_ts + p_dur + 1e-9,
                "child end {} > parent end {}",
                c_ts + c_dur,
                p_ts + p_dur
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_session_profiling_compiled_op_prof_panic_resets_and_recovers() {
        let dir = create_secure_temp_dir("cf_prof_panic_reset").expect("temp dir");
        let prefix = dir.join("panic_prof");
        let mlir = CString::new(
            "module {\n\
               func.func @add_mul(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
                 %s = stablehlo.add %a, %b : tensor<4xf32>\n\
                 %p = stablehlo.multiply %s, %b : tensor<4xf32>\n\
                 func.return %p : tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir cstr");
        let cfg = CString::new(
            serde_json::json!({
                "execution_mode": "compiled",
                "profile_ops": true,
                "enable_profiling": true,
                "profile_file_prefix": prefix.to_string_lossy(),
            })
            .to_string(),
        )
        .expect("cfg cstr");

        let mut sess_raw: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut sess_raw,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "create failed: {:?}", take_err(err));

        let sess = unsafe { &*sess_raw };
        let lib = sess.compiled_lib.as_ref().expect("compiled lib");
        let op_prof = lib.op_profiler.as_ref().expect("op profiler");
        let prof = sess.profiling.as_ref().expect("profiling state");

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = lib.invoke_profiled_with(
                prof,
                &sess.function_name,
                &sess.outputs,
                || -> Result<(), String> {
                    panic!("simulated panic inside profiled invocation");
                },
            );
        }));
        assert!(panicked.is_err(), "expected injected panic");
        assert_eq!(
            ACTIVE_OP_PROFILER_DSO.with(Cell::get),
            0,
            "TLS DSO key must be cleared on unwind"
        );

        let a_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = [2.0f32, 3.0, 4.0, 5.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let shape = [4i64];
        let validated = [
            (a_bytes.as_slice(), shape.as_slice(), CastForgeDType::F32),
            (b_bytes.as_slice(), shape.as_slice(), CastForgeDType::F32),
        ];

        // An unprofiled invoke after the panic must not record into C99 slots, proving
        // `OpProfResetGuard` called `reset_fn(0)` during unwind.
        let unprof_out = invoke_compiled_raw_with_lib(
            lib,
            &sess.outputs,
            &validated,
            sess.effective_runtime_num_threads_i32(),
        )
        .expect("unprofiled invoke after panic");
        assert_eq!(unprof_out.len(), 1);
        assert!(
            op_prof.collect_spans().is_empty(),
            "C99 op profiler must remain disabled after panic unwind"
        );

        // Subsequent profiled invocation recovers cleanly from the poisoned RwLock and records
        // fresh per-op spans.
        let prof_out = lib
            .invoke_profiled_with(prof, &sess.function_name, &sess.outputs, || {
                invoke_compiled_raw_with_lib(
                    lib,
                    &sess.outputs,
                    &validated,
                    sess.effective_runtime_num_threads_i32(),
                )
            })
            .expect("profiled invoke recovery");
        assert_eq!(prof_out.len(), 1);

        let trace_path = sess.end_profiling().expect("end_profiling");
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&trace_path).expect("read trace"))
                .expect("parse trace");
        let events = parsed["traceEvents"].as_array().expect("traceEvents");
        let names: Vec<&str> = events.iter().filter_map(|e| e["name"].as_str()).collect();
        assert!(
            names.contains(&"stablehlo.add") && names.contains(&"stablehlo.multiply"),
            "expected recovered per-op spans, got: {names:?}"
        );

        unsafe { castforge_session_destroy(sess_raw) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_session_profiling_compiled_end_profiling_race_and_shared_dso() {
        use std::sync::Barrier;

        let dir = create_secure_temp_dir("cf_prof_dso_race").expect("temp dir");
        let prefix = dir.join("dso_race_prof");
        let mlir = CString::new(
            "module {\n\
               func.func @add_mul(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
                 %s = stablehlo.add %a, %b : tensor<4xf32>\n\
                 %p = stablehlo.multiply %s, %b : tensor<4xf32>\n\
                 func.return %p : tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir cstr");
        let cfg = CString::new(
            serde_json::json!({
                "execution_mode": "compiled",
                "profile_ops": true,
                "enable_profiling": true,
                "profile_file_prefix": prefix.to_string_lossy(),
            })
            .to_string(),
        )
        .expect("cfg cstr");

        let mut sess_raw: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut sess_raw,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "create failed: {:?}", take_err(err));

        // Open a second handle to the exact same `.so` and verify both share the same DSO RwLock.
        let sess_ref = unsafe { &*sess_raw };
        let lib1 = sess_ref.compiled_lib.as_ref().expect("compiled lib");
        let so_path = lib1
            .temp_dir
            .as_ref()
            .expect("temp dir")
            .join("libcastforge_session_kernel.so");
        let lib2 = Arc::new(
            CompiledNativeLib::load_path_with_temp(
                &so_path,
                &session_entry_symbol("add_mul"),
                None,
                false,
                lib1.session_abi_version,
                lib1.arena_f32_len,
                Vec::new(),
            )
            .expect("second dlopen of same .so"),
        );
        let op1 = lib1.op_profiler.as_ref().expect("op_prof 1");
        let op2 = lib2.op_profiler.as_ref().expect("op_prof 2");
        assert_eq!(op1.dso_key, op2.dso_key);
        assert!(
            Arc::ptr_eq(&op1.lock, &op2.lock),
            "two handles to one .so must share one DSO RwLock"
        );

        let expected: Vec<u8> = [6.0f32, 15.0, 28.0, 45.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let sess_addr = sess_raw as usize;
        let outputs_clone = sess_ref.outputs.clone();
        let threads = sess_ref.effective_runtime_num_threads_i32();
        let barrier = Arc::new(Barrier::new(4));

        // 2 threads run `castforge_session_run` across the `end_profiling()` transition,
        // 1 thread runs unprofiled invocations through the second handle to the same `.so`,
        // and the main thread calls `end_profiling()` mid-flight.
        let mut handles = Vec::new();
        for _ in 0..2 {
            let b = Arc::clone(&barrier);
            let exp = expected.clone();
            handles.push(std::thread::spawn(move || {
                let sess_ptr = sess_addr as *const CastForgeSession;
                let mut a_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let mut b_bytes: Vec<u8> = [2.0f32, 3.0, 4.0, 5.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let mut shape = [4i64];
                let inputs = [
                    CastForgeTensor {
                        data: a_bytes.as_mut_ptr(),
                        byte_len: a_bytes.len(),
                        shape: shape.as_mut_ptr(),
                        rank: 1,
                        dtype: CastForgeDType::F32 as i32,
                    },
                    CastForgeTensor {
                        data: b_bytes.as_mut_ptr(),
                        byte_len: b_bytes.len(),
                        shape: shape.as_mut_ptr(),
                        rank: 1,
                        dtype: CastForgeDType::F32 as i32,
                    },
                ];
                b.wait();
                for _ in 0..20 {
                    let mut outs: *mut CastForgeTensor = std::ptr::null_mut();
                    let mut out_count = 0usize;
                    let mut thread_err: *mut c_char = std::ptr::null_mut();
                    let rc_run = unsafe {
                        castforge_session_run(
                            sess_ptr,
                            inputs.as_ptr(),
                            inputs.len(),
                            &raw mut outs,
                            &raw mut out_count,
                            &raw mut thread_err,
                        )
                    };
                    assert_eq!(rc_run, 0, "run failed: {:?}", take_err(thread_err));
                    assert_eq!(out_count, 1);
                    let got = unsafe {
                        let out = &*outs;
                        std::slice::from_raw_parts(out.data, out.byte_len).to_vec()
                    };
                    assert_eq!(got, exp);
                    unsafe { castforge_free_tensors(outs, out_count) };
                }
            }));
        }

        {
            let b = Arc::clone(&barrier);
            let exp = expected;
            let lib2_ref = Arc::clone(&lib2);
            handles.push(std::thread::spawn(move || {
                let a_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let b_bytes: Vec<u8> = [2.0f32, 3.0, 4.0, 5.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let shape = [4i64];
                let validated = [
                    (a_bytes.as_slice(), shape.as_slice(), CastForgeDType::F32),
                    (b_bytes.as_slice(), shape.as_slice(), CastForgeDType::F32),
                ];
                b.wait();
                for _ in 0..20 {
                    let out = invoke_compiled_raw_with_lib(
                        &lib2_ref,
                        &outputs_clone,
                        &validated,
                        threads,
                    )
                    .expect("shared-DSO unprofiled invoke");
                    assert_eq!(out[0].1, exp);
                }
            }));
        }

        barrier.wait();
        let mut path_ptr: *mut c_char = std::ptr::null_mut();
        let rc_end =
            unsafe { castforge_session_end_profiling(sess_raw, &raw mut path_ptr, &raw mut err) };
        assert_eq!(rc_end, 0, "end_profiling failed: {:?}", take_err(err));

        for h in handles {
            h.join().expect("worker thread panicked");
        }

        let trace_path = take_err(path_ptr).expect("trace path");
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&trace_path).expect("read trace"))
                .expect("parse trace");
        assert!(parsed["traceEvents"].is_array());

        drop(lib2);
        unsafe { castforge_session_destroy(sess_raw) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "gpu-wgpu")]
    #[test]
    fn test_session_profiling_wgpu_stage_spans() {
        let dir = create_secure_temp_dir("cf_prof_wgpu").expect("temp dir");
        let prefix = dir.join("wgpu_prof");
        let mlir = CString::new(
            "module {\n\
               func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n\
                 %s = stablehlo.add %a, %b : tensor<4xf32>\n\
                 func.return %s : tensor<4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir cstr");
        let cfg = CString::new(
            serde_json::json!({
                "execution_mode": "wgpu",
                "enable_profiling": true,
                "profile_file_prefix": prefix.to_string_lossy(),
            })
            .to_string(),
        )
        .expect("cfg cstr");

        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg.as_ptr(),
                &raw mut sess,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "wgpu create failed: {:?}", take_err(err));

        let mut a_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut b_bytes: Vec<u8> = [5.0f32, 6.0, 7.0, 8.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut shape = [4i64];
        let inputs = [
            CastForgeTensor {
                data: a_bytes.as_mut_ptr(),
                byte_len: a_bytes.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: b_bytes.as_mut_ptr(),
                byte_len: b_bytes.len(),
                shape: shape.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
        ];
        let mut outs: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_count = 0usize;
        let rc_run = unsafe {
            castforge_session_run(
                sess,
                inputs.as_ptr(),
                inputs.len(),
                &raw mut outs,
                &raw mut out_count,
                &raw mut err,
            )
        };
        assert_eq!(rc_run, 0, "wgpu run failed: {:?}", take_err(err));
        unsafe { castforge_free_tensors(outs, out_count) };

        let mut path_ptr: *mut c_char = std::ptr::null_mut();
        let rc_end =
            unsafe { castforge_session_end_profiling(sess, &raw mut path_ptr, &raw mut err) };
        assert_eq!(rc_end, 0, "wgpu end_profiling failed: {:?}", take_err(err));
        let trace_path = take_err(path_ptr).expect("trace path");
        let parsed: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&trace_path).expect("read trace"))
                .expect("parse trace json");
        assert_eq!(parsed["displayTimeUnit"], "ns");
        let events = parsed["traceEvents"].as_array().expect("traceEvents");
        assert!(!events.is_empty(), "expected >= 1 wgpu stage span");
        for ev in events {
            let src = ev["args"]["timing_source"]
                .as_str()
                .expect("timing_source metadata");
            assert!(
                src == crate::codegen::TIMING_SOURCE_GPU_TIMESTAMP
                    || src == crate::codegen::TIMING_SOURCE_HOST_SYNC_FALLBACK,
                "unexpected timing_source: {src}"
            );
        }

        unsafe { castforge_session_destroy(sess) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_validate_input_tensor_rejects_isize_max_and_allows_empty_null() {
        let elems_over_isize = (isize::MAX as usize / 4) + 1;
        let shape_over = [elems_over_isize as i64];
        let spec_over = SessionTensorSpec {
            name: "huge".to_string(),
            shape: vec![-1],
            dims: vec![Dim::Symbolic("N".to_string())],
            dtype: "f32".to_string(),
            dtype_code: CastForgeDType::F32 as i32,
            num_elements: 0,
            byte_len: 0,
        };
        let tensor_over = CastForgeTensor {
            data: std::ptr::NonNull::<u8>::dangling().as_ptr(),
            byte_len: elems_over_isize * 4,
            shape: shape_over.as_ptr().cast_mut(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        };
        let err = unsafe { validate_input_tensor(0, &tensor_over, &spec_over) }
            .expect_err("byte_len > isize::MAX must be rejected");
        assert!(
            err.contains("exceeds platform limit"),
            "unexpected error: {err}"
        );

        let shape_empty = [0i64];
        let tensor_empty = CastForgeTensor {
            data: std::ptr::null_mut(),
            byte_len: 0,
            shape: shape_empty.as_ptr().cast_mut(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        };
        let (bytes, shape, dtype) = unsafe { validate_input_tensor(0, &tensor_empty, &spec_over) }
            .expect("empty tensor with null data must be accepted");
        assert!(bytes.is_empty());
        assert_eq!(shape, &[0]);
        assert_eq!(dtype, CastForgeDType::F32);
    }

    #[test]
    fn test_unmarshal_wgsl_bytes_into_host_mismatches_and_conversions() {
        let mut dst = [0u8; 4];
        let div_err = unmarshal_wgsl_bytes_into_host(
            &[1, 2, 3],
            &mut dst,
            CastForgeDType::F32,
            WgslStorageType::F32,
            0,
            "out",
        )
        .expect_err("non-multiple raw length must fail");
        assert!(div_err.contains("not divisible by 4"), "got: {div_err}");

        let mut wrong_dst = [0u8; 2];
        let len_err = unmarshal_wgsl_bytes_into_host(
            &1.5f32.to_le_bytes(),
            &mut wrong_dst,
            CastForgeDType::F32,
            WgslStorageType::F32,
            0,
            "out",
        )
        .expect_err("mismatched destination length must fail");
        assert!(
            len_err.contains("destination byte length mismatch"),
            "got: {len_err}"
        );

        let unsup_into = unmarshal_wgsl_bytes_into_host(
            &1u32.to_le_bytes(),
            &mut dst,
            CastForgeDType::F32,
            WgslStorageType::U32,
            1,
            "bad_out",
        )
        .expect_err("unsupported pair in into_host must fail");
        assert!(
            unsup_into.contains("Unsupported Wgpu output unmarshaling"),
            "got: {unsup_into}"
        );

        let unsup_to = unmarshal_wgsl_bytes_to_host(
            1u32.to_le_bytes().to_vec(),
            CastForgeDType::F32,
            WgslStorageType::U32,
            1,
            "bad_out",
        )
        .expect_err("unsupported pair in to_host must fail");
        assert_eq!(unsup_to, unsup_into);

        // Identity copy path (F32 -> F32)
        let f32_raw = [1.25f32, -2.5f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let mut f32_dst = vec![0u8; f32_raw.len()];
        unmarshal_wgsl_bytes_into_host(
            &f32_raw,
            &mut f32_dst,
            CastForgeDType::F32,
            WgslStorageType::F32,
            0,
            "f32_out",
        )
        .expect("f32 identity unmarshal");
        assert_eq!(f32_dst, f32_raw);

        // Narrowing/widening conversions (I1, I8, I16, U8, U16, I64, Index, U64, F16, BF16, F64)
        let u32_raw = [0u32, 300u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let mut i1_dst = [0u8; 2];
        unmarshal_wgsl_bytes_into_host(
            &u32_raw,
            &mut i1_dst,
            CastForgeDType::I1,
            WgslStorageType::U32,
            0,
            "i1_out",
        )
        .expect("i1 unmarshal");
        assert_eq!(i1_dst, [0, 1]);

        let mut u8_dst = [0u8; 2];
        unmarshal_wgsl_bytes_into_host(
            &u32_raw,
            &mut u8_dst,
            CastForgeDType::U8,
            WgslStorageType::U32,
            0,
            "u8_out",
        )
        .expect("u8 unmarshal");
        assert_eq!(u8_dst, [0, 44]);

        let mut u16_dst = [0u8; 4];
        unmarshal_wgsl_bytes_into_host(
            &u32_raw,
            &mut u16_dst,
            CastForgeDType::U16,
            WgslStorageType::U32,
            0,
            "u16_out",
        )
        .expect("u16 unmarshal");
        assert_eq!(u16_dst, [0, 0, 44, 1]);

        let mut u64_dst = [0u8; 16];
        unmarshal_wgsl_bytes_into_host(
            &u32_raw,
            &mut u64_dst,
            CastForgeDType::U64,
            WgslStorageType::U32,
            0,
            "u64_out",
        )
        .expect("u64 unmarshal");
        assert_eq!(
            u64_dst[8..16],
            300u64.to_le_bytes(),
            "u64 second element mismatch"
        );

        let i32_raw = [-5i32, 1000i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>();
        let mut i8_dst = [0u8; 2];
        unmarshal_wgsl_bytes_into_host(
            &i32_raw,
            &mut i8_dst,
            CastForgeDType::I8,
            WgslStorageType::I32,
            0,
            "i8_out",
        )
        .expect("i8 unmarshal");
        assert_eq!(i8_dst[0] as i8, -5);

        let mut i16_dst = [0u8; 4];
        unmarshal_wgsl_bytes_into_host(
            &i32_raw,
            &mut i16_dst,
            CastForgeDType::I16,
            WgslStorageType::I32,
            0,
            "i16_out",
        )
        .expect("i16 unmarshal");
        assert_eq!(i16_dst[2..4], 1000i16.to_le_bytes());

        let mut i64_dst = [0u8; 16];
        unmarshal_wgsl_bytes_into_host(
            &i32_raw,
            &mut i64_dst,
            CastForgeDType::I64,
            WgslStorageType::I32,
            0,
            "i64_out",
        )
        .expect("i64 unmarshal");
        assert_eq!(i64_dst[0..8], (-5i64).to_le_bytes());

        let mut idx_dst = [0u8; 16];
        unmarshal_wgsl_bytes_into_host(
            &i32_raw,
            &mut idx_dst,
            CastForgeDType::Index,
            WgslStorageType::I32,
            0,
            "idx_out",
        )
        .expect("index unmarshal");
        assert_eq!(idx_dst, i64_dst);

        let mut f16_dst = [0u8; 4];
        unmarshal_wgsl_bytes_into_host(
            &f32_raw,
            &mut f16_dst,
            CastForgeDType::F16,
            WgslStorageType::F32,
            0,
            "f16_out",
        )
        .expect("f16 unmarshal");
        assert_eq!(f16_dst[0..2], f32_to_f16_bits(1.25).to_le_bytes());

        let mut bf16_dst = [0u8; 4];
        unmarshal_wgsl_bytes_into_host(
            &f32_raw,
            &mut bf16_dst,
            CastForgeDType::BF16,
            WgslStorageType::F32,
            0,
            "bf16_out",
        )
        .expect("bf16 unmarshal");
        assert_eq!(
            bf16_dst[0..2],
            crate::ir::f32_to_bf16_bits(1.25).to_le_bytes()
        );

        let mut f64_dst = [0u8; 16];
        unmarshal_wgsl_bytes_into_host(
            &f32_raw,
            &mut f64_dst,
            CastForgeDType::F64,
            WgslStorageType::F32,
            0,
            "f64_out",
        )
        .expect("f64 unmarshal");
        assert_eq!(f64_dst[0..8], 1.25f64.to_le_bytes());
    }

    #[test]
    fn test_stage_native_output_pointers_zero_aligned_and_unaligned() {
        let mut aligned_words = [0u64; 2];
        let aligned_ptr = aligned_words.as_mut_ptr().cast::<u8>();
        let mut unaligned_buf = [0u64; 3];
        // Offset by 1 byte so the pointer is not 4-byte aligned for F32.
        let unaligned_ptr = unsafe { unaligned_buf.as_mut_ptr().cast::<u8>().add(1) };

        let shape_zero = [0i64];
        let shape_two = [2i64];
        let outputs = [
            RawOutputTensor {
                data: std::ptr::null_mut(),
                byte_len: 0,
                shape: &shape_zero,
                dtype: CastForgeDType::F32,
            },
            RawOutputTensor {
                data: aligned_ptr,
                byte_len: 8,
                shape: &shape_two,
                dtype: CastForgeDType::F32,
            },
            RawOutputTensor {
                data: unaligned_ptr,
                byte_len: 8,
                shape: &shape_two,
                dtype: CastForgeDType::F32,
            },
        ];

        let mut dummy_outs = [0u64; 3];
        let mut output_ptrs = [std::ptr::null_mut::<c_void>(); 3];
        let mut staged_outputs: Vec<(usize, Vec<u64>)> = Vec::new();
        stage_native_output_pointers(
            &outputs,
            &mut dummy_outs,
            &mut output_ptrs,
            &mut staged_outputs,
        );

        assert_eq!(
            output_ptrs[0],
            std::ptr::from_mut(&mut dummy_outs[0]).cast::<c_void>()
        );
        if cfg!(target_endian = "little") {
            assert_eq!(output_ptrs[1], aligned_ptr.cast::<c_void>());
            assert_eq!(staged_outputs.len(), 1);
            assert_eq!(staged_outputs[0].0, 2);
            assert_eq!(staged_outputs[0].1.len(), 1);
            assert_eq!(
                output_ptrs[2],
                staged_outputs[0].1.as_mut_ptr().cast::<c_void>()
            );
        } else {
            assert_eq!(staged_outputs.len(), 2);
            assert_eq!(staged_outputs[0].0, 1);
            assert_eq!(staged_outputs[1].0, 2);
            assert_eq!(
                output_ptrs[1],
                staged_outputs[0].1.as_mut_ptr().cast::<c_void>()
            );
            assert_eq!(
                output_ptrs[2],
                staged_outputs[1].1.as_mut_ptr().cast::<c_void>()
            );
        }
    }

    #[test]
    fn test_session_metadata_symbolic_shape_and_dim_params() {
        let fetch_meta = |mlir: &str, cfg: &str| -> serde_json::Value {
            let mlir_c = CString::new(mlir).expect("mlir");
            let cfg_c = CString::new(cfg).expect("cfg");
            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_create(
                    mlir_c.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg_c.as_ptr(),
                    &raw mut sess,
                    &raw mut err,
                )
            };
            assert_eq!(rc, 0, "session create failed: {}", take_c_string(err));
            let mut meta_ptr: *mut c_char = std::ptr::null_mut();
            let mut meta_err: *mut c_char = std::ptr::null_mut();
            let rc_meta =
                unsafe { castforge_session_metadata(sess, &raw mut meta_ptr, &raw mut meta_err) };
            assert_eq!(rc_meta, 0, "metadata failed: {}", take_c_string(meta_err));
            let meta_val: serde_json::Value =
                serde_json::from_str(&take_c_string(meta_ptr)).expect("parse metadata json");
            unsafe { castforge_session_destroy(sess) };
            meta_val
        };

        // 1. Mixed static, unnamed dynamic, and named symbolic dimensions.
        let mixed_mlir = "module @mixed_dims {\n\
            func.func @forward(%a: tensor<batchx?x4xf32>, %b: tensor<batchx?x4xf32>) \
                -> tensor<batchx?x4xf32> {\n\
              %c = stablehlo.add %a, %b : tensor<batchx?x4xf32>\n\
              func.return %c : tensor<batchx?x4xf32>\n\
            }\n\
          }\n";
        let mixed_meta = fetch_meta(mixed_mlir, r#"{"execution_mode":"interpreter"}"#);
        for field in ["inputs", "outputs"] {
            assert_eq!(
                mixed_meta[field][0]["shape"],
                serde_json::json!([-1, -1, 4])
            );
            assert_eq!(
                mixed_meta[field][0]["symbolic_shape"],
                serde_json::json!(["batch", null, 4])
            );
            assert_eq!(
                mixed_meta[field][0]["dim_params"],
                serde_json::json!(["batch", null, null])
            );
        }

        // 2. Static tensor dimensions.
        let static_mlir = "module @static_dims {\n\
            func.func @forward(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {\n\
              %y = stablehlo.add %x, %x : tensor<2x3xf32>\n\
              func.return %y : tensor<2x3xf32>\n\
            }\n\
          }\n";
        let static_meta = fetch_meta(static_mlir, r#"{"execution_mode":"interpreter"}"#);
        assert_eq!(static_meta["inputs"][0]["shape"], serde_json::json!([2, 3]));
        assert_eq!(
            static_meta["inputs"][0]["symbolic_shape"],
            serde_json::json!([2, 3])
        );
        assert_eq!(
            static_meta["inputs"][0]["dim_params"],
            serde_json::json!([null, null])
        );

        // 3. Rank-0 scalar tensor (tensor<f32>) and Type::Scalar spec.
        let scalar_mlir = "module @scalar_dims {\n\
            func.func @forward(%x: tensor<f32>) -> tensor<f32> {\n\
              %y = stablehlo.add %x, %x : tensor<f32>\n\
              func.return %y : tensor<f32>\n\
            }\n\
          }\n";
        let scalar_meta = fetch_meta(scalar_mlir, r#"{"execution_mode":"interpreter"}"#);
        assert_eq!(scalar_meta["inputs"][0]["shape"], serde_json::json!([]));
        assert_eq!(
            scalar_meta["inputs"][0]["symbolic_shape"],
            serde_json::json!([])
        );
        assert_eq!(
            scalar_meta["inputs"][0]["dim_params"],
            serde_json::json!([])
        );
        let scalar_spec =
            spec_from_ir_type("s".to_string(), &Type::Scalar(DType::F32)).expect("scalar spec");
        let scalar_json = serde_json::to_value(&scalar_spec).expect("serialize scalar spec");
        assert_eq!(scalar_json["shape"], serde_json::json!([]));
        assert_eq!(scalar_json["symbolic_shape"], serde_json::json!([]));
        assert_eq!(scalar_json["dim_params"], serde_json::json!([]));

        // 4. free_dim_overrides full and partial specialization.
        let sym_mlir = "module @sym_override_meta {\n\
            func.func @add(%a: tensor<batchxseqx4xf32>, %b: tensor<batchxseqx4xf32>) \
                -> tensor<batchxseqx4xf32> {\n\
              %c = stablehlo.add %a, %b : tensor<batchxseqx4xf32>\n\
              func.return %c : tensor<batchxseqx4xf32>\n\
            }\n\
          }\n";
        let full_meta = fetch_meta(
            sym_mlir,
            r#"{"execution_mode":"compiled","free_dim_overrides":{"batch":2,"seq":3}}"#,
        );
        assert_eq!(
            full_meta["inputs"][0]["shape"],
            serde_json::json!([2, 3, 4])
        );
        assert_eq!(
            full_meta["inputs"][0]["symbolic_shape"],
            serde_json::json!([2, 3, 4])
        );
        assert_eq!(
            full_meta["inputs"][0]["dim_params"],
            serde_json::json!([null, null, null])
        );
        assert_eq!(
            full_meta["outputs"][0]["symbolic_shape"],
            serde_json::json!([2, 3, 4])
        );

        let partial_meta = fetch_meta(
            sym_mlir,
            r#"{"execution_mode":"interpreter","free_dim_overrides":{"batch":2}}"#,
        );
        assert_eq!(
            partial_meta["inputs"][0]["shape"],
            serde_json::json!([2, -1, 4])
        );
        assert_eq!(
            partial_meta["inputs"][0]["symbolic_shape"],
            serde_json::json!([2, "seq", 4])
        );
        assert_eq!(
            partial_meta["inputs"][0]["dim_params"],
            serde_json::json!([null, "seq", null])
        );

        // 5. Artifact spec round-trip (from_lib sessions).
        let artifact_spec = ArtifactTensorSpec {
            name: "%x".to_string(),
            shape: vec![2, 3],
            dtype: "f32".to_string(),
            dtype_code: CastForgeDType::F32 as i32,
            num_elements: 6,
            byte_len: 24,
        };
        let from_art = session_spec_from_artifact(artifact_spec);
        let from_art_json = serde_json::to_value(&from_art).expect("serialize artifact spec");
        assert_eq!(from_art_json["shape"], serde_json::json!([2, 3]));
        assert_eq!(from_art_json["symbolic_shape"], serde_json::json!([2, 3]));
        assert_eq!(from_art_json["dim_params"], serde_json::json!([null, null]));
    }

    fn dummy_compiled_lib(
        session_abi_version: u32,
        arena_f32_len: usize,
        arena_pool_cap: usize,
    ) -> CompiledNativeLib {
        CompiledNativeLib {
            handle: std::ptr::null_mut(),
            fn_ptr: std::ptr::null_mut(),
            session_abi_version,
            arena_f32_len,
            arena_pool: Mutex::new(Vec::new()),
            arena_pool_cap,
            temp_dir: None,
            op_profiler: None,
        }
    }

    #[test]
    fn test_compiled_native_lib_arena_pool_gating_reuse_bounds_and_poison_recovery() {
        // 0. Default cap is bounded to 1..=8.
        let default_cap = default_arena_pool_cap();
        assert!(
            (1..=8).contains(&default_cap),
            "default_arena_pool_cap must be clamped to 1..=8, got {default_cap}"
        );

        // 1. Gating: <= STACK_ARENA_MAX_ELEMS or ABI < 4 must not allocate pooled arenas.
        for (abi, len) in [
            (5, 0),
            (5, STACK_ARENA_MAX_ELEMS),
            (4, 0),
            (4, STACK_ARENA_MAX_ELEMS),
            (3, STACK_ARENA_MAX_ELEMS + 16),
            (2, STACK_ARENA_MAX_ELEMS + 16),
        ] {
            let lib = dummy_compiled_lib(abi, len, 2);
            assert!(!lib.needs_pooled_arena());
            {
                let guard = lib.checkout_arena();
                assert!(guard.is_none());
            }
            assert_eq!(
                lib.arena_pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .len(),
                0
            );
        }

        // 2. Pointer reuse & 64-byte alignment across consecutive checkouts.
        let arena_len = STACK_ARENA_MAX_ELEMS + 64;
        let cap = 2usize;
        let lib = Arc::new(dummy_compiled_lib(5, arena_len, cap));
        assert!(lib.needs_pooled_arena());

        let ptr1 = {
            let mut guard = lib.checkout_arena().expect("expected pooled arena");
            let slice = guard.as_mut_slice();
            assert_eq!(slice.len(), arena_len);
            let addr = slice.as_ptr().addr();
            assert!(
                addr.is_multiple_of(64),
                "arena must be 64-byte aligned, got 0x{addr:x}"
            );
            slice[0] = 42.5;
            addr
        };
        assert_eq!(
            lib.arena_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            1
        );

        let ptr2 = {
            let mut guard = lib.checkout_arena().expect("expected reused arena");
            let slice = guard.as_mut_slice();
            assert_eq!(slice.len(), arena_len);
            slice.as_ptr().addr()
        };
        assert_eq!(
            ptr1, ptr2,
            "consecutive checkout must reuse cached AlignedF32Arena pointer"
        );
        assert_eq!(
            lib.arena_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            1
        );

        // 3. Concurrency & bounded capacity: cap + 3 concurrent checkouts never alias and
        //    excess arenas drop outside the mutex so pool len stays capped at `cap`.
        let num_threads = cap + 3;
        let barrier = Arc::new(std::sync::Barrier::new(num_threads));
        let mut handles = Vec::with_capacity(num_threads);
        for tid in 0..num_threads {
            let lib_c = Arc::clone(&lib);
            let bar_c = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let mut guard = lib_c.checkout_arena().expect("concurrent pooled arena");
                let slice = guard.as_mut_slice();
                assert_eq!(slice.len(), arena_len);
                let marker = (tid as f32) + 100.0;
                slice[0] = marker;
                let addr = slice.as_ptr().addr();
                bar_c.wait();
                assert_eq!(
                    slice[0], marker,
                    "arena slice must remain exclusive to thread {tid}"
                );
                addr
            }));
        }
        let mut addrs = Vec::with_capacity(num_threads);
        for h in handles {
            addrs.push(h.join().expect("thread join"));
        }
        addrs.sort_unstable();
        addrs.dedup();
        assert_eq!(
            addrs.len(),
            num_threads,
            "concurrent checkouts must never alias the same arena buffer"
        );
        assert_eq!(
            lib.arena_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            cap,
            "pool size must remain bounded at arena_pool_cap"
        );

        // 4. Poisoned mutex recovery in both checkout and drop.
        let lib_poison = Arc::clone(&lib);
        let poison_res = std::thread::spawn(move || {
            let _guard = lib_poison.arena_pool.lock().expect("lock before poison");
            panic!("intentional poison for recovery test");
        })
        .join();
        assert!(poison_res.is_err());
        assert!(lib.arena_pool.is_poisoned());
        {
            let mut guard = lib.checkout_arena().expect("checkout after poison");
            assert_eq!(guard.as_mut_slice().len(), arena_len);
        }
        assert_eq!(
            lib.arena_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            cap
        );
    }

    #[test]
    fn test_castforge_available_providers_discovery_and_guards() {
        let mut prov_ptr: *mut c_char = std::ptr::null_mut();
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        let rc = unsafe { castforge_available_providers(&raw mut prov_ptr, &raw mut err_ptr) };
        assert_eq!(rc, 0, "castforge_available_providers must succeed");
        assert!(err_ptr.is_null(), "out_error must be null on success");
        assert!(!prov_ptr.is_null(), "out_providers_json must be non-null");
        let json_str = unsafe { CStr::from_ptr(prov_ptr) }
            .to_str()
            .expect("utf8")
            .to_string();
        unsafe { castforge_free_string(prov_ptr) };

        let providers: Vec<String> =
            serde_json::from_str(&json_str).expect("parse available providers JSON array");
        assert!(
            providers.contains(&"interpreter".to_string()),
            "interpreter must always be available: {providers:?}"
        );
        #[cfg(not(feature = "gpu-wgpu"))]
        assert!(
            !providers.contains(&"wgpu".to_string()),
            "wgpu must be omitted when gpu-wgpu feature is disabled: {providers:?}"
        );

        // Null output pointer fails cleanly.
        let mut null_err: *mut c_char = std::ptr::null_mut();
        let rc_null =
            unsafe { castforge_available_providers(std::ptr::null_mut(), &raw mut null_err) };
        assert_ne!(rc_null, 0);
        assert!(!null_err.is_null());
        unsafe { castforge_free_string(null_err) };

        // Aliased output pointers fail cleanly.
        let mut alias_slot: *mut c_char = std::ptr::null_mut();
        let alias_ptr = &raw mut alias_slot;
        let rc_alias = unsafe { castforge_available_providers(alias_ptr, alias_ptr) };
        assert_ne!(rc_alias, 0);
    }

    #[test]
    fn test_parse_session_config_providers_validation_and_options() {
        // String entries + object entry with options inheriting base TargetConfig.
        let parsed = parse_session_config(
            r#"{
                "simd_width": 8,
                "intra_op_num_threads": 2,
                "providers": [
                    {
                        "name": "wgpu",
                        "options": {"device": "vulkan://0", "allow_cpu_fallback": false}
                    },
                    {"name": "compiled", "options": {"intra_op_num_threads": 4, "no_cache": true}},
                    "interpreter"
                ]
            }"#,
        )
        .expect("parse providers with options");
        let list = parsed.providers.expect("providers list");
        assert_eq!(list.len(), 3);
        assert_eq!(list[0].mode, ExecutionMode::Wgpu);
        assert_eq!(list[0].wgpu_device.device.as_deref(), Some("vulkan://0"));
        assert!(!list[0].wgpu_device.allow_cpu_fallback);
        assert_eq!(list[1].mode, ExecutionMode::Compiled);
        assert_eq!(list[1].target_cfg.intra_op_num_threads, Some(4));
        assert_eq!(list[1].target_cfg.simd_width, 8);
        assert!(list[1].no_cache);
        assert_eq!(list[2].mode, ExecutionMode::Interpreter);

        // Default execution_mode ("interpreter") + providers is allowed.
        let with_default_mode = parse_session_config(
            r#"{"execution_mode": "interpreter", "providers": ["wgpu", "interpreter"]}"#,
        )
        .expect("default execution_mode with providers");
        assert_eq!(with_default_mode.providers.expect("providers").len(), 2);

        // Non-default execution_mode + providers is rejected.
        let conflict = parse_session_config(
            r#"{"execution_mode": "compiled", "providers": ["wgpu", "interpreter"]}"#,
        )
        .expect_err("non-default execution_mode + providers must fail");
        assert!(conflict.contains("execution_mode"));
        assert!(conflict.contains("providers"));

        // Empty providers array is rejected and lists valid providers.
        let empty_err =
            parse_session_config(r#"{"providers": []}"#).expect_err("empty providers must fail");
        assert!(empty_err.contains("interpreter"));
        assert!(empty_err.contains("compiled"));
        assert!(empty_err.contains("wgpu"));

        // Invalid provider name is rejected and lists valid providers.
        let bad_name = parse_session_config(r#"{"providers": ["cuda"]}"#)
            .expect_err("unknown provider must fail");
        assert!(bad_name.contains("cuda"));
        assert!(bad_name.contains("interpreter"));
        assert!(bad_name.contains("compiled"));
        assert!(bad_name.contains("wgpu"));

        // Non-array providers is rejected.
        let bad_type = parse_session_config(r#"{"providers": "interpreter"}"#)
            .expect_err("string providers must fail");
        assert!(bad_type.contains("providers"));

        // Unknown field in provider entry object is rejected.
        let bad_field =
            parse_session_config(r#"{"providers": [{"name": "interpreter", "extra": 1}]}"#)
                .expect_err("unknown provider field must fail");
        assert!(bad_field.contains("extra"));
    }

    #[test]
    fn test_session_provider_fallback_metadata_and_aggregated_error() {
        let mlir = "module {\n\
            func.func @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {\n\
                %c = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>\n\
                %r = stablehlo.add %arg0, %c : tensor<2xf32>\n\
                return %r : tensor<2xf32>\n\
            }\n\
        }\n";
        let c_mlir = CString::new(mlir).expect("c_mlir");

        let create_and_meta = |cfg: &str| -> Result<serde_json::Value, String> {
            let c_cfg = CString::new(cfg).expect("c_cfg");
            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err_ptr: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_create(
                    c_mlir.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    c_cfg.as_ptr(),
                    &raw mut sess,
                    &raw mut err_ptr,
                )
            };
            if rc != 0 {
                let msg = if err_ptr.is_null() {
                    String::new()
                } else {
                    let s = unsafe { CStr::from_ptr(err_ptr) }
                        .to_str()
                        .expect("utf8")
                        .to_string();
                    unsafe { castforge_free_string(err_ptr) };
                    s
                };
                return Err(msg);
            }
            let mut meta_ptr: *mut c_char = std::ptr::null_mut();
            let mut meta_err: *mut c_char = std::ptr::null_mut();
            let mrc =
                unsafe { castforge_session_metadata(sess, &raw mut meta_ptr, &raw mut meta_err) };
            assert_eq!(mrc, 0);
            let meta_str = unsafe { CStr::from_ptr(meta_ptr) }
                .to_str()
                .expect("utf8")
                .to_string();
            unsafe {
                castforge_free_string(meta_ptr);
                castforge_session_destroy(sess);
            }
            Ok(serde_json::from_str(&meta_str).expect("parse metadata"))
        };

        // Fallback from wgpu to interpreter when gpu-wgpu is disabled.
        #[cfg(not(feature = "gpu-wgpu"))]
        {
            let meta = create_and_meta(r#"{"providers": ["wgpu", "interpreter"]}"#)
                .expect("wgpu -> interpreter fallback");
            assert_eq!(meta["execution_mode"], "interpreter");
            assert_eq!(meta["providers"], serde_json::json!(["interpreter"]));
            assert_eq!(
                meta["provider_options"],
                serde_json::json!({"interpreter": {}})
            );

            // All failing providers return an aggregated error mentioning each provider.
            let agg_err = create_and_meta(
                r#"{"providers": [{"name": "wgpu", "options": {"device": "bad"}}, "wgpu"]}"#,
            )
            .expect_err("all failing providers must error");
            assert!(
                agg_err.contains("All requested execution providers failed"),
                "unexpected error: {agg_err}"
            );
            assert!(agg_err.contains("[wgpu]:"));
        }

        // Provider options on winning provider are recorded in metadata.
        let opts_meta = create_and_meta(
            r#"{"providers":[{"name":"interpreter","options":{"allow_lossy_narrowing":true}}]}"#,
        )
        .expect("interpreter with options");
        assert_eq!(opts_meta["execution_mode"], "interpreter");
        assert_eq!(opts_meta["providers"], serde_json::json!(["interpreter"]));
        assert_eq!(
            opts_meta["provider_options"],
            serde_json::json!({"interpreter": {"allow_lossy_narrowing": true}})
        );
    }

    #[test]
    fn test_prepare_wgpu_inputs_validates_output_count_before_marshaling_and_copies_overlap() {
        use crate::codegen::{WgslBindingDesc, WgslKernelDispatchPlan, WgslOutputDesc};

        let in_spec = SessionTensorSpec {
            name: "%x".to_string(),
            shape: vec![2],
            dims: vec![Dim::Static(2)],
            dtype: "f32".to_string(),
            dtype_code: CastForgeDType::F32 as i32,
            num_elements: 2,
            byte_len: 8,
        };
        let out_spec = SessionTensorSpec {
            name: "output_0".to_string(),
            shape: vec![2],
            dims: vec![Dim::Static(2)],
            dtype: "f32".to_string(),
            dtype_code: CastForgeDType::F32 as i32,
            num_elements: 2,
            byte_len: 8,
        };

        // Plan has 0 output descriptors (mismatched with 1 expected) AND missing input binding:
        // output-descriptor count mismatch must fire before input binding lookup / marshaling.
        let mismatched_plan = WgslKernelDispatchPlan {
            kernel_name: "main".to_string(),
            group: 0,
            workgroup_size: 64,
            bindings: Vec::new(),
            const_buffer_data: Vec::new(),
            arena_elems: 0,
            non_arena_workspaces: Vec::new(),
            outputs: Vec::new(),
            stages: Vec::new(),
        };
        let input_bytes = [0u8; 8];
        let err = prepare_wgpu_inputs(
            &mismatched_plan,
            std::slice::from_ref(&in_spec),
            std::slice::from_ref(&out_spec),
            std::iter::once((input_bytes.as_slice(), CastForgeDType::F32, None)),
            None,
            false,
        )
        .expect_err("plan output count mismatch must fail before input marshaling");
        assert!(
            err.contains("Wgpu dispatch plan has 0 output descriptor(s), expected 1"),
            "unexpected error: {err}"
        );

        // Matching plan with overlapping vs disjoint caller output buffers:
        let matching_plan = WgslKernelDispatchPlan {
            kernel_name: "main".to_string(),
            group: 0,
            workgroup_size: 64,
            bindings: vec![WgslBindingDesc {
                group: 0,
                binding: 0,
                name: "x".to_string(),
                kind: WgslBindingKind::Input { param_index: 0 },
                storage_type: WgslStorageType::F32,
                elem_count: 2,
                byte_size: 8,
                read_only: true,
                needs_zero_init: false,
            }],
            const_buffer_data: Vec::new(),
            arena_elems: 0,
            non_arena_workspaces: Vec::new(),
            outputs: vec![WgslOutputDesc {
                name: "y".to_string(),
                elem_count: 2,
                storage_type: WgslStorageType::F32,
                byte_size: 8,
            }],
            stages: Vec::new(),
        };
        let mut shared_buf = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let shape = [2i64];
        let raw_out = RawOutputTensor {
            data: shared_buf.as_mut_ptr(),
            byte_len: shared_buf.len(),
            shape: &shape,
            dtype: CastForgeDType::F32,
        };
        let overlap_range = ptr_byte_range(shared_buf.as_ptr(), shared_buf.len());
        let overlapped = prepare_wgpu_inputs(
            &matching_plan,
            std::slice::from_ref(&in_spec),
            std::slice::from_ref(&out_spec),
            std::iter::once((shared_buf.as_slice(), CastForgeDType::F32, overlap_range)),
            Some(std::slice::from_ref(&raw_out)),
            false,
        )
        .expect("overlapping input should copy into owned buffer");
        assert!(matches!(overlapped[0], Cow::Owned(_)));
        assert_eq!(overlapped[0].as_ref(), shared_buf.as_slice());

        let disjoint_in = [9u8; 8];
        let disjoint_range = ptr_byte_range(disjoint_in.as_ptr(), disjoint_in.len());
        let disjoint = prepare_wgpu_inputs(
            &matching_plan,
            std::slice::from_ref(&in_spec),
            std::slice::from_ref(&out_spec),
            std::iter::once((disjoint_in.as_slice(), CastForgeDType::F32, disjoint_range)),
            Some(std::slice::from_ref(&raw_out)),
            false,
        )
        .expect("disjoint input should stay borrowed");
        assert!(matches!(disjoint[0], Cow::Borrowed(_)));
    }

    #[test]
    fn test_resolve_dynamic_wgpu_adapter_metadata_validation() {
        use crate::codegen::{WgpuDeviceInfo, WgpuDeviceOptions, WgpuDispatchLimits};

        let limits = WgpuDispatchLimits {
            max_storage_buffers_per_shader_stage: 8,
            max_storage_buffer_binding_size: 1 << 27,
            max_buffer_size: 1 << 28,
            max_compute_workgroup_size_x: 256,
            max_compute_invocations_per_workgroup: 256,
            max_compute_workgroups_per_dimension: 65535,
        };
        let cpu_adapter = WgpuDeviceInfo {
            uri: "cpu://0".to_string(),
            name: "llvmpipe".to_string(),
            backend: "vulkan".to_string(),
            device_type: "cpu".to_string(),
            is_cpu: true,
            vendor_id: 0x10005,
            device_id: 0,
            driver: "llvmpipe".to_string(),
            driver_info: "Mesa".to_string(),
            limits,
        };
        let gpu_adapter = WgpuDeviceInfo {
            uri: "vulkan://0".to_string(),
            name: "Test GPU".to_string(),
            backend: "vulkan".to_string(),
            device_type: "discrete_gpu".to_string(),
            is_cpu: false,
            vendor_id: 0x10de,
            device_id: 0x2684,
            driver: "NVIDIA".to_string(),
            driver_info: "550".to_string(),
            limits,
        };

        // Empty adapter list fails with Device status.
        let empty_err = resolve_dynamic_wgpu_adapter_metadata(&[], &WgpuDeviceOptions::default())
            .expect_err("empty adapter list must fail");
        assert_eq!(empty_err.status, CastForgeStatus::Device);

        // CPU-only host succeeds when allow_cpu_fallback is true.
        let (uri, name) = resolve_dynamic_wgpu_adapter_metadata(
            std::slice::from_ref(&cpu_adapter),
            &WgpuDeviceOptions {
                device: None,
                allow_cpu_fallback: true,
            },
        )
        .expect("cpu adapter should be selected when allowed");
        assert_eq!(uri, "cpu://0");
        assert_eq!(name, "llvmpipe (vulkan)");

        // CPU-only host rejects when allow_cpu_fallback is false.
        let no_cpu_err = resolve_dynamic_wgpu_adapter_metadata(
            std::slice::from_ref(&cpu_adapter),
            &WgpuDeviceOptions {
                device: None,
                allow_cpu_fallback: false,
            },
        )
        .expect_err("cpu adapter must be rejected when allow_cpu_fallback is false");
        assert_eq!(no_cpu_err.status, CastForgeStatus::Device);
        assert!(
            no_cpu_err.message.contains("CPU fallback disabled"),
            "unexpected error: {}",
            no_cpu_err.message
        );

        // Invalid device URI fails with Device status.
        let bad_uri_err = resolve_dynamic_wgpu_adapter_metadata(
            std::slice::from_ref(&cpu_adapter),
            &WgpuDeviceOptions {
                device: Some("vulkan://9".to_string()),
                allow_cpu_fallback: true,
            },
        )
        .expect_err("unknown device URI must fail");
        assert_eq!(bad_uri_err.status, CastForgeStatus::Device);
        assert!(bad_uri_err.message.contains("vulkan://9"));

        // Hardware GPU adapter is selected over CPU adapter even with allow_cpu_fallback = false.
        let (gpu_uri, gpu_name) = resolve_dynamic_wgpu_adapter_metadata(
            &[cpu_adapter, gpu_adapter],
            &WgpuDeviceOptions {
                device: None,
                allow_cpu_fallback: false,
            },
        )
        .expect("hardware GPU should be selected");
        assert_eq!(gpu_uri, "vulkan://0");
        assert_eq!(gpu_name, "Test GPU (vulkan)");
    }

    #[test]
    fn test_dynamic_session_provider_fallbacks_and_wgpu_metadata() {
        let dyn_mlir = CString::new(
            "module {\n\
               func.func @main(%arg0: tensor<?xf32>, %arg1: tensor<?xf32>) -> tensor<?xf32> {\n\
                 %0 = stablehlo.add %arg0, %arg1 : tensor<?xf32>\n\
                 return %0 : tensor<?xf32>\n\
               }\n\
             }\n",
        )
        .expect("cstring");

        let create_and_meta = |cfg_json: &str| -> Result<serde_json::Value, String> {
            let cfg_c = CString::new(cfg_json).expect("cfg cstring");
            let mut sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err_ptr: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_create(
                    dyn_mlir.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg_c.as_ptr(),
                    &raw mut sess,
                    &raw mut err_ptr,
                )
            };
            if rc != 0 {
                let msg = if err_ptr.is_null() {
                    String::new()
                } else {
                    let s = unsafe { CStr::from_ptr(err_ptr) }
                        .to_str()
                        .expect("utf8")
                        .to_string();
                    unsafe { castforge_free_string(err_ptr) };
                    s
                };
                return Err(msg);
            }
            let mut meta_ptr: *mut c_char = std::ptr::null_mut();
            let mut meta_err: *mut c_char = std::ptr::null_mut();
            let mrc =
                unsafe { castforge_session_metadata(sess, &raw mut meta_ptr, &raw mut meta_err) };
            assert_eq!(mrc, 0);
            let meta_str = unsafe { CStr::from_ptr(meta_ptr) }
                .to_str()
                .expect("utf8")
                .to_string();
            unsafe {
                castforge_free_string(meta_ptr);
                castforge_session_destroy(sess);
            }
            Ok(serde_json::from_str(&meta_str).expect("parse metadata"))
        };

        // 1. Single succeeding provider omits `provider_fallbacks` from metadata JSON.
        let single_meta =
            create_and_meta(r#"{"providers": ["interpreter"]}"#).expect("interpreter session");
        assert_eq!(single_meta["execution_mode"], "interpreter");
        assert!(
            single_meta.get("provider_fallbacks").is_none(),
            "single succeeding provider must omit provider_fallbacks: {single_meta}"
        );

        // 2. Dynamic model with invalid wgpu device URI falls back to interpreter at session
        // creation and records structured fallback diagnostics.
        let fallback_meta = create_and_meta(
            r#"{"providers":[{"name":"wgpu","options":{"device":"vulkan://9"}},"interpreter"]}"#,
        )
        .expect("dynamic wgpu invalid device should fall back to interpreter");
        assert_eq!(fallback_meta["execution_mode"], "interpreter");
        assert_eq!(
            fallback_meta["providers"],
            serde_json::json!(["interpreter"])
        );
        let fallbacks = fallback_meta["provider_fallbacks"]
            .as_array()
            .expect("provider_fallbacks array must be present");
        assert_eq!(fallbacks.len(), 1);
        assert_eq!(fallbacks[0]["provider"], "wgpu");
        assert_eq!(fallbacks[0]["status"], CastForgeStatus::Device.name());
        assert_eq!(
            fallbacks[0]["status_code"],
            CastForgeStatus::Device.as_i32()
        );
        let err_msg = fallbacks[0]["error"].as_str().expect("error string");
        assert!(!err_msg.is_empty());

        // 3. When gpu-wgpu is enabled and an adapter exists, dynamic wgpu reports device_uri and
        // adapter_name immediately after creation without running inference.
        #[cfg(feature = "gpu-wgpu")]
        if let Ok(devices) = crate::codegen::list_wgpu_devices()
            && !devices.is_empty()
        {
            let wgpu_meta =
                create_and_meta(r#"{"providers": ["wgpu"]}"#).expect("dynamic wgpu session");
            assert_eq!(wgpu_meta["execution_mode"], "wgpu");
            assert!(wgpu_meta.get("provider_fallbacks").is_none());
            assert!(
                wgpu_meta["device_uri"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty()),
                "dynamic wgpu session must report non-empty device_uri: {wgpu_meta}"
            );
            assert!(
                wgpu_meta["adapter_name"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty()),
                "dynamic wgpu session must report non-empty adapter_name: {wgpu_meta}"
            );

            // On CPU-only hosts, allow_cpu_fallback=false falls back to interpreter.
            if devices.iter().all(|d| d.is_cpu) {
                let no_cpu_cfg = concat!(
                    r#"{"providers":[{"name":"wgpu","options":"#,
                    r#"{"allow_cpu_fallback":false}},"interpreter"]}"#,
                );
                let no_cpu_meta = create_and_meta(no_cpu_cfg)
                    .expect("cpu-only host with allow_cpu_fallback=false must fall back");
                assert_eq!(no_cpu_meta["execution_mode"], "interpreter");
                let fb = no_cpu_meta["provider_fallbacks"]
                    .as_array()
                    .expect("fallback record expected");
                assert_eq!(fb.len(), 1);
                assert_eq!(fb[0]["provider"], "wgpu");
                assert_eq!(fb[0]["status"], CastForgeStatus::Device.name());
                assert_eq!(fb[0]["status_code"], CastForgeStatus::Device.as_i32());
            }
        }
    }
}
