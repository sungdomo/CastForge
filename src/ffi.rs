//! C Foreign Function Interface (`extern "C"` ABI) for embedding CastForge in C, C++, Python,
//! Go, or other host runtimes (`src/ffi.rs`).

use crate::codegen::{
    BackendRegistry, GemmLoopOrder, SimdIsa, TargetConfig, evaluate_function,
    generate_synthetic_inputs, inspect_module, validate_thread_count, validate_workgroup_size,
};
use crate::ir::{
    BytecodeError, ExportTensorView, GgmlType, GgufExportOptions, GgufExportPreset,
    GgufTensorTypeOverride, MAX_GGUF_TENSOR_TYPE_OVERRIDES, Module, OpId, ParseError,
    ShapeVerifyError, TensorResolveError, VerifyError, detect_export_format, detect_import_format,
    export_gguf_file, export_gguf_file_with_options, export_onnx_binary_file, export_onnx_file,
    import_gguf_bytes, import_gguf_file, import_hf_config_json, import_hf_model_dir,
    import_onnx_bytes, import_onnx_file, import_onnx_json, import_safetensors_bytes,
    import_safetensors_file, is_mlir_bytecode, parse_mlir, parse_mlir_bytecode, print_mlir,
};
use crate::passes::{PassManager, PassRegistry};
use serde::Deserialize;
use std::cell::Cell;
use std::ffi::{CStr, CString, c_char};
use std::fmt;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

mod session;

pub use session::{
    CastForgeDType, CastForgeSession, CastForgeTensor, CompiledExecutionWorkspace,
    SessionTensorData, SessionTensorInfo, ShapeCacheStats, build_artifact_metadata,
    build_artifact_metadata_with_config, build_artifact_metadata_with_overrides,
    castforge_available_providers, castforge_free_tensors, castforge_list_devices,
    castforge_session_create, castforge_session_create_from_bytes,
    castforge_session_create_from_file, castforge_session_create_from_lib,
    castforge_session_create_from_lib_with_config, castforge_session_destroy,
    castforge_session_end_profiling, castforge_session_metadata, castforge_session_run,
    castforge_session_run_into,
};

/// ABI version exported by [`castforge_abi_version`] (matches `CASTFORGE_ABI_VERSION`).
pub const CASTFORGE_ABI_VERSION: u32 = 1;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const STATUS_UNKNOWN_CSTR: &[u8] = b"CASTFORGE_ERR_UNKNOWN\0";

/// Typed status codes returned by CastForge FFI functions (matching `CastForgeStatus` in
/// `include/castforge.h`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CastForgeStatus {
    /// Operation succeeded (`CASTFORGE_OK`).
    Ok = 0,
    /// Generic unclassified error (`CASTFORGE_ERR`).
    Err = 1,
    /// Uncaught Rust panic trapped at the FFI boundary (`CASTFORGE_ERR_PANIC`).
    Panic = 2,
    /// Invalid argument, null pointer, aliasing output, or bad config
    /// (`CASTFORGE_ERR_INVALID_ARGUMENT`).
    InvalidArgument = 3,
    /// Requested file, symbol, function, or resource was not found (`CASTFORGE_ERR_NOT_FOUND`).
    NotFound = 4,
    /// Malformed or invalid model, IR, or bytecode (`CASTFORGE_ERR_INVALID_MODEL`).
    InvalidModel = 5,
    /// Unsupported format, dtype, operation, or feature (`CASTFORGE_ERR_UNSUPPORTED`).
    Unsupported = 6,
    /// Filesystem or stream I/O failure (`CASTFORGE_ERR_IO`).
    Io = 7,
    /// Optimization pass, lowering, or codegen/compilation failure (`CASTFORGE_ERR_COMPILE`).
    Compile = 8,
    /// Runtime execution failure (`CASTFORGE_ERR_RUNTIME`).
    Runtime = 9,
    /// GPU/compute device discovery, compilation, or dispatch failure (`CASTFORGE_ERR_DEVICE`).
    Device = 10,
    /// Invalid object or lifecycle state (`CASTFORGE_ERR_INVALID_STATE`).
    InvalidState = 11,
}

impl CastForgeStatus {
    /// Returns the raw `i32` ABI value.
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Converts a raw `i32` status code into a [`CastForgeStatus`], or `None` if unknown.
    pub const fn from_raw(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::Ok),
            1 => Some(Self::Err),
            2 => Some(Self::Panic),
            3 => Some(Self::InvalidArgument),
            4 => Some(Self::NotFound),
            5 => Some(Self::InvalidModel),
            6 => Some(Self::Unsupported),
            7 => Some(Self::Io),
            8 => Some(Self::Compile),
            9 => Some(Self::Runtime),
            10 => Some(Self::Device),
            11 => Some(Self::InvalidState),
            _ => None,
        }
    }

    /// Returns the static ASCII C enum name (without trailing NUL).
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ok => "CASTFORGE_OK",
            Self::Err => "CASTFORGE_ERR",
            Self::Panic => "CASTFORGE_ERR_PANIC",
            Self::InvalidArgument => "CASTFORGE_ERR_INVALID_ARGUMENT",
            Self::NotFound => "CASTFORGE_ERR_NOT_FOUND",
            Self::InvalidModel => "CASTFORGE_ERR_INVALID_MODEL",
            Self::Unsupported => "CASTFORGE_ERR_UNSUPPORTED",
            Self::Io => "CASTFORGE_ERR_IO",
            Self::Compile => "CASTFORGE_ERR_COMPILE",
            Self::Runtime => "CASTFORGE_ERR_RUNTIME",
            Self::Device => "CASTFORGE_ERR_DEVICE",
            Self::InvalidState => "CASTFORGE_ERR_INVALID_STATE",
        }
    }

    const fn c_name(self) -> &'static [u8] {
        match self {
            Self::Ok => b"CASTFORGE_OK\0",
            Self::Err => b"CASTFORGE_ERR\0",
            Self::Panic => b"CASTFORGE_ERR_PANIC\0",
            Self::InvalidArgument => b"CASTFORGE_ERR_INVALID_ARGUMENT\0",
            Self::NotFound => b"CASTFORGE_ERR_NOT_FOUND\0",
            Self::InvalidModel => b"CASTFORGE_ERR_INVALID_MODEL\0",
            Self::Unsupported => b"CASTFORGE_ERR_UNSUPPORTED\0",
            Self::Io => b"CASTFORGE_ERR_IO\0",
            Self::Compile => b"CASTFORGE_ERR_COMPILE\0",
            Self::Runtime => b"CASTFORGE_ERR_RUNTIME\0",
            Self::Device => b"CASTFORGE_ERR_DEVICE\0",
            Self::InvalidState => b"CASTFORGE_ERR_INVALID_STATE\0",
        }
    }
}

thread_local! {
    static LAST_ERROR_CODE: Cell<i32> = const { Cell::new(CastForgeStatus::Ok as i32) };
}

fn set_last_error_code(status: CastForgeStatus) {
    LAST_ERROR_CODE.with(|slot| slot.set(status.as_i32()));
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FfiError {
    pub(crate) status: CastForgeStatus,
    pub(crate) message: String,
}

impl FfiError {
    pub(crate) fn new(status: CastForgeStatus, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    pub(crate) fn invalid_argument(message: impl Into<String>) -> Self {
        Self::new(CastForgeStatus::InvalidArgument, message)
    }

    pub(crate) fn not_found(message: impl Into<String>) -> Self {
        Self::new(CastForgeStatus::NotFound, message)
    }

    pub(crate) fn invalid_model(message: impl Into<String>) -> Self {
        Self::new(CastForgeStatus::InvalidModel, message)
    }

    pub(crate) fn unsupported(message: impl Into<String>) -> Self {
        Self::new(CastForgeStatus::Unsupported, message)
    }

    pub(crate) fn compile(message: impl Into<String>) -> Self {
        Self::new(CastForgeStatus::Compile, message)
    }

    pub(crate) fn runtime(message: impl Into<String>) -> Self {
        Self::new(CastForgeStatus::Runtime, message)
    }

    pub(crate) fn device(message: impl Into<String>) -> Self {
        Self::new(CastForgeStatus::Device, message)
    }

    pub(crate) fn invalid_state(message: impl Into<String>) -> Self {
        Self::new(CastForgeStatus::InvalidState, message)
    }

    pub(crate) fn from_io_with_context(err: &io::Error, message: impl Into<String>) -> Self {
        let status = if err.kind() == io::ErrorKind::NotFound {
            CastForgeStatus::NotFound
        } else {
            CastForgeStatus::Io
        };
        Self::new(status, message)
    }
}

impl fmt::Display for FfiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl From<io::Error> for FfiError {
    fn from(err: io::Error) -> Self {
        let msg = err.to_string();
        Self::from_io_with_context(&err, msg)
    }
}

impl From<ParseError> for FfiError {
    fn from(err: ParseError) -> Self {
        Self::invalid_model(err.to_string())
    }
}

impl From<VerifyError> for FfiError {
    fn from(err: VerifyError) -> Self {
        Self::invalid_model(err.to_string())
    }
}

impl From<ShapeVerifyError> for FfiError {
    fn from(err: ShapeVerifyError) -> Self {
        Self::invalid_model(err.to_string())
    }
}

impl From<BytecodeError> for FfiError {
    fn from(err: BytecodeError) -> Self {
        let status = match &err {
            BytecodeError::UnsupportedVersion { .. } => CastForgeStatus::Unsupported,
            _ => CastForgeStatus::InvalidModel,
        };
        Self::new(status, err.to_string())
    }
}

impl From<TensorResolveError> for FfiError {
    fn from(err: TensorResolveError) -> Self {
        let status = match &err {
            TensorResolveError::ExternalIo { source, .. } => {
                if source.kind() == io::ErrorKind::NotFound {
                    CastForgeStatus::NotFound
                } else {
                    CastForgeStatus::Io
                }
            }
            TensorResolveError::GgmlDecode { .. }
            | TensorResolveError::RawDecodeMismatch { .. }
            | TensorResolveError::BudgetExceeded { .. } => CastForgeStatus::InvalidModel,
        };
        Self::new(status, err.to_string())
    }
}

pub(crate) fn classify_anyhow_error(
    err: &anyhow::Error,
    default_status: CastForgeStatus,
) -> FfiError {
    classify_anyhow_with_message(err, default_status, err.to_string())
}

pub(crate) fn classify_anyhow_with_message(
    err: &anyhow::Error,
    default_status: CastForgeStatus,
    message: String,
) -> FfiError {
    for cause in err.chain() {
        if let Some(io_err) = cause.downcast_ref::<io::Error>() {
            return FfiError::from_io_with_context(io_err, message);
        }
        if cause.downcast_ref::<ParseError>().is_some()
            || cause.downcast_ref::<VerifyError>().is_some()
            || cause.downcast_ref::<ShapeVerifyError>().is_some()
        {
            return FfiError::new(CastForgeStatus::InvalidModel, message);
        }
        if let Some(bc_err) = cause.downcast_ref::<BytecodeError>() {
            let status = match bc_err {
                BytecodeError::UnsupportedVersion { .. } => CastForgeStatus::Unsupported,
                _ => CastForgeStatus::InvalidModel,
            };
            return FfiError::new(status, message);
        }
        if let Some(tr_err) = cause.downcast_ref::<TensorResolveError>() {
            let status = match tr_err {
                TensorResolveError::ExternalIo { source, .. } => {
                    if source.kind() == io::ErrorKind::NotFound {
                        CastForgeStatus::NotFound
                    } else {
                        CastForgeStatus::Io
                    }
                }
                TensorResolveError::GgmlDecode { .. }
                | TensorResolveError::RawDecodeMismatch { .. }
                | TensorResolveError::BudgetExceeded { .. } => CastForgeStatus::InvalidModel,
            };
            return FfiError::new(status, message);
        }
    }

    let lower = message.to_ascii_lowercase();
    if lower.contains("not found")
        || lower.contains("does not exist")
        || lower.contains("no such file")
    {
        return FfiError::new(CastForgeStatus::NotFound, message);
    }
    if lower.contains("unsupported")
        || lower.contains("unrecognized")
        || lower.contains("requires `--features")
        || lower.contains("requires --features")
        || lower.contains("not enabled")
        || lower.contains("not implemented")
    {
        return FfiError::new(CastForgeStatus::Unsupported, message);
    }
    FfiError::new(default_status, message)
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum TensorTypeOverrideJson {
    Spec(String),
    Object {
        pattern: String,
        #[serde(alias = "type")]
        target_type: String,
    },
}

impl TensorTypeOverrideJson {
    fn into_override(self) -> Result<GgufTensorTypeOverride, FfiError> {
        match self {
            Self::Spec(spec) => GgufTensorTypeOverride::parse(&spec)
                .map_err(|e| FfiError::invalid_argument(format!("{e:#}"))),
            Self::Object {
                pattern,
                target_type,
            } => {
                let target_type = GgmlType::parse_export_target(&target_type)
                    .map_err(|e| FfiError::invalid_argument(e.to_string()))?;
                Ok(GgufTensorTypeOverride {
                    pattern,
                    target_type,
                })
            }
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ExportOptionsJson {
    #[serde(alias = "type", alias = "target_type", alias = "preset")]
    gguf_type: Option<String>,
    #[serde(alias = "gguf_pure")]
    pure: Option<bool>,
    #[serde(alias = "gguf_leave_output_tensor")]
    leave_output_tensor: Option<bool>,
    #[serde(alias = "gguf_output_tensor_type")]
    output_tensor_type: Option<String>,
    #[serde(alias = "gguf_token_embedding_type")]
    token_embedding_type: Option<String>,
    #[serde(
        alias = "gguf_tensor_type",
        alias = "tensor_type",
        alias = "tensor_types"
    )]
    tensor_type_overrides: Vec<TensorTypeOverrideJson>,
}

impl ExportOptionsJson {
    fn has_gguf_options(&self) -> bool {
        self.gguf_type.is_some()
            || self.pure.is_some()
            || self.leave_output_tensor.is_some()
            || self.output_tensor_type.is_some()
            || self.token_embedding_type.is_some()
            || !self.tensor_type_overrides.is_empty()
    }

    fn into_gguf_options(self) -> Result<GgufExportOptions, FfiError> {
        let preset = self
            .gguf_type
            .as_deref()
            .map(GgufExportPreset::parse)
            .transpose()
            .map_err(|e| FfiError::invalid_argument(e.to_string()))?;
        let output_tensor_type = self
            .output_tensor_type
            .as_deref()
            .map(GgmlType::parse_export_target)
            .transpose()
            .map_err(|e| FfiError::invalid_argument(e.to_string()))?;
        let token_embedding_type = self
            .token_embedding_type
            .as_deref()
            .map(GgmlType::parse_export_target)
            .transpose()
            .map_err(|e| FfiError::invalid_argument(e.to_string()))?;
        if self.tensor_type_overrides.len() > MAX_GGUF_TENSOR_TYPE_OVERRIDES {
            return Err(FfiError::invalid_argument(format!(
                "Too many GGUF tensor type overrides: {} exceeds maximum allowed \
                 ({MAX_GGUF_TENSOR_TYPE_OVERRIDES})",
                self.tensor_type_overrides.len()
            )));
        }
        let tensor_type_overrides = self
            .tensor_type_overrides
            .into_iter()
            .map(TensorTypeOverrideJson::into_override)
            .collect::<Result<Vec<_>, _>>()?;
        let opts = GgufExportOptions {
            target_type: None,
            preset,
            pure: self.pure.unwrap_or(false),
            leave_output_tensor: self.leave_output_tensor.unwrap_or(false),
            output_tensor_type,
            token_embedding_type,
            tensor_type_overrides,
            imatrix: None,
        };
        opts.validate()
            .map_err(|e| FfiError::invalid_argument(format!("{e:#}")))?;
        Ok(opts)
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct CompileConfigOverrides {
    arch: Option<String>,
    tile_m: Option<usize>,
    tile_n: Option<usize>,
    tile_k: Option<usize>,
    simd_width: Option<usize>,
    wgsl_workgroup_size: Option<u32>,
    loop_order: Option<String>,
    unroll_factor: Option<usize>,
    vectorize: Option<bool>,
    reg_tile_m: Option<usize>,
    reg_tile_n: Option<usize>,
    collapse_loops: Option<bool>,
    parallel: Option<bool>,
    intra_op_num_threads: Option<usize>,
    l2_tile_size: Option<usize>,
    prefetch_distance: Option<usize>,
    split_k: Option<usize>,
    loop_skew: Option<bool>,
    double_buffer: Option<bool>,
    simd_isa: Option<String>,
    profile_ops: Option<bool>,
}

/// Returns the C ABI version number (`1`).
pub extern "C" fn castforge_abi_version() -> u32 {
    CASTFORGE_ABI_VERSION
}

/// Returns a static NUL-terminated version string matching `CARGO_PKG_VERSION`.
pub extern "C" fn castforge_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Returns the thread-local [`CastForgeStatus`] code from the latest FFI call on this thread.
pub extern "C" fn castforge_last_error_code() -> i32 {
    LAST_ERROR_CODE.with(Cell::get)
}

/// Returns a static NUL-terminated ASCII name for any [`CastForgeStatus`] code.
pub extern "C" fn castforge_status_name(status_code: i32) -> *const c_char {
    let bytes =
        CastForgeStatus::from_raw(status_code).map_or(STATUS_UNKNOWN_CSTR, CastForgeStatus::c_name);
    bytes.as_ptr().cast::<c_char>()
}

/// Frees a NUL-terminated string previously allocated and returned by CastForge FFI functions.
///
/// # Safety
///
/// `ptr` must be either null or a pointer previously returned by a CastForge FFI function that
/// has not yet been freed.
pub unsafe extern "C" fn castforge_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            drop(CString::from_raw(ptr));
        }
    }
}

/// Optimizes an MLIR text string using `pipeline_spec` (e.g., `"O2"`, `"cse,dce"`) and writes
/// the resulting MLIR text to `*out_mlir` and optional JSON telemetry to `*out_telemetry_json`.
///
/// Returns `0` on success or a non-zero status code on failure (populating `*out_error` when
/// non-null).
///
/// # Safety
///
/// - `input_mlir` and `pipeline_spec` must be valid, NUL-terminated UTF-8 C strings.
/// - `out_mlir` must be a valid non-null pointer to a `*mut c_char`.
/// - `out_telemetry_json` and `out_error` may be null or valid pointers to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_optimize_mlir(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    out_mlir: *mut *mut c_char,
    out_telemetry_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_mlir);
        init_out_ptr(out_telemetry_json);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_optimize_mlir",
        &[
            out_mlir.cast::<()>(),
            out_telemetry_json.cast::<()>(),
            out_error.cast::<()>(),
        ],
        out_error,
        || unsafe { optimize_mlir_inner(input_mlir, pipeline_spec, out_mlir, out_telemetry_json) },
    )
}

/// Compiles an MLIR text string through `pipeline_spec` (or empty string for no passes) and emits
/// source code for `target_name` (`"rust"`, `"c"`, `"wgsl"`, `"cuda"`, `"msl"`, `"hip"`,
/// `"opencl"`).
///
/// Returns `0` on success or a non-zero status code on failure (populating `*out_error` when
/// non-null).
///
/// # Safety
///
/// - `input_mlir`, `pipeline_spec`, and `target_name` must be valid NUL-terminated C strings.
/// - `out_code` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_compile_mlir(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    target_name: *const c_char,
    out_code: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_code);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_compile_mlir",
        &[out_code.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe { compile_mlir_inner(input_mlir, pipeline_spec, target_name, out_code) },
    )
}

/// Compiles an MLIR text string through optional `pipeline_spec`, optional JSON [`TargetConfig`]
/// overrides (`config_json`), and optional `.safetensors` weights (`weights_path`), emitting
/// source code for `target_name`.
///
/// Returns `0` on success or a non-zero status code on failure (populating `*out_error` when
/// non-null).
///
/// # Safety
///
/// - `input_mlir` and `target_name` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `pipeline_spec`, `config_json`, and `weights_path` may be null or valid UTF-8 C strings.
/// - `out_code` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_compile_mlir_with_config(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    target_name: *const c_char,
    config_json: *const c_char,
    weights_path: *const c_char,
    out_code: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_code);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_compile_mlir_with_config",
        &[out_code.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe {
            compile_mlir_with_config_inner(
                input_mlir,
                pipeline_spec,
                target_name,
                config_json,
                weights_path,
                out_code,
            )
        },
    )
}

/// Imports a model file or directory (`mlirbc`, `gguf`, `onnx`, `safetensors`, or `hf_config`),
/// optionally runs `pipeline_spec`, optionally saves weights to `save_weights_path`, and writes
/// the resulting MLIR text to `*out_mlir`.
///
/// Returns `0` on success or a non-zero status code on failure (populating `*out_error` when
/// non-null).
///
/// # Safety
///
/// - `input_path` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `format`, `pipeline_spec`, and `save_weights_path` may be null or valid UTF-8 C strings.
/// - `out_mlir` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_import_model(
    input_path: *const c_char,
    format: *const c_char,
    pipeline_spec: *const c_char,
    save_weights_path: *const c_char,
    out_mlir: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_mlir);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_import_model",
        &[out_mlir.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe {
            import_model_inner(
                input_path,
                format,
                pipeline_spec,
                save_weights_path,
                out_mlir,
            )
        },
    )
}

/// Exports an MLIR module (optionally loading `.safetensors` `weights_path` and running
/// `pipeline_spec`) to `output_path` in `format` (`gguf`, `onnx`, or `safetensors`).
///
/// Returns `0` on success or a non-zero status code on failure (populating `*out_error` when
/// non-null).
///
/// # Safety
///
/// - `input_mlir` and `output_path` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `format`, `pipeline_spec`, and `weights_path` may be null or valid UTF-8 C strings.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
pub unsafe extern "C" fn castforge_export_model(
    input_mlir: *const c_char,
    output_path: *const c_char,
    format: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_error);
    }
    run_ffi_guarded(out_error, || unsafe {
        export_model_inner(
            "castforge_export_model",
            input_mlir,
            output_path,
            format,
            pipeline_spec,
            weights_path,
            std::ptr::null(),
        )
    })
}

/// Exports an MLIR module (optionally loading `.safetensors` `weights_path`, running
/// `pipeline_spec`, and applying JSON `options_json`) to `output_path` in `format` (`gguf`,
/// `onnx`, `onnx-json`, or `safetensors`).
///
/// For `gguf` export, `options_json` may specify `gguf_type` (or `type` / `target_type`), `pure`,
/// `leave_output_tensor`, `output_tensor_type`, `token_embedding_type`, and
/// `tensor_type_overrides` (list of `"<regex=type>"` strings or `{"pattern", "target_type"}`
/// objects).
///
/// Returns `0` on success or a non-zero status code on failure (populating `*out_error` when
/// non-null).
///
/// # Safety
///
/// - `input_mlir` and `output_path` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `format`, `pipeline_spec`, `weights_path`, and `options_json` may be null or valid UTF-8 C
///   strings.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
pub unsafe extern "C" fn castforge_export_model_with_options(
    input_mlir: *const c_char,
    output_path: *const c_char,
    format: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    options_json: *const c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_error);
    }
    run_ffi_guarded(out_error, || unsafe {
        export_model_inner(
            "castforge_export_model_with_options",
            input_mlir,
            output_path,
            format,
            pipeline_spec,
            weights_path,
            options_json,
        )
    })
}

/// Inspects an MLIR module (optionally loading `weights_path` and running `pipeline_spec`) and
/// writes the JSON-serialized [`crate::codegen::ModuleInspectionReport`] to `*out_report_json`.
///
/// Returns `0` on success or a non-zero status code on failure (populating `*out_error` when
/// non-null).
///
/// # Safety
///
/// - `input_mlir` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `pipeline_spec` and `weights_path` may be null or valid UTF-8 C strings.
/// - `out_report_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_inspect_mlir(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    out_report_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_report_json);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_inspect_mlir",
        &[out_report_json.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe { inspect_mlir_inner(input_mlir, pipeline_spec, weights_path, out_report_json) },
    )
}

/// Evaluates an MLIR module using the reference interpreter with optional `func_name`, optional
/// JSON input tensors (`inputs_json`, an array of float arrays), and optional `.safetensors`
/// `weights_path`, writing JSON `{"function", "inputs", "outputs"}` to `*out_result_json`.
///
/// Returns `0` on success or a non-zero status code on failure (populating `*out_error` when
/// non-null).
///
/// # Safety
///
/// - `input_mlir` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `func_name`, `inputs_json`, and `weights_path` may be null or valid UTF-8 C strings.
/// - `out_result_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_run_mlir(
    input_mlir: *const c_char,
    func_name: *const c_char,
    inputs_json: *const c_char,
    weights_path: *const c_char,
    out_result_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_result_json);
        init_out_ptr(out_error);
    }
    run_ffi_checked(
        "castforge_run_mlir",
        &[out_result_json.cast::<()>(), out_error.cast::<()>()],
        out_error,
        || unsafe {
            run_mlir_inner(
                input_mlir,
                func_name,
                inputs_json,
                weights_path,
                out_result_json,
            )
        },
    )
}

fn run_ffi_checked<F>(
    fn_name: &str,
    out_ptrs: &[*const ()],
    out_error: *mut *mut c_char,
    f: F,
) -> i32
where
    F: FnOnce() -> Result<(), FfiError>,
{
    if has_aliasing_out_ptrs(out_ptrs) {
        set_last_error_code(CastForgeStatus::InvalidArgument);
        unsafe {
            write_c_string(out_error, &format!("Aliasing output pointers in {fn_name}"));
        }
        return CastForgeStatus::InvalidArgument.as_i32();
    }
    run_ffi_guarded(out_error, f)
}

fn run_ffi_guarded<F>(out_error: *mut *mut c_char, f: F) -> i32
where
    F: FnOnce() -> Result<(), FfiError>,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            set_last_error_code(CastForgeStatus::Ok);
            CastForgeStatus::Ok.as_i32()
        }
        Ok(Err(err)) => {
            set_last_error_code(err.status);
            unsafe { write_c_string(out_error, &err.message) };
            err.status.as_i32()
        }
        Err(_) => {
            set_last_error_code(CastForgeStatus::Panic);
            unsafe { write_c_string(out_error, "panic caught across FFI boundary") };
            CastForgeStatus::Panic.as_i32()
        }
    }
}

unsafe fn optimize_mlir_inner(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    out_mlir: *mut *mut c_char,
    out_telemetry_json: *mut *mut c_char,
) -> Result<(), FfiError> {
    if input_mlir.is_null() || pipeline_spec.is_null() || out_mlir.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_optimize_mlir",
        ));
    }
    let src = unsafe { read_required_c_str(input_mlir, "input_mlir") }?;
    let spec = unsafe { read_required_c_str(pipeline_spec, "pipeline_spec") }?.trim();

    let mut module = parse_mlir(src).map_err(FfiError::from)?;
    let mut pm = build_pass_manager(spec)?;
    let telemetry = pm
        .run_with_telemetry(&mut module)
        .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Compile))?;

    let printed = print_mlir(&module);
    let tel_json = if !out_telemetry_json.is_null() {
        Some(
            PassManager::telemetry_to_json(&telemetry)
                .map_err(|e| FfiError::runtime(e.to_string()))?,
        )
    } else {
        None
    };

    unsafe { write_c_string(out_mlir, &printed) };
    if let Some(json) = tel_json {
        unsafe { write_c_string(out_telemetry_json, &json) };
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WeightLoadMode {
    LazyPath,
    EagerSingleFile,
}

fn finalize_loaded_module(
    mut module: Module,
    weights: Option<&str>,
    pipeline_spec: &str,
    weight_mode: WeightLoadMode,
) -> Result<Module, FfiError> {
    if let Some(w_path) = weights {
        let p = Path::new(w_path);
        let load_res = match weight_mode {
            WeightLoadMode::LazyPath => module.tensor_store.load_safetensors_path(p),
            WeightLoadMode::EagerSingleFile => {
                if crate::ir::TensorStore::is_safetensors_index_path(p) {
                    module.tensor_store.load_safetensors_path(p)
                } else {
                    module.tensor_store.load_safetensors_file(p)
                }
            }
        };
        load_res.map_err(|e| {
            FfiError::from_io_with_context(&e, format!("Failed to load weights `{w_path}`: {e}"))
        })?;
    }
    if !pipeline_spec.is_empty() {
        let mut pm = build_pass_manager(pipeline_spec)?;
        pm.run(&mut module)
            .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Compile))?;
    }
    Ok(module)
}

fn prepare_mlir_module(
    src: &str,
    weights: Option<&str>,
    pipeline_spec: &str,
    weight_mode: WeightLoadMode,
) -> Result<Module, FfiError> {
    let module = parse_mlir(src).map_err(FfiError::from)?;
    finalize_loaded_module(module, weights, pipeline_spec, weight_mode)
}

fn is_json_object_bytes(bytes: &[u8]) -> bool {
    let slice = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    slice
        .iter()
        .find(|b| !b.is_ascii_whitespace())
        .is_some_and(|&b| b == b'{')
}

fn looks_like_safetensors_bytes(bytes: &[u8]) -> bool {
    if bytes.len() < 10 {
        return false;
    }
    let Ok(len_bytes) = <[u8; 8]>::try_from(&bytes[..8]) else {
        return false;
    };
    let hdr_len = u64::from_le_bytes(len_bytes);
    let Ok(hdr_len) = usize::try_from(hdr_len) else {
        return false;
    };
    if hdr_len < 2 || bytes.len().saturating_sub(8) < hdr_len {
        return false;
    }
    let header = &bytes[8..8 + hdr_len];
    let first = header.iter().find(|b| !b.is_ascii_whitespace()).copied();
    let last = header
        .iter()
        .rev()
        .find(|b| !b.is_ascii_whitespace())
        .copied();
    first == Some(b'{') && last == Some(b'}') && std::str::from_utf8(header).is_ok()
}

fn looks_like_mlir_text(text: &str) -> bool {
    let trimmed = text.strip_prefix('\u{feff}').unwrap_or(text);
    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with("//") {
            continue;
        }
        return l.starts_with("module")
            || l.starts_with("builtin.module")
            || l.starts_with("func.func");
    }
    false
}

fn load_module_from_file(path: &Path, fmt_opt: Option<&str>) -> Result<Module, FfiError> {
    let fmt = match fmt_opt {
        Some(f) => f.to_ascii_lowercase(),
        None => {
            let lower = path.to_string_lossy().to_ascii_lowercase();
            if lower.ends_with(".mlir") {
                "mlir".to_string()
            } else {
                detect_import_format(path)
                    .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Unsupported))?
                    .to_string()
            }
        }
    };

    match fmt.as_str() {
        "mlir" | "mlir-text" => {
            let bytes = std::fs::read(path).map_err(|e| {
                FfiError::from_io_with_context(
                    &e,
                    format!("Failed to read MLIR file `{}`: {e}", path.display()),
                )
            })?;
            if is_mlir_bytecode(&bytes) {
                parse_mlir_bytecode(&bytes).map_err(FfiError::from)
            } else {
                let text = std::str::from_utf8(&bytes).map_err(|e| {
                    FfiError::invalid_model(format!(
                        "MLIR file `{}` is not valid UTF-8 (and does not start with \
                         `ML\\xefR` bytecode magic): {e}",
                        path.display()
                    ))
                })?;
                parse_mlir(text).map_err(FfiError::from)
            }
        }
        "mlirbc" | "mlir-bytecode" | "bytecode" => {
            let bytes = std::fs::read(path).map_err(|e| {
                FfiError::from_io_with_context(
                    &e,
                    format!(
                        "Failed to read MLIR bytecode file `{}`: {e}",
                        path.display()
                    ),
                )
            })?;
            parse_mlir_bytecode(&bytes).map_err(FfiError::from)
        }
        "gguf" => import_gguf_file(path)
            .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel)),
        "safetensors" | "st" => import_safetensors_file(path)
            .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel)),
        "hf_config" | "hf" | "huggingface" | "config.json" => import_hf_model_dir(path)
            .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel)),
        "onnx" | "onnx.json" | "onnx-json" | "json" => import_onnx_file(path)
            .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel)),
        other => Err(FfiError::unsupported(format!(
            "Unknown model format `{other}` (expected: mlir, mlirbc, onnx, onnx-json, gguf, \
             safetensors, or hf_config)"
        ))),
    }
}

fn load_module_from_bytes(bytes: &[u8], fmt_opt: Option<&str>) -> Result<Module, FfiError> {
    if bytes.is_empty() {
        return Err(FfiError::invalid_argument(
            "Model byte buffer must not be empty",
        ));
    }

    if let Some(raw_fmt) = fmt_opt {
        let fmt = raw_fmt.to_ascii_lowercase();
        return match fmt.as_str() {
            "mlir" | "mlir-text" => {
                let text = std::str::from_utf8(bytes).map_err(|e| {
                    FfiError::invalid_model(format!("Invalid UTF-8 in MLIR text buffer: {e}"))
                })?;
                parse_mlir(text).map_err(FfiError::from)
            }
            "mlirbc" | "mlir-bytecode" | "bytecode" => {
                parse_mlir_bytecode(bytes).map_err(FfiError::from)
            }
            "gguf" => import_gguf_bytes(bytes)
                .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel)),
            "safetensors" | "st" => import_safetensors_bytes(bytes)
                .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel)),
            "onnx" => {
                if is_json_object_bytes(bytes) {
                    let text = std::str::from_utf8(bytes).map_err(|e| {
                        FfiError::invalid_model(format!("Invalid UTF-8 in ONNX JSON buffer: {e}"))
                    })?;
                    import_onnx_json(text)
                        .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel))
                } else {
                    import_onnx_bytes(bytes)
                        .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel))
                }
            }
            "onnx.json" | "onnx-json" | "json" => {
                let text = std::str::from_utf8(bytes).map_err(|e| {
                    FfiError::invalid_model(format!("Invalid UTF-8 in ONNX JSON buffer: {e}"))
                })?;
                import_onnx_json(text)
                    .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel))
            }
            "hf_config" | "hf" | "huggingface" | "config.json" => {
                let text = std::str::from_utf8(bytes).map_err(|e| {
                    FfiError::invalid_model(format!(
                        "Invalid UTF-8 in HuggingFace config buffer: {e}"
                    ))
                })?;
                import_hf_config_json(text, None)
                    .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel))
            }
            other => Err(FfiError::unsupported(format!(
                "Unknown model format `{other}` (expected: mlir, mlirbc, onnx, onnx-json, gguf, \
                 safetensors, or hf_config)"
            ))),
        };
    }

    if is_mlir_bytecode(bytes) {
        return parse_mlir_bytecode(bytes).map_err(FfiError::from);
    }
    if bytes.starts_with(b"GGUF") {
        return import_gguf_bytes(bytes)
            .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel));
    }
    if looks_like_safetensors_bytes(bytes) {
        return import_safetensors_bytes(bytes)
            .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel));
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        if is_json_object_bytes(bytes) {
            let val: serde_json::Value = serde_json::from_str(text)
                .map_err(|e| FfiError::invalid_model(format!("Invalid JSON model buffer: {e}")))?;
            if let Some(obj) = val.as_object() {
                if obj.contains_key("nodes")
                    || (obj.contains_key("inputs") && obj.contains_key("outputs"))
                {
                    return import_onnx_json(text)
                        .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel));
                }
                if obj.contains_key("model_type") || obj.contains_key("architectures") {
                    return import_hf_config_json(text, None)
                        .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::InvalidModel));
                }
            }
            return Err(FfiError::invalid_model(
                "Ambiguous JSON model buffer: unable to distinguish ONNX-JSON vs HuggingFace \
                 config; specify `format` explicitly (`onnx-json` or `hf_config`)",
            ));
        }
        if looks_like_mlir_text(text) {
            return parse_mlir(text).map_err(FfiError::from);
        }
    }
    if let Ok(module) = import_onnx_bytes(bytes) {
        return Ok(module);
    }

    Err(FfiError::invalid_model(
        "Unable to auto-detect model format from byte buffer; specify `format` explicitly \
         (expected: mlir, mlirbc, onnx, onnx-json, gguf, safetensors, or hf_config)",
    ))
}

unsafe fn compile_mlir_core(
    src: &str,
    pipeline_spec: &str,
    target_str: &str,
    weights: Option<&str>,
    cfg: &TargetConfig,
    out_code: *mut *mut c_char,
) -> Result<(), FfiError> {
    let module = prepare_mlir_module(src, weights, pipeline_spec, WeightLoadMode::LazyPath)?;
    let cg_reg = BackendRegistry::with_builtin_backends();
    let backend = cg_reg
        .get(target_str)
        .ok_or_else(|| FfiError::unsupported(format!("Unknown codegen target `{target_str}`")))?;
    let code = backend
        .emit_module(&module, cfg)
        .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Compile))?;
    unsafe { write_c_string(out_code, &code) };
    Ok(())
}

unsafe fn compile_mlir_inner(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    target_name: *const c_char,
    out_code: *mut *mut c_char,
) -> Result<(), FfiError> {
    if input_mlir.is_null()
        || pipeline_spec.is_null()
        || target_name.is_null()
        || out_code.is_null()
    {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_compile_mlir",
        ));
    }
    let src = unsafe { read_required_c_str(input_mlir, "input_mlir") }?;
    let spec = unsafe { read_required_c_str(pipeline_spec, "pipeline_spec") }?.trim();
    let target_str = unsafe { read_required_c_str(target_name, "target_name") }?.trim();
    let cfg = TargetConfig::default();
    unsafe { compile_mlir_core(src, spec, target_str, None, &cfg, out_code) }
}

unsafe fn compile_mlir_with_config_inner(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    target_name: *const c_char,
    config_json: *const c_char,
    weights_path: *const c_char,
    out_code: *mut *mut c_char,
) -> Result<(), FfiError> {
    if input_mlir.is_null() || target_name.is_null() || out_code.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_compile_mlir_with_config",
        ));
    }
    let src = unsafe { read_required_c_str(input_mlir, "input_mlir") }?;
    let spec = unsafe { read_optional_c_str(pipeline_spec, "pipeline_spec") }?
        .unwrap_or("")
        .trim();
    let target_str = unsafe { read_required_c_str(target_name, "target_name") }?.trim();
    let cfg_str = unsafe { read_optional_c_str(config_json, "config_json") }?
        .unwrap_or("")
        .trim();
    let weights = unsafe { read_optional_c_str(weights_path, "weights_path") }?
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let cfg = resolve_target_config(cfg_str)?;
    unsafe { compile_mlir_core(src, spec, target_str, weights, &cfg, out_code) }
}

unsafe fn import_model_inner(
    input_path: *const c_char,
    format: *const c_char,
    pipeline_spec: *const c_char,
    save_weights_path: *const c_char,
    out_mlir: *mut *mut c_char,
) -> Result<(), FfiError> {
    if input_path.is_null() || out_mlir.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_import_model",
        ));
    }
    let path_str = unsafe { read_required_c_str(input_path, "input_path") }?.trim();
    if path_str.is_empty() {
        return Err(FfiError::invalid_argument("input_path must not be empty"));
    }
    let fmt_opt = unsafe { read_optional_c_str(format, "format") }?
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let spec = unsafe { read_optional_c_str(pipeline_spec, "pipeline_spec") }?
        .unwrap_or("")
        .trim();
    let save_weights = unsafe { read_optional_c_str(save_weights_path, "save_weights_path") }?
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let path = Path::new(path_str);
    let mut module = load_module_from_file(path, fmt_opt)?;

    if !spec.is_empty() {
        let mut pm = build_pass_manager(spec)?;
        pm.run(&mut module)
            .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Compile))?;
    }
    if let Some(sw_path) = save_weights {
        module
            .tensor_store
            .save_safetensors_file(Path::new(sw_path))
            .map_err(|e| {
                FfiError::from_io_with_context(
                    &e,
                    format!("Failed to save weights `{sw_path}`: {e}"),
                )
            })?;
    }
    let printed = print_mlir(&module);
    unsafe { write_c_string(out_mlir, &printed) };
    Ok(())
}

unsafe fn export_model_inner(
    fn_name: &str,
    input_mlir: *const c_char,
    output_path: *const c_char,
    format: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    options_json: *const c_char,
) -> Result<(), FfiError> {
    if input_mlir.is_null() || output_path.is_null() {
        return Err(FfiError::invalid_argument(format!(
            "Null pointer passed to {fn_name}"
        )));
    }
    let src = unsafe { read_required_c_str(input_mlir, "input_mlir") }?;
    let out_path_str = unsafe { read_required_c_str(output_path, "output_path") }?.trim();
    if out_path_str.is_empty() {
        return Err(FfiError::invalid_argument("output_path must not be empty"));
    }
    let fmt_opt = unsafe { read_optional_c_str(format, "format") }?
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let spec = unsafe { read_optional_c_str(pipeline_spec, "pipeline_spec") }?
        .unwrap_or("")
        .trim();
    let weights = unsafe { read_optional_c_str(weights_path, "weights_path") }?
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let opts_str = unsafe { read_optional_c_str(options_json, "options_json") }?
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let parsed_opts: ExportOptionsJson = match opts_str {
        Some(raw) => serde_json::from_str(raw)
            .map_err(|e| FfiError::invalid_argument(format!("Invalid options_json: {e}")))?,
        None => ExportOptionsJson::default(),
    };

    let out_path = Path::new(out_path_str);
    let fmt = match fmt_opt {
        Some(f) => f.to_ascii_lowercase(),
        None => detect_export_format(out_path)
            .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Unsupported))?
            .to_string(),
    };

    if fmt != "gguf" && parsed_opts.has_gguf_options() {
        return Err(FfiError::invalid_argument(format!(
            "GGUF quantization options are only supported when exporting to `gguf` format \
             (resolved format: `{fmt}`)"
        )));
    }

    let gguf_options = if fmt == "gguf" && parsed_opts.has_gguf_options() {
        Some(parsed_opts.into_gguf_options()?)
    } else {
        None
    };

    let module = prepare_mlir_module(src, weights, spec, WeightLoadMode::LazyPath)?;

    match fmt.as_str() {
        "gguf" => match gguf_options {
            Some(opts) => export_gguf_file_with_options(&module, out_path, &opts)
                .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Io))?,
            None => export_gguf_file(&module, out_path)
                .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Io))?,
        },
        "safetensors" | "st" => {
            let view = ExportTensorView::from_module(&module);
            view.save_safetensors_file(out_path)?;
        }
        "onnx" | "onnx-bytes" => {
            export_onnx_binary_file(&module, out_path)
                .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Io))?;
        }
        "onnx-json" | "onnx.json" | "json" => {
            export_onnx_file(&module, out_path)
                .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Io))?;
        }
        "hf_config" | "hf" | "huggingface" => {
            return Err(FfiError::unsupported(
                "Format `hf_config` is import-only; supported export formats: gguf, onnx, \
                 onnx-json, safetensors",
            ));
        }
        other => {
            return Err(FfiError::unsupported(format!(
                "Unknown export format `{other}` (expected: gguf, onnx, onnx-json, or safetensors)"
            )));
        }
    }
    Ok(())
}

unsafe fn inspect_mlir_inner(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    out_report_json: *mut *mut c_char,
) -> Result<(), FfiError> {
    if input_mlir.is_null() || out_report_json.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_inspect_mlir",
        ));
    }
    let src = unsafe { read_required_c_str(input_mlir, "input_mlir") }?;
    let spec = unsafe { read_optional_c_str(pipeline_spec, "pipeline_spec") }?
        .unwrap_or("")
        .trim();
    let weights = unsafe { read_optional_c_str(weights_path, "weights_path") }?
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let module = prepare_mlir_module(src, weights, spec, WeightLoadMode::LazyPath)?;

    let report = inspect_module(&module);
    let json = serde_json::to_string(&report).map_err(|e| FfiError::runtime(e.to_string()))?;
    unsafe { write_c_string(out_report_json, &json) };
    Ok(())
}

unsafe fn run_mlir_inner(
    input_mlir: *const c_char,
    func_name: *const c_char,
    inputs_json: *const c_char,
    weights_path: *const c_char,
    out_result_json: *mut *mut c_char,
) -> Result<(), FfiError> {
    if input_mlir.is_null() || out_result_json.is_null() {
        return Err(FfiError::invalid_argument(
            "Null pointer passed to castforge_run_mlir",
        ));
    }
    let src = unsafe { read_required_c_str(input_mlir, "input_mlir") }?;
    let fn_opt = unsafe { read_optional_c_str(func_name, "func_name") }?
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let inputs_str = unsafe { read_optional_c_str(inputs_json, "inputs_json") }?
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let weights = unsafe { read_optional_c_str(weights_path, "weights_path") }?
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let module = prepare_mlir_module(src, weights, "", WeightLoadMode::LazyPath)?;

    let (fn_id, resolved_name) = resolve_target_func(&module, fn_opt)?;
    let inputs: Vec<Vec<f32>> = match inputs_str {
        Some(raw) => serde_json::from_str(raw).map_err(|e| {
            FfiError::invalid_argument(format!(
                "Invalid inputs_json (expected JSON array of float arrays): {e}"
            ))
        })?,
        None => generate_synthetic_inputs(&module, Some(fn_id))
            .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Runtime))?,
    };
    let outputs = evaluate_function(&module, fn_id, &inputs)
        .map_err(|e| classify_anyhow_error(&e, CastForgeStatus::Runtime))?;
    let payload = serde_json::json!({
        "function": resolved_name,
        "inputs": inputs,
        "outputs": outputs,
    });
    let json = serde_json::to_string(&payload).map_err(|e| FfiError::runtime(e.to_string()))?;
    unsafe { write_c_string(out_result_json, &json) };
    Ok(())
}

fn resolve_target_config(cfg_str: &str) -> Result<TargetConfig, FfiError> {
    if cfg_str.is_empty() {
        return Ok(TargetConfig::default());
    }
    let req: CompileConfigOverrides = serde_json::from_str(cfg_str)
        .map_err(|e| FfiError::invalid_argument(format!("Invalid config_json: {e}")))?;
    let mut cfg = match req.arch.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(arch) => TargetConfig::try_for_arch(arch)
            .map_err(|e| FfiError::invalid_argument(e.to_string()))?,
        None => TargetConfig::default(),
    };

    if let Some(v) = req.tile_m {
        cfg.tile_m = v;
    }
    if let Some(v) = req.tile_n {
        cfg.tile_n = v;
    }
    if let Some(v) = req.tile_k {
        cfg.tile_k = v;
    }
    if let Some(v) = req.wgsl_workgroup_size {
        cfg.wgsl_workgroup_size =
            validate_workgroup_size(v).map_err(|e| FfiError::invalid_argument(e.to_string()))?;
    }
    if let Some(ref order) = req.loop_order {
        cfg.loop_order = GemmLoopOrder::try_parse(order)
            .map_err(|e| FfiError::invalid_argument(e.to_string()))?;
    }
    if let Some(v) = req.unroll_factor {
        cfg.unroll_factor = v.max(1);
    }
    if let Some(v) = req.vectorize {
        cfg.vectorize = v;
    }
    if let Some(v) = req.reg_tile_m {
        cfg.reg_tile_m = v;
    }
    if let Some(v) = req.reg_tile_n {
        cfg.reg_tile_n = v;
    }
    if let Some(v) = req.collapse_loops {
        cfg.collapse_loops = v;
    }
    if let Some(v) = req.parallel {
        cfg.parallel = v;
        cfg.parallel_explicit = v;
    }
    if let Some(v) = req.intra_op_num_threads {
        let valid =
            validate_thread_count(v).map_err(|e| FfiError::invalid_argument(e.to_string()))?;
        if req.parallel == Some(false) && valid > 1 {
            return Err(FfiError::invalid_argument(format!(
                "Conflicting config_json options: `parallel: false` cannot be combined with \
                 `intra_op_num_threads: {valid}` (expected 1 or `parallel: true`)"
            )));
        }
        cfg.intra_op_num_threads = Some(valid);
        if valid == 1 {
            cfg.parallel = false;
            cfg.parallel_explicit = false;
        } else {
            if req.parallel.is_none() {
                cfg.parallel = true;
            }
            cfg.parallel_explicit = true;
        }
    }
    if let Some(v) = req.l2_tile_size {
        cfg.l2_tile_size = v;
    }
    if let Some(v) = req.prefetch_distance {
        cfg.prefetch_distance = v;
    }
    if let Some(v) = req.split_k {
        cfg.split_k = v.max(1);
    }
    if let Some(v) = req.loop_skew {
        cfg.loop_skew = v;
    }
    if let Some(v) = req.double_buffer {
        cfg.double_buffer = v;
    }
    if let Some(ref isa) = req.simd_isa {
        let parsed =
            SimdIsa::try_parse(isa).map_err(|e| FfiError::invalid_argument(e.to_string()))?;
        cfg.simd_isa = parsed;
        if req.vectorize.is_none() && parsed != SimdIsa::Scalar {
            cfg.vectorize = true;
        }
        if req.simd_width.is_none() {
            cfg.simd_width = parsed.default_lanes().max(1);
        }
    }
    if let Some(v) = req.simd_width {
        cfg.simd_width = v.max(1);
    }
    if let Some(v) = req.profile_ops {
        cfg.profile_ops = v;
    }
    Ok(cfg)
}

fn resolve_target_func(
    module: &Module,
    func_name: Option<&str>,
) -> Result<(OpId, String), FfiError> {
    let fns = module.functions();
    let fn_id = match func_name {
        None => fns
            .first()
            .copied()
            .ok_or_else(|| FfiError::invalid_model("Module contains no `func.func` operations"))?,
        Some(target) => {
            let clean = target.trim().trim_start_matches('@');
            fns.into_iter()
                .find(|&id| {
                    module.ops[id]
                        .attributes
                        .get("sym_name")
                        .and_then(|a| a.as_str())
                        .is_some_and(|s| s == clean)
                })
                .ok_or_else(|| {
                    FfiError::not_found(format!("Function `@{clean}` not found in module"))
                })?
        }
    };
    let name = module.ops[fn_id]
        .attributes
        .get("sym_name")
        .and_then(|a| a.as_str())
        .unwrap_or("main")
        .to_string();
    Ok((fn_id, name))
}

unsafe fn read_required_c_str<'a>(ptr: *const c_char, field: &str) -> Result<&'a str, FfiError> {
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| FfiError::invalid_argument(format!("Invalid UTF-8 in {field}: {e}")))
}

unsafe fn read_optional_c_str<'a>(
    ptr: *const c_char,
    field: &str,
) -> Result<Option<&'a str>, FfiError> {
    if ptr.is_null() {
        return Ok(None);
    }
    unsafe { read_required_c_str(ptr, field) }.map(Some)
}

fn build_pass_manager(spec: &str) -> Result<PassManager, FfiError> {
    let reg = PassRegistry::with_builtin_passes();
    if spec.is_empty() {
        return Ok(PassManager::new());
    }
    PassManager::from_pipeline_str(&reg, spec)
        .map_err(|e| FfiError::invalid_argument(e.to_string()))
}

fn has_aliasing_out_ptrs(ptrs: &[*const ()]) -> bool {
    for (i, &p) in ptrs.iter().enumerate() {
        if !p.is_null() && ptrs[i + 1..].contains(&p) {
            return true;
        }
    }
    false
}

unsafe fn init_out_ptr<T>(dst: *mut *mut T) {
    if !dst.is_null() {
        unsafe {
            *dst = std::ptr::null_mut();
        }
    }
}

unsafe fn write_c_string(dst: *mut *mut c_char, text: &str) {
    if dst.is_null() {
        return;
    }
    let clean = text.replace('\0', " ");
    let cstr = CString::new(clean).unwrap_or_default();
    unsafe {
        *dst = cstr.into_raw();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_path(suffix: &str) -> std::path::PathBuf {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "castforge_ffi_test_{}_{}_{}",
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

    #[test]
    fn test_ffi_version_and_abi_version() {
        assert_eq!(castforge_abi_version(), 1);
        let ver_ptr = castforge_version();
        assert!(!ver_ptr.is_null());
        let ver = unsafe { CStr::from_ptr(ver_ptr) }
            .to_str()
            .expect("version utf8");
        assert_eq!(ver, env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn test_ffi_optimize_and_compile_memory_safety() {
        let mlir = CString::new(
            "module @m {\n  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n\
             \x20\x20\x20\x20%y = stablehlo.tanh %x : tensor<4xf32>\n\
             \x20\x20\x20\x20func.return %y : tensor<4xf32>\n\
             \x20\x20}\n}\n",
        )
        .expect("mlir cstr");
        let preset = CString::new("O1").expect("preset cstr");
        let mut out_mlir: *mut c_char = std::ptr::null_mut();
        let mut out_tel: *mut c_char = std::ptr::null_mut();
        let mut out_err: *mut c_char = std::ptr::null_mut();

        let rc = unsafe {
            castforge_optimize_mlir(
                mlir.as_ptr(),
                preset.as_ptr(),
                &raw mut out_mlir,
                &raw mut out_tel,
                &raw mut out_err,
            )
        };
        assert_eq!(rc, 0);
        assert!(!out_mlir.is_null());
        assert!(!out_tel.is_null());
        assert!(out_err.is_null());

        unsafe {
            castforge_free_string(out_mlir);
            castforge_free_string(out_tel);
            castforge_free_string(std::ptr::null_mut());
        }

        let target = CString::new("c").expect("target cstr");
        let mut out_code: *mut c_char = std::ptr::null_mut();
        let mut err_c: *mut c_char = std::ptr::null_mut();
        let rc2 = unsafe {
            castforge_compile_mlir(
                mlir.as_ptr(),
                preset.as_ptr(),
                target.as_ptr(),
                &raw mut out_code,
                &raw mut err_c,
            )
        };
        assert_eq!(rc2, 0);
        assert!(!out_code.is_null());
        assert!(err_c.is_null());
        let c_txt = take_c_string(out_code);
        assert!(c_txt.contains("void f("));
    }

    #[test]
    fn test_ffi_null_aliasing_and_invalid_utf8_guards() {
        let mlir = CString::new("module @m {}").expect("m cstr");
        let preset = CString::new("O1").expect("o1 cstr");
        let mut slot: *mut c_char = std::ptr::null_mut();
        let mut err_out: *mut c_char = std::ptr::null_mut();

        let rc_null = unsafe {
            castforge_optimize_mlir(
                std::ptr::null(),
                preset.as_ptr(),
                &raw mut slot,
                &raw mut err_out,
                &raw mut err_out,
            )
        };
        assert_ne!(rc_null, 0);
        assert!(!err_out.is_null());
        unsafe { castforge_free_string(err_out) };

        let mut err_alias: *mut c_char = std::ptr::null_mut();
        let err_ptr: *mut *mut c_char = &raw mut err_alias;
        let rc_alias = unsafe {
            castforge_optimize_mlir(
                mlir.as_ptr(),
                preset.as_ptr(),
                err_ptr,
                &raw mut slot,
                err_ptr,
            )
        };
        assert_ne!(rc_alias, 0);
        assert!(!err_alias.is_null());
        unsafe { castforge_free_string(err_alias) };

        let bad_utf8: [u8; 3] = [0xff, 0xfe, 0x00];
        let mut out_code: *mut c_char = std::ptr::null_mut();
        let mut err_utf8: *mut c_char = std::ptr::null_mut();
        let target = CString::new("rust").expect("target");
        let rc_utf8 = unsafe {
            castforge_compile_mlir(
                bad_utf8.as_ptr().cast::<c_char>(),
                preset.as_ptr(),
                target.as_ptr(),
                &raw mut out_code,
                &raw mut err_utf8,
            )
        };
        assert_ne!(rc_utf8, 0);
        assert!(out_code.is_null());
        assert!(!err_utf8.is_null());
        unsafe { castforge_free_string(err_utf8) };
    }

    #[test]
    fn test_ffi_compile_with_config_and_guards() {
        let mlir = CString::new(
            "module @m {\n  func.func @gemm(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) \
             -> tensor<16x16xf32> {\n    %c = stablehlo.dot_general %a, %b, \
             contracting_dims = [1] x [0] : \
             (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>\n    \
             func.return %c : tensor<16x16xf32>\n  }\n}\n",
        )
        .expect("mlir");
        let target = CString::new("c").expect("target");
        let cfg = CString::new(r#"{"arch":"x86_64-avx2","tile_m":8}"#).expect("cfg");
        let mut out_code: *mut c_char = std::ptr::null_mut();
        let mut out_err: *mut c_char = std::ptr::null_mut();

        let rc = unsafe {
            castforge_compile_mlir_with_config(
                mlir.as_ptr(),
                std::ptr::null(),
                target.as_ptr(),
                cfg.as_ptr(),
                std::ptr::null(),
                &raw mut out_code,
                &raw mut out_err,
            )
        };
        assert_eq!(rc, 0);
        assert!(out_err.is_null());
        let code = take_c_string(out_code);
        assert!(code.contains("void gemm("));
        assert!(code.contains("immintrin.h") || code.contains("_mm256_"));

        // Aliasing output pointers rejected
        let mut alias_slot: *mut c_char = std::ptr::null_mut();
        let alias_ptr: *mut *mut c_char = &raw mut alias_slot;
        let rc_alias = unsafe {
            castforge_compile_mlir_with_config(
                mlir.as_ptr(),
                std::ptr::null(),
                target.as_ptr(),
                cfg.as_ptr(),
                std::ptr::null(),
                alias_ptr,
                alias_ptr,
            )
        };
        assert_ne!(rc_alias, 0);
        let msg = take_c_string(alias_slot);
        assert!(msg.contains("Aliasing"));

        // Unknown arch rejected
        let bad_cfg = CString::new(r#"{"arch":"not-a-real-arch"}"#).expect("bad cfg");
        let mut err_arch: *mut c_char = std::ptr::null_mut();
        let rc_arch = unsafe {
            castforge_compile_mlir_with_config(
                mlir.as_ptr(),
                std::ptr::null(),
                target.as_ptr(),
                bad_cfg.as_ptr(),
                std::ptr::null(),
                &raw mut out_code,
                &raw mut err_arch,
            )
        };
        assert_ne!(rc_arch, 0);
        assert!(out_code.is_null());
        let arch_msg = take_c_string(err_arch);
        assert!(arch_msg.contains("Unknown hardware architecture profile"));
    }

    #[test]
    fn test_ffi_inspect_and_run_mlir() {
        let mlir = CString::new(
            "module @calc {\n  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) \
             -> tensor<4xf32> {\n    %c = stablehlo.add %a, %b : tensor<4xf32>\n    \
             func.return %c : tensor<4xf32>\n  }\n}\n",
        )
        .expect("mlir");

        let mut report_ptr: *mut c_char = std::ptr::null_mut();
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        let rc_insp = unsafe {
            castforge_inspect_mlir(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut report_ptr,
                &raw mut err_ptr,
            )
        };
        assert_eq!(rc_insp, 0);
        assert!(err_ptr.is_null());
        let report_str = take_c_string(report_ptr);
        let report: serde_json::Value = serde_json::from_str(&report_str).expect("report json");
        assert_eq!(report["name"], "calc");
        assert_eq!(report["total_ops"], 1);
        assert_eq!(report["op_histogram"]["stablehlo.add"], 1);

        let inputs = CString::new("[[1.0,2.0,3.0,4.0],[10.0,20.0,30.0,40.0]]").expect("inputs");
        let func = CString::new("add").expect("func");
        let mut run_ptr: *mut c_char = std::ptr::null_mut();
        let mut run_err: *mut c_char = std::ptr::null_mut();
        let rc_run = unsafe {
            castforge_run_mlir(
                mlir.as_ptr(),
                func.as_ptr(),
                inputs.as_ptr(),
                std::ptr::null(),
                &raw mut run_ptr,
                &raw mut run_err,
            )
        };
        assert_eq!(rc_run, 0);
        assert!(run_err.is_null());
        let run_str = take_c_string(run_ptr);
        let run_val: serde_json::Value = serde_json::from_str(&run_str).expect("run json");
        assert_eq!(run_val["function"], "add");
        assert_eq!(run_val["outputs"][0][0], 11.0);
        assert_eq!(run_val["outputs"][0][3], 44.0);

        // Null pointer guard on inspect and run
        let mut err_null: *mut c_char = std::ptr::null_mut();
        let rc_null = unsafe {
            castforge_inspect_mlir(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut report_ptr,
                &raw mut err_null,
            )
        };
        assert_ne!(rc_null, 0);
        unsafe { castforge_free_string(err_null) };

        let mut err_run_null: *mut c_char = std::ptr::null_mut();
        let rc_run_null = unsafe {
            castforge_run_mlir(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut run_ptr,
                &raw mut err_run_null,
            )
        };
        assert_ne!(rc_run_null, 0);
        unsafe { castforge_free_string(err_run_null) };
    }

    #[test]
    fn test_ffi_import_and_export_models() {
        let mlir = CString::new(
            "module @wmod {\n  func.func @f(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {\n    \
             %w = stablehlo.constant dense<1.5> : tensor<2x2xf32>\n    \
             %y = stablehlo.add %x, %w : tensor<2x2xf32>\n    \
             func.return %y : tensor<2x2xf32>\n  }\n}\n",
        )
        .expect("mlir");

        let gguf_path = temp_path("model.gguf");
        let onnx_bin_path = temp_path("model.onnx");
        let onnx_json_path = temp_path("model.onnx.json");
        let st_path = temp_path("weights.safetensors");
        let hf_path = temp_path("config.json");

        for (path, fmt) in [
            (&gguf_path, "gguf"),
            (&onnx_bin_path, "onnx"),
            (&onnx_json_path, "onnx-json"),
            (&st_path, "safetensors"),
        ] {
            let p_c = CString::new(path.to_string_lossy().as_ref()).expect("path");
            let f_c = CString::new(fmt).expect("fmt");
            let mut err_ptr: *mut c_char = std::ptr::null_mut();
            let rc_exp = unsafe {
                castforge_export_model(
                    mlir.as_ptr(),
                    p_c.as_ptr(),
                    f_c.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &raw mut err_ptr,
                )
            };
            assert_eq!(rc_exp, 0, "export {fmt} failed");
            assert!(err_ptr.is_null());

            if fmt == "onnx" {
                let raw = std::fs::read(path).expect("read binary onnx");
                assert!(!raw.is_empty());
                assert!(
                    !raw.starts_with(b"{"),
                    "expected binary protobuf bytes for .onnx, got JSON"
                );
                let rt = import_onnx_bytes(&raw).expect("round-trip binary onnx");
                assert!(rt.verify().is_ok());
            } else if fmt == "onnx-json" {
                let text = std::fs::read_to_string(path).expect("read onnx-json");
                assert!(text.trim_start().starts_with('{'));
            }

            let imp_fmt = if fmt == "onnx-json" { "onnx" } else { fmt };
            let imp_f_c = CString::new(imp_fmt).expect("imp_fmt");
            let mut out_mlir: *mut c_char = std::ptr::null_mut();
            let mut imp_err: *mut c_char = std::ptr::null_mut();
            let rc_imp = unsafe {
                castforge_import_model(
                    p_c.as_ptr(),
                    imp_f_c.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &raw mut out_mlir,
                    &raw mut imp_err,
                )
            };
            assert_eq!(rc_imp, 0, "import {fmt} failed");
            assert!(imp_err.is_null());
            let imported = take_c_string(out_mlir);
            assert!(imported.contains("module "));
            let _ = std::fs::remove_file(path);
        }

        // Verify NULL format auto-detect distinguishes .onnx (binary) from .onnx.json (JSON)
        for (path, expect_json) in [(&onnx_bin_path, false), (&onnx_json_path, true)] {
            let p_c = CString::new(path.to_string_lossy().as_ref()).expect("path");
            let mut err_ptr: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_export_model(
                    mlir.as_ptr(),
                    p_c.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &raw mut err_ptr,
                )
            };
            assert_eq!(rc, 0, "auto-detect export failed for {}", path.display());
            assert!(err_ptr.is_null());
            let raw = std::fs::read(path).expect("read exported file");
            assert_eq!(raw.starts_with(b"{"), expect_json);
            if !expect_json {
                assert!(import_onnx_bytes(&raw).is_ok());
            }
            let _ = std::fs::remove_file(path);
        }

        // HuggingFace config.json + model.safetensors import (strict real-weight loading)
        let hf_dir = std::env::temp_dir().join(format!("castforge_ffi_hf_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&hf_dir);
        std::fs::create_dir_all(&hf_dir).expect("mkdir hf_dir");
        let hf_cfg_path = hf_dir.join("config.json");
        std::fs::write(
            &hf_cfg_path,
            concat!(
                r#"{"model_type":"llama","hidden_size":4,"intermediate_size":8,"#,
                r#""num_hidden_layers":1,"num_attention_heads":2,"seq_len":2}"#,
            ),
        )
        .expect("write hf config");
        let mut hf_store = crate::ir::TensorStore::new();
        let t44 = crate::ir::TensorType::static_shape(&[4, 4], crate::ir::DType::F32);
        let t48 = crate::ir::TensorType::static_shape(&[4, 8], crate::ir::DType::F32);
        let t84 = crate::ir::TensorType::static_shape(&[8, 4], crate::ir::DType::F32);
        for (name, ty, n) in [
            ("model.layers.0.self_attn.q_proj.weight", &t44, 16),
            ("model.layers.0.self_attn.k_proj.weight", &t44, 16),
            ("model.layers.0.self_attn.v_proj.weight", &t44, 16),
            ("model.layers.0.self_attn.o_proj.weight", &t44, 16),
            ("model.layers.0.mlp.gate_proj.weight", &t48, 32),
            ("model.layers.0.mlp.up_proj.weight", &t48, 32),
            ("model.layers.0.mlp.down_proj.weight", &t84, 32),
        ] {
            hf_store.insert(crate::ir::TensorEntry::from_f32(
                name,
                ty.clone(),
                vec![0.1; n],
            ));
        }
        hf_store
            .save_safetensors_file(hf_dir.join("model.safetensors"))
            .expect("save hf model.safetensors");
        let hf_c = CString::new(hf_cfg_path.to_string_lossy().as_ref()).expect("hf path");
        let hf_fmt = CString::new("hf_config").expect("hf fmt");
        let mut hf_mlir: *mut c_char = std::ptr::null_mut();
        let mut hf_err: *mut c_char = std::ptr::null_mut();
        let rc_hf = unsafe {
            castforge_import_model(
                hf_c.as_ptr(),
                hf_fmt.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut hf_mlir,
                &raw mut hf_err,
            )
        };
        assert_eq!(rc_hf, 0);
        assert!(hf_err.is_null());
        let hf_text = take_c_string(hf_mlir);
        assert!(hf_text.contains("func.func"));
        assert!(hf_text.contains("dense_resource<"));
        let _ = std::fs::remove_dir_all(&hf_dir);
        let _ = std::fs::remove_file(&hf_path);

        // Invalid UTF-8 & null guard on import/export
        let bad_utf8: [u8; 3] = [0xff, 0xfe, 0x00];
        let mut out_mlir: *mut c_char = std::ptr::null_mut();
        let mut err_utf8: *mut c_char = std::ptr::null_mut();
        let rc_bad = unsafe {
            castforge_import_model(
                bad_utf8.as_ptr().cast::<c_char>(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut out_mlir,
                &raw mut err_utf8,
            )
        };
        assert_ne!(rc_bad, 0);
        assert!(out_mlir.is_null());
        unsafe { castforge_free_string(err_utf8) };
    }

    #[test]
    fn test_ffi_sharded_safetensors_index_loading_all_entry_points() {
        let dir = temp_path("sharded_weights");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir sharded_weights");

        let ty = crate::ir::TensorType::static_shape(&[4], crate::ir::DType::F32);
        let mut shard0 = crate::ir::TensorStore::new();
        shard0.insert(crate::ir::TensorEntry::from_f32(
            "w0",
            ty.clone(),
            vec![1.0, 2.0, 3.0, 4.0],
        ));
        shard0
            .save_safetensors_file(dir.join("model-00001-of-00002.safetensors"))
            .expect("save shard0");

        let mut shard1 = crate::ir::TensorStore::new();
        shard1.insert(crate::ir::TensorEntry::from_f32(
            "w1",
            ty,
            vec![10.0, 20.0, 30.0, 40.0],
        ));
        shard1
            .save_safetensors_file(dir.join("model-00002-of-00002.safetensors"))
            .expect("save shard1");

        let index_path = dir.join("model.safetensors.index.json");
        std::fs::write(
            &index_path,
            concat!(
                r#"{"metadata":{},"weight_map":{"#,
                r#""w0":"model-00001-of-00002.safetensors","#,
                r#""w1":"model-00002-of-00002.safetensors"}}"#,
            ),
        )
        .expect("write sharded index");

        let index_c = CString::new(index_path.to_string_lossy().as_ref()).expect("index cstr");
        let mlir = CString::new(concat!(
            "module @sharded_mod {\n",
            "  func.func @add_w(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %w0 = stablehlo.constant dense_resource<w0> : tensor<4xf32>\n",
            "    %w1 = stablehlo.constant dense_resource<w1> : tensor<4xf32>\n",
            "    %t = stablehlo.add %x, %w0 : tensor<4xf32>\n",
            "    %y = stablehlo.add %t, %w1 : tensor<4xf32>\n",
            "    func.return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        ))
        .expect("mlir cstr");

        // 1. castforge_import_model with format = NULL auto-detects .safetensors.index.json
        let mut imp_mlir: *mut c_char = std::ptr::null_mut();
        let mut imp_err: *mut c_char = std::ptr::null_mut();
        let rc_imp = unsafe {
            castforge_import_model(
                index_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut imp_mlir,
                &raw mut imp_err,
            )
        };
        assert_eq!(rc_imp, 0, "import sharded index failed");
        assert!(imp_err.is_null());
        let imp_text = take_c_string(imp_mlir);
        assert!(imp_text.contains("dense_resource<w0>"));
        assert!(imp_text.contains("dense_resource<w1>"));

        // 2. castforge_compile_mlir_with_config with sharded weights_path
        let target_c = CString::new("c").expect("target");
        let mut out_code: *mut c_char = std::ptr::null_mut();
        let mut comp_err: *mut c_char = std::ptr::null_mut();
        let rc_comp = unsafe {
            castforge_compile_mlir_with_config(
                mlir.as_ptr(),
                std::ptr::null(),
                target_c.as_ptr(),
                std::ptr::null(),
                index_c.as_ptr(),
                &raw mut out_code,
                &raw mut comp_err,
            )
        };
        assert_eq!(rc_comp, 0, "compile with sharded weights failed");
        assert!(comp_err.is_null());
        let code = take_c_string(out_code);
        assert!(code.contains("void add_w("));

        // 3. castforge_export_model with sharded weights_path
        let export_path = dir.join("exported.safetensors");
        let export_c = CString::new(export_path.to_string_lossy().as_ref()).expect("export cstr");
        let mut exp_err: *mut c_char = std::ptr::null_mut();
        let rc_exp = unsafe {
            castforge_export_model(
                mlir.as_ptr(),
                export_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                index_c.as_ptr(),
                &raw mut exp_err,
            )
        };
        assert_eq!(rc_exp, 0, "export with sharded weights failed");
        assert!(exp_err.is_null());
        assert!(export_path.is_file());

        // 4. castforge_inspect_mlir with sharded weights_path
        let mut report_ptr: *mut c_char = std::ptr::null_mut();
        let mut insp_err: *mut c_char = std::ptr::null_mut();
        let rc_insp = unsafe {
            castforge_inspect_mlir(
                mlir.as_ptr(),
                std::ptr::null(),
                index_c.as_ptr(),
                &raw mut report_ptr,
                &raw mut insp_err,
            )
        };
        assert_eq!(rc_insp, 0, "inspect with sharded weights failed");
        assert!(insp_err.is_null());
        let report_str = take_c_string(report_ptr);
        let report: serde_json::Value = serde_json::from_str(&report_str).expect("report json");
        assert_eq!(report["name"], "sharded_mod");

        // 5. castforge_run_mlir with sharded weights_path
        let func_c = CString::new("add_w").expect("func");
        let inputs_c = CString::new("[[1.0, 1.0, 1.0, 1.0]]").expect("inputs");
        let mut run_ptr: *mut c_char = std::ptr::null_mut();
        let mut run_err: *mut c_char = std::ptr::null_mut();
        let rc_run = unsafe {
            castforge_run_mlir(
                mlir.as_ptr(),
                func_c.as_ptr(),
                inputs_c.as_ptr(),
                index_c.as_ptr(),
                &raw mut run_ptr,
                &raw mut run_err,
            )
        };
        assert_eq!(rc_run, 0, "run with sharded weights failed");
        assert!(run_err.is_null());
        let run_str = take_c_string(run_ptr);
        let run_val: serde_json::Value = serde_json::from_str(&run_str).expect("run json");
        assert_eq!(run_val["outputs"][0][0], 12.0);
        assert_eq!(run_val["outputs"][0][3], 45.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ffi_format_autodetect_st_and_rejects_unknown_extension() {
        let mlir = CString::new(
            "module @fmt_mod {\n  func.func @f(%x: tensor<2xf32>) -> tensor<2xf32> {\n    \
             %w = stablehlo.constant dense<2.0> : tensor<2xf32>\n    \
             %y = stablehlo.add %x, %w : tensor<2xf32>\n    \
             func.return %y : tensor<2xf32>\n  }\n}\n",
        )
        .expect("mlir");

        // Auto-detect .st for export and import with format = NULL
        let st_path = temp_path("weights.st");
        let st_c = CString::new(st_path.to_string_lossy().as_ref()).expect("st path");
        let mut exp_err: *mut c_char = std::ptr::null_mut();
        let rc_exp = unsafe {
            castforge_export_model(
                mlir.as_ptr(),
                st_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut exp_err,
            )
        };
        assert_eq!(rc_exp, 0, "export .st with format=NULL failed");
        assert!(exp_err.is_null());

        let mut imp_mlir: *mut c_char = std::ptr::null_mut();
        let mut imp_err: *mut c_char = std::ptr::null_mut();
        let rc_imp = unsafe {
            castforge_import_model(
                st_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut imp_mlir,
                &raw mut imp_err,
            )
        };
        assert_eq!(rc_imp, 0, "import .st with format=NULL failed");
        assert!(imp_err.is_null());
        let imported = take_c_string(imp_mlir);
        assert!(imported.contains("module "));
        let _ = std::fs::remove_file(&st_path);

        // Unknown .bin extension returns CASTFORGE_ERR_UNSUPPORTED (6) with actionable message
        let bin_path = temp_path("unknown.bin");
        let bin_c = CString::new(bin_path.to_string_lossy().as_ref()).expect("bin path");

        let mut bad_imp_mlir: *mut c_char = std::ptr::null_mut();
        let mut bad_imp_err: *mut c_char = std::ptr::null_mut();
        let rc_bad_imp = unsafe {
            castforge_import_model(
                bin_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut bad_imp_mlir,
                &raw mut bad_imp_err,
            )
        };
        assert_eq!(rc_bad_imp, CastForgeStatus::Unsupported.as_i32());
        assert_eq!(
            castforge_last_error_code(),
            CastForgeStatus::Unsupported.as_i32()
        );
        assert!(bad_imp_mlir.is_null());
        let imp_msg = take_c_string(bad_imp_err);
        assert!(imp_msg.contains("Unrecognized import file extension"));
        assert!(imp_msg.contains(".safetensors.index.json"));

        let mut bad_exp_err: *mut c_char = std::ptr::null_mut();
        let rc_bad_exp = unsafe {
            castforge_export_model(
                mlir.as_ptr(),
                bin_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut bad_exp_err,
            )
        };
        assert_eq!(rc_bad_exp, CastForgeStatus::Unsupported.as_i32());
        assert_eq!(
            castforge_last_error_code(),
            CastForgeStatus::Unsupported.as_i32()
        );
        let exp_msg = take_c_string(bad_exp_err);
        assert!(exp_msg.contains("Unrecognized export file extension"));
        assert!(exp_msg.contains(".safetensors"));
    }

    #[test]
    fn test_ffi_resolve_target_config_parity_and_hints() {
        for arch in ["opencl", "webgpu", "wgsl", "scalar", "host"] {
            let cfg = resolve_target_config(&format!(r#"{{"arch":"{arch}"}}"#)).expect(arch);
            assert_eq!(cfg, TargetConfig::for_arch(arch));
        }
        for order in ["broadcast-a", "broadcast_a", "mkn", "ikj"] {
            let cfg =
                resolve_target_config(&format!(r#"{{"loop_order":"{order}"}}"#)).expect(order);
            assert_eq!(cfg.loop_order, GemmLoopOrder::Mkn);
        }
        for (isa, expected) in [
            ("fma", SimdIsa::Avx2),
            ("avx512f", SimdIsa::Avx512),
            ("armv9", SimdIsa::Sve),
            ("riscv", SimdIsa::Rvv),
            ("wasm32", SimdIsa::WasmSimd128),
            ("wasm_simd128", SimdIsa::WasmSimd128),
            ("wasmsimd128", SimdIsa::WasmSimd128),
        ] {
            let cfg = resolve_target_config(&format!(r#"{{"simd_isa":"{isa}"}}"#)).expect(isa);
            assert_eq!(cfg.simd_isa, expected);
        }

        let bad_order =
            resolve_target_config(r#"{"loop_order":"mkk"}"#).expect_err("bad loop_order");
        assert_eq!(bad_order.status, CastForgeStatus::InvalidArgument);
        assert!(bad_order.message.contains("Unknown loop order `mkk`"));
        assert!(bad_order.message.contains("Did you mean"));

        let bad_isa = resolve_target_config(r#"{"simd_isa":"avx22"}"#).expect_err("bad simd_isa");
        assert_eq!(bad_isa.status, CastForgeStatus::InvalidArgument);
        assert!(bad_isa.message.contains("Unknown SIMD ISA `avx22`"));
        assert!(bad_isa.message.contains("Did you mean `avx2`?"));

        let bad_arch = resolve_target_config(r#"{"arch":"webgp"}"#).expect_err("bad arch");
        assert_eq!(bad_arch.status, CastForgeStatus::InvalidArgument);
        assert!(
            bad_arch
                .message
                .contains("Unknown hardware architecture profile `webgp`")
        );
        assert!(bad_arch.message.contains("Did you mean `webgpu`?"));
    }

    #[test]
    fn test_ffi_workgroup_size_validation() {
        let err_zero = resolve_target_config(r#"{"wgsl_workgroup_size": 0}"#)
            .expect_err("FFI must reject wgsl_workgroup_size=0");
        assert_eq!(err_zero.status, CastForgeStatus::InvalidArgument);
        assert!(
            err_zero.message.contains("Invalid workgroup size 0"),
            "unexpected FFI error: {err_zero}"
        );
        let err_high = resolve_target_config(r#"{"wgsl_workgroup_size": 2048}"#)
            .expect_err("FFI must reject wgsl_workgroup_size=2048");
        assert_eq!(err_high.status, CastForgeStatus::InvalidArgument);
        assert!(
            err_high.message.contains("1..=1024"),
            "unexpected FFI error: {err_high}"
        );
        let ok = resolve_target_config(r#"{"wgsl_workgroup_size": 32}"#)
            .expect("FFI must accept wgsl_workgroup_size=32");
        assert_eq!(ok.wgsl_workgroup_size, 32);
    }

    #[test]
    fn test_ffi_intra_op_num_threads_validation_and_codegen() {
        let err_zero = resolve_target_config(r#"{"intra_op_num_threads": 0}"#)
            .expect_err("FFI must reject intra_op_num_threads=0");
        assert_eq!(err_zero.status, CastForgeStatus::InvalidArgument);
        assert!(
            err_zero.message.contains("Invalid intra-op thread count 0"),
            "unexpected FFI error: {err_zero}"
        );

        let err_conflict =
            resolve_target_config(r#"{"parallel": false, "intra_op_num_threads": 4}"#)
                .expect_err("FFI must reject parallel=false with intra_op_num_threads=4");
        assert_eq!(err_conflict.status, CastForgeStatus::InvalidArgument);
        assert!(
            err_conflict
                .message
                .contains("Conflicting config_json options"),
            "unexpected conflict error: {err_conflict}"
        );

        // N > 1 auto-enables parallel when parallel is omitted.
        let par4 = resolve_target_config(r#"{"intra_op_num_threads": 4}"#)
            .expect("FFI must accept intra_op_num_threads=4");
        assert!(par4.parallel);
        assert_eq!(par4.intra_op_num_threads, Some(4));

        // N = 1 disables parallel even if arch enables it by default.
        let single = resolve_target_config(r#"{"arch": "x86_64-avx2", "intra_op_num_threads": 1}"#)
            .expect("FFI must accept intra_op_num_threads=1");
        assert!(!single.parallel);
        assert_eq!(single.intra_op_num_threads, Some(1));

        // Verify castforge_compile_mlir_with_config emits runtime OpenMP thread clause.
        let mlir = CString::new(
            "module @m {\n  func.func @gemm(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) -> \
             tensor<8x8xf32> {\n    %c = stablehlo.dot_general %a, %b, \
             contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x8xf32>) -> \
             tensor<8x8xf32>\n    func.return %c : tensor<8x8xf32>\n  }\n}\n",
        )
        .expect("mlir");
        let target = CString::new("c").expect("target");
        let cfg = CString::new(r#"{"intra_op_num_threads": 3}"#).expect("cfg");
        let mut out_code: *mut c_char = std::ptr::null_mut();
        let mut out_err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_compile_mlir_with_config(
                mlir.as_ptr(),
                std::ptr::null(),
                target.as_ptr(),
                cfg.as_ptr(),
                std::ptr::null(),
                &raw mut out_code,
                &raw mut out_err,
            )
        };
        assert_eq!(rc, 0);
        assert!(out_err.is_null());
        let code = take_c_string(out_code);
        assert!(
            code.contains("if(cf_num_threads != 1) num_threads(cf_num_threads)"),
            "missing runtime OpenMP thread clause:\n{code}"
        );
        assert!(
            !code.contains("num_threads(3)"),
            "unexpected compile-time num_threads(3) literal:\n{code}"
        );
    }

    #[test]
    fn test_ffi_import_model_mlirbc() {
        let src = concat!(
            "module @bc_mod {\n",
            "  func.func @add(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %c = stablehlo.add %a, %b : tensor<4xf32>\n",
            "    func.return %c : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = parse_mlir(src).expect("parse mlir");
        let bc_bytes = crate::ir::write_mlir_bytecode(&module).expect("write mlirbc");
        let bc_path = temp_path("import_test.mlirbc");
        std::fs::write(&bc_path, &bc_bytes).expect("write mlirbc file");
        let bc_c = CString::new(bc_path.to_string_lossy().as_ref()).expect("bc path");

        // Auto-detect .mlirbc with format = NULL
        let mut out_mlir: *mut c_char = std::ptr::null_mut();
        let mut out_err: *mut c_char = std::ptr::null_mut();
        let rc_auto = unsafe {
            castforge_import_model(
                bc_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut out_mlir,
                &raw mut out_err,
            )
        };
        assert_eq!(rc_auto, 0, "auto-detect mlirbc import failed");
        assert!(out_err.is_null());
        let text_auto = take_c_string(out_mlir);
        assert!(text_auto.contains("func.func @add"));

        // Explicit format = "mlirbc"
        let fmt_c = CString::new("mlirbc").expect("fmt");
        let mut out_mlir2: *mut c_char = std::ptr::null_mut();
        let mut out_err2: *mut c_char = std::ptr::null_mut();
        let rc_exp = unsafe {
            castforge_import_model(
                bc_c.as_ptr(),
                fmt_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut out_mlir2,
                &raw mut out_err2,
            )
        };
        assert_eq!(rc_exp, 0, "explicit mlirbc import failed");
        assert!(out_err2.is_null());
        let text_exp = take_c_string(out_mlir2);
        assert!(text_exp.contains("func.func @add"));

        let _ = std::fs::remove_file(&bc_path);
    }

    #[test]
    fn test_ffi_export_model_with_options_gguf_quantization() {
        let mlir = CString::new(
            "module @gguf_ffi_quant {\n  func.func @forward(%x: tensor<2x256xf32>) -> \
             tensor<2x256xf32> {\n    %w = stablehlo.constant dense<0.5> : tensor<2x256xf32>\n    \
             %b = stablehlo.constant dense<0.1> : tensor<256xf32>\n    \
             %y = stablehlo.add %x, %w : tensor<2x256xf32>\n    \
             func.return %y : tensor<2x256xf32>\n  }\n}\n",
        )
        .expect("mlir");
        let tmp_dir =
            std::env::temp_dir().join(format!("castforge_ffi_gguf_opts_{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let out_gguf = tmp_dir.join("quant_q8_0.gguf");
        let out_gguf_c = CString::new(out_gguf.to_str().expect("utf8 path")).expect("cstr");
        let opts_q8 = CString::new(r#"{"gguf_type":"q8_0"}"#).expect("opts");
        let mut out_err: *mut c_char = std::ptr::null_mut();

        let rc = unsafe {
            castforge_export_model_with_options(
                mlir.as_ptr(),
                out_gguf_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                opts_q8.as_ptr(),
                &raw mut out_err,
            )
        };
        assert_eq!(rc, 0, "expected success for q8_0 export");
        assert!(out_err.is_null());

        let imported = import_gguf_file(&out_gguf).expect("import exported q8_0 gguf");
        let w = imported.tensor_store.get("w").expect("w tensor");
        assert!(matches!(
            w.backing,
            crate::ir::TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q8_0,
                ..
            }
        ));
        let b = imported.tensor_store.get("b").expect("1D b tensor");
        assert_eq!(b.ty.dtype, crate::ir::DType::F32);

        // Invalid GGUF type returns clear error listing valid types and mixed presets.
        let bad_opts = CString::new(r#"{"gguf_type":"q99_invalid"}"#).expect("bad opts");
        let mut bad_err: *mut c_char = std::ptr::null_mut();
        let rc_bad = unsafe {
            castforge_export_model_with_options(
                mlir.as_ptr(),
                out_gguf_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                bad_opts.as_ptr(),
                &raw mut bad_err,
            )
        };
        assert_ne!(rc_bad, 0);
        let msg = take_c_string(bad_err);
        assert!(
            msg.contains("q4_k")
                && msg.contains("q8_0")
                && msg.contains("q4_k_m")
                && msg.contains("q5_k_m"),
            "expected valid types and mixed presets in error message, got: {msg}"
        );

        // Mixed-precision preset Q4_K_M succeeds and records general.file_type = 15.
        let out_q4km = tmp_dir.join("quant_q4_k_m.gguf");
        let out_q4km_c = CString::new(out_q4km.to_str().expect("utf8 path")).expect("cstr");
        let opts_q4km = CString::new(r#"{"gguf_type":"Q4_K_M"}"#).expect("opts q4km");
        let mut q4km_err: *mut c_char = std::ptr::null_mut();
        let rc_q4km = unsafe {
            castforge_export_model_with_options(
                mlir.as_ptr(),
                out_q4km_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                opts_q4km.as_ptr(),
                &raw mut q4km_err,
            )
        };
        assert_eq!(rc_q4km, 0, "expected success for Q4_K_M FFI export");
        assert!(q4km_err.is_null());
        let imp_q4km = import_gguf_file(&out_q4km).expect("import q4_k_m gguf");
        assert_eq!(
            imp_q4km.gguf_metadata.get("general.file_type"),
            Some(&crate::ir::GgufMetadataValue::UInt32(15))
        );
        assert!(matches!(
            imp_q4km.tensor_store.get("w").expect("w").backing,
            crate::ir::TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q4_K,
                ..
            }
        ));

        // Pure mode + mixed preset is rejected cleanly via FFI.
        let pure_mixed = CString::new(r#"{"gguf_type":"Q4_K_M","pure":true}"#).expect("pure");
        let mut pure_err: *mut c_char = std::ptr::null_mut();
        let rc_pure = unsafe {
            castforge_export_model_with_options(
                mlir.as_ptr(),
                out_q4km_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                pure_mixed.as_ptr(),
                &raw mut pure_err,
            )
        };
        assert_ne!(rc_pure, 0);
        let pure_msg = take_c_string(pure_err);
        assert!(
            pure_msg.contains("pure"),
            "expected pure-mode error, got: {pure_msg}"
        );

        // Contradictory and missing-type GGUF option combinations are rejected via FFI.
        for (json_str, expected) in [
            (
                r#"{"gguf_type":"q4_k","leave_output_tensor":true,"output_tensor_type":"f16"}"#,
                "leave-output-tensor",
            ),
            (
                r#"{"gguf_type":"q4_k","pure":true,"leave_output_tensor":true}"#,
                "pure",
            ),
            (
                r#"{"gguf_type":"q4_k","pure":true,"output_tensor_type":"f16"}"#,
                "pure",
            ),
            (
                r#"{"gguf_type":"q4_k","pure":true,"token_embedding_type":"q6_k"}"#,
                "pure",
            ),
            (
                r#"{"gguf_type":"q4_k","pure":true,"tensor_type_overrides":[".*w.*=f16"]}"#,
                "pure",
            ),
            (
                r#"{"gguf_type":"q4_k","tensor_type_overrides":["[bad=f16"]}"#,
                "Invalid regex",
            ),
            (
                r#"{"gguf_type":"q4_k","tensor_type_overrides":["a{10000}=f16"]}"#,
                "size limit",
            ),
            (r#"{"pure":true}"#, "requires"),
            (r#"{"leave_output_tensor":true}"#, "requires"),
        ] {
            let opts_c = CString::new(json_str).expect("opts json");
            let mut err_ptr: *mut c_char = std::ptr::null_mut();
            let rc_invalid = unsafe {
                castforge_export_model_with_options(
                    mlir.as_ptr(),
                    out_q4km_c.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    opts_c.as_ptr(),
                    &raw mut err_ptr,
                )
            };
            assert_ne!(rc_invalid, 0, "expected FFI error for {json_str}");
            let err_msg = take_c_string(err_ptr);
            assert!(
                err_msg.contains(expected),
                "expected `{expected}` for {json_str}, got: {err_msg}"
            );
        }

        // Exceeding MAX_GGUF_TENSOR_TYPE_OVERRIDES via FFI JSON fails before regex compilation.
        let excessive_rules: Vec<String> = (0..=MAX_GGUF_TENSOR_TYPE_OVERRIDES)
            .map(|i| format!(r#""blk\\.{i}\\.attn_q=f16""#))
            .collect();
        let excessive_json = format!(
            r#"{{"gguf_type":"q4_k","tensor_type_overrides":[{}]}}"#,
            excessive_rules.join(",")
        );
        let excessive_c = CString::new(excessive_json).expect("excessive json");
        let mut excess_err: *mut c_char = std::ptr::null_mut();
        let rc_excess = unsafe {
            castforge_export_model_with_options(
                mlir.as_ptr(),
                out_q4km_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                excessive_c.as_ptr(),
                &raw mut excess_err,
            )
        };
        assert_ne!(rc_excess, 0, "expected FFI error for excessive rules");
        let excess_msg = take_c_string(excess_err);
        assert!(
            excess_msg.contains("Too many GGUF tensor type overrides"),
            "unexpected FFI error for excessive rules: {excess_msg}"
        );

        // Valid token_embedding_type and tensor_type_overrides succeed via FFI.
        let out_overrides = tmp_dir.join("overrides.gguf");
        let out_overrides_c =
            CString::new(out_overrides.to_str().expect("utf8 path")).expect("cstr");
        let opts_overrides = CString::new(concat!(
            r#"{"gguf_type":"q4_k_m","token_embedding_type":"q6_k","#,
            r#""tensor_type_overrides":[".*attn.*=f16","#,
            r#"{"pattern":".*router.*","target_type":"f32"}]}"#,
        ))
        .expect("overrides json");
        let mut ov_err: *mut c_char = std::ptr::null_mut();
        let rc_ov = unsafe {
            castforge_export_model_with_options(
                mlir.as_ptr(),
                out_overrides_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                opts_overrides.as_ptr(),
                &raw mut ov_err,
            )
        };
        assert_eq!(
            rc_ov,
            0,
            "FFI export with overrides failed: {}",
            take_c_string(ov_err)
        );
        assert!(out_overrides.exists());

        // Non-GGUF format rejects GGUF quantization options.
        let out_onnx = tmp_dir.join("mismatch.onnx");
        let out_onnx_c = CString::new(out_onnx.to_str().expect("utf8 path")).expect("cstr");
        let mut fmt_err: *mut c_char = std::ptr::null_mut();
        let rc_fmt = unsafe {
            castforge_export_model_with_options(
                mlir.as_ptr(),
                out_onnx_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                opts_q8.as_ptr(),
                &raw mut fmt_err,
            )
        };
        assert_ne!(rc_fmt, 0);
        let fmt_msg = take_c_string(fmt_err);
        assert!(
            fmt_msg.contains("gguf"),
            "expected gguf-only error message, got: {fmt_msg}"
        );
        assert!(!out_onnx.exists());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_ffi_status_names_and_unknown_code() {
        let cases: &[(i32, &str)] = &[
            (0, "CASTFORGE_OK"),
            (1, "CASTFORGE_ERR"),
            (2, "CASTFORGE_ERR_PANIC"),
            (3, "CASTFORGE_ERR_INVALID_ARGUMENT"),
            (4, "CASTFORGE_ERR_NOT_FOUND"),
            (5, "CASTFORGE_ERR_INVALID_MODEL"),
            (6, "CASTFORGE_ERR_UNSUPPORTED"),
            (7, "CASTFORGE_ERR_IO"),
            (8, "CASTFORGE_ERR_COMPILE"),
            (9, "CASTFORGE_ERR_RUNTIME"),
            (10, "CASTFORGE_ERR_DEVICE"),
            (11, "CASTFORGE_ERR_INVALID_STATE"),
            (-1, "CASTFORGE_ERR_UNKNOWN"),
            (999, "CASTFORGE_ERR_UNKNOWN"),
        ];
        for &(code, expected) in cases {
            let ptr = castforge_status_name(code);
            assert!(!ptr.is_null(), "status_name({code}) must not be null");
            let name = unsafe { CStr::from_ptr(ptr) }
                .to_str()
                .expect("status name must be ASCII");
            assert_eq!(name, expected, "unexpected status_name({code})");
        }
    }

    #[test]
    fn test_ffi_typed_status_codes_last_error_code_and_thread_isolation() {
        let mut out: *mut c_char = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();

        // 1. Invalid argument (null input pointer)
        let rc_null = unsafe {
            castforge_optimize_mlir(
                std::ptr::null(),
                std::ptr::null(),
                &raw mut out,
                std::ptr::null_mut(),
                &raw mut err,
            )
        };
        assert_eq!(rc_null, CastForgeStatus::InvalidArgument.as_i32());
        assert_eq!(castforge_last_error_code(), rc_null);
        let _ = take_c_string(err);

        // 2. Invalid model (parse error)
        let bad_mlir = CString::new("not valid mlir {{{").expect("cstr");
        let empty_spec = CString::new("").expect("cstr");
        let rc_parse = unsafe {
            castforge_optimize_mlir(
                bad_mlir.as_ptr(),
                empty_spec.as_ptr(),
                &raw mut out,
                std::ptr::null_mut(),
                &raw mut err,
            )
        };
        assert_eq!(rc_parse, CastForgeStatus::InvalidModel.as_i32());
        assert_eq!(castforge_last_error_code(), rc_parse);
        let _ = take_c_string(err);

        // 3. Not found (missing model file)
        let missing =
            CString::new("/tmp/castforge_definitely_does_not_exist_12345.onnx").expect("cstr");
        let rc_not_found = unsafe {
            castforge_import_model(
                missing.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &raw mut out,
                &raw mut err,
            )
        };
        assert_eq!(rc_not_found, CastForgeStatus::NotFound.as_i32());
        assert_eq!(castforge_last_error_code(), rc_not_found);
        let _ = take_c_string(err);

        // 4. Thread isolation: another thread's failure must not alter this thread's status
        let handle = std::thread::spawn(|| {
            assert_eq!(castforge_last_error_code(), CastForgeStatus::Ok.as_i32());
            let mut t_out: *mut c_char = std::ptr::null_mut();
            let mut t_err: *mut c_char = std::ptr::null_mut();
            let bad_fmt = CString::new("unknown_fmt").expect("cstr");
            let p = CString::new("/tmp/any.onnx").expect("cstr");
            let rc = unsafe {
                castforge_import_model(
                    p.as_ptr(),
                    bad_fmt.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &raw mut t_out,
                    &raw mut t_err,
                )
            };
            assert_eq!(rc, CastForgeStatus::Unsupported.as_i32());
            assert_eq!(castforge_last_error_code(), rc);
            let _ = take_c_string(t_err);
        });
        handle.join().expect("worker thread panicked");
        assert_eq!(
            castforge_last_error_code(),
            CastForgeStatus::NotFound.as_i32(),
            "main thread last_error_code must remain unaffected by worker thread"
        );

        // 5. Success clears thread-local last_error_code back to CASTFORGE_OK (0)
        let good_mlir = CString::new(
            "module {\n  func.func @id(%x: tensor<2xf32>) -> tensor<2xf32> {\n    \
             return %x : tensor<2xf32>\n  }\n}\n",
        )
        .expect("cstr");
        let rc_ok = unsafe {
            castforge_optimize_mlir(
                good_mlir.as_ptr(),
                empty_spec.as_ptr(),
                &raw mut out,
                std::ptr::null_mut(),
                &raw mut err,
            )
        };
        assert_eq!(rc_ok, CastForgeStatus::Ok.as_i32());
        assert_eq!(castforge_last_error_code(), CastForgeStatus::Ok.as_i32());
        assert!(err.is_null());
        let _ = take_c_string(out);
    }

    #[test]
    fn test_ffi_panic_returns_panic_status_and_sets_last_error_code() {
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = run_ffi_guarded(&raw mut err, || -> Result<(), FfiError> {
            panic!("synthetic ffi panic");
        });
        assert_eq!(rc, CastForgeStatus::Panic.as_i32());
        assert_eq!(castforge_last_error_code(), CastForgeStatus::Panic.as_i32());
        let msg = take_c_string(err);
        assert!(
            msg.contains("panic caught across FFI boundary"),
            "expected panic message, got: {msg}"
        );
    }
}
