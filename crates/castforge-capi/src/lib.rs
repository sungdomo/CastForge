//! C ABI (`cdylib` + `staticlib`) entry points forwarding to `castforge::ffi`.

use castforge::ffi::{CastForgeSession, CastForgeTensor};
use std::ffi::c_char;

/// Returns the C ABI version number (`2`).
#[unsafe(no_mangle)]
pub extern "C" fn castforge_abi_version() -> u32 {
    castforge::ffi::castforge_abi_version()
}

/// Returns a static NUL-terminated version string matching `CARGO_PKG_VERSION`.
#[unsafe(no_mangle)]
pub extern "C" fn castforge_version() -> *const c_char {
    castforge::ffi::castforge_version()
}

/// Returns the thread-local `CastForgeStatus` code from the latest FFI call on this thread.
#[unsafe(no_mangle)]
pub extern "C" fn castforge_last_error_code() -> i32 {
    castforge::ffi::castforge_last_error_code()
}

/// Returns a static NUL-terminated ASCII name for any `CastForgeStatus` code.
#[unsafe(no_mangle)]
pub extern "C" fn castforge_status_name(status_code: i32) -> *const c_char {
    castforge::ffi::castforge_status_name(status_code)
}

/// Frees a NUL-terminated string returned by CastForge FFI functions.
///
/// # Safety
///
/// `ptr` must be either null or a pointer previously returned by a CastForge FFI function that
/// has not yet been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_free_string(ptr: *mut c_char) {
    unsafe {
        castforge::ffi::castforge_free_string(ptr);
    }
}

/// Optimizes an MLIR text string using `pipeline_spec` and writes the resulting MLIR text to
/// `*out_mlir` and optional JSON telemetry to `*out_telemetry_json`.
///
/// # Safety
///
/// - `input_mlir` and `pipeline_spec` must be valid, NUL-terminated UTF-8 C strings.
/// - `out_mlir` must be a valid non-null pointer to a `*mut c_char`.
/// - `out_telemetry_json` and `out_error` may be null or valid pointers to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_optimize_mlir(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    out_mlir: *mut *mut c_char,
    out_telemetry_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        castforge::ffi::castforge_optimize_mlir(
            input_mlir,
            pipeline_spec,
            out_mlir,
            out_telemetry_json,
            out_error,
        )
    }
}

/// Compiles an MLIR text string through `pipeline_spec` and emits source code for `target_name`.
///
/// # Safety
///
/// - `input_mlir`, `pipeline_spec`, and `target_name` must be valid NUL-terminated C strings.
/// - `out_code` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_compile_mlir(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    target_name: *const c_char,
    out_code: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        castforge::ffi::castforge_compile_mlir(
            input_mlir,
            pipeline_spec,
            target_name,
            out_code,
            out_error,
        )
    }
}

/// Compiles an MLIR text string with optional JSON `TargetConfig` overrides and `.safetensors`
/// weights.
///
/// # Safety
///
/// - `input_mlir` and `target_name` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `pipeline_spec`, `config_json`, and `weights_path` may be null or valid UTF-8 C strings.
/// - `out_code` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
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
        castforge::ffi::castforge_compile_mlir_with_config(
            input_mlir,
            pipeline_spec,
            target_name,
            config_json,
            weights_path,
            out_code,
            out_error,
        )
    }
}

/// Imports an `mlir`, `mlir-text`, `mlirbc`, `gguf`, `onnx`, `safetensors`, or `hf_config` model
/// into MLIR text.
///
/// # Safety
///
/// - `input_path` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `format`, `pipeline_spec`, and `save_weights_path` may be null or valid UTF-8 C strings.
/// - `out_mlir` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_import_model(
    input_path: *const c_char,
    format: *const c_char,
    pipeline_spec: *const c_char,
    save_weights_path: *const c_char,
    out_mlir: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        castforge::ffi::castforge_import_model(
            input_path,
            format,
            pipeline_spec,
            save_weights_path,
            out_mlir,
            out_error,
        )
    }
}

/// Exports an MLIR module to `gguf`, `onnx`, or `safetensors`.
///
/// # Safety
///
/// - `input_mlir` and `output_path` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `format`, `pipeline_spec`, and `weights_path` may be null or valid UTF-8 C strings.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_export_model(
    input_mlir: *const c_char,
    output_path: *const c_char,
    format: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        castforge::ffi::castforge_export_model(
            input_mlir,
            output_path,
            format,
            pipeline_spec,
            weights_path,
            out_error,
        )
    }
}

/// Exports an MLIR module to `gguf`, `onnx`, `onnx-json`, or `safetensors` with optional JSON
/// export options (`options_json`).
///
/// # Safety
///
/// - `input_mlir` and `output_path` must be valid non-null NUL-terminated UTF-8 C strings.
/// - `format`, `pipeline_spec`, `weights_path`, and `options_json` may be null or valid UTF-8 C
///   strings.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
#[unsafe(no_mangle)]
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
        castforge::ffi::castforge_export_model_with_options(
            input_mlir,
            output_path,
            format,
            pipeline_spec,
            weights_path,
            options_json,
            out_error,
        )
    }
}

/// Inspects an MLIR module and returns a JSON `ModuleInspectionReport`.
///
/// # Safety
///
/// - `input_mlir` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `pipeline_spec` and `weights_path` may be null or valid UTF-8 C strings.
/// - `out_report_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_inspect_mlir(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    weights_path: *const c_char,
    out_report_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        castforge::ffi::castforge_inspect_mlir(
            input_mlir,
            pipeline_spec,
            weights_path,
            out_report_json,
            out_error,
        )
    }
}

/// Evaluates an MLIR module using the reference interpreter and returns JSON outputs.
///
/// # Safety
///
/// - `input_mlir` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `func_name`, `inputs_json`, and `weights_path` may be null or valid UTF-8 C strings.
/// - `out_result_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_run_mlir(
    input_mlir: *const c_char,
    func_name: *const c_char,
    inputs_json: *const c_char,
    weights_path: *const c_char,
    out_result_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        castforge::ffi::castforge_run_mlir(
            input_mlir,
            func_name,
            inputs_json,
            weights_path,
            out_result_json,
            out_error,
        )
    }
}

/// Creates a reusable inference session holding parsed IR, cached weights, and optional compiled
/// native shared library.
///
/// # Safety
///
/// - `input_mlir` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `func_name`, `pipeline_spec`, `weights_path`, and `config_json` may be null or valid UTF-8
///   C strings.
/// - `out_session` must be a valid non-null pointer to `*mut CastForgeSession`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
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
        castforge::ffi::castforge_session_create(
            input_mlir,
            func_name,
            pipeline_spec,
            weights_path,
            config_json,
            out_session,
            out_error,
        )
    }
}

/// Creates a reusable inference session directly from a model file or directory (`mlir`,
/// `mlirbc`, `onnx`, `onnx-json`, `gguf`, `safetensors`, or `hf_config`).
///
/// # Safety
///
/// - `input_path` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `format`, `func_name`, `pipeline_spec`, `weights_path`, and `config_json` may be null or
///   valid UTF-8 C strings.
/// - `out_session` must be a valid non-null pointer to `*mut CastForgeSession`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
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
        castforge::ffi::castforge_session_create_from_file(
            input_path,
            format,
            func_name,
            pipeline_spec,
            weights_path,
            config_json,
            out_session,
            out_error,
        )
    }
}

/// Creates a reusable inference session directly from an in-memory serialized model byte buffer.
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
#[unsafe(no_mangle)]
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
        castforge::ffi::castforge_session_create_from_bytes(
            data,
            data_len,
            format,
            func_name,
            pipeline_spec,
            weights_path,
            config_json,
            out_session,
            out_error,
        )
    }
}

/// Creates a compiled inference session directly from a precompiled native shared library and
/// its companion JSON metadata sidecar, without parsing MLIR or invoking a host compiler.
///
/// # Safety
///
/// - `lib_path` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `metadata_path` may be null or a valid UTF-8 C string.
/// - `out_session` must be a valid non-null pointer to `*mut CastForgeSession`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_session_create_from_lib(
    lib_path: *const c_char,
    metadata_path: *const c_char,
    out_session: *mut *mut CastForgeSession,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        castforge::ffi::castforge_session_create_from_lib(
            lib_path,
            metadata_path,
            out_session,
            out_error,
        )
    }
}

/// Creates a compiled inference session directly from a precompiled native shared library,
/// its companion JSON metadata sidecar, and an optional JSON runtime configuration (such as
/// `{"intra_op_num_threads": 4}`), without parsing MLIR or invoking a host compiler.
///
/// # Safety
///
/// - `lib_path` must be a valid non-null NUL-terminated UTF-8 C string.
/// - `metadata_path` and `config_json` may be null or valid UTF-8 C strings.
/// - `out_session` must be a valid non-null pointer to `*mut CastForgeSession`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_session_create_from_lib_with_config(
    lib_path: *const c_char,
    metadata_path: *const c_char,
    config_json: *const c_char,
    out_session: *mut *mut CastForgeSession,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        castforge::ffi::castforge_session_create_from_lib_with_config(
            lib_path,
            metadata_path,
            config_json,
            out_session,
            out_error,
        )
    }
}

/// Destroys a session created by `castforge_session_create` or
/// `castforge_session_create_from_lib`. Safe to call with null.
///
/// # Safety
///
/// `session` must be either null or a pointer previously returned by `castforge_session_create`
/// that has not yet been destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_session_destroy(session: *mut CastForgeSession) {
    unsafe {
        castforge::ffi::castforge_session_destroy(session);
    }
}

/// Ends session profiling, writes collected Chrome Trace Event Format JSON to a timestamped file,
/// disables further profiling on `session`, and writes the output path to `*out_profile_path`.
///
/// # Safety
///
/// - `session` must be a valid non-null pointer to a live `CastForgeSession`.
/// - `out_profile_path` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_session_end_profiling(
    session: *const CastForgeSession,
    out_profile_path: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe { castforge::ffi::castforge_session_end_profiling(session, out_profile_path, out_error) }
}

/// Serializes session metadata (function name, execution mode, input/output tensor specs) to JSON.
///
/// # Safety
///
/// - `session` must be a valid non-null pointer to a live `CastForgeSession`.
/// - `out_metadata_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_session_metadata(
    session: *const CastForgeSession,
    out_metadata_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe { castforge::ffi::castforge_session_metadata(session, out_metadata_json, out_error) }
}

/// Executes a prepared session on contiguous binary `CastForgeTensor` inputs.
///
/// # Safety
///
/// - `session` must be a valid non-null pointer to a live `CastForgeSession`.
/// - If `num_inputs > 0`, `inputs` must point to `num_inputs` valid `CastForgeTensor` structs.
/// - `out_outputs` and `out_num_outputs` must be valid non-null pointers.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_session_run(
    session: *const CastForgeSession,
    inputs: *const CastForgeTensor,
    num_inputs: usize,
    out_outputs: *mut *mut CastForgeTensor,
    out_num_outputs: *mut usize,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        castforge::ffi::castforge_session_run(
            session,
            inputs,
            num_inputs,
            out_outputs,
            out_num_outputs,
            out_error,
        )
    }
}

/// Executes a prepared session on contiguous binary `CastForgeTensor` inputs, writing outputs
/// directly into caller-owned `CastForgeTensor` output buffers.
///
/// # Safety
///
/// - `session` must be a valid non-null pointer to a live `CastForgeSession`.
/// - If `num_inputs > 0`, `inputs` must point to `num_inputs` valid `CastForgeTensor` structs.
/// - If `num_outputs > 0`, `outputs` must point to `num_outputs` valid `CastForgeTensor` structs
///   with writable, non-overlapping `data` buffers for non-empty tensors.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_session_run_into(
    session: *const CastForgeSession,
    inputs: *const CastForgeTensor,
    num_inputs: usize,
    outputs: *mut CastForgeTensor,
    num_outputs: usize,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        castforge::ffi::castforge_session_run_into(
            session,
            inputs,
            num_inputs,
            outputs,
            num_outputs,
            out_error,
        )
    }
}

/// Frees an owned `CastForgeTensor` array returned by `castforge_session_run`.
///
/// # Safety
///
/// `tensors` must be either null or a pointer previously returned by `castforge_session_run` with
/// the matching `num_tensors` that has not yet been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_free_tensors(tensors: *mut CastForgeTensor, num_tensors: usize) {
    unsafe {
        castforge::ffi::castforge_free_tensors(tensors, num_tensors);
    }
}

/// Enumerates live host `wgpu` compute adapters and writes JSON (`{"devices": [...]}`) to
/// `*out_devices_json`.
///
/// # Safety
///
/// - `out_devices_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_list_devices(
    out_devices_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe { castforge::ffi::castforge_list_devices(out_devices_json, out_error) }
}

/// Enumerates available execution providers on this host and writes a JSON array of provider names
/// (e.g. `["compiled","interpreter"]`) to `*out_providers_json`.
///
/// # Safety
///
/// - `out_providers_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_available_providers(
    out_providers_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe { castforge::ffi::castforge_available_providers(out_providers_json, out_error) }
}
