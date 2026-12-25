//! C ABI (`cdylib` + `staticlib`) entry points forwarding to `castforge::ffi`.

use std::ffi::c_char;

/// Returns the C ABI version number (`1`).
#[unsafe(no_mangle)]
pub extern "C" fn castforge_abi_version() -> u32 {
    castforge::ffi::castforge_abi_version()
}

/// Returns a static NUL-terminated version string matching `CARGO_PKG_VERSION`.
#[unsafe(no_mangle)]
pub extern "C" fn castforge_version() -> *const c_char {
    castforge::ffi::castforge_version()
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

/// Imports a `gguf`, `onnx`, `safetensors`, or `hf_config` model into MLIR text.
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
