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

/// Frees a NUL-terminated string returned by `castforge_compile_mlir` or
/// `castforge_optimize_mlir`.
///
/// # Safety
///
/// `ptr` must be either null or a pointer previously returned by `castforge_compile_mlir` or
/// `castforge_optimize_mlir` that has not yet been freed.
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

/// Compiles an MLIR text string through `pipeline_spec` and emits source code for `target_name`
/// using an optional UTF-8 JSON `config_json` payload.
///
/// # Safety
///
/// - `input_mlir`, `pipeline_spec`, and `target_name` must be valid NUL-terminated C strings.
/// - `config_json` may be null or a valid NUL-terminated UTF-8 JSON C string.
/// - `out_code` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_compile_mlir_with_config(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    target_name: *const c_char,
    config_json: *const c_char,
    out_code: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        castforge::ffi::castforge_compile_mlir_with_config(
            input_mlir,
            pipeline_spec,
            target_name,
            config_json,
            out_code,
            out_error,
        )
    }
}

/// Writes a JSON array of all registered codegen targets to `*out_json`.
///
/// # Safety
///
/// - `out_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_list_targets(
    out_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe { castforge::ffi::castforge_list_targets(out_json, out_error) }
}

/// Writes a JSON array of all registered optimization passes to `*out_json`.
///
/// # Safety
///
/// - `out_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn castforge_list_passes(
    out_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe { castforge::ffi::castforge_list_passes(out_json, out_error) }
}
