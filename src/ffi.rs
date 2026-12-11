//! C Foreign Function Interface (`extern "C"` ABI) for embedding CastForge in C, C++, Python,
//! Go, or other host runtimes (`src/ffi.rs`).

use crate::codegen::{BackendRegistry, TargetConfig};
use crate::ir::{parse_mlir, print_mlir};
use crate::passes::{PassManager, PassRegistry};
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// ABI version exported by [`castforge_abi_version`] (matches `CASTFORGE_ABI_VERSION`).
pub const CASTFORGE_ABI_VERSION: u32 = 1;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// Returns the C ABI version number (`1`).
pub extern "C" fn castforge_abi_version() -> u32 {
    CASTFORGE_ABI_VERSION
}

/// Returns a static NUL-terminated version string matching `CARGO_PKG_VERSION`.
pub extern "C" fn castforge_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Frees a NUL-terminated string previously allocated and returned by CastForge FFI functions.
///
/// # Safety
///
/// `ptr` must be either null or a pointer previously returned by `castforge_compile_mlir` or
/// `castforge_optimize_mlir` that has not yet been freed.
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
    if has_aliasing_out_ptrs(&[out_mlir, out_telemetry_json, out_error]) {
        unsafe {
            write_c_string(
                out_error,
                "Aliasing output pointers in castforge_optimize_mlir",
            )
        };
        return 1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        optimize_mlir_inner(input_mlir, pipeline_spec, out_mlir, out_telemetry_json)
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            unsafe { write_c_string(out_error, &msg) };
            1
        }
        Err(_) => {
            unsafe { write_c_string(out_error, "panic caught across FFI boundary") };
            2
        }
    }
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
    if has_aliasing_out_ptrs(&[out_code, out_error]) {
        unsafe {
            write_c_string(
                out_error,
                "Aliasing output pointers in castforge_compile_mlir",
            )
        };
        return 1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        compile_mlir_inner(input_mlir, pipeline_spec, target_name, out_code)
    }));
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            unsafe { write_c_string(out_error, &msg) };
            1
        }
        Err(_) => {
            unsafe { write_c_string(out_error, "panic caught across FFI boundary") };
            2
        }
    }
}

unsafe fn optimize_mlir_inner(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    out_mlir: *mut *mut c_char,
    out_telemetry_json: *mut *mut c_char,
) -> Result<(), String> {
    if input_mlir.is_null() || pipeline_spec.is_null() || out_mlir.is_null() {
        return Err("Null pointer passed to castforge_optimize_mlir".to_string());
    }
    let src = unsafe { CStr::from_ptr(input_mlir) }
        .to_str()
        .map_err(|e| format!("Invalid UTF-8 in input_mlir: {e}"))?;
    let spec = unsafe { CStr::from_ptr(pipeline_spec) }
        .to_str()
        .map_err(|e| format!("Invalid UTF-8 in pipeline_spec: {e}"))?
        .trim();

    let mut module = parse_mlir(src).map_err(|e| e.to_string())?;
    let mut pm = build_pass_manager(spec)?;
    let telemetry = pm
        .run_with_telemetry(&mut module)
        .map_err(|e| e.to_string())?;

    let printed = print_mlir(&module);
    let tel_json = if !out_telemetry_json.is_null() {
        Some(PassManager::telemetry_to_json(&telemetry).map_err(|e| e.to_string())?)
    } else {
        None
    };

    unsafe { write_c_string(out_mlir, &printed) };
    if let Some(json) = tel_json {
        unsafe { write_c_string(out_telemetry_json, &json) };
    }
    Ok(())
}

unsafe fn compile_mlir_inner(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    target_name: *const c_char,
    out_code: *mut *mut c_char,
) -> Result<(), String> {
    if input_mlir.is_null()
        || pipeline_spec.is_null()
        || target_name.is_null()
        || out_code.is_null()
    {
        return Err("Null pointer passed to castforge_compile_mlir".to_string());
    }
    let src = unsafe { CStr::from_ptr(input_mlir) }
        .to_str()
        .map_err(|e| format!("Invalid UTF-8 in input_mlir: {e}"))?;
    let spec = unsafe { CStr::from_ptr(pipeline_spec) }
        .to_str()
        .map_err(|e| format!("Invalid UTF-8 in pipeline_spec: {e}"))?
        .trim();
    let target_str = unsafe { CStr::from_ptr(target_name) }
        .to_str()
        .map_err(|e| format!("Invalid UTF-8 in target_name: {e}"))?
        .trim();

    let mut module = parse_mlir(src).map_err(|e| e.to_string())?;
    if !spec.is_empty() {
        let mut pm = build_pass_manager(spec)?;
        pm.run(&mut module).map_err(|e| e.to_string())?;
    }

    let cg_reg = BackendRegistry::with_builtin_backends();
    let backend = cg_reg
        .get(target_str)
        .ok_or_else(|| format!("Unknown codegen target `{target_str}`"))?;
    let cfg = TargetConfig::default();
    let code = backend
        .emit_module(&module, &cfg)
        .map_err(|e| e.to_string())?;
    unsafe { write_c_string(out_code, &code) };
    Ok(())
}

fn build_pass_manager(spec: &str) -> Result<PassManager, String> {
    let reg = PassRegistry::with_builtin_passes();
    if spec.is_empty() {
        return Ok(PassManager::new());
    }
    PassManager::from_pipeline_str(&reg, spec).map_err(|e| e.to_string())
}

fn has_aliasing_out_ptrs(ptrs: &[*mut *mut c_char]) -> bool {
    for (i, &p) in ptrs.iter().enumerate() {
        if !p.is_null() && ptrs[i + 1..].contains(&p) {
            return true;
        }
    }
    false
}

unsafe fn init_out_ptr(dst: *mut *mut c_char) {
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
                &mut out_mlir,
                &mut out_tel,
                &mut out_err,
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
                &mut out_code,
                &mut err_c,
            )
        };
        assert_eq!(rc2, 0);
        assert!(!out_code.is_null());
        assert!(err_c.is_null());
        let c_txt = unsafe { CStr::from_ptr(out_code) }
            .to_str()
            .expect("c utf8");
        assert!(c_txt.contains("void f("));
        unsafe { castforge_free_string(out_code) };
    }

    #[test]
    fn test_ffi_null_aliasing_and_invalid_utf8_guards() {
        let mlir = CString::new("module @m {}").expect("m cstr");
        let preset = CString::new("O1").expect("o1 cstr");
        let mut slot: *mut c_char = std::ptr::null_mut();
        let mut err_out: *mut c_char = std::ptr::null_mut();

        // 1. Null input pointer returns error
        let rc_null = unsafe {
            castforge_optimize_mlir(
                std::ptr::null(),
                preset.as_ptr(),
                &mut slot,
                &mut err_out,
                &mut err_out,
            )
        };
        assert_ne!(rc_null, 0);
        assert!(!err_out.is_null());
        unsafe { castforge_free_string(err_out) };

        // 2. Aliasing out pointers rejected cleanly
        let mut err_alias: *mut c_char = std::ptr::null_mut();
        let err_ptr: *mut *mut c_char = &mut err_alias;
        let rc_alias = unsafe {
            castforge_optimize_mlir(mlir.as_ptr(), preset.as_ptr(), err_ptr, &mut slot, err_ptr)
        };
        assert_ne!(rc_alias, 0);
        assert!(!err_alias.is_null());
        unsafe { castforge_free_string(err_alias) };

        // 3. Invalid UTF-8 rejected with clean error message
        let bad_utf8: [u8; 3] = [0xff, 0xfe, 0x00];
        let mut out_code: *mut c_char = std::ptr::null_mut();
        let mut err_utf8: *mut c_char = std::ptr::null_mut();
        let target = CString::new("rust").expect("target");
        let rc_utf8 = unsafe {
            castforge_compile_mlir(
                bad_utf8.as_ptr().cast::<c_char>(),
                preset.as_ptr(),
                target.as_ptr(),
                &mut out_code,
                &mut err_utf8,
            )
        };
        assert_ne!(rc_utf8, 0);
        assert!(out_code.is_null());
        assert!(!err_utf8.is_null());
        unsafe { castforge_free_string(err_utf8) };
    }
}
