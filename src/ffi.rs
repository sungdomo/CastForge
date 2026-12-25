//! C Foreign Function Interface (`extern "C"` ABI) for embedding CastForge in C, C++, Python,
//! Go, or other host runtimes (`src/ffi.rs`).

use crate::codegen::{BackendRegistry, GemmLoopOrder, SimdIsa, TargetConfig};
use crate::ir::{parse_mlir, print_mlir};
use crate::passes::{PassManager, PassRegistry, pass_catalog};
use serde::{Deserialize, Serialize};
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
        compile_mlir_inner(
            input_mlir,
            pipeline_spec,
            target_name,
            std::ptr::null(),
            out_code,
        )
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
/// source code for `target_name` using an optional UTF-8 JSON `config_json` object.
///
/// Supports an optional `arch` profile (resolved via [`TargetConfig::for_arch`]) plus explicit
/// [`TargetConfig`] field overrides. Unknown JSON keys are rejected with a descriptive error.
///
/// Returns `0` on success or a non-zero status code on failure (populating `*out_error` when
/// non-null).
///
/// # Safety
///
/// - `input_mlir`, `pipeline_spec`, and `target_name` must be valid NUL-terminated C strings.
/// - `config_json` may be null or a valid NUL-terminated UTF-8 JSON C string.
/// - `out_code` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_compile_mlir_with_config(
    input_mlir: *const c_char,
    pipeline_spec: *const c_char,
    target_name: *const c_char,
    config_json: *const c_char,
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
                "Aliasing output pointers in castforge_compile_mlir_with_config",
            )
        };
        return 1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
        compile_mlir_inner(
            input_mlir,
            pipeline_spec,
            target_name,
            config_json,
            out_code,
        )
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

/// Writes a JSON array of all registered codegen targets (`name`, `file_extension`, `description`)
/// to `*out_json`.
///
/// Returns `0` on success or a non-zero status code on failure (populating `*out_error` when
/// non-null).
///
/// # Safety
///
/// - `out_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_list_targets(
    out_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_json);
        init_out_ptr(out_error);
    }
    if has_aliasing_out_ptrs(&[out_json, out_error]) {
        unsafe {
            write_c_string(
                out_error,
                "Aliasing output pointers in castforge_list_targets",
            )
        };
        return 1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| unsafe { list_targets_inner(out_json) }));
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

/// Writes a JSON array of all registered optimization passes from the pass catalog to `*out_json`.
///
/// Returns `0` on success or a non-zero status code on failure (populating `*out_error` when
/// non-null).
///
/// # Safety
///
/// - `out_json` must be a valid non-null pointer to `*mut c_char`.
/// - `out_error` may be null or a valid pointer to `*mut c_char`.
/// - Non-null output pointers must not alias one another.
pub unsafe extern "C" fn castforge_list_passes(
    out_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    unsafe {
        init_out_ptr(out_json);
        init_out_ptr(out_error);
    }
    if has_aliasing_out_ptrs(&[out_json, out_error]) {
        unsafe {
            write_c_string(
                out_error,
                "Aliasing output pointers in castforge_list_passes",
            )
        };
        return 1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| unsafe { list_passes_inner(out_json) }));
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

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FfiTargetConfigPatch {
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
    l2_tile_size: Option<usize>,
    prefetch_distance: Option<usize>,
    split_k: Option<usize>,
    loop_skew: Option<bool>,
    double_buffer: Option<bool>,
    simd_isa: Option<String>,
}

#[derive(Debug, Serialize)]
struct FfiTargetInfo {
    name: &'static str,
    file_extension: &'static str,
    description: &'static str,
}

fn parse_simd_isa_strict(raw: &str) -> Result<SimdIsa, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "scalar" => Ok(SimdIsa::Scalar),
        "avx2" | "fma" | "x86_64" => Ok(SimdIsa::Avx2),
        "avx512" | "avx-512" | "avx512f" => Ok(SimdIsa::Avx512),
        "neon" | "aarch64" | "arm64" => Ok(SimdIsa::Neon),
        "sve" | "sve2" | "armv9" => Ok(SimdIsa::Sve),
        "rvv" | "riscv" | "riscv64" => Ok(SimdIsa::Rvv),
        "wasm" | "wasm32" | "simd128" | "wasm-simd128" | "wasm_simd128" | "wasmsimd128" => {
            Ok(SimdIsa::WasmSimd128)
        }
        other => Err(format!(
            "Invalid simd_isa `{other}`. Expected one of: \
             scalar, avx2, avx512, neon, sve, rvv, wasm_simd128"
        )),
    }
}

fn parse_loop_order_strict(raw: &str) -> Result<GemmLoopOrder, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mnk" => Ok(GemmLoopOrder::Mnk),
        "mkn" | "ikj" => Ok(GemmLoopOrder::Mkn),
        "nkm" | "jki" => Ok(GemmLoopOrder::Nkm),
        other => Err(format!(
            "Invalid loop_order `{other}`. Expected one of: mnk, mkn, nkm"
        )),
    }
}

fn parse_target_config_json(raw: &str) -> Result<TargetConfig, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(TargetConfig::default());
    }
    let patch: FfiTargetConfigPatch =
        serde_json::from_str(trimmed).map_err(|e| format!("Invalid config_json: {e}"))?;

    let mut cfg = match patch.arch.as_deref().map(str::trim) {
        Some(arch) if !arch.is_empty() => TargetConfig::for_arch(arch),
        _ => TargetConfig::default(),
    };

    if let Some(isa_str) = patch.simd_isa.as_deref() {
        let isa = parse_simd_isa_strict(isa_str)?;
        cfg = cfg.with_simd_isa(isa);
    }
    if let Some(order_str) = patch.loop_order.as_deref() {
        let order = parse_loop_order_strict(order_str)?;
        cfg = cfg.with_loop_order(order);
    }
    if let Some(v) = patch.tile_m {
        cfg.tile_m = v;
    }
    if let Some(v) = patch.tile_n {
        cfg.tile_n = v;
    }
    if let Some(v) = patch.tile_k {
        cfg.tile_k = v;
    }
    if let Some(v) = patch.simd_width {
        cfg.simd_width = v;
    }
    if let Some(v) = patch.wgsl_workgroup_size {
        cfg.wgsl_workgroup_size = v.max(1);
    }
    if let Some(v) = patch.unroll_factor {
        cfg = cfg.with_unroll(v);
    }
    if let Some(v) = patch.vectorize {
        cfg = cfg.with_vectorize(v);
    }
    if let Some(v) = patch.reg_tile_m {
        cfg.reg_tile_m = v;
    }
    if let Some(v) = patch.reg_tile_n {
        cfg.reg_tile_n = v;
    }
    if let Some(v) = patch.collapse_loops {
        cfg = cfg.with_collapse_loops(v);
    }
    if let Some(v) = patch.parallel {
        cfg = cfg.with_parallel(v);
    }
    if let Some(v) = patch.l2_tile_size {
        cfg = cfg.with_l2_tile_size(v);
    }
    if let Some(v) = patch.prefetch_distance {
        cfg = cfg.with_prefetch(v);
    }
    if let Some(v) = patch.split_k {
        cfg = cfg.with_split_k(v);
    }
    if let Some(v) = patch.loop_skew {
        cfg = cfg.with_loop_skew(v);
    }
    if let Some(v) = patch.double_buffer {
        cfg = cfg.with_double_buffer(v);
    }
    Ok(cfg)
}

unsafe fn list_targets_inner(out_json: *mut *mut c_char) -> Result<(), String> {
    if out_json.is_null() {
        return Err("Null pointer passed to castforge_list_targets".to_string());
    }
    let reg = BackendRegistry::with_builtin_backends();
    let targets: Vec<FfiTargetInfo> = reg
        .list()
        .map(|(name, file_extension, description)| FfiTargetInfo {
            name,
            file_extension,
            description,
        })
        .collect();
    let json = serde_json::to_string(&targets).map_err(|e| e.to_string())?;
    unsafe { write_c_string(out_json, &json) };
    Ok(())
}

unsafe fn list_passes_inner(out_json: *mut *mut c_char) -> Result<(), String> {
    if out_json.is_null() {
        return Err("Null pointer passed to castforge_list_passes".to_string());
    }
    let json = serde_json::to_string(&pass_catalog().pass).map_err(|e| e.to_string())?;
    unsafe { write_c_string(out_json, &json) };
    Ok(())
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
    config_json: *const c_char,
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
    let cfg = if config_json.is_null() {
        TargetConfig::default()
    } else {
        let cfg_str = unsafe { CStr::from_ptr(config_json) }
            .to_str()
            .map_err(|e| format!("Invalid UTF-8 in config_json: {e}"))?;
        parse_target_config_json(cfg_str)?
    };

    let mut module = parse_mlir(src).map_err(|e| e.to_string())?;
    if !spec.is_empty() {
        let mut pm = build_pass_manager(spec)?;
        pm.run(&mut module).map_err(|e| e.to_string())?;
    }

    let cg_reg = BackendRegistry::with_builtin_backends();
    let code = cg_reg
        .generate(target_str, &module, &cfg)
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

    #[test]
    fn test_ffi_unknown_target_lists_available_targets() {
        let mlir = CString::new(
            "module @m {\n  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {\n\
             \x20\x20\x20\x20func.return %x : tensor<4xf32>\n  }\n}\n",
        )
        .expect("mlir cstr");
        let preset = CString::new("").expect("preset");
        let bad_target = CString::new("bogus").expect("bad target");
        let mut out_code: *mut c_char = std::ptr::null_mut();
        let mut out_err: *mut c_char = std::ptr::null_mut();

        let rc = unsafe {
            castforge_compile_mlir(
                mlir.as_ptr(),
                preset.as_ptr(),
                bad_target.as_ptr(),
                &mut out_code,
                &mut out_err,
            )
        };
        assert_eq!(rc, 1);
        assert!(out_code.is_null());
        assert!(!out_err.is_null());
        let err_msg = unsafe { CStr::from_ptr(out_err) }
            .to_str()
            .expect("err utf8")
            .to_string();
        unsafe { castforge_free_string(out_err) };
        assert!(
            err_msg.contains("rust, c, wgsl, cuda, msl, hip, opencl"),
            "unexpected error: {err_msg}"
        );
    }

    #[test]
    fn test_ffi_compile_with_config_arch_and_overrides() {
        let mlir = CString::new(
            "module @m {\n  func.func @gemm(%a: tensor<32x32xf32>, %b: tensor<32x32xf32>) \
             -> tensor<32x32xf32> {\n    %c = stablehlo.dot_general %a, %b, \
             contracting_dims = [1] x [0] : \
             (tensor<32x32xf32>, tensor<32x32xf32>) -> tensor<32x32xf32>\n    \
             func.return %c : tensor<32x32xf32>\n  }\n}\n",
        )
        .expect("mlir cstr");
        let preset = CString::new("").expect("preset");
        let target = CString::new("rust").expect("target");
        let avx2_cfg = CString::new(r#"{"arch":"x86_64-avx2"}"#).expect("cfg");

        let mut default_code: *mut c_char = std::ptr::null_mut();
        let mut default_err: *mut c_char = std::ptr::null_mut();
        let rc_def = unsafe {
            castforge_compile_mlir(
                mlir.as_ptr(),
                preset.as_ptr(),
                target.as_ptr(),
                &mut default_code,
                &mut default_err,
            )
        };
        assert_eq!(rc_def, 0);
        assert!(default_err.is_null());
        let def_str = unsafe { CStr::from_ptr(default_code) }
            .to_str()
            .expect("def utf8")
            .to_string();
        unsafe { castforge_free_string(default_code) };

        let mut avx2_code: *mut c_char = std::ptr::null_mut();
        let mut avx2_err: *mut c_char = std::ptr::null_mut();
        let rc_avx = unsafe {
            castforge_compile_mlir_with_config(
                mlir.as_ptr(),
                preset.as_ptr(),
                target.as_ptr(),
                avx2_cfg.as_ptr(),
                &mut avx2_code,
                &mut avx2_err,
            )
        };
        assert_eq!(rc_avx, 0);
        assert!(avx2_err.is_null());
        let avx_str = unsafe { CStr::from_ptr(avx2_code) }
            .to_str()
            .expect("avx utf8")
            .to_string();
        unsafe { castforge_free_string(avx2_code) };
        assert_ne!(def_str, avx_str);

        let parsed = parse_target_config_json(
            r#"{
                "arch": "x86_64-avx2",
                "tile_m": 8,
                "tile_n": 16,
                "tile_k": 32,
                "simd_isa": "neon",
                "unroll_factor": 2,
                "vectorize": false,
                "parallel": false,
                "wgsl_workgroup_size": 128,
                "loop_order": "nkm",
                "reg_tile_m": 4,
                "reg_tile_n": 4
            }"#,
        )
        .expect("valid config json");
        assert_eq!(parsed.tile_m, 8);
        assert_eq!(parsed.tile_n, 16);
        assert_eq!(parsed.tile_k, 32);
        assert_eq!(parsed.simd_isa, SimdIsa::Neon);
        assert_eq!(parsed.unroll_factor, 2);
        assert!(!parsed.vectorize);
        assert!(!parsed.parallel);
        assert_eq!(parsed.wgsl_workgroup_size, 128);
        assert_eq!(parsed.loop_order, GemmLoopOrder::Nkm);
        assert_eq!(parsed.reg_tile_m, 4);
        assert_eq!(parsed.reg_tile_n, 4);
    }

    #[test]
    fn test_ffi_compile_with_config_rejects_unknown_keys_and_invalid_values() {
        let err_unknown = parse_target_config_json(r#"{"tile_m": 16, "tiel_n": 16}"#)
            .expect_err("unknown key must fail");
        assert!(err_unknown.contains("unknown field"));

        let err_isa = parse_target_config_json(r#"{"simd_isa": "avx999"}"#)
            .expect_err("invalid simd_isa must fail");
        assert!(err_isa.contains("Invalid simd_isa"));

        let err_order = parse_target_config_json(r#"{"loop_order": "xyz"}"#)
            .expect_err("invalid loop_order must fail");
        assert!(err_order.contains("Invalid loop_order"));

        let mlir = CString::new("module @m {}").expect("m");
        let preset = CString::new("").expect("p");
        let target = CString::new("rust").expect("t");
        let bad_cfg = CString::new(r#"{"unknown_key": 1}"#).expect("cfg");
        let mut out_code: *mut c_char = std::ptr::null_mut();
        let mut out_err: *mut c_char = std::ptr::null_mut();

        let rc = unsafe {
            castforge_compile_mlir_with_config(
                mlir.as_ptr(),
                preset.as_ptr(),
                target.as_ptr(),
                bad_cfg.as_ptr(),
                &mut out_code,
                &mut out_err,
            )
        };
        assert_eq!(rc, 1);
        assert!(out_code.is_null());
        assert!(!out_err.is_null());
        unsafe { castforge_free_string(out_err) };

        // Aliasing check on castforge_compile_mlir_with_config
        let mut alias: *mut c_char = std::ptr::null_mut();
        let alias_ptr: *mut *mut c_char = &mut alias;
        let rc_alias = unsafe {
            castforge_compile_mlir_with_config(
                mlir.as_ptr(),
                preset.as_ptr(),
                target.as_ptr(),
                std::ptr::null(),
                alias_ptr,
                alias_ptr,
            )
        };
        assert_eq!(rc_alias, 1);
        assert!(!alias.is_null());
        unsafe { castforge_free_string(alias) };
    }

    #[test]
    fn test_ffi_list_targets_and_passes() {
        let mut out_targets: *mut c_char = std::ptr::null_mut();
        let mut out_err: *mut c_char = std::ptr::null_mut();
        let rc_t = unsafe { castforge_list_targets(&mut out_targets, &mut out_err) };
        assert_eq!(rc_t, 0);
        assert!(!out_targets.is_null());
        assert!(out_err.is_null());
        let targets_json = unsafe { CStr::from_ptr(out_targets) }
            .to_str()
            .expect("targets utf8")
            .to_string();
        unsafe { castforge_free_string(out_targets) };

        let parsed_targets: Vec<serde_json::Value> =
            serde_json::from_str(&targets_json).expect("targets json array");
        let names: Vec<&str> = parsed_targets
            .iter()
            .filter_map(|v| v.get("name").and_then(serde_json::Value::as_str))
            .collect();
        assert_eq!(
            names,
            vec!["rust", "c", "wgsl", "cuda", "msl", "hip", "opencl"]
        );

        let mut out_passes: *mut c_char = std::ptr::null_mut();
        let mut out_err2: *mut c_char = std::ptr::null_mut();
        let rc_p = unsafe { castforge_list_passes(&mut out_passes, &mut out_err2) };
        assert_eq!(rc_p, 0);
        assert!(!out_passes.is_null());
        assert!(out_err2.is_null());
        let passes_json = unsafe { CStr::from_ptr(out_passes) }
            .to_str()
            .expect("passes utf8")
            .to_string();
        unsafe { castforge_free_string(out_passes) };

        let parsed_passes: Vec<serde_json::Value> =
            serde_json::from_str(&passes_json).expect("passes json array");
        assert_eq!(parsed_passes.len(), pass_catalog().pass.len());

        // Null and aliasing guards
        let mut err_null: *mut c_char = std::ptr::null_mut();
        assert_eq!(
            unsafe { castforge_list_targets(std::ptr::null_mut(), &mut err_null) },
            1
        );
        assert!(!err_null.is_null());
        unsafe { castforge_free_string(err_null) };

        let mut alias: *mut c_char = std::ptr::null_mut();
        let alias_ptr: *mut *mut c_char = &mut alias;
        assert_eq!(unsafe { castforge_list_passes(alias_ptr, alias_ptr) }, 1);
        assert!(!alias.is_null());
        unsafe { castforge_free_string(alias) };
    }
}
