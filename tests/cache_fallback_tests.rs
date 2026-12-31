//! Integration tests for best-effort implicit default cache fallback, strict explicit cache
//! errors, per-session `no_cache` config handling, and invalid `CASTFORGE_CACHE_MAX_BYTES`
//! warnings.

#[cfg(unix)]
use castforge::codegen::{
    CodegenTarget, JitBenchmarkOptions, NativeCompileOptions, TargetConfig, compile_jit_benchmark,
    compile_native_artifact_detailed, execute_compiled_jit_benchmark,
};
use castforge::ffi::{
    CastForgeDType, CastForgeSession, CastForgeTensor, castforge_free_string,
    castforge_free_tensors, castforge_session_create, castforge_session_destroy,
    castforge_session_run,
};
#[cfg(unix)]
use castforge::ir::parse_mlir;
use std::ffi::{CStr, CString, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

const ADD_STATIC_MLIR: &str = r#"
module {
  func.func @add_vec(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;

const ADD_DYNAMIC_MLIR: &str = r#"
module {
  func.func @add_dyn(%a: tensor<?xf32>, %b: tensor<?xf32>) -> tensor<?xf32> {
    %c = stablehlo.add %a, %b : tensor<?xf32>
    func.return %c : tensor<?xf32>
  }
}
"#;

static ENV_LOCK: Mutex<()> = Mutex::new(());
static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "castforge_cache_fb_{prefix}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)
            .expect("create test temp dir");
    }
    #[cfg(not(unix))]
    fs::create_dir_all(&dir).expect("create test temp dir");
    dir
}

struct DirCleanup(PathBuf);

impl Drop for DirCleanup {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o700));
            if let Ok(entries) = fs::read_dir(&self.0) {
                for entry in entries.flatten() {
                    let _ = fs::set_permissions(entry.path(), fs::Permissions::from_mode(0o700));
                }
            }
        }
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct EnvGuard {
    saved: Vec<(&'static str, Option<OsString>)>,
}

impl EnvGuard {
    fn new(keys: &[&'static str]) -> Self {
        let saved = keys.iter().map(|&k| (k, std::env::var_os(k))).collect();
        Self { saved }
    }

    fn set(key: &str, val: &Path) {
        // SAFETY: Serialized by `ENV_LOCK` within this isolated integration test binary.
        unsafe { std::env::set_var(key, val) };
    }

    fn remove(key: &str) {
        // SAFETY: Serialized by `ENV_LOCK` within this isolated integration test binary.
        unsafe { std::env::remove_var(key) };
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, prev) in &self.saved {
            match prev {
                Some(v) => {
                    // SAFETY: Serialized by `ENV_LOCK` within this isolated test binary.
                    unsafe { std::env::set_var(k, v) };
                }
                None => {
                    // SAFETY: Serialized by `ENV_LOCK` within this isolated test binary.
                    unsafe { std::env::remove_var(k) };
                }
            }
        }
    }
}

fn take_c_err(ptr: *mut std::ffi::c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let msg = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    unsafe { castforge_free_string(ptr) };
    msg
}

fn create_and_run_add_session(
    mlir: &str,
    config_json: &str,
    input_len: usize,
) -> Result<Vec<f32>, String> {
    let c_mlir = CString::new(mlir).expect("mlir cstring");
    let c_cfg = CString::new(config_json).expect("cfg cstring");
    let mut sess: *mut CastForgeSession = std::ptr::null_mut();
    let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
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
        return Err(take_c_err(err_ptr));
    }
    assert!(!sess.is_null());

    let a: Vec<f32> = (1..=input_len).map(|i| i as f32).collect();
    let b: Vec<f32> = (1..=input_len).map(|i| (i * 10) as f32).collect();
    let mut a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut shape = [input_len as i64];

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

    let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
    let mut out_len: usize = 0;
    let mut run_err: *mut std::ffi::c_char = std::ptr::null_mut();
    let run_rc = unsafe {
        castforge_session_run(
            sess,
            inputs.as_ptr(),
            inputs.len(),
            &raw mut out_ptr,
            &raw mut out_len,
            &raw mut run_err,
        )
    };
    unsafe { castforge_session_destroy(sess) };
    if run_rc != 0 {
        return Err(take_c_err(run_err));
    }
    assert_eq!(out_len, 1);
    let out_slice = unsafe { std::slice::from_raw_parts(out_ptr, out_len) };
    let raw = unsafe { std::slice::from_raw_parts(out_slice[0].data, out_slice[0].byte_len) };
    let floats: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_ne_bytes(c))
        .collect();
    unsafe { castforge_free_tensors(out_ptr, out_len) };
    Ok(floats)
}

#[cfg(unix)]
#[test]
fn test_implicit_default_cache_fallback_and_strict_explicit_errors() {
    use std::os::unix::fs::PermissionsExt;

    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::new(&[
        "CASTFORGE_CACHE_DIR",
        "CASTFORGE_NO_CACHE",
        "XDG_CACHE_HOME",
    ]);
    EnvGuard::remove("CASTFORGE_CACHE_DIR");
    EnvGuard::remove("CASTFORGE_NO_CACHE");

    let base = fresh_temp_dir("implicit_vs_explicit");
    let _cleanup = DirCleanup(base.clone());

    // 1. Group-writable (0775) implicit default cache ($XDG_CACHE_HOME/castforge).
    let xdg_775 = base.join("xdg_775");
    let implicit_775 = xdg_775.join("castforge");
    fs::create_dir_all(&implicit_775).expect("create xdg_775/castforge");
    fs::set_permissions(&implicit_775, fs::Permissions::from_mode(0o775))
        .expect("chmod 0775 implicit");
    EnvGuard::set("XDG_CACHE_HOME", &xdg_775);

    let module = parse_mlir(ADD_STATIC_MLIR).expect("parse mlir");
    let cfg = TargetConfig::default();

    // compile_native_artifact_detailed succeeds by falling back to uncached compilation.
    let native_out =
        compile_native_artifact_detailed(&module, &cfg, &NativeCompileOptions::default())
            .expect("implicit 0775 cache should fall back for compile_native_artifact_detailed");
    assert!(!native_out.bytes.is_empty());

    // Compiled CastForgeSession succeeds by falling back to uncached compilation.
    let sess_out =
        create_and_run_add_session(ADD_STATIC_MLIR, r#"{"execution_mode":"compiled"}"#, 4)
            .expect("implicit 0775 cache should fall back for compiled session");
    assert_eq!(sess_out, vec![11.0, 22.0, 33.0, 44.0]);

    // compile_jit_benchmark succeeds by falling back to uncached compilation.
    let jit_bin = compile_jit_benchmark(
        &module,
        CodegenTarget::C,
        &cfg,
        &JitBenchmarkOptions::default(),
    )
    .expect("implicit 0775 cache should fall back for compile_jit_benchmark");
    let jit_res = execute_compiled_jit_benchmark(&module, jit_bin).expect("execute jit benchmark");
    assert!(jit_res.avg_latency_ns > 0.0);

    // 2. Read-only (0500) parent XDG_CACHE_HOME so `ensure_root_dir` fails on `put_atomic`.
    let xdg_ro = base.join("xdg_ro");
    fs::create_dir_all(&xdg_ro).expect("create xdg_ro");
    fs::set_permissions(&xdg_ro, fs::Permissions::from_mode(0o500)).expect("chmod 0500 xdg_ro");
    EnvGuard::set("XDG_CACHE_HOME", &xdg_ro);

    let native_ro =
        compile_native_artifact_detailed(&module, &cfg, &NativeCompileOptions::default())
            .expect("read-only implicit cache should fall back for compile_native_artifact");
    assert!(!native_ro.bytes.is_empty());

    let sess_ro =
        create_and_run_add_session(ADD_STATIC_MLIR, r#"{"execution_mode":"compiled"}"#, 4)
            .expect("read-only implicit cache should fall back for compiled session");
    assert_eq!(sess_ro, vec![11.0, 22.0, 33.0, 44.0]);

    let jit_ro = compile_jit_benchmark(
        &module,
        CodegenTarget::C,
        &cfg,
        &JitBenchmarkOptions::default(),
    )
    .expect("read-only implicit cache should fall back for compile_jit_benchmark");
    let jit_ro_res =
        execute_compiled_jit_benchmark(&module, jit_ro).expect("execute ro jit benchmark");
    assert!(jit_ro_res.avg_latency_ns > 0.0);

    // 3. Explicit cache_dir with mode 0775 must fail strictly on all three entry points.
    let explicit_opts = NativeCompileOptions {
        cache_dir: Some(implicit_775.clone()),
        ..NativeCompileOptions::default()
    };
    assert!(
        compile_native_artifact_detailed(&module, &cfg, &explicit_opts).is_err(),
        "explicit 0775 cache_dir must fail strictly for compile_native_artifact_detailed"
    );

    let explicit_cfg = serde_json::json!({
        "execution_mode": "compiled",
        "cache_dir": implicit_775.to_string_lossy(),
    })
    .to_string();
    assert!(
        create_and_run_add_session(ADD_STATIC_MLIR, &explicit_cfg, 4).is_err(),
        "explicit 0775 cache_dir must fail strictly for compiled session"
    );

    let explicit_jit_opts = JitBenchmarkOptions {
        cache_dir: Some(implicit_775.clone()),
        ..JitBenchmarkOptions::default()
    };
    assert!(
        compile_jit_benchmark(&module, CodegenTarget::C, &cfg, &explicit_jit_opts).is_err(),
        "explicit 0775 cache_dir must fail strictly for compile_jit_benchmark"
    );

    // 4. Explicit CASTFORGE_CACHE_DIR with mode 0775 must also fail strictly.
    EnvGuard::set("CASTFORGE_CACHE_DIR", &implicit_775);
    assert!(
        compile_native_artifact_detailed(&module, &cfg, &NativeCompileOptions::default()).is_err(),
        "CASTFORGE_CACHE_DIR=0775 must fail strictly for compile_native_artifact_detailed"
    );
    assert!(
        create_and_run_add_session(ADD_STATIC_MLIR, r#"{"execution_mode":"compiled"}"#, 4).is_err(),
        "CASTFORGE_CACHE_DIR=0775 must fail strictly for compiled session"
    );
    assert!(
        compile_jit_benchmark(
            &module,
            CodegenTarget::C,
            &cfg,
            &JitBenchmarkOptions::default()
        )
        .is_err(),
        "CASTFORGE_CACHE_DIR=0775 must fail strictly for compile_jit_benchmark"
    );
}

#[test]
fn test_session_no_cache_option_and_validation() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env = EnvGuard::new(&[
        "CASTFORGE_CACHE_DIR",
        "CASTFORGE_NO_CACHE",
        "XDG_CACHE_HOME",
    ]);
    EnvGuard::remove("CASTFORGE_NO_CACHE");

    let base = fresh_temp_dir("session_no_cache");
    let _cleanup = DirCleanup(base.clone());
    let env_cache = base.join("env_cache");
    EnvGuard::set("CASTFORGE_CACHE_DIR", &env_cache);

    // 1. Static compiled session with `no_cache: true` skips CASTFORGE_CACHE_DIR completely.
    let static_out = create_and_run_add_session(
        ADD_STATIC_MLIR,
        r#"{"execution_mode":"compiled","no_cache":true}"#,
        4,
    )
    .expect("static compiled session with no_cache=true should succeed");
    assert_eq!(static_out, vec![11.0, 22.0, 33.0, 44.0]);
    assert!(
        !env_cache.exists(),
        "no_cache=true static session must not create or write CASTFORGE_CACHE_DIR"
    );

    // 2. Dynamic-shape compiled session (`ShapeJitState`) with `no_cache: true` skips disk cache.
    let dyn_out = create_and_run_add_session(
        ADD_DYNAMIC_MLIR,
        r#"{"execution_mode":"compiled","no_cache":true}"#,
        6,
    )
    .expect("dynamic compiled session with no_cache=true should succeed");
    assert_eq!(dyn_out, vec![11.0, 22.0, 33.0, 44.0, 55.0, 66.0]);
    assert!(
        !env_cache.exists(),
        "no_cache=true dynamic session must not create or write CASTFORGE_CACHE_DIR"
    );

    // 3. `no_cache: true` with empty `cache_dir` is accepted.
    let empty_dir_out = create_and_run_add_session(
        ADD_STATIC_MLIR,
        r#"{"execution_mode":"compiled","no_cache":true,"cache_dir":""}"#,
        4,
    )
    .expect("no_cache=true with empty cache_dir should succeed");
    assert_eq!(empty_dir_out, vec![11.0, 22.0, 33.0, 44.0]);

    // 4. `no_cache: true` with non-empty `cache_dir` is rejected with a clear error.
    let conflict_err = create_and_run_add_session(
        ADD_STATIC_MLIR,
        r#"{"execution_mode":"compiled","no_cache":true,"cache_dir":"/tmp/some_cache"}"#,
        4,
    )
    .expect_err("no_cache=true + non-empty cache_dir must fail");
    assert!(
        conflict_err.contains("no_cache") && conflict_err.contains("cache_dir"),
        "unexpected conflict error: {conflict_err}"
    );

    // 5. Non-boolean `no_cache` is rejected.
    let type_err = create_and_run_add_session(
        ADD_STATIC_MLIR,
        r#"{"execution_mode":"compiled","no_cache":"true"}"#,
        4,
    )
    .expect_err("non-boolean no_cache must fail");
    assert!(
        type_err.contains("no_cache") && type_err.contains("boolean"),
        "unexpected type error: {type_err}"
    );
}

#[cfg(all(unix, feature = "cli"))]
#[test]
fn test_cli_implicit_cache_fallback_and_invalid_max_bytes_stderr_warnings() {
    use std::os::unix::fs::PermissionsExt;
    use std::process::Command;

    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let base = fresh_temp_dir("cli_warnings");
    let _cleanup = DirCleanup(base.clone());

    let mlir_path = base.join("add.mlir");
    fs::write(&mlir_path, ADD_STATIC_MLIR).expect("write mlir");
    let out_lib = base.join("out.so");

    let xdg_775 = base.join("xdg_775");
    let implicit_775 = xdg_775.join("castforge");
    fs::create_dir_all(&implicit_775).expect("create xdg_775/castforge");
    fs::set_permissions(&implicit_775, fs::Permissions::from_mode(0o775))
        .expect("chmod 0775 implicit");

    let bin = env!("CARGO_BIN_EXE_castforge");
    let output = Command::new(bin)
        .args([
            "codegen",
            "-t",
            "lib",
            "-o",
            &out_lib.to_string_lossy(),
            &mlir_path.to_string_lossy(),
        ])
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .env("XDG_CACHE_HOME", &xdg_775)
        .output()
        .expect("run castforge codegen -t lib");
    assert!(
        output.status.success(),
        "codegen -t lib should succeed on implicit 0775 cache; stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("chmod 700")
            && stderr.contains("CASTFORGE_CACHE_DIR")
            && stderr.contains("CASTFORGE_NO_CACHE=1"),
        "expected remediation hints in stderr, got: {stderr}"
    );
    assert_eq!(
        stderr.matches("continuing without disk caching").count(),
        1,
        "fallback warning must be emitted once, got: {stderr}"
    );

    // Invalid CASTFORGE_CACHE_MAX_BYTES emits a clear warning to stderr and still succeeds.
    let valid_cache = base.join("valid_cache");
    let max_bytes_out = Command::new(bin)
        .args([
            "codegen",
            "-t",
            "lib",
            "--cache-dir",
            &valid_cache.to_string_lossy(),
            "-o",
            &out_lib.to_string_lossy(),
            &mlir_path.to_string_lossy(),
        ])
        .env_remove("CASTFORGE_NO_CACHE")
        .env("CASTFORGE_CACHE_MAX_BYTES", "not-a-valid-size")
        .output()
        .expect("run castforge with invalid CASTFORGE_CACHE_MAX_BYTES");
    assert!(
        max_bytes_out.status.success(),
        "codegen should succeed with invalid CASTFORGE_CACHE_MAX_BYTES; stderr: {}",
        String::from_utf8_lossy(&max_bytes_out.stderr)
    );
    let max_stderr = String::from_utf8_lossy(&max_bytes_out.stderr);
    assert!(
        max_stderr.contains("CASTFORGE_CACHE_MAX_BYTES") && max_stderr.contains("not-a-valid-size"),
        "expected CASTFORGE_CACHE_MAX_BYTES warning in stderr, got: {max_stderr}"
    );
}
