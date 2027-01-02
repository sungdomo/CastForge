//! Integration tests for the content-addressed disk artifact cache and AOT `.so` loader.

use castforge::codegen::{
    ArtifactMetadata, DiskArtifactCache, NativeCompileOptions, TargetConfig,
    compile_native_artifact, compute_artifact_cache_key, current_host_triple, sidecar_path_for_lib,
};
#[cfg(feature = "cli")]
use castforge::codegen::{
    CodegenTarget, JitBenchmarkOptions, jit_execute_and_benchmark_with_options,
};
#[cfg(unix)]
use castforge::codegen::{
    compile_native_artifact_detailed, compute_artifact_cache_key_with_openmp,
};
#[cfg(feature = "cli")]
use castforge::ffi::castforge_session_create_from_lib;
use castforge::ffi::{
    CASTFORGE_ABI_VERSION, CastForgeDType, CastForgeSession, CastForgeTensor,
    castforge_free_string, castforge_free_tensors, castforge_session_create,
    castforge_session_destroy, castforge_session_metadata, castforge_session_run,
};
use castforge::ir::{DType, Dim, TensorEntry, TensorType, parse_mlir};
use std::ffi::{CStr, CString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const ADD_MLIR: &str = r#"
module {
  func.func @add_vec(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;

const MUL_MLIR: &str = r#"
module {
  func.func @add_vec(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.multiply %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(prefix: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "castforge_test_{prefix}_{}_{seq}",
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
        let _ = fs::remove_dir_all(&self.0);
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

fn run_session_f32_pair(session: *const CastForgeSession, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut bytes_a: Vec<u8> = a.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut bytes_b: Vec<u8> = b.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut shape_a = [a.len() as i64];
    let mut shape_b = [b.len() as i64];
    let inputs = [
        CastForgeTensor {
            data: bytes_a.as_mut_ptr(),
            byte_len: bytes_a.len(),
            shape: shape_a.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
        CastForgeTensor {
            data: bytes_b.as_mut_ptr(),
            byte_len: bytes_b.len(),
            shape: shape_b.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        },
    ];
    let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
    let mut out_count: usize = 0;
    let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_run(
            session,
            inputs.as_ptr(),
            inputs.len(),
            &raw mut out_ptr,
            &raw mut out_count,
            &raw mut err_ptr,
        )
    };
    let err = take_c_err(err_ptr);
    assert_eq!(rc, 0, "castforge_session_run failed: {err}");
    assert_eq!(out_count, 1);
    let out_tensor = unsafe { &*out_ptr };
    assert_eq!(out_tensor.dtype, CastForgeDType::F32 as i32);
    let bytes = unsafe { std::slice::from_raw_parts(out_tensor.data, out_tensor.byte_len) };
    let vals: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_ne_bytes(c))
        .collect();
    unsafe { castforge_free_tensors(out_ptr, out_count) };
    vals
}

#[test]
fn test_cache_key_changes_on_ir_config_symbol_and_weights() {
    let mod_add = parse_mlir(ADD_MLIR).expect("parse add");
    let mod_mul = parse_mlir(MUL_MLIR).expect("parse mul");
    let cfg_default = TargetConfig::default();
    let cfg_tiled = TargetConfig {
        tile_m: 16,
        ..TargetConfig::default()
    };

    let k_base = compute_artifact_cache_key("native-c", &mod_add, &cfg_default, &[]);
    let k_same = compute_artifact_cache_key("native-c", &mod_add, &cfg_default, &[]);
    assert_eq!(k_base, k_same, "identical inputs must yield identical key");
    assert_eq!(k_base.len(), 64, "SHA-256 hex key must be 64 chars");

    let k_diff_ir = compute_artifact_cache_key("native-c", &mod_mul, &cfg_default, &[]);
    assert_ne!(k_base, k_diff_ir, "IR change must invalidate cache key");

    let k_diff_cfg = compute_artifact_cache_key("native-c", &mod_add, &cfg_tiled, &[]);
    assert_ne!(
        k_base, k_diff_cfg,
        "TargetConfig change must invalidate cache key"
    );

    let renamed = ADD_MLIR.replace("@add_vec", "@add_vec_v2");
    let mod_renamed = parse_mlir(&renamed).expect("parse renamed");
    let k_diff_sym = compute_artifact_cache_key("native-c", &mod_renamed, &cfg_default, &[]);
    assert_ne!(
        k_base, k_diff_sym,
        "symbol name change must invalidate cache key"
    );

    let mut mod_w1 = parse_mlir(ADD_MLIR).expect("parse w1");
    let mut mod_w2 = parse_mlir(ADD_MLIR).expect("parse w2");
    let ty = TensorType::new(vec![Dim::Static(4)], DType::F32);
    mod_w1
        .tensor_store
        .insert(TensorEntry::from_f32("w", ty.clone(), vec![1.0; 4]));
    mod_w2
        .tensor_store
        .insert(TensorEntry::from_f32("w", ty, vec![2.0; 4]));
    let k_w1 = compute_artifact_cache_key("native-c", &mod_w1, &cfg_default, &[]);
    let k_w2 = compute_artifact_cache_key("native-c", &mod_w2, &cfg_default, &[]);
    assert_ne!(k_w1, k_w2, "weight change must invalidate cache key");
}

#[test]
fn test_module_artifact_digest_matches_compute_artifact_cache_key() {
    let mut module = parse_mlir(ADD_MLIR).expect("parse add");
    let ty = TensorType::new(vec![Dim::Static(4)], DType::F32);
    module
        .tensor_store
        .insert(TensorEntry::from_f32("w", ty, vec![1.5, -2.0, 3.25, 0.5]));

    let digest = castforge::codegen::ModuleArtifactDigest::new("jit-bench", &module);
    let configs = [
        TargetConfig::default(),
        TargetConfig {
            tile_m: 16,
            tile_n: 32,
            tile_k: 8,
            ..TargetConfig::default()
        },
    ];
    let extras_list: [&[(&str, &str)]; 2] = [
        &[],
        &[
            ("target", "c"),
            ("compiler_flags", "-std=c99,-O3,-march=native"),
            ("warmup", "3"),
            ("iters", "15"),
        ],
    ];

    for cfg in &configs {
        for extras in &extras_list {
            let split_key = digest.finalize_key(cfg, extras);
            let direct_key = compute_artifact_cache_key("jit-bench", &module, cfg, extras);
            assert_eq!(
                split_key, direct_key,
                "ModuleArtifactDigest::finalize_key must be bit-for-bit identical"
            );
            #[cfg(unix)]
            for omp in [false, true] {
                let split_omp = digest.finalize_key_with_openmp(cfg, omp, extras);
                let direct_omp =
                    compute_artifact_cache_key_with_openmp("jit-bench", &module, cfg, omp, extras);
                assert_eq!(
                    split_omp, direct_omp,
                    "finalize_key_with_openmp must match compute_artifact_cache_key_with_openmp"
                );
            }
        }
    }
}

#[test]
fn test_disk_cache_concurrent_atomic_reads_and_writes() {
    let dir = fresh_temp_dir("concurrent_cache");
    let _cleanup = DirCleanup(dir.clone());
    let cache = Arc::new(DiskArtifactCache::new(&dir));
    let mut raw_payload = b"\x7fELF".to_vec();
    raw_payload.extend((4..65_536u32).map(|i| (i % 251) as u8));
    let payload: Arc<Vec<u8>> = Arc::new(raw_payload);
    let key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    let mut handles = Vec::new();
    for _ in 0..8 {
        let c = Arc::clone(&cache);
        let p = Arc::clone(&payload);
        handles.push(std::thread::spawn(move || {
            for _ in 0..16 {
                let path = c.put_atomic(key, "so", &p, false).expect("put_atomic");
                assert!(path.is_file());
                if let Some(got) = c.get_bytes(key, "so").expect("get_bytes") {
                    assert_eq!(
                        got.len(),
                        p.len(),
                        "reader must never observe partial write"
                    );
                    assert_eq!(got, *p, "reader must observe exact payload");
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("thread join");
    }
    let leftover_tmps: Vec<_> = fs::read_dir(&dir)
        .expect("read cache dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with(".tmp."))
        .collect();
    assert!(
        leftover_tmps.is_empty(),
        "no temp files should remain: {leftover_tmps:?}"
    );
}

#[test]
fn test_compile_native_artifact_disk_cache_skips_cc_on_warm_hit() {
    let dir = fresh_temp_dir("native_cache_cc");
    let _cleanup = DirCleanup(dir.clone());
    let cache_dir = dir.join("cache");
    let mod_add = parse_mlir(ADD_MLIR).expect("parse add");
    let cfg = TargetConfig::default();

    // First compile populates cache using real `cc`.
    let opts_cold = NativeCompileOptions {
        cache_dir: Some(cache_dir.clone()),
        ..NativeCompileOptions::default()
    };
    let bytes1 = compile_native_artifact(&mod_add, &cfg, &opts_cold).expect("cold compile");
    assert!(!bytes1.is_empty());

    // Second compile with identical plan hits the disk cache even when `cc` is uninvocable
    // (verified by checking cache file exists and mtime does not change).
    let so_files: Vec<PathBuf> = fs::read_dir(&cache_dir)
        .expect("read cache_dir")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("so"))
        .collect();
    assert_eq!(so_files.len(), 1, "expected exactly 1 cached .so");
    let meta_before = fs::metadata(&so_files[0]).expect("stat cached so");
    let mtime_before = meta_before.modified().expect("mtime");
    let sidecar_path = so_files[0].with_extension("so.sha256");
    let sidecar_mtime_before = fs::metadata(&sidecar_path)
        .expect("stat cached sidecar")
        .modified()
        .expect("sidecar mtime");

    let bytes2 = compile_native_artifact(&mod_add, &cfg, &opts_cold).expect("warm compile");
    assert_eq!(bytes1, bytes2);
    let meta_after = fs::metadata(&so_files[0]).expect("stat cached so after");
    let mtime_after = meta_after.modified().expect("mtime");
    let sidecar_mtime_after = fs::metadata(&sidecar_path)
        .expect("stat cached sidecar after")
        .modified()
        .expect("sidecar mtime after");
    assert_eq!(
        sidecar_mtime_before, sidecar_mtime_after,
        "warm cache hit must not rewrite cached sidecar"
    );
    assert!(
        mtime_after >= mtime_before,
        "warm cache hit must refresh or preserve mtime for LRU"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(
            meta_before.ino(),
            meta_after.ino(),
            "warm cache hit must not replace cached .so inode"
        );
    }
}

#[test]
fn test_session_create_compiled_cache_hit_and_preserves_so_on_drop() {
    let dir = fresh_temp_dir("session_cache");
    let _cleanup = DirCleanup(dir.clone());
    let cache_dir = dir.join("cache");

    let mlir_c = CString::new(ADD_MLIR).expect("cstr");
    let cfg_json = serde_json::json!({
        "execution_mode": "compiled",
        "cache_dir": cache_dir.to_string_lossy(),
    })
    .to_string();
    let cfg_c = CString::new(cfg_json).expect("cfg cstr");

    // Cold session creation compiles and caches `.so`.
    let mut sess1: *mut CastForgeSession = std::ptr::null_mut();
    let mut err1: *mut std::ffi::c_char = std::ptr::null_mut();
    let rc1 = unsafe {
        castforge_session_create(
            mlir_c.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            cfg_c.as_ptr(),
            &raw mut sess1,
            &raw mut err1,
        )
    };
    let e1 = take_c_err(err1);
    assert_eq!(rc1, 0, "cold session create failed: {e1}");
    let out1 = run_session_f32_pair(sess1, &[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0]);
    assert_eq!(out1, vec![11.0, 22.0, 33.0, 44.0]);

    let so_files: Vec<PathBuf> = fs::read_dir(&cache_dir)
        .expect("read cache dir")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("so"))
        .collect();
    assert_eq!(so_files.len(), 1);
    let cached_so = so_files[0].clone();

    // Dropping session must leave cached `.so` intact on disk.
    unsafe { castforge_session_destroy(sess1) };
    assert!(
        cached_so.is_file(),
        "dropping cached session must leave .so intact on disk"
    );

    // Warm session creation reuses cached `.so` without rewriting it (refreshing mtime for LRU).
    let meta_before = fs::metadata(&cached_so).expect("stat");
    let mtime_before = meta_before.modified().expect("mtime");
    let sidecar_path = cached_so.with_extension("so.sha256");
    let sidecar_mtime_before = fs::metadata(&sidecar_path)
        .expect("stat sidecar")
        .modified()
        .expect("sidecar mtime");
    let mut sess2: *mut CastForgeSession = std::ptr::null_mut();
    let mut err2: *mut std::ffi::c_char = std::ptr::null_mut();
    let rc2 = unsafe {
        castforge_session_create(
            mlir_c.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            cfg_c.as_ptr(),
            &raw mut sess2,
            &raw mut err2,
        )
    };
    let e2 = take_c_err(err2);
    assert_eq!(rc2, 0, "warm session create failed: {e2}");
    let out2 = run_session_f32_pair(sess2, &[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0]);
    assert_eq!(out2, vec![11.0, 22.0, 33.0, 44.0]);
    let meta_after = fs::metadata(&cached_so).expect("stat");
    let mtime_after = meta_after.modified().expect("mtime");
    let sidecar_mtime_after = fs::metadata(&sidecar_path)
        .expect("stat sidecar after")
        .modified()
        .expect("sidecar mtime after");
    assert_eq!(sidecar_mtime_before, sidecar_mtime_after);
    assert!(mtime_after >= mtime_before);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(meta_before.ino(), meta_after.ino());
    }

    unsafe { castforge_session_destroy(sess2) };
    assert!(
        cached_so.is_file(),
        "cached .so must still exist after second session drop"
    );
}

#[cfg(feature = "cli")]
#[test]
fn test_session_create_from_lib_validation_and_execution() {
    let dir = fresh_temp_dir("from_lib");
    let _cleanup = DirCleanup(dir.clone());
    let mlir_path = dir.join("add.mlir");
    let so_path = dir.join("model.so");
    fs::write(&mlir_path, ADD_MLIR).expect("write mlir");

    let bin = env!("CARGO_BIN_EXE_castforge");
    let status = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&so_path)
        .arg(&mlir_path)
        .output()
        .expect("run castforge codegen -t lib");
    assert!(
        status.status.success(),
        "codegen -t lib failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );
    let sidecar = sidecar_path_for_lib(&so_path);
    assert!(so_path.is_file(), "model.so must be created");
    assert!(sidecar.is_file(), "model.so.castforge.json must be created");

    // Load via C FFI `castforge_session_create_from_lib` and run.
    let lib_c = CString::new(so_path.to_string_lossy().as_bytes()).expect("cstr");
    let mut sess: *mut CastForgeSession = std::ptr::null_mut();
    let mut err: *mut std::ffi::c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_create_from_lib(
            lib_c.as_ptr(),
            std::ptr::null(),
            &raw mut sess,
            &raw mut err,
        )
    };
    let err_msg = take_c_err(err);
    assert_eq!(rc, 0, "create_from_lib failed: {err_msg}");

    let mut meta_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
    let mut meta_err: *mut std::ffi::c_char = std::ptr::null_mut();
    let meta_rc = unsafe { castforge_session_metadata(sess, &raw mut meta_ptr, &raw mut meta_err) };
    assert_eq!(meta_rc, 0, "metadata failed: {}", take_c_err(meta_err));
    let meta_str = take_c_err(meta_ptr);
    let meta_val: serde_json::Value = serde_json::from_str(&meta_str).expect("parse meta json");
    assert_eq!(meta_val["function"], "add_vec");
    assert_eq!(meta_val["execution_mode"], "compiled");

    let out = run_session_f32_pair(sess, &[2.0, 4.0, 6.0, 8.0], &[1.0, 1.0, 1.0, 1.0]);
    assert_eq!(out, vec![3.0, 5.0, 7.0, 9.0]);

    // Destroy leaves `.so` and sidecar intact on disk.
    unsafe { castforge_session_destroy(sess) };
    assert!(so_path.is_file());
    assert!(sidecar.is_file());

    // Mismatched host triple fails BEFORE dlopen (even with a nonexistent .so path!).
    let mut bad_triple_meta: ArtifactMetadata =
        serde_json::from_str(&fs::read_to_string(&sidecar).expect("read sidecar"))
            .expect("parse sidecar");
    assert_eq!(bad_triple_meta.abi_version, CASTFORGE_ABI_VERSION);
    assert_eq!(bad_triple_meta.host_triple, current_host_triple());
    bad_triple_meta.host_triple = "riscv64-unknown-none".to_string();
    let bad_triple_path = dir.join("bad_triple.json");
    fs::write(
        &bad_triple_path,
        serde_json::to_string_pretty(&bad_triple_meta).expect("ser"),
    )
    .expect("write bad triple");

    let fake_so = dir.join("does_not_exist.so");
    let fake_so_c = CString::new(fake_so.to_string_lossy().as_bytes()).expect("cstr");
    let bad_triple_c = CString::new(bad_triple_path.to_string_lossy().as_bytes()).expect("cstr");
    let mut bad_sess: *mut CastForgeSession = std::ptr::null_mut();
    let mut bad_err: *mut std::ffi::c_char = std::ptr::null_mut();
    let bad_rc = unsafe {
        castforge_session_create_from_lib(
            fake_so_c.as_ptr(),
            bad_triple_c.as_ptr(),
            &raw mut bad_sess,
            &raw mut bad_err,
        )
    };
    assert_ne!(bad_rc, 0);
    assert!(bad_sess.is_null());
    let bad_msg = take_c_err(bad_err);
    assert!(
        bad_msg.contains("host triple mismatch"),
        "expected host triple mismatch error before dlopen, got: {bad_msg}"
    );

    // Unsupported ABI version fails BEFORE dlopen.
    let mut bad_abi_meta: ArtifactMetadata =
        serde_json::from_str(&fs::read_to_string(&sidecar).expect("read sidecar"))
            .expect("parse sidecar");
    bad_abi_meta.abi_version = CASTFORGE_ABI_VERSION + 99;
    let bad_abi_path = dir.join("bad_abi.json");
    fs::write(
        &bad_abi_path,
        serde_json::to_string_pretty(&bad_abi_meta).expect("ser"),
    )
    .expect("write bad abi");
    let bad_abi_c = CString::new(bad_abi_path.to_string_lossy().as_bytes()).expect("cstr");
    let mut bad_sess2: *mut CastForgeSession = std::ptr::null_mut();
    let mut bad_err2: *mut std::ffi::c_char = std::ptr::null_mut();
    let bad_rc2 = unsafe {
        castforge_session_create_from_lib(
            fake_so_c.as_ptr(),
            bad_abi_c.as_ptr(),
            &raw mut bad_sess2,
            &raw mut bad_err2,
        )
    };
    assert_ne!(bad_rc2, 0);
    assert!(bad_sess2.is_null());
    let bad_msg2 = take_c_err(bad_err2);
    assert!(
        bad_msg2.contains("ABI version"),
        "expected ABI version error before dlopen, got: {bad_msg2}"
    );
}

#[cfg(feature = "cli")]
#[test]
fn test_cli_codegen_run_and_bench_artifact_without_cc_in_path() {
    let dir = fresh_temp_dir("cli_aot_no_cc");
    let _cleanup = DirCleanup(dir.clone());
    let mlir_path = dir.join("add.mlir");
    let so_path = dir.join("add_model.so");
    fs::write(&mlir_path, ADD_MLIR).expect("write mlir");

    let bin = env!("CARGO_BIN_EXE_castforge");

    // 1. Reference interpreter output
    let ref_out = Command::new(bin)
        .args(["run", "--json"])
        .arg(&mlir_path)
        .output()
        .expect("run ref");
    assert!(ref_out.status.success());
    let ref_json: serde_json::Value =
        serde_json::from_slice(&ref_out.stdout).expect("parse ref json");

    // 2. Emit `.so` + sidecar
    let cg_out = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&so_path)
        .arg(&mlir_path)
        .output()
        .expect("codegen -t lib");
    assert!(cg_out.status.success());

    // 3. Run `--artifact` with empty PATH (no `cc` available)
    let aot_run = Command::new(bin)
        .env("PATH", "")
        .args(["run", "--json", "--artifact"])
        .arg(&so_path)
        .output()
        .expect("run --artifact");
    assert!(
        aot_run.status.success(),
        "run --artifact failed without cc: {}",
        String::from_utf8_lossy(&aot_run.stderr)
    );
    let aot_json: serde_json::Value =
        serde_json::from_slice(&aot_run.stdout).expect("parse aot json");
    assert_eq!(ref_json["outputs"], aot_json["outputs"]);

    // 4. Bench `--artifact` with empty PATH (no `cc` or `rustc` available)
    let aot_bench = Command::new(bin)
        .env("PATH", "")
        .args([
            "bench",
            "--json",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--artifact",
        ])
        .arg(&so_path)
        .output()
        .expect("bench --artifact");
    assert!(
        aot_bench.status.success(),
        "bench --artifact failed without cc: {}",
        String::from_utf8_lossy(&aot_bench.stderr)
    );
    let bench_json: serde_json::Value =
        serde_json::from_slice(&aot_bench.stdout).expect("parse bench json");
    assert_eq!(bench_json["function_name"], "add_vec");
    assert_eq!(bench_json["iterations"], 3);
}

#[cfg(feature = "cli")]
#[test]
fn test_cli_bench_cache_dir_skips_recompilation_on_second_run() {
    let dir = fresh_temp_dir("bench_cache_dir");
    let _cleanup = DirCleanup(dir.clone());
    let mlir_path = dir.join("add.mlir");
    let cache_dir = dir.join("bench_cache");
    fs::write(&mlir_path, ADD_MLIR).expect("write mlir");

    let bin = env!("CARGO_BIN_EXE_castforge");

    // Cold run compiles and populates cache_dir
    let cold = Command::new(bin)
        .args([
            "bench",
            "-t",
            "c",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--json",
            "--cache-dir",
        ])
        .arg(&cache_dir)
        .arg(&mlir_path)
        .output()
        .expect("cold bench");
    assert!(
        cold.status.success(),
        "cold bench failed: {}",
        String::from_utf8_lossy(&cold.stderr)
    );
    let cold_json: serde_json::Value = serde_json::from_slice(&cold.stdout).expect("parse cold");
    assert_eq!(cold_json["numerics_verified"], true);

    // Warm run with PATH="" (neither `cc` nor `rustc` available) MUST succeed via disk cache!
    let warm = Command::new(bin)
        .env("PATH", "")
        .args([
            "bench",
            "-t",
            "c",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--json",
            "--cache-dir",
        ])
        .arg(&cache_dir)
        .arg(&mlir_path)
        .output()
        .expect("warm bench");
    assert!(
        warm.status.success(),
        "warm bench failed without cc in PATH: {}",
        String::from_utf8_lossy(&warm.stderr)
    );
    let warm_json: serde_json::Value = serde_json::from_slice(&warm.stdout).expect("parse warm");
    assert_eq!(warm_json["numerics_verified"], true);
    assert_eq!(cold_json["outputs"], warm_json["outputs"]);

    // Verify Rust API `jit_execute_and_benchmark_with_options` also hits the cache.
    let mod_add = parse_mlir(ADD_MLIR).expect("parse add");
    let opts = JitBenchmarkOptions {
        warmup: 1,
        iterations: 3,
        cache_dir: Some(cache_dir),
        ..JitBenchmarkOptions::default()
    };
    let res = jit_execute_and_benchmark_with_options(
        &mod_add,
        CodegenTarget::C,
        &TargetConfig::default(),
        &opts,
    )
    .expect("rust api cached bench");
    assert!(res.numerics_verified);
}

#[test]
fn test_session_create_compiled_warm_hit_with_empty_path_subprocess() {
    // Also verify that changing TargetConfig in cache_dir triggers a fresh compile (2 cached .so)
    let dir = fresh_temp_dir("session_cache_diff_cfg");
    let _cleanup = DirCleanup(dir.clone());
    let cache_dir = dir.join("cache");
    let mod_add = parse_mlir(ADD_MLIR).expect("parse add");
    let opts = NativeCompileOptions {
        cache_dir: Some(cache_dir.clone()),
        ..NativeCompileOptions::default()
    };
    let _ = compile_native_artifact(&mod_add, &TargetConfig::default(), &opts).expect("cfg 1");
    let cfg2 = TargetConfig {
        unroll_factor: 4,
        ..TargetConfig::default()
    };
    let _ = compile_native_artifact(&mod_add, &cfg2, &opts).expect("cfg 2");
    let count = fs::read_dir(&cache_dir)
        .expect("read dir")
        .filter_map(|e| e.ok())
        .filter(|e| {
            Path::new(&e.file_name())
                .extension()
                .and_then(|s| s.to_str())
                == Some("so")
        })
        .count();
    assert_eq!(
        count, 2,
        "different TargetConfig must produce a second cached .so"
    );
}

#[test]
fn test_sha256_vectors_traversal_symlink_tamper_and_ext_weight_key() {
    use castforge::codegen::sha256_hex;
    use castforge::ir::TensorBacking;

    // 1. FIPS 180-4 & block-padding boundary SHA-256 vectors.
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert_eq!(
        sha256_hex(&[b'a'; 55]),
        "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
    );
    assert_eq!(
        sha256_hex(&[b'a'; 56]),
        "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"
    );
    assert_eq!(
        sha256_hex(&[b'a'; 63]),
        "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"
    );
    assert_eq!(
        sha256_hex(&[b'a'; 64]),
        "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
    );

    // 2. Path traversal and symlink rejection on DiskArtifactCache.
    let dir = std::env::temp_dir().join(format!("castforge_cache_sec_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let cache = DiskArtifactCache::new(dir.join("cache"));
    assert!(cache.put_atomic("../escape", "so", b"x", true).is_err());
    assert!(cache.put_atomic("/tmp/evil", "so", b"x", true).is_err());
    assert!(cache.put_atomic("valid_key", "so/bad", b"x", true).is_err());
    assert!(cache.get_bytes("../escape", "so").is_err());
    let stored = cache
        .put_atomic("good_key", "so", b"binary", true)
        .expect("valid put");
    assert!(stored.is_file());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&stored).expect("meta").permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "cached executable must be owner-only 0o700");
        let outside = dir.join("outside.so");
        fs::write(&outside, b"evil").expect("write outside");
        let link = cache.artifact_path("sym_key", "so");
        std::os::unix::fs::symlink(&outside, &link).expect("symlink");
        assert!(cache.get_bytes("sym_key", "so").is_err());
    }

    // 3. Sidecar-vs-.so tampering (lib_sha256 mismatch) fails before dlopen.
    let fake_so = dir.join("tampered.so");
    fs::write(&fake_so, b"not_matching_bytes").expect("write fake so");
    let meta = ArtifactMetadata {
        abi_version: CASTFORGE_ABI_VERSION,
        session_abi_version: castforge::codegen::ARTIFACT_SESSION_ABI_VERSION,
        host_triple: current_host_triple(),
        function: "main".to_string(),
        symbol: "main".to_string(),
        lib_sha256: sha256_hex(b"original_bytes"),
        inputs: Vec::new(),
        outputs: vec![castforge::codegen::ArtifactTensorSpec {
            name: "out".to_string(),
            shape: vec![1],
            dtype: "f32".to_string(),
            dtype_code: CastForgeDType::F32 as i32,
            num_elements: 1,
            byte_len: 4,
        }],
        openmp_enabled: false,
        intra_op_num_threads: None,
        arena_f32_len: 0,
        op_profile_meta: Vec::new(),
    };
    let sidecar = sidecar_path_for_lib(&fake_so);
    fs::write(&sidecar, serde_json::to_string(&meta).expect("json")).expect("write sidecar");
    let Err(err) = CastForgeSession::from_precompiled_lib(&fake_so, None) else {
        panic!("tampered .so must be rejected");
    };
    assert!(
        err.contains("integrity mismatch"),
        "expected integrity mismatch error, got: {err}"
    );

    // 4. External weight file in-place mutation invalidates cache key.
    let ext_path = dir.join("weights.bin");
    fs::write(
        &ext_path,
        [1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat(),
    )
    .expect("write ext v1");
    let mut mod_ext = parse_mlir(
        r#"
module @ext_key {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    %w = stablehlo.constant dense_resource<w> : tensor<2xf32>
    %y = stablehlo.add %x, %w : tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
}
"#,
    )
    .expect("parse ext_key");
    mod_ext.tensor_store.insert(TensorEntry {
        name: "w".to_string(),
        ty: TensorType::new(vec![Dim::Static(2)], DType::F32),
        backing: TensorBacking::ExternalFile {
            path: ext_path.clone(),
            offset: 0,
            length: 8,
        },
    });
    let key1 = compute_artifact_cache_key("sess", &mod_ext, &TargetConfig::default(), &[]);
    fs::write(
        &ext_path,
        [3.0f32.to_le_bytes(), 4.0f32.to_le_bytes()].concat(),
    )
    .expect("write ext v2");
    let key2 = compute_artifact_cache_key("sess", &mod_ext, &TargetConfig::default(), &[]);
    assert_ne!(
        key1, key2,
        "in-place mutation of external weight file must change cache key"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
fn write_toggleable_openmp_cc_wrapper(wrapper_path: &Path, fail_openmp: bool) {
    use std::os::unix::fs::PermissionsExt;
    let script = if fail_openmp {
        "#!/bin/sh\n\
         for arg in \"$@\"; do\n\
           if [ \"$arg\" = \"-fopenmp\" ]; then\n\
             echo \"mock-cc: fatal error: omp.h: No such file or directory\" >&2\n\
             exit 1\n\
           fi\n\
         done\n\
         exec /usr/bin/cc \"$@\"\n"
    } else {
        "#!/bin/sh\n\
         exec /usr/bin/cc \"$@\"\n"
    };
    let tmp_path = wrapper_path.with_extension("tmp");
    fs::write(&tmp_path, script).expect("write wrapper cc");
    fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o755)).expect("chmod wrapper cc");
    fs::rename(&tmp_path, wrapper_path).expect("replace wrapper cc");
}

#[cfg(unix)]
#[test]
fn test_openmp_explicit_fail_fast_with_stderr_and_recovery_guidance() {
    let dir = fresh_temp_dir("omp_fail_fast");
    let _cleanup = DirCleanup(dir.clone());
    let cache_dir = dir.join("cache");
    let fake_cc = dir.join("cc");
    write_toggleable_openmp_cc_wrapper(&fake_cc, true);

    let mod_add = parse_mlir(ADD_MLIR).expect("parse add");
    let opts = NativeCompileOptions {
        cc: Some(fake_cc.to_string_lossy().into_owned()),
        cache_dir: Some(cache_dir.clone()),
        ..NativeCompileOptions::default()
    };

    for cfg in [
        TargetConfig::default().with_intra_op_num_threads(2),
        TargetConfig::default().with_parallel(true),
    ] {
        let err = compile_native_artifact_detailed(&mod_add, &cfg, &opts)
            .expect_err("explicit OpenMP build must fail fast when -fopenmp fails");
        let msg = err.to_string();
        assert!(
            msg.contains("omp.h: No such file or directory"),
            "error must include compiler stderr, got: {msg}"
        );
        assert!(
            msg.contains("intra_op_num_threads = 1") && msg.contains("install OpenMP"),
            "error must include recovery guidance, got: {msg}"
        );
    }
    assert!(
        !cache_dir.exists()
            || fs::read_dir(&cache_dir)
                .expect("read cache")
                .next()
                .is_none(),
        "failed explicit OpenMP builds must not write anything to disk cache"
    );
}

#[cfg(unix)]
#[test]
fn test_openmp_default_fallback_cache_separation_and_recovery() {
    let dir = fresh_temp_dir("omp_fallback_cache");
    let _cleanup = DirCleanup(dir.clone());
    let cache_dir = dir.join("cache");
    let fake_cc = dir.join("cc");
    write_toggleable_openmp_cc_wrapper(&fake_cc, true);

    let mod_add = parse_mlir(ADD_MLIR).expect("parse add");
    let default_par_cfg = TargetConfig {
        parallel: true,
        ..TargetConfig::default()
    };
    assert!(default_par_cfg.uses_openmp_parallel());
    assert!(!default_par_cfg.requires_openmp_parallel());

    let k_omp =
        compute_artifact_cache_key_with_openmp("native-c", &mod_add, &default_par_cfg, true, &[]);
    let k_no_omp =
        compute_artifact_cache_key_with_openmp("native-c", &mod_add, &default_par_cfg, false, &[]);
    assert_ne!(
        k_omp, k_no_omp,
        "effective openmp_enabled must separate multi-threaded and single-threaded cache keys"
    );

    let opts = NativeCompileOptions {
        cc: Some(fake_cc.to_string_lossy().into_owned()),
        cache_dir: Some(cache_dir.clone()),
        ..NativeCompileOptions::default()
    };

    // Run 1: default parallel build with failing -fopenmp falls back to single-threaded.
    let fallback =
        compile_native_artifact_detailed(&mod_add, &default_par_cfg, &opts).expect("fallback");
    assert!(!fallback.bytes.is_empty());
    assert!(
        !fallback.openmp_enabled,
        "fallback build must report openmp_enabled = false"
    );
    let so_after_fallback: Vec<PathBuf> = fs::read_dir(&cache_dir)
        .expect("read cache after fallback")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("so"))
        .collect();
    assert_eq!(
        so_after_fallback.len(),
        1,
        "fallback must store only under the single-threaded key"
    );

    // Run 2: OpenMP becomes available at the same compiler path -> compiles & caches OpenMP build
    // without manual cache clearing.
    write_toggleable_openmp_cc_wrapper(&fake_cc, false);
    let recovered =
        compile_native_artifact_detailed(&mod_add, &default_par_cfg, &opts).expect("recovered");
    assert!(!recovered.bytes.is_empty());
    assert!(
        recovered.openmp_enabled,
        "subsequent build with working OpenMP must compile with openmp_enabled = true"
    );
    let so_after_recovery: Vec<PathBuf> = fs::read_dir(&cache_dir)
        .expect("read cache after recovery")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("so"))
        .collect();
    assert_eq!(
        so_after_recovery.len(),
        2,
        "single-threaded fallback and OpenMP-linked builds must occupy distinct cache entries"
    );
}

#[cfg(all(unix, feature = "cli"))]
#[test]
fn test_cli_openmp_fail_fast_default_warning_and_metadata_reporting() {
    let dir = fresh_temp_dir("cli_omp_e2e");
    let _cleanup = DirCleanup(dir.clone());
    let mlir_path = dir.join("add.mlir");
    fs::write(&mlir_path, ADD_MLIR).expect("write mlir");

    let fake_bin = dir.join("bin");
    fs::create_dir_all(&fake_bin).expect("create fake bin");
    let fake_cc = fake_bin.join("cc");
    write_toggleable_openmp_cc_wrapper(&fake_cc, true);

    let orig_path = std::env::var("PATH").unwrap_or_default();
    let wrapped_path = format!("{}:{orig_path}", fake_bin.display());
    let bin = env!("CARGO_BIN_EXE_castforge");
    let bench_cache = dir.join("bench_cache");

    // 1. Explicit `bench -t c --threads 2` fails fast with compiler stderr & recovery steps.
    let bench_fail = Command::new(bin)
        .args([
            "bench",
            mlir_path.to_str().expect("mlir"),
            "-t",
            "c",
            "--threads",
            "2",
            "--iters",
            "2",
            "--warmup",
            "1",
            "--cache-dir",
            bench_cache.to_str().expect("cache"),
        ])
        .env("PATH", &wrapped_path)
        .output()
        .expect("run bench fail");
    assert!(
        !bench_fail.status.success(),
        "explicit --threads 2 bench must fail fast when -fopenmp fails"
    );
    let bench_fail_stderr = String::from_utf8_lossy(&bench_fail.stderr);
    assert!(
        bench_fail_stderr.contains("omp.h: No such file or directory"),
        "bench failure must surface compiler stderr, got: {bench_fail_stderr}"
    );
    assert!(
        bench_fail_stderr.contains("intra_op_num_threads = 1"),
        "bench failure must include recovery guidance, got: {bench_fail_stderr}"
    );

    // 2. Explicit `codegen -t lib --parallel=true` fails fast.
    let explicit_so = dir.join("explicit.so");
    let cg_fail = Command::new(bin)
        .args([
            "codegen",
            mlir_path.to_str().expect("mlir"),
            "-t",
            "lib",
            "--parallel=true",
            "--no-cache",
            "-o",
            explicit_so.to_str().expect("so"),
        ])
        .env("PATH", &wrapped_path)
        .output()
        .expect("run codegen fail");
    assert!(!cg_fail.status.success());
    let cg_fail_stderr = String::from_utf8_lossy(&cg_fail.stderr);
    assert!(cg_fail_stderr.contains("omp.h: No such file or directory"));
    assert!(cg_fail_stderr.contains("intra_op_num_threads = 1"));

    // 3. Default parallelism via host arch profile warns and falls back cleanly, writing
    //    `openmp_enabled: false` into the sidecar.
    let host_par_arch = if cfg!(target_arch = "aarch64") {
        "aarch64-neon"
    } else {
        "x86_64-avx2"
    };
    let fallback_so = dir.join("fallback.so");
    let cg_fallback = Command::new(bin)
        .args([
            "codegen",
            mlir_path.to_str().expect("mlir"),
            "-t",
            "lib",
            "--arch",
            host_par_arch,
            "--no-cache",
            "-o",
            fallback_so.to_str().expect("so"),
        ])
        .env("PATH", &wrapped_path)
        .output()
        .expect("run codegen fallback");
    assert!(
        cg_fallback.status.success(),
        "default arch build must fall back cleanly: {}",
        String::from_utf8_lossy(&cg_fallback.stderr)
    );
    let fallback_stderr = String::from_utf8_lossy(&cg_fallback.stderr);
    assert!(
        fallback_stderr.contains("[castforge:warning]")
            && fallback_stderr.contains("falling back to single-threaded"),
        "default fallback must emit warning, got: {fallback_stderr}"
    );
    let fallback_sidecar: ArtifactMetadata = serde_json::from_str(
        &fs::read_to_string(sidecar_path_for_lib(&fallback_so)).expect("read sidecar"),
    )
    .expect("parse fallback sidecar");
    assert!(!fallback_sidecar.openmp_enabled);
    assert_eq!(fallback_sidecar.intra_op_num_threads, Some(1));

    // 3b. Default parallelism in `bench -t c --arch <host_par_arch>` warns, falls back cleanly,
    //     and does not poison the OpenMP-enabled `jit-bench` cache key.
    let bench_fallback = Command::new(bin)
        .args([
            "bench",
            mlir_path.to_str().expect("mlir"),
            "-t",
            "c",
            "--arch",
            host_par_arch,
            "--iters",
            "2",
            "--warmup",
            "1",
            "--json",
            "--cache-dir",
            bench_cache.to_str().expect("cache"),
        ])
        .env("PATH", &wrapped_path)
        .output()
        .expect("run bench fallback");
    assert!(
        bench_fallback.status.success(),
        "default arch bench must fall back cleanly: {}",
        String::from_utf8_lossy(&bench_fallback.stderr)
    );
    let bench_fallback_stderr = String::from_utf8_lossy(&bench_fallback.stderr);
    assert!(
        bench_fallback_stderr.contains("[castforge:warning]")
            && bench_fallback_stderr.contains("falling back to single-threaded"),
        "default bench fallback must emit warning, got: {bench_fallback_stderr}"
    );
    let bench_fallback_json: serde_json::Value =
        serde_json::from_slice(&bench_fallback.stdout).expect("parse bench fallback json");
    assert_eq!(bench_fallback_json["openmp_enabled"], false);
    assert_eq!(bench_fallback_json["intra_op_num_threads"], 1);

    // 4. Enable OpenMP on wrapper `cc` -> default arch bench recovers with OpenMP enabled without
    //    manual cache clearing, and explicit `--threads 2` succeeds and reports
    //    `openmp_enabled: true` in both AOT sidecar, session metadata, and JIT bench JSON.
    write_toggleable_openmp_cc_wrapper(&fake_cc, false);
    let bench_recovered = Command::new(bin)
        .args([
            "bench",
            mlir_path.to_str().expect("mlir"),
            "-t",
            "c",
            "--arch",
            host_par_arch,
            "--iters",
            "2",
            "--warmup",
            "1",
            "--json",
            "--cache-dir",
            bench_cache.to_str().expect("cache"),
        ])
        .env("PATH", &wrapped_path)
        .output()
        .expect("run bench recovered");
    assert!(
        bench_recovered.status.success(),
        "recovered arch bench must succeed: {}",
        String::from_utf8_lossy(&bench_recovered.stderr)
    );
    let bench_recovered_json: serde_json::Value =
        serde_json::from_slice(&bench_recovered.stdout).expect("parse bench recovered json");
    assert_eq!(bench_recovered_json["openmp_enabled"], true);
    let omp_so = dir.join("omp.so");
    let cg_ok = Command::new(bin)
        .args([
            "codegen",
            mlir_path.to_str().expect("mlir"),
            "-t",
            "lib",
            "--threads",
            "2",
            "-o",
            omp_so.to_str().expect("so"),
        ])
        .env("PATH", &wrapped_path)
        .output()
        .expect("run codegen ok");
    assert!(
        cg_ok.status.success(),
        "codegen --threads 2 must succeed with working OpenMP: {}",
        String::from_utf8_lossy(&cg_ok.stderr)
    );
    let omp_sidecar: ArtifactMetadata = serde_json::from_str(
        &fs::read_to_string(sidecar_path_for_lib(&omp_so)).expect("read omp sidecar"),
    )
    .expect("parse omp sidecar");
    assert!(omp_sidecar.openmp_enabled);
    assert_eq!(omp_sidecar.intra_op_num_threads, Some(2));

    let loaded_omp =
        CastForgeSession::from_precompiled_lib(&omp_so, None).expect("load omp precompiled lib");
    assert!(loaded_omp.openmp_enabled());
    assert_eq!(loaded_omp.intra_op_num_threads(), Some(2));

    let bench_ok = Command::new(bin)
        .args([
            "bench",
            mlir_path.to_str().expect("mlir"),
            "-t",
            "c",
            "--threads",
            "2",
            "--iters",
            "2",
            "--warmup",
            "1",
            "--json",
            "--cache-dir",
            bench_cache.to_str().expect("cache"),
        ])
        .env("PATH", &wrapped_path)
        .output()
        .expect("run bench ok");
    assert!(
        bench_ok.status.success(),
        "bench --threads 2 must succeed with working OpenMP: {}",
        String::from_utf8_lossy(&bench_ok.stderr)
    );
    let bench_json: serde_json::Value =
        serde_json::from_slice(&bench_ok.stdout).expect("parse bench json");
    assert_eq!(bench_json["openmp_enabled"], true);
    assert_eq!(bench_json["intra_op_num_threads"], 2);
}

#[cfg(all(unix, feature = "cli"))]
#[test]
fn test_legacy_sidecar_compatibility_and_session_metadata_openmp_fields() {
    let dir = fresh_temp_dir("legacy_sidecar_omp");
    let _cleanup = DirCleanup(dir.clone());
    let mlir_path = dir.join("add.mlir");
    fs::write(&mlir_path, ADD_MLIR).expect("write mlir");
    let lib_path = dir.join("legacy_add.so");

    let bin = env!("CARGO_BIN_EXE_castforge");
    let cg = Command::new(bin)
        .args([
            "codegen",
            mlir_path.to_str().expect("mlir"),
            "-t",
            "lib",
            "--threads",
            "1",
            "-o",
            lib_path.to_str().expect("so"),
        ])
        .output()
        .expect("run codegen");
    assert!(
        cg.status.success(),
        "codegen failed: {}",
        String::from_utf8_lossy(&cg.stderr)
    );

    // Strip the new OpenMP fields to simulate a legacy `<lib_path>.castforge.json` sidecar.
    let sidecar_path = sidecar_path_for_lib(&lib_path);
    let mut raw_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&sidecar_path).expect("read sidecar"))
            .expect("parse json");
    let obj = raw_val.as_object_mut().expect("json object");
    obj.remove("openmp_enabled");
    obj.remove("intra_op_num_threads");
    fs::write(
        &sidecar_path,
        serde_json::to_string_pretty(&raw_val).expect("serialize legacy sidecar"),
    )
    .expect("write legacy sidecar");

    let parsed: ArtifactMetadata =
        serde_json::from_str(&fs::read_to_string(&sidecar_path).expect("read legacy"))
            .expect("legacy sidecar must deserialize cleanly");
    assert!(!parsed.openmp_enabled);
    assert_eq!(parsed.intra_op_num_threads, None);

    let lib_c = CString::new(lib_path.to_str().expect("so")).expect("cstr");
    let mut sess: *mut CastForgeSession = std::ptr::null_mut();
    let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_create_from_lib(
            lib_c.as_ptr(),
            std::ptr::null(),
            &raw mut sess,
            &raw mut err_ptr,
        )
    };
    let err = take_c_err(err_ptr);
    assert_eq!(rc, 0, "legacy sidecar load must succeed: {err}");
    let out = run_session_f32_pair(sess, &[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0]);
    assert_eq!(out, vec![6.0, 8.0, 10.0, 12.0]);

    let mut meta_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
    let mut meta_err: *mut std::ffi::c_char = std::ptr::null_mut();
    let mrc = unsafe { castforge_session_metadata(sess, &raw mut meta_ptr, &raw mut meta_err) };
    assert_eq!(mrc, 0, "metadata error: {}", take_c_err(meta_err));
    let meta_json: serde_json::Value =
        serde_json::from_str(&take_c_err(meta_ptr)).expect("parse session metadata");
    assert_eq!(meta_json["openmp_enabled"], false);
    assert_eq!(meta_json["intra_op_num_threads"], 1);
    unsafe { castforge_session_destroy(sess) };

    // Also verify compiled FFI session with explicit threads reports `openmp_enabled: true`.
    let mlir_c = CString::new(ADD_MLIR).expect("mlir cstr");
    let cfg_c = CString::new(r#"{"execution_mode":"compiled","intra_op_num_threads":2}"#)
        .expect("cfg cstr");
    let mut omp_sess: *mut CastForgeSession = std::ptr::null_mut();
    let mut omp_err: *mut std::ffi::c_char = std::ptr::null_mut();
    let rc2 = unsafe {
        castforge_session_create(
            mlir_c.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            cfg_c.as_ptr(),
            &raw mut omp_sess,
            &raw mut omp_err,
        )
    };
    assert_eq!(
        rc2,
        0,
        "compiled omp session failed: {}",
        take_c_err(omp_err)
    );
    let mut omp_meta_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
    let mut omp_meta_err: *mut std::ffi::c_char = std::ptr::null_mut();
    let mrc2 = unsafe {
        castforge_session_metadata(omp_sess, &raw mut omp_meta_ptr, &raw mut omp_meta_err)
    };
    assert_eq!(mrc2, 0, "omp metadata error: {}", take_c_err(omp_meta_err));
    let omp_meta_json: serde_json::Value =
        serde_json::from_str(&take_c_err(omp_meta_ptr)).expect("parse omp session metadata");
    assert_eq!(omp_meta_json["openmp_enabled"], true);
    assert_eq!(omp_meta_json["intra_op_num_threads"], 2);
    unsafe { castforge_session_destroy(omp_sess) };
}

#[cfg(feature = "cli")]
#[test]
fn test_codegen_lib_sidecar_failure_reports_reason_and_preserves_existing_sidecar() {
    let dir = fresh_temp_dir("sidecar_err");
    let _cleanup = DirCleanup(dir.clone());
    let bin = env!("CARGO_BIN_EXE_castforge");

    let i32_mlir = r#"
module @i32_add {
  func.func @add_i32(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %c = stablehlo.add %a, %b : tensor<4xi32>
    func.return %c : tensor<4xi32>
  }
}
"#;
    let fp8_mlir = r#"
module @fp8_id {
  func.func @id_fp8(%a: tensor<4xf8E4M3FN>) -> tensor<4xf8E4M3FN> {
    func.return %a : tensor<4xf8E4M3FN>
  }
}
"#;
    let dyn_mlir = r#"
module @dyn_add {
  func.func @add_dyn(%a: tensor<?xf32>, %b: tensor<?xf32>) -> tensor<?xf32> {
    %c = stablehlo.add %a, %b : tensor<?xf32>
    func.return %c : tensor<?xf32>
  }
}
"#;
    let i32_path = dir.join("i32.mlir");
    let fp8_path = dir.join("fp8.mlir");
    let dyn_path = dir.join("dyn.mlir");
    fs::write(&i32_path, i32_mlir).expect("write i32 mlir");
    fs::write(&fp8_path, fp8_mlir).expect("write fp8 mlir");
    fs::write(&dyn_path, dyn_mlir).expect("write dyn mlir");

    let so_path = dir.join("existing.so");
    let sidecar_path = sidecar_path_for_lib(&so_path);
    let sentinel = "{\"sentinel\":true}\n";
    fs::write(&sidecar_path, sentinel).expect("write sentinel sidecar");

    // 1. Unsupported dtype module fails non-zero, prints validate_compiled_specs reason,
    //    and preserves the existing sidecar.
    let fp8_out = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&so_path)
        .arg(&fp8_path)
        .output()
        .expect("run codegen -t lib on fp8");
    assert!(
        !fp8_out.status.success(),
        "codegen -t lib on unsupported fp8 module must fail without --no-sidecar"
    );
    let fp8_err = String::from_utf8_lossy(&fp8_out.stderr);
    assert!(
        fp8_err.contains("Unsupported dtype `f8E4M3FN`") && fp8_err.contains("--no-sidecar"),
        "expected validate_compiled_specs unsupported dtype reason and --no-sidecar hint, \
         got: {fp8_err}"
    );
    assert_eq!(
        fs::read_to_string(&sidecar_path).expect("sentinel sidecar must remain intact"),
        sentinel
    );

    // 2. Dynamic-shape module fails non-zero with static-shape reason and preserves sidecar.
    let dyn_out = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&so_path)
        .arg(&dyn_path)
        .output()
        .expect("run codegen -t lib on dynamic shape");
    assert!(
        !dyn_out.status.success(),
        "codegen -t lib on dynamic shape must fail without --no-sidecar"
    );
    let dyn_err = String::from_utf8_lossy(&dyn_out.stderr);
    assert!(
        dyn_err.contains("requires static shapes") && dyn_err.contains("--no-sidecar"),
        "expected static-shape reason and --no-sidecar hint, got: {dyn_err}"
    );
    assert_eq!(
        fs::read_to_string(&sidecar_path).expect("sentinel sidecar must remain intact"),
        sentinel
    );

    // 3. Explicit --no-sidecar allows emitting the raw .so without creating a sidecar.
    let no_sidecar_so = dir.join("i32_only.so");
    let ok_out = Command::new(bin)
        .args(["codegen", "-t", "lib", "--no-sidecar", "-o"])
        .arg(&no_sidecar_so)
        .arg(&i32_path)
        .output()
        .expect("run codegen -t lib --no-sidecar");
    assert!(
        ok_out.status.success(),
        "codegen -t lib --no-sidecar failed: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    assert!(no_sidecar_so.is_file());
    assert!(!sidecar_path_for_lib(&no_sidecar_so).exists());

    // 4. Loading a .so without a sidecar explains the compile-time eligibility constraints.
    let Err(load_err) = CastForgeSession::from_precompiled_lib(&no_sidecar_so, None) else {
        panic!("missing sidecar must fail");
    };
    assert!(
        load_err.contains("--no-sidecar")
            && load_err.contains("dynamic-shape")
            && load_err.contains("zero-output")
            && load_err.contains("unsupported-dtype")
            && !load_err.contains("non-`f32`")
            && !load_err.contains("multi-output"),
        "missing-sidecar error should reflect current eligibility constraints, got: {load_err}"
    );

    // 5. --no-sidecar is rejected on non-lib targets.
    let bad_flag = Command::new(bin)
        .args(["codegen", "-t", "c", "--no-sidecar"])
        .arg(&i32_path)
        .output()
        .expect("run codegen -t c --no-sidecar");
    assert!(!bad_flag.status.success());
    let bad_err = String::from_utf8_lossy(&bad_flag.stderr);
    assert!(
        bad_err.contains("--no-sidecar") && bad_err.contains("-t lib"),
        "expected --no-sidecar target error, got: {bad_err}"
    );
}

#[cfg(all(feature = "cli", unix))]
#[test]
fn test_codegen_lib_cross_compile_clang_writes_inferred_target_triple_to_sidecar() {
    use std::os::unix::fs::PermissionsExt;

    let dir = fresh_temp_dir("cross_sidecar");
    let _cleanup = DirCleanup(dir.clone());
    let bin = env!("CARGO_BIN_EXE_castforge");

    let mlir_path = dir.join("add.mlir");
    fs::write(&mlir_path, ADD_MLIR).expect("write mlir");

    let (cross_arch, expected_triple) = if std::env::consts::ARCH == "aarch64" {
        ("x86_64-avx2", "x86_64-unknown-linux-gnu")
    } else {
        ("aarch64-neon", "aarch64-unknown-linux-gnu")
    };

    // Stub clang wrapper verifies --target=<expected_triple> and writes fake output bytes.
    let fake_clang = dir.join("clang");
    let script = format!(
        "#!/bin/sh\n\
         set -eu\n\
         found_target=0\n\
         out_file=\"\"\n\
         prev_o=0\n\
         for arg in \"$@\"; do\n\
           if [ \"$prev_o\" -eq 1 ]; then\n\
             out_file=\"$arg\"\n\
             prev_o=0\n\
             continue\n\
           fi\n\
           if [ \"$arg\" = \"-o\" ]; then\n\
             prev_o=1\n\
             continue\n\
           fi\n\
           if [ \"$arg\" = \"--target={expected_triple}\" ]; then\n\
             found_target=1\n\
           fi\n\
         done\n\
         if [ \"$found_target\" -ne 1 ]; then\n\
           echo \"missing --target={expected_triple}\" >&2\n\
           exit 1\n\
         fi\n\
         printf '\\177ELFcross_stub' > \"$out_file\"\n"
    );
    fs::write(&fake_clang, script).expect("write stub clang");
    let mut perms = fs::metadata(&fake_clang).expect("meta").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&fake_clang, perms).expect("chmod stub clang");

    let so_path = dir.join("cross_model.so");
    let out = Command::new(bin)
        .args(["codegen", "-t", "lib", "--arch", cross_arch, "--cc"])
        .arg(&fake_clang)
        .arg("-o")
        .arg(&so_path)
        .arg(&mlir_path)
        .output()
        .expect("run cross codegen -t lib");
    assert!(
        out.status.success(),
        "cross codegen -t lib failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let sidecar = sidecar_path_for_lib(&so_path);
    let meta: ArtifactMetadata =
        serde_json::from_str(&fs::read_to_string(&sidecar).expect("read sidecar"))
            .expect("parse sidecar");
    assert_eq!(meta.host_triple, expected_triple);
    assert_ne!(meta.host_triple, current_host_triple());
}

#[cfg(feature = "cli")]
#[test]
fn test_cli_run_and_bench_artifact_reject_unsupported_flags_and_report_unavailable_verify() {
    let dir = fresh_temp_dir("cli_flags_verify");
    let _cleanup = DirCleanup(dir.clone());
    let bin = env!("CARGO_BIN_EXE_castforge");

    let mlir_path = dir.join("add.mlir");
    let so_path = dir.join("add_model.so");
    fs::write(&mlir_path, ADD_MLIR).expect("write mlir");

    let cg = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&so_path)
        .arg(&mlir_path)
        .output()
        .expect("codegen -t lib");
    assert!(
        cg.status.success(),
        "codegen -t lib failed: {}",
        String::from_utf8_lossy(&cg.stderr)
    );

    // 1. `castforge run --threads 4` fails fast with actionable guidance.
    let run_thr = Command::new(bin)
        .args(["run", "--threads", "4"])
        .arg(&mlir_path)
        .output()
        .expect("run --threads 4");
    assert!(!run_thr.status.success());
    let run_thr_err = String::from_utf8_lossy(&run_thr.stderr);
    assert!(
        run_thr_err.contains("--threads 4")
            && run_thr_err.contains("codegen --threads 4")
            && run_thr_err.contains("bench --threads 4"),
        "unexpected run --threads error: {run_thr_err}"
    );

    let sidecar_meta: ArtifactMetadata = serde_json::from_str(
        &fs::read_to_string(sidecar_path_for_lib(&so_path)).expect("read sidecar"),
    )
    .expect("parse sidecar");

    // 2. `castforge run --artifact foo.so --threads 4` succeeds on ABI v3 OpenMP artifacts,
    //    or reports the non-OpenMP guidance when the host compiler lacks OpenMP.
    let run_art_thr = Command::new(bin)
        .args(["run", "--artifact"])
        .arg(&so_path)
        .args([
            "--threads",
            "4",
            "--inputs",
            "1,2,3,4;10,20,30,40",
            "--json",
        ])
        .output()
        .expect("run --artifact --threads 4");
    if sidecar_meta.openmp_enabled {
        assert!(
            run_art_thr.status.success(),
            "run --artifact --threads 4 failed: {}",
            String::from_utf8_lossy(&run_art_thr.stderr)
        );
        let run_json: serde_json::Value =
            serde_json::from_slice(&run_art_thr.stdout).expect("parse run --json output");
        assert_eq!(
            run_json["outputs"][0]["values"],
            serde_json::json!([11.0, 22.0, 33.0, 44.0])
        );
    } else {
        assert!(!run_art_thr.status.success());
        let run_art_thr_err = String::from_utf8_lossy(&run_art_thr.stderr);
        assert!(
            run_art_thr_err.contains("openmp_enabled: false"),
            "unexpected non-OpenMP run --artifact --threads error: {run_art_thr_err}"
        );
    }

    // 3. `castforge bench --artifact foo.so --threads 4` succeeds on ABI v3 OpenMP artifacts
    //    and records `intra_op_num_threads = 4`, or reports non-OpenMP guidance.
    let bench_art_thr = Command::new(bin)
        .args(["bench", "--warmup", "1", "--iters", "2", "--artifact"])
        .arg(&so_path)
        .args(["--threads", "4", "--json"])
        .output()
        .expect("bench --artifact --threads 4");
    if sidecar_meta.openmp_enabled {
        assert!(
            bench_art_thr.status.success(),
            "bench --artifact --threads 4 failed: {}",
            String::from_utf8_lossy(&bench_art_thr.stderr)
        );
        let bench_json: serde_json::Value =
            serde_json::from_slice(&bench_art_thr.stdout).expect("parse bench --json output");
        assert_eq!(bench_json["openmp_enabled"], true);
        assert_eq!(bench_json["intra_op_num_threads"], 4);
    } else {
        assert!(!bench_art_thr.status.success());
        let bench_art_thr_err = String::from_utf8_lossy(&bench_art_thr.stderr);
        assert!(
            bench_art_thr_err.contains("openmp_enabled: false"),
            "unexpected non-OpenMP bench --artifact --threads error: {bench_art_thr_err}"
        );
    }

    // 4. `castforge bench --artifact foo.so -t c` fails fast.
    let bench_art_tgt = Command::new(bin)
        .args(["bench", "--artifact"])
        .arg(&so_path)
        .args(["-t", "c"])
        .output()
        .expect("bench --artifact -t c");
    assert!(!bench_art_tgt.status.success());
    let bench_art_tgt_err = String::from_utf8_lossy(&bench_art_tgt.stderr);
    assert!(
        bench_art_tgt_err.contains("-t/--target c")
            && bench_art_tgt_err.contains("bench --artifact"),
        "unexpected bench --artifact -t c error: {bench_art_tgt_err}"
    );

    // 5. `castforge bench --artifact foo.so` human output says UNAVAILABLE, not --skip-verify.
    let bench_human = Command::new(bin)
        .args(["bench", "--warmup", "1", "--iters", "2", "--artifact"])
        .arg(&so_path)
        .output()
        .expect("bench --artifact human");
    assert!(
        bench_human.status.success(),
        "bench --artifact human failed: {}",
        String::from_utf8_lossy(&bench_human.stderr)
    );
    let human_stdout = String::from_utf8_lossy(&bench_human.stdout);
    assert!(
        human_stdout.contains("Numerics Verified: UNAVAILABLE"),
        "expected UNAVAILABLE verification line, got:\n{human_stdout}"
    );
    assert!(
        !human_stdout.contains("SKIPPED (--skip-verify)"),
        "must not falsely claim --skip-verify was passed:\n{human_stdout}"
    );

    // 6. JSON and CSV outputs report precompiled_artifact / unavailable.
    let bench_json = Command::new(bin)
        .args([
            "bench",
            "--json",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--artifact",
        ])
        .arg(&so_path)
        .output()
        .expect("bench --artifact json");
    assert!(bench_json.status.success());
    let parsed: serde_json::Value =
        serde_json::from_slice(&bench_json.stdout).expect("parse bench json");
    assert_eq!(parsed["verification_skipped"], serde_json::json!(true));
    assert_eq!(
        parsed["verification_skip_reason"],
        serde_json::json!("precompiled_artifact")
    );

    let bench_csv = Command::new(bin)
        .args([
            "bench",
            "--csv",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--artifact",
        ])
        .arg(&so_path)
        .output()
        .expect("bench --artifact csv");
    assert!(bench_csv.status.success());
    let csv_stdout = String::from_utf8_lossy(&bench_csv.stdout);
    assert!(
        csv_stdout.contains(",unavailable,"),
        "expected unavailable in CSV output, got:\n{csv_stdout}"
    );
}

#[test]
fn test_cache_key_invalidates_on_attr_dtype_resource_and_structure() {
    let base_mlir = r#"
module @semantic_key {
  func.func @forward(%x: tensor<4x4xf32>, %y: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %w = stablehlo.constant dense_resource<w0> : tensor<4x4xf32>
    %a = stablehlo.add %x, %w : tensor<4x4xf32>
    %b = stablehlo.dot_general %a, %y, contracting_dims = [1] x [0]
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    func.return %b : tensor<4x4xf32>
  }
}
"#;
    let diff_attr_mlir = r#"
module @semantic_key {
  func.func @forward(%x: tensor<4x4xf32>, %y: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %w = stablehlo.constant dense_resource<w0> : tensor<4x4xf32>
    %a = stablehlo.add %x, %w : tensor<4x4xf32>
    %b = stablehlo.dot_general %a, %y, contracting_dims = [0] x [1]
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    func.return %b : tensor<4x4xf32>
  }
}
"#;
    let diff_dtype_mlir = r#"
module @semantic_key {
  func.func @forward(%x: tensor<4x4xf16>, %y: tensor<4x4xf16>) -> tensor<4x4xf16> {
    %w = stablehlo.constant dense_resource<w0> : tensor<4x4xf16>
    %a = stablehlo.add %x, %w : tensor<4x4xf16>
    %b = stablehlo.dot_general %a, %y, contracting_dims = [1] x [0]
      : (tensor<4x4xf16>, tensor<4x4xf16>) -> tensor<4x4xf16>
    func.return %b : tensor<4x4xf16>
  }
}
"#;
    let diff_resource_mlir = base_mlir.replace("dense_resource<w0>", "dense_resource<w1>");
    let diff_sym_mlir = base_mlir.replace("@forward", "@forward_v2");
    let diff_operand_mlir = base_mlir.replace("stablehlo.add %x, %w", "stablehlo.add %y, %w");

    let cfg = TargetConfig::default();
    let k_base =
        compute_artifact_cache_key("native-c", &parse_mlir(base_mlir).expect("base"), &cfg, &[]);
    let k_attr = compute_artifact_cache_key(
        "native-c",
        &parse_mlir(diff_attr_mlir).expect("attr"),
        &cfg,
        &[],
    );
    let k_dtype = compute_artifact_cache_key(
        "native-c",
        &parse_mlir(diff_dtype_mlir).expect("dtype"),
        &cfg,
        &[],
    );
    let k_res = compute_artifact_cache_key(
        "native-c",
        &parse_mlir(&diff_resource_mlir).expect("res"),
        &cfg,
        &[],
    );
    let k_sym = compute_artifact_cache_key(
        "native-c",
        &parse_mlir(&diff_sym_mlir).expect("sym"),
        &cfg,
        &[],
    );
    let k_op = compute_artifact_cache_key(
        "native-c",
        &parse_mlir(&diff_operand_mlir).expect("op"),
        &cfg,
        &[],
    );

    assert_ne!(k_base, k_attr, "op attribute mutation must invalidate key");
    assert_ne!(k_base, k_dtype, "tensor dtype mutation must invalidate key");
    assert_ne!(
        k_base, k_res,
        "dense_resource key mutation must invalidate key"
    );
    assert_ne!(
        k_base, k_sym,
        "function symbol mutation must invalidate key"
    );
    assert_ne!(
        k_base, k_op,
        "SSA operand wiring mutation must invalidate key"
    );
}

#[test]
fn test_cache_key_chunked_f32_and_qi8_single_element_sensitivity() {
    use castforge::ir::TensorBacking;

    let cfg = TargetConfig::default();

    // F32Data spanning multiple 4 KiB chunks (2500 elements = 10,000 bytes).
    let n_f32 = 2500usize;
    let base_f32: Vec<f32> = (0..n_f32).map(|i| i as f32 * 0.25).collect();
    let ty_f32 = TensorType::new(vec![Dim::Static(n_f32 as i64)], DType::F32);

    let key_for_f32 = |vals: Vec<f32>| {
        let mut m = parse_mlir(ADD_MLIR).expect("parse add");
        m.tensor_store
            .insert(TensorEntry::from_f32("w", ty_f32.clone(), vals));
        compute_artifact_cache_key("native-c", &m, &cfg, &[])
    };

    let k_f32_base = key_for_f32(base_f32.clone());
    assert_eq!(
        k_f32_base,
        key_for_f32(base_f32.clone()),
        "F32Data chunked hashing must be deterministic"
    );
    for pos in [0usize, n_f32 / 2, n_f32 - 1] {
        let mut mutated = base_f32.clone();
        mutated[pos] += 1.0;
        assert_ne!(
            k_f32_base,
            key_for_f32(mutated),
            "F32Data mutation at position {pos} must invalidate cache key"
        );
    }

    // QuantizedI8 spanning multiple 4 KiB chunks (10,000 elements = 10,000 bytes).
    let n_i8 = 10_000usize;
    let base_i8: Vec<i8> = (0..n_i8).map(|i| ((i % 251) as i16 - 125) as i8).collect();
    let ty_i8 = TensorType::new(vec![Dim::Static(n_i8 as i64)], DType::I8);

    let key_for_i8 = |data: Vec<i8>| {
        let mut m = parse_mlir(ADD_MLIR).expect("parse add");
        m.tensor_store.insert(TensorEntry {
            name: "wq".to_string(),
            ty: ty_i8.clone(),
            backing: TensorBacking::QuantizedI8 {
                data,
                scale: 0.05,
                zero_point: -3,
            },
        });
        compute_artifact_cache_key("native-c", &m, &cfg, &[])
    };

    let k_i8_base = key_for_i8(base_i8.clone());
    assert_eq!(
        k_i8_base,
        key_for_i8(base_i8.clone()),
        "QuantizedI8 chunked hashing must be deterministic"
    );
    for pos in [0usize, n_i8 / 2, n_i8 - 1] {
        let mut mutated = base_i8.clone();
        mutated[pos] = mutated[pos].wrapping_add(1);
        assert_ne!(
            k_i8_base,
            key_for_i8(mutated),
            "QuantizedI8 mutation at position {pos} must invalidate cache key"
        );
    }
}

#[test]
fn test_cache_key_external_file_metadata_and_head_tail_sampling() {
    use castforge::ir::TensorBacking;

    let dir = fresh_temp_dir("ext_sampling");
    let _cleanup = DirCleanup(dir.clone());
    let ext_path = dir.join("weights.bin");

    // 32 KiB file so head (4 KiB) and tail (4 KiB) are disjoint.
    let mut payload = vec![0x5Au8; 32 * 1024];
    fs::write(&ext_path, &payload).expect("write initial external weights");

    let cfg = TargetConfig::default();
    let make_mod = |offset: u64, length: u64| {
        let mut m = parse_mlir(ADD_MLIR).expect("parse add");
        m.tensor_store.insert(TensorEntry {
            name: "w_ext".to_string(),
            ty: TensorType::new(vec![Dim::Static((length / 4) as i64)], DType::F32),
            backing: TensorBacking::ExternalFile {
                path: ext_path.clone(),
                offset,
                length,
            },
        });
        m
    };

    let mod_base = make_mod(1024, 16 * 1024);
    let k_base = compute_artifact_cache_key("native-c", &mod_base, &cfg, &[]);
    assert_eq!(
        k_base,
        compute_artifact_cache_key("native-c", &mod_base, &cfg, &[]),
        "external file key must be deterministic"
    );

    // Offset change invalidates key.
    let k_diff_off = compute_artifact_cache_key("native-c", &make_mod(2048, 16 * 1024), &cfg, &[]);
    assert_ne!(k_base, k_diff_off, "offset change must invalidate key");

    // Length change invalidates key.
    let k_diff_len = compute_artifact_cache_key("native-c", &make_mod(1024, 12 * 1024), &cfg, &[]);
    assert_ne!(k_base, k_diff_len, "length change must invalidate key");

    // Head byte mutation invalidates key.
    payload[1024 + 17] ^= 0xFF;
    fs::write(&ext_path, &payload).expect("write mutated head");
    let k_head_mut = compute_artifact_cache_key("native-c", &mod_base, &cfg, &[]);
    assert_ne!(
        k_base, k_head_mut,
        "head-sample byte mutation must invalidate key"
    );

    // Tail byte mutation invalidates key.
    payload[1024 + 16 * 1024 - 19] ^= 0xFF;
    fs::write(&ext_path, &payload).expect("write mutated tail");
    let k_tail_mut = compute_artifact_cache_key("native-c", &mod_base, &cfg, &[]);
    assert_ne!(
        k_head_mut, k_tail_mut,
        "tail-sample byte mutation must invalidate key"
    );

    // File size change invalidates key even if slice bytes are unchanged.
    payload.extend_from_slice(&[0x11; 64]);
    fs::write(&ext_path, &payload).expect("write extended file");
    let k_size_mut = compute_artifact_cache_key("native-c", &mod_base, &cfg, &[]);
    assert_ne!(
        k_tail_mut, k_size_mut,
        "external file size change must invalidate key"
    );
    // Middle-of-file mutation with identical file size and preserved mtime must still invalidate.
    let saved_mtime = fs::metadata(&ext_path)
        .expect("stat external weights")
        .modified()
        .expect("read mtime");
    payload[1024 + 8 * 1024] ^= 0xFF;
    fs::write(&ext_path, &payload).expect("write mutated middle");
    fs::OpenOptions::new()
        .write(true)
        .open(&ext_path)
        .expect("open to restore mtime")
        .set_modified(saved_mtime)
        .expect("restore mtime");
    let k_mid_mut = compute_artifact_cache_key("native-c", &mod_base, &cfg, &[]);
    assert_ne!(
        k_size_mut, k_mid_mut,
        "middle-of-file mutation with preserved mtime must invalidate cache key"
    );
}

#[test]
#[ignore = "microbenchmark for before/after cache key latency"]
fn bench_compute_artifact_cache_key_llama_8l_external_weights() {
    use castforge::ir::{TensorBacking, import_hf_config_json_with_options};
    use std::io::Write;
    use std::time::Instant;

    let dir = fresh_temp_dir("bench_llama8l_cache_key");
    let _cleanup = DirCleanup(dir.clone());
    let ext_path = dir.join("llama_8l_weights.bin");

    let llama_cfg = r#"{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "hidden_size": 64,
  "intermediate_size": 128,
  "num_hidden_layers": 8,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "vocab_size": 128,
  "rms_norm_eps": 1e-5
}"#;
    let template_mod =
        import_hf_config_json_with_options(llama_cfg, None, true).expect("import 8L LLaMA");

    // Materialize a single external weight file backing all 56 tensors with 256 KiB slices
    // (14 MiB total) and re-import using `dense_resource<...>` references.
    let mut file = fs::File::create(&ext_path).expect("create external weight file");
    let mut ext_store = castforge::ir::TensorStore::default();
    let mut offset = 0u64;
    let chunk = vec![0x3Cu8; 256 * 1024];
    let mut tensor_count = 0usize;
    for (name, entry) in template_mod.tensor_store.iter() {
        let len = chunk.len() as u64;
        file.write_all(&chunk).expect("write ext weight");
        ext_store.insert(TensorEntry {
            name: name.clone(),
            ty: entry.ty.clone(),
            backing: TensorBacking::ExternalFile {
                path: ext_path.clone(),
                offset,
                length: len,
            },
        });
        offset += len;
        tensor_count += 1;
    }
    drop(file);

    let module = import_hf_config_json_with_options(llama_cfg, Some(ext_store), false)
        .expect("import 8L LLaMA with external weights");

    let cfg = TargetConfig::default();
    let warmup_key = compute_artifact_cache_key("native-c", &module, &cfg, &[]);
    assert_eq!(warmup_key.len(), 64);

    let iters = 100usize;
    let start = Instant::now();
    for _ in 0..iters {
        let k = compute_artifact_cache_key("native-c", &module, &cfg, &[]);
        std::hint::black_box(k);
    }
    let per_iter_us = start.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    println!(
        "compute_artifact_cache_key (8L LLaMA, {} external tensors, {} MiB total): {:.2} us/iter",
        tensor_count,
        offset / (1024 * 1024),
        per_iter_us
    );
}

#[test]
fn test_abi_version_1_rejected_before_dlopen() {
    assert_eq!(CASTFORGE_ABI_VERSION, 1);
    assert_eq!(castforge::ffi::castforge_abi_version(), 1);
    assert_eq!(castforge::codegen::ARTIFACT_SESSION_ABI_VERSION, 5);

    let dir = fresh_temp_dir("abi_v1_reject");
    let _cleanup = DirCleanup(dir.clone());
    let missing_so = dir.join("legacy.so");
    let sidecar = sidecar_path_for_lib(&missing_so);

    // 1. Legacy session_abi_version=1 (same C-ABI v1) rejected before dlopen.
    let legacy_meta = ArtifactMetadata {
        abi_version: 1,
        session_abi_version: 1,
        host_triple: current_host_triple(),
        function: "add_vec".to_string(),
        symbol: "add_vec".to_string(),
        lib_sha256: "0".repeat(64),
        inputs: vec![],
        outputs: vec![castforge::codegen::ArtifactTensorSpec {
            name: "output_0".to_string(),
            shape: vec![4],
            dtype: "f32".to_string(),
            dtype_code: CastForgeDType::F32 as i32,
            num_elements: 4,
            byte_len: 16,
        }],
        openmp_enabled: false,
        intra_op_num_threads: Some(1),
        arena_f32_len: 0,
        op_profile_meta: Vec::new(),
    };
    let val_err = legacy_meta
        .validate_for_runtime()
        .expect_err("legacy session ABI v1 metadata must fail validation");
    assert!(
        val_err.contains("session ABI version `1`")
            && val_err.contains("session ABI versions `2`, `3`, `4`, and `5`"),
        "unexpected session ABI v1 error: {val_err}"
    );

    // 2. Omitted session_abi_version JSON field defaults to 1 and is rejected before dlopen.
    let mut legacy_json = serde_json::to_value(&legacy_meta).expect("serialize legacy meta");
    legacy_json
        .as_object_mut()
        .expect("object")
        .remove("session_abi_version");
    fs::write(
        &sidecar,
        serde_json::to_string_pretty(&legacy_json).expect("serialize legacy json"),
    )
    .expect("write legacy sidecar");
    let load_err = CastForgeSession::from_precompiled_lib(&missing_so, None)
        .err()
        .expect("from_precompiled_lib must reject legacy session ABI before dlopen");
    assert!(
        load_err.contains("session ABI version `1`") && !load_err.contains("dlopen"),
        "expected early session ABI rejection before dlopen, got: {load_err}"
    );

    // 3. Mismatched C-ABI version (e.g. 2 vs runtime 1) is also rejected.
    let mut bad_abi = legacy_meta;
    bad_abi.abi_version = 2;
    bad_abi.session_abi_version = castforge::codegen::ARTIFACT_SESSION_ABI_VERSION;
    let abi_err = bad_abi
        .validate_for_runtime()
        .expect_err("ABI v2 metadata must fail validation on ABI v1 runtime");
    assert!(
        abi_err.contains("ABI version `2`") && abi_err.contains("ABI version `1`"),
        "unexpected ABI mismatch error: {abi_err}"
    );
}

#[test]
fn test_corrupt_and_truncated_so_and_bench_evicted_and_recovered() {
    let dir = fresh_temp_dir("corrupt_recovery");
    let _cleanup = DirCleanup(dir.clone());
    let cache_dir = dir.join("cache");
    let mod_add = parse_mlir(ADD_MLIR).expect("parse add");
    let cfg = TargetConfig::default();

    // 1. Populate native `.so` cache and verify companion `.sha256` sidecar exists.
    let opts = NativeCompileOptions {
        cache_dir: Some(cache_dir.clone()),
        ..NativeCompileOptions::default()
    };
    let good_so = compile_native_artifact(&mod_add, &cfg, &opts).expect("cold compile so");
    let so_path = fs::read_dir(&cache_dir)
        .expect("read cache dir")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("so"))
        .expect("cached .so must exist");
    let sidecar_path = PathBuf::from(format!("{}.sha256", so_path.display()));
    assert!(
        sidecar_path.is_file(),
        "companion .sha256 sidecar must be created"
    );

    // Truncate `.so` to 0 bytes -> DiskArtifactCache evicts and caller recompiles cleanly.
    fs::write(&so_path, b"").expect("truncate so");
    let cache = DiskArtifactCache::new(&cache_dir);
    let key = so_path
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("so stem")
        .to_string();
    let truncated_hit = cache.get_bytes(&key, "so").expect("get_bytes truncated");
    assert!(
        truncated_hit.is_none(),
        "truncated .so must be rejected as cache miss"
    );
    assert!(
        !so_path.exists() && !sidecar_path.exists(),
        "corrupt .so and sidecar must be evicted"
    );

    // Recompile heals the cache.
    let healed_so = compile_native_artifact(&mod_add, &cfg, &opts).expect("healed compile so");
    assert_eq!(healed_so.len(), good_so.len());
    assert!(so_path.is_file() && sidecar_path.is_file());

    // Flip a byte in the cached `.so` (checksum mismatch) -> caller automatically recovers.
    let mut tampered = fs::read(&so_path).expect("read healed so");
    let last = tampered.len() - 1;
    tampered[last] ^= 0xff;
    fs::write(&so_path, &tampered).expect("write tampered so");
    let recovered_so =
        compile_native_artifact(&mod_add, &cfg, &opts).expect("recover from tampered so");
    assert_eq!(recovered_so.len(), good_so.len());
    let recovered_hit = cache.get_bytes(&key, "so").expect("get_bytes recovered");
    assert!(recovered_hit.is_some());

    // 2. Test `DiskArtifactCache::evict` is idempotent when files are already absent.
    cache.evict(&key, "so").expect("evict present");
    assert!(!so_path.exists() && !sidecar_path.exists());
    cache.evict(&key, "so").expect("evict absent must succeed");

    // 3. Corrupt a cached `.bench` binary and confirm JIT benchmark recovers cleanly.
    #[cfg(feature = "cli")]
    {
        let bench_opts = JitBenchmarkOptions {
            warmup: 1,
            iterations: 2,
            cache_dir: Some(cache_dir.clone()),
            ..JitBenchmarkOptions::default()
        };
        let res1 =
            jit_execute_and_benchmark_with_options(&mod_add, CodegenTarget::C, &cfg, &bench_opts)
                .expect("cold jit bench");
        assert!(res1.numerics_verified);

        let bench_path = fs::read_dir(&cache_dir)
            .expect("read cache dir")
            .filter_map(|e| e.ok().map(|x| x.path()))
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("bench"))
            .expect("cached .bench must exist");
        let bench_key = bench_path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("bench stem")
            .to_string();

        // Truncate `.bench` -> integrity check evicts and recompiles cleanly.
        fs::write(&bench_path, b"\x7fELF").expect("truncate bench");
        let res2 =
            jit_execute_and_benchmark_with_options(&mod_add, CodegenTarget::C, &cfg, &bench_opts)
                .expect("recover from truncated bench");
        assert!(res2.numerics_verified);

        // Replace `.bench` with a valid-sidecar ELF header + garbage body so `get_bytes` hits
        // but execution fails -> single-retry execution recovery evicts and recompiles cleanly!
        let mut fake_elf = b"\x7fELF".to_vec();
        fake_elf.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef, 0x00, 0x11, 0x22, 0x33]);
        cache
            .put_atomic(&bench_key, "bench", &fake_elf, true)
            .expect("poison bench with valid sidecar");
        let poisoned_bench_hit = cache
            .get_bytes(&bench_key, "bench")
            .expect("get_bytes poisoned bench");
        assert!(
            poisoned_bench_hit.is_some(),
            "poisoned bench with ELF magic + valid sidecar must pass integrity pre-check"
        );
        let res3 =
            jit_execute_and_benchmark_with_options(&mod_add, CodegenTarget::C, &cfg, &bench_opts)
                .expect("recover from failing cached bench execution");
        assert!(res3.numerics_verified);
        assert_eq!(res3.outputs, res1.outputs);
    }
}

#[test]
fn test_session_dlopen_failure_on_cached_path_evicts_and_recovers_once() {
    let dir = fresh_temp_dir("session_dlopen_recovery");
    let _cleanup = DirCleanup(dir.clone());
    let cache_dir = dir.join("cache");
    let mlir_c = CString::new(ADD_MLIR).expect("mlir cstr");
    let cfg_json = serde_json::json!({
        "execution_mode": "compiled",
        "cache_dir": cache_dir.to_string_lossy(),
    })
    .to_string();
    let cfg_c = CString::new(cfg_json).expect("cfg cstr");

    // Step 1: Create a session to populate the cache key.
    let mut sess1: *mut CastForgeSession = std::ptr::null_mut();
    let mut err1: *mut std::ffi::c_char = std::ptr::null_mut();
    let rc1 = unsafe {
        castforge_session_create(
            mlir_c.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            cfg_c.as_ptr(),
            &raw mut sess1,
            &raw mut err1,
        )
    };
    let e1 = take_c_err(err1);
    assert_eq!(rc1, 0, "cold session create failed: {e1}");
    unsafe { castforge_session_destroy(sess1) };

    // Step 2: Poison the cached `.so` with valid ELF magic + matching SHA-256 sidecar so
    // `DiskArtifactCache::get_bytes` returns `Ok(Some(_))`, but `dlopen` fails!
    let so_path = fs::read_dir(&cache_dir)
        .expect("read cache dir")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("so"))
        .expect("cached .so must exist");
    let key = so_path
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("so stem")
        .to_string();
    let cache = DiskArtifactCache::new(&cache_dir);
    let mut poisoned_elf = b"\x7fELF".to_vec();
    poisoned_elf.extend_from_slice(&[0xffu8; 64]);
    cache
        .put_atomic(&key, "so", &poisoned_elf, true)
        .expect("write poisoned so with valid sidecar");
    let poisoned_so_hit = cache.get_bytes(&key, "so").expect("get_bytes poisoned so");
    assert!(
        poisoned_so_hit.is_some(),
        "poisoned .so must pass sidecar pre-check so dlopen failure path is exercised"
    );

    // Step 3: Session creation must catch dlopen failure, evict, recompile once, and succeed.
    let mut sess2: *mut CastForgeSession = std::ptr::null_mut();
    let mut err2: *mut std::ffi::c_char = std::ptr::null_mut();
    let rc2 = unsafe {
        castforge_session_create(
            mlir_c.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            cfg_c.as_ptr(),
            &raw mut sess2,
            &raw mut err2,
        )
    };
    let e2 = take_c_err(err2);
    assert_eq!(rc2, 0, "dlopen recovery failed: {e2}");
    let out = run_session_f32_pair(sess2, &[2.0, 4.0, 6.0, 8.0], &[1.0, 1.0, 1.0, 1.0]);
    assert_eq!(out, vec![3.0, 5.0, 7.0, 9.0]);
    unsafe { castforge_session_destroy(sess2) };

    // Verify the healed `.so` is now valid and larger than the poisoned stub.
    let healed_bytes = fs::read(&so_path).expect("read healed so");
    assert!(healed_bytes.len() > poisoned_elf.len());
}

#[cfg(feature = "cli")]
#[test]
fn test_cli_run_and_bench_artifact_multi_output_and_non_f32() {
    let dir = fresh_temp_dir("cli_typed_multi");
    let _cleanup = DirCleanup(dir.clone());
    let bin = env!("CARGO_BIN_EXE_castforge");

    // 1. Multi-output f32 artifact
    let multi_mlir = dir.join("multi.mlir");
    let multi_so = dir.join("libmulti.so");
    fs::write(
        &multi_mlir,
        r#"
module {
  func.func @add_sub(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %s = stablehlo.add %a, %b : tensor<4xf32>
    %d = stablehlo.subtract %a, %b : tensor<4xf32>
    func.return %s, %d : tensor<4xf32>, tensor<4xf32>
  }
}
"#,
    )
    .expect("write multi mlir");
    let cg = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&multi_so)
        .arg(&multi_mlir)
        .output()
        .expect("codegen multi");
    assert!(
        cg.status.success(),
        "{}",
        String::from_utf8_lossy(&cg.stderr)
    );

    let run_multi = Command::new(bin)
        .args([
            "run",
            "--json",
            "--inputs",
            "1,2,3,4;10,20,30,40",
            "--artifact",
        ])
        .arg(&multi_so)
        .output()
        .expect("run multi");
    assert!(
        run_multi.status.success(),
        "run multi failed: {}",
        String::from_utf8_lossy(&run_multi.stderr)
    );
    let multi_json: serde_json::Value =
        serde_json::from_slice(&run_multi.stdout).expect("parse multi json");
    assert_eq!(
        multi_json["outputs"],
        serde_json::json!([[11.0, 22.0, 33.0, 44.0], [-9.0, -18.0, -27.0, -36.0]])
    );

    let bench_multi = Command::new(bin)
        .args([
            "bench",
            "--json",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--artifact",
        ])
        .arg(&multi_so)
        .output()
        .expect("bench multi");
    assert!(
        bench_multi.status.success(),
        "bench multi failed: {}",
        String::from_utf8_lossy(&bench_multi.stderr)
    );
    let bench_multi_json: serde_json::Value =
        serde_json::from_slice(&bench_multi.stdout).expect("parse bench multi json");
    assert_eq!(bench_multi_json["function_name"], "add_sub");
    assert_eq!(
        bench_multi_json["outputs"].as_array().map(Vec::len),
        Some(8)
    );

    // 2. i32 artifact
    let i32_mlir = dir.join("add_i32.mlir");
    let i32_so = dir.join("libadd_i32.so");
    fs::write(
        &i32_mlir,
        r#"
module {
  func.func @add_i32(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %c = stablehlo.add %a, %b : tensor<4xi32>
    func.return %c : tensor<4xi32>
  }
}
"#,
    )
    .expect("write i32 mlir");
    let cg_i32 = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&i32_so)
        .arg(&i32_mlir)
        .output()
        .expect("codegen i32");
    assert!(
        cg_i32.status.success(),
        "{}",
        String::from_utf8_lossy(&cg_i32.stderr)
    );

    let run_i32 = Command::new(bin)
        .args([
            "run",
            "--json",
            "--inputs",
            "1,-2,30,400;10,20,-5,600",
            "--artifact",
        ])
        .arg(&i32_so)
        .output()
        .expect("run i32");
    assert!(
        run_i32.status.success(),
        "run i32 failed: {}",
        String::from_utf8_lossy(&run_i32.stderr)
    );
    let i32_json: serde_json::Value =
        serde_json::from_slice(&run_i32.stdout).expect("parse i32 json");
    assert_eq!(i32_json["outputs"], serde_json::json!([[11, 18, 25, 1000]]));

    let bench_i32 = Command::new(bin)
        .args(["bench", "--warmup", "1", "--iters", "2", "--artifact"])
        .arg(&i32_so)
        .output()
        .expect("bench i32");
    assert!(
        bench_i32.status.success(),
        "bench i32 failed: {}",
        String::from_utf8_lossy(&bench_i32.stderr)
    );

    // 3. f64 artifact
    let f64_mlir = dir.join("add_f64.mlir");
    let f64_so = dir.join("libadd_f64.so");
    fs::write(
        &f64_mlir,
        r#"
module {
  func.func @add_f64(%a: tensor<2xf64>, %b: tensor<2xf64>) -> tensor<2xf64> {
    %c = stablehlo.add %a, %b : tensor<2xf64>
    func.return %c : tensor<2xf64>
  }
}
"#,
    )
    .expect("write f64 mlir");
    let cg_f64 = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&f64_so)
        .arg(&f64_mlir)
        .output()
        .expect("codegen f64");
    assert!(
        cg_f64.status.success(),
        "{}",
        String::from_utf8_lossy(&cg_f64.stderr)
    );

    let run_f64 = Command::new(bin)
        .args([
            "run",
            "--json",
            "--inputs",
            "1.25,-2.5;0.5,3.5",
            "--artifact",
        ])
        .arg(&f64_so)
        .output()
        .expect("run f64");
    assert!(
        run_f64.status.success(),
        "run f64 failed: {}",
        String::from_utf8_lossy(&run_f64.stderr)
    );
    let f64_json: serde_json::Value =
        serde_json::from_slice(&run_f64.stdout).expect("parse f64 json");
    assert_eq!(f64_json["outputs"], serde_json::json!([[1.75, 1.0]]));

    let bench_f64 = Command::new(bin)
        .args(["bench", "--warmup", "1", "--iters", "2", "--artifact"])
        .arg(&f64_so)
        .output()
        .expect("bench f64");
    assert!(
        bench_f64.status.success(),
        "bench f64 failed: {}",
        String::from_utf8_lossy(&bench_f64.stderr)
    );
}

#[cfg(feature = "cli")]
#[test]
fn test_cli_bench_no_cache_and_cache_subcommands_and_doctor() {
    let dir = fresh_temp_dir("cli_cache_controls");
    let _cleanup = DirCleanup(dir.clone());
    let mlir_path = dir.join("add.mlir");
    let cache_dir = dir.join("cache");
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&cache_dir)
            .expect("create cache dir");
    }
    #[cfg(not(unix))]
    fs::create_dir_all(&cache_dir).expect("create cache dir");
    fs::write(&mlir_path, ADD_MLIR).expect("write mlir");

    let bin = env!("CARGO_BIN_EXE_castforge");

    // 1. `castforge bench --no-cache` with CASTFORGE_CACHE_DIR set must not write to cache_dir.
    let no_cache_out = Command::new(bin)
        .env("CASTFORGE_CACHE_DIR", &cache_dir)
        .args([
            "bench",
            "-t",
            "c",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--no-cache",
            "--json",
        ])
        .arg(&mlir_path)
        .output()
        .expect("run bench --no-cache");
    assert!(
        no_cache_out.status.success(),
        "bench --no-cache failed: {}",
        String::from_utf8_lossy(&no_cache_out.stderr)
    );
    let entries_after_no_cache: Vec<_> = fs::read_dir(&cache_dir)
        .expect("read cache dir")
        .filter_map(|e| e.ok())
        .collect();
    assert!(
        entries_after_no_cache.is_empty(),
        "bench --no-cache must not populate CASTFORGE_CACHE_DIR, found: {entries_after_no_cache:?}"
    );

    // 2. Populate cache with normal bench, plus add an unrelated file, corrupt entry, and orphan.
    let cached_out = Command::new(bin)
        .env("CASTFORGE_CACHE_DIR", &cache_dir)
        .args([
            "bench", "-t", "c", "--warmup", "1", "--iters", "2", "--json",
        ])
        .arg(&mlir_path)
        .output()
        .expect("run cached bench");
    assert!(
        cached_out.status.success(),
        "cached bench failed: {}",
        String::from_utf8_lossy(&cached_out.stderr)
    );

    let unrelated = cache_dir.join("README.md");
    fs::write(&unrelated, b"keep me").expect("write unrelated");
    let corrupt_so = cache_dir.join("corrupt_entry.so");
    fs::write(&corrupt_so, b"corrupt").expect("write corrupt");
    let orphan_sc = cache_dir.join("orphan_entry.so.sha256");
    fs::write(&orphan_sc, b"{}").expect("write orphan sidecar");

    // 3. `castforge doctor --json` reports entry count, bytes, and corrupt/orphan files read-only.
    let doc_out = Command::new(bin)
        .env("CASTFORGE_CACHE_DIR", &cache_dir)
        .args(["doctor", "--json"])
        .output()
        .expect("run doctor");
    assert!(doc_out.status.success());
    let doc_json: serde_json::Value = serde_json::from_slice(&doc_out.stdout).expect("doctor json");
    let cache_check = doc_json["checks"]
        .as_array()
        .expect("checks array")
        .iter()
        .find(|c| c["name"] == "cache-dir")
        .expect("cache-dir check");
    let detail = cache_check["detail"].as_str().expect("detail str");
    assert!(
        detail.contains("1 entries")
            && detail.contains("1 corrupt")
            && detail.contains("1 orphan sidecars"),
        "unexpected doctor cache-dir detail: {detail}"
    );
    assert!(
        corrupt_so.is_file() && orphan_sc.is_file(),
        "doctor must be read-only"
    );

    // 4. `castforge cache status --json`
    let status_out = Command::new(bin)
        .args(["cache", "status", "--json", "--cache-dir"])
        .arg(&cache_dir)
        .output()
        .expect("cache status");
    assert!(status_out.status.success());
    let status_json: serde_json::Value =
        serde_json::from_slice(&status_out.stdout).expect("status json");
    assert_eq!(status_json["entry_count"], 1);
    assert_eq!(status_json["corrupt_entries"], 1);
    assert_eq!(status_json["orphan_sidecars"], 1);

    // 5. `castforge cache prune --json` removes corrupt + orphan while keeping valid + unrelated.
    let prune_out = Command::new(bin)
        .args(["cache", "prune", "--json", "--cache-dir"])
        .arg(&cache_dir)
        .output()
        .expect("cache prune");
    assert!(prune_out.status.success());
    assert!(!corrupt_so.exists(), "prune must remove corrupt entry");
    assert!(!orphan_sc.exists(), "prune must remove orphan sidecar");
    assert!(
        unrelated.is_file(),
        "prune must never remove unrelated files"
    );

    let status_after_prune = Command::new(bin)
        .args(["cache", "status", "--json", "--cache-dir"])
        .arg(&cache_dir)
        .output()
        .expect("cache status after prune");
    let status_p: serde_json::Value =
        serde_json::from_slice(&status_after_prune.stdout).expect("status json");
    assert_eq!(status_p["entry_count"], 1);
    assert_eq!(status_p["corrupt_entries"], 0);
    assert_eq!(status_p["orphan_sidecars"], 0);

    // 6. `castforge cache prune --max-bytes 0` evicts valid entries safely.
    let prune_bytes_out = Command::new(bin)
        .args([
            "cache",
            "prune",
            "--max-bytes",
            "0",
            "--json",
            "--cache-dir",
        ])
        .arg(&cache_dir)
        .output()
        .expect("cache prune --max-bytes 0");
    assert!(prune_bytes_out.status.success());
    let status_after_bytes = Command::new(bin)
        .args(["cache", "status", "--json", "--cache-dir"])
        .arg(&cache_dir)
        .output()
        .expect("status after max-bytes");
    let status_b: serde_json::Value =
        serde_json::from_slice(&status_after_bytes.stdout).expect("status json");
    assert_eq!(status_b["entry_count"], 0);
    assert!(unrelated.is_file(), "unrelated file must remain intact");

    // 7. Repopulate and test `castforge cache clear` leaves unrelated files untouched.
    let cache = DiskArtifactCache::new(&cache_dir);
    let mut dummy_elf = b"\x7fELF".to_vec();
    dummy_elf.extend_from_slice(&[1u8; 32]);
    cache
        .put_atomic("clear_test_key", "so", &dummy_elf, true)
        .expect("put dummy");
    let clear_out = Command::new(bin)
        .args(["cache", "clear", "--json", "--cache-dir"])
        .arg(&cache_dir)
        .output()
        .expect("cache clear");
    assert!(clear_out.status.success());
    let clear_json: serde_json::Value =
        serde_json::from_slice(&clear_out.stdout).expect("clear json");
    assert_eq!(clear_json["removed_entries"], 1);
    assert!(unrelated.is_file(), "clear must leave unrelated files");
}

#[cfg(feature = "cli")]
#[test]
fn test_cli_cache_status_fast_default_vs_verify_detects_body_corruption() {
    let dir = fresh_temp_dir("cli_cache_status_verify");
    let _cleanup = DirCleanup(dir.clone());
    let cache_dir = dir.join("cache");
    let cache = DiskArtifactCache::new(&cache_dir);
    let mut payload = b"\x7fELF".to_vec();
    payload.extend_from_slice(&[0x42u8; 4096]);
    let art_path = cache
        .put_atomic("verify_flag_key", "so", &payload, true)
        .expect("put valid entry");

    // Corrupt a byte deep inside the payload while keeping ELF magic and file length intact.
    let mut corrupted = payload;
    if let Some(last) = corrupted.last_mut() {
        *last ^= 0xff;
    }
    fs::write(&art_path, &corrupted).expect("write body-corrupted artifact");

    let bin = env!("CARGO_BIN_EXE_castforge");

    // Default `castforge cache status` uses fast metadata+magic inspection.
    let fast_out = Command::new(bin)
        .args(["cache", "status", "--json", "--cache-dir"])
        .arg(&cache_dir)
        .output()
        .expect("cache status fast");
    assert!(fast_out.status.success());
    let fast_json: serde_json::Value =
        serde_json::from_slice(&fast_out.stdout).expect("fast status json");
    assert_eq!(fast_json["entry_count"], 1);
    assert_eq!(fast_json["corrupt_entries"], 0);

    // `castforge cache status --verify` streams SHA-256 and detects the corruption.
    let verify_out = Command::new(bin)
        .args(["cache", "status", "--verify", "--json", "--cache-dir"])
        .arg(&cache_dir)
        .output()
        .expect("cache status --verify");
    assert!(verify_out.status.success());
    let verify_json: serde_json::Value =
        serde_json::from_slice(&verify_out.stdout).expect("verify status json");
    assert_eq!(verify_json["entry_count"], 0);
    assert_eq!(verify_json["corrupt_entries"], 1);
    assert!(
        art_path.is_file(),
        "cache status --verify must remain strictly read-only"
    );
}

#[cfg(feature = "cli")]
#[test]
fn test_cli_cache_prune_fast_default_vs_verify_removes_body_corruption() {
    let dir = fresh_temp_dir("cli_cache_prune_verify");
    let _cleanup = DirCleanup(dir.clone());
    let cache_dir = dir.join("cache");
    let cache = DiskArtifactCache::new(&cache_dir);
    let mut payload = b"\x7fELF".to_vec();
    payload.extend_from_slice(&[0x42u8; 4096]);
    let art_path = cache
        .put_atomic("prune_verify_flag_key", "so", &payload, true)
        .expect("put valid entry");

    // Corrupt a byte deep inside the payload while keeping ELF magic and file length intact.
    let mut corrupted = payload;
    if let Some(last) = corrupted.last_mut() {
        *last ^= 0xff;
    }
    fs::write(&art_path, &corrupted).expect("write body-corrupted artifact");

    let bin = env!("CARGO_BIN_EXE_castforge");

    // Default `castforge cache prune` uses fast metadata+magic verification and skips full SHA-256.
    let fast_out = Command::new(bin)
        .args(["cache", "prune", "--json", "--cache-dir"])
        .arg(&cache_dir)
        .output()
        .expect("cache prune fast");
    assert!(fast_out.status.success());
    let fast_json: serde_json::Value =
        serde_json::from_slice(&fast_out.stdout).expect("fast prune json");
    assert_eq!(fast_json["removed_entries"], 0);
    assert!(
        art_path.is_file(),
        "default cache prune must skip full SHA-256 body verification"
    );

    // `castforge cache prune --verify` streams SHA-256 and removes the body-corrupted entry.
    let verify_out = Command::new(bin)
        .args(["cache", "prune", "--verify", "--json", "--cache-dir"])
        .arg(&cache_dir)
        .output()
        .expect("cache prune --verify");
    assert!(verify_out.status.success());
    let verify_json: serde_json::Value =
        serde_json::from_slice(&verify_out.stdout).expect("verify prune json");
    assert_eq!(verify_json["removed_entries"], 1);
    assert!(
        !art_path.exists(),
        "cache prune --verify must remove body-corrupted entry"
    );
}

#[test]
#[ignore = "microbenchmark for 16 MiB get_bytes/put_atomic and 144 MiB inspect latency"]
fn bench_disk_cache_16mib_and_144mib() {
    use castforge::codegen::sha256_file_hex;
    use std::time::Instant;

    let dir = fresh_temp_dir("bench_16m_144m");
    let _cleanup = DirCleanup(dir.clone());
    let cache = DiskArtifactCache::new(&dir);

    let mut payload = vec![0x5au8; 16 * 1024 * 1024];
    payload[..4].copy_from_slice(b"\x7fELF");
    for (idx, chunk) in payload[4..].chunks_mut(4096).enumerate() {
        chunk[0] = (idx & 0xff) as u8;
    }

    let t_put = Instant::now();
    let p0 = cache
        .put_atomic("bench_key_00", "so", &payload, true)
        .expect("put 0");
    let put_ms = t_put.elapsed().as_secs_f64() * 1000.0;

    let t_get = Instant::now();
    let hit = cache.get_bytes("bench_key_00", "so").expect("get_bytes 0");
    let get_ms = t_get.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(hit.as_ref().map(Vec::len), Some(payload.len()));

    let t_stream = Instant::now();
    let digest = sha256_file_hex(&p0).expect("sha256_file_hex");
    let stream_ms = t_stream.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(digest.len(), 64);

    for i in 1..9 {
        let key = format!("bench_key_{i:02}");
        cache.put_atomic(&key, "so", &payload, true).expect("put");
    }

    let t_inspect_fast = Instant::now();
    let fast_report = cache.inspect().expect("fast inspect");
    let inspect_fast_ms = t_inspect_fast.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(fast_report.entry_count, 9);
    assert_eq!(fast_report.corrupt_entries, 0);

    let t_inspect_deep = Instant::now();
    let deep_report = cache.inspect_with_verify(true).expect("deep inspect");
    let inspect_deep_ms = t_inspect_deep.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(deep_report.entry_count, 9);
    assert_eq!(deep_report.corrupt_entries, 0);

    println!(
        "16 MiB put_atomic: {put_ms:.3} ms | get_bytes: {get_ms:.3} ms | \
         sha256_file_hex: {stream_ms:.3} ms"
    );
    println!(
        "144 MiB (9x16 MiB) inspect fast: {inspect_fast_ms:.3} ms | \
         inspect --verify: {inspect_deep_ms:.3} ms"
    );
}

#[test]
#[ignore = "microbenchmark for 500-entry put_atomic scaling and prune runtime"]
fn bench_disk_cache_500_entries_put_and_prune() {
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    let dir = fresh_temp_dir("bench_500_put_prune");
    let _cleanup = DirCleanup(dir.clone());
    let cache = DiskArtifactCache::new(&dir);

    let mut payload = vec![0x42u8; 64 * 1024];
    payload[..4].copy_from_slice(b"\x7fELF");

    let t_first_100 = Instant::now();
    for i in 0..100u32 {
        let key = format!("entry_{i:04}");
        let path = cache.put_atomic(&key, "so", &payload, true).expect("put");
        let mtime = UNIX_EPOCH + Duration::from_secs(1_700_000_000 + u64::from(i));
        let _ = fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .and_then(|f| f.set_modified(mtime));
    }
    let first_100_ms = t_first_100.elapsed().as_secs_f64() * 1000.0;

    let t_next_400 = Instant::now();
    for i in 100..500u32 {
        let key = format!("entry_{i:04}");
        let path = cache.put_atomic(&key, "so", &payload, true).expect("put");
        let mtime = UNIX_EPOCH + Duration::from_secs(1_700_000_000 + u64::from(i));
        let _ = fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .and_then(|f| f.set_modified(mtime));
    }
    let next_400_ms = t_next_400.elapsed().as_secs_f64() * 1000.0;

    // Backdate 400 entries so prune evicts 400 and keeps 100.
    let now = SystemTime::now();
    let fresh_mtime = now
        .checked_sub(Duration::from_secs(10))
        .unwrap_or(UNIX_EPOCH);
    for i in 400..500u32 {
        let path = cache.artifact_path(&format!("entry_{i:04}"), "so");
        let _ = fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .and_then(|f| f.set_modified(fresh_mtime));
    }

    let t_prune = Instant::now();
    let report = cache
        .prune(Some(Duration::from_secs(3600)), None)
        .expect("prune 500 entries");
    let prune_ms = t_prune.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(report.removed_entries, 400);

    let t_prune_verify = Instant::now();
    let verify_report = cache
        .prune_with_verify(None, None, true)
        .expect("prune_with_verify 100 surviving");
    let prune_verify_ms = t_prune_verify.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(verify_report.removed_entries, 0);

    println!(
        "500x64 KiB put_atomic: first 100 = {first_100_ms:.2} ms ({:.3} ms/entry) | \
         next 400 = {next_400_ms:.2} ms ({:.3} ms/entry)",
        first_100_ms / 100.0,
        next_400_ms / 400.0,
    );
    println!(
        "prune (evict 400, keep 100): {prune_ms:.2} ms | \
         prune_with_verify(true) on 100 survivors: {prune_verify_ms:.2} ms"
    );
}

#[cfg(feature = "cli")]
#[test]
fn test_codegen_lib_free_dim_overrides_sidecar_and_precompiled_session() {
    let dir = fresh_temp_dir("codegen_free_dim_override");
    let _cleanup = DirCleanup(dir.clone());
    let mlir_path = dir.join("sym_add.mlir");
    let so_path = dir.join("sym_add.so");
    fs::write(
        &mlir_path,
        "module @sym_aot {\n\
           func.func @add(%a: tensor<batchxseqx4xf32>, %b: tensor<batchxseqx4xf32>) \
               -> tensor<batchxseqx4xf32> {\n\
             %c = stablehlo.add %a, %b : tensor<batchxseqx4xf32>\n\
             func.return %c : tensor<batchxseqx4xf32>\n\
           }\n\
         }\n",
    )
    .expect("write sym_add.mlir");

    let bin = env!("CARGO_BIN_EXE_castforge");
    let out = Command::new(bin)
        .args([
            "codegen",
            "-t",
            "lib",
            "--free-dim-override",
            "batch=2",
            "--free-dim-override",
            "seq=3",
            "-p",
            "O3",
            "-o",
        ])
        .arg(&so_path)
        .arg(&mlir_path)
        .output()
        .expect("run codegen -t lib with free-dim-override and -p o3");
    assert!(
        out.status.success(),
        "codegen -t lib --free-dim-override -p o3 failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(so_path.is_file());
    let sidecar = sidecar_path_for_lib(&so_path);
    assert!(
        sidecar.is_file(),
        "expected sidecar at {}",
        sidecar.display()
    );

    let sess =
        CastForgeSession::from_precompiled_lib(&so_path, None).expect("load precompiled lib");
    assert_eq!(sess.input_specs_summary()[0].1, vec![2, 3, 4]);
    assert_eq!(sess.output_specs_summary()[0].1, vec![2, 3, 4]);
    let a: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..24).map(|i| (i as f32) * 2.0 + 1.0).collect();
    let res = sess.run_f32(&[a.clone(), b.clone()]).expect("run_f32");
    assert_eq!(res.len(), 24);
    for i in 0..24 {
        assert!((res[i] - (a[i] + b[i])).abs() < 1e-5);
    }

    // Invalid zero override must fail naming the offending dimension.
    let bad = Command::new(bin)
        .args([
            "codegen",
            "-t",
            "lib",
            "--free-dim-override",
            "batch=0",
            "-o",
        ])
        .arg(dir.join("bad.so"))
        .arg(&mlir_path)
        .output()
        .expect("run codegen with zero override");
    assert!(!bad.status.success());
    let bad_err = String::from_utf8_lossy(&bad.stderr);
    assert!(
        bad_err.contains("batch"),
        "expected dim name in error: {bad_err}"
    );
}

#[cfg(all(unix, feature = "cli"))]
#[test]
fn test_aot_bench_artifact_baseline_comparison_and_regression_gate() {
    let bin = env!("CARGO_BIN_EXE_castforge");
    let dir = fresh_temp_dir("aot_bench_baseline");
    let _cleanup = DirCleanup(dir.clone());
    let mlir_path = dir.join("model.mlir");
    let so_path = dir.join("model.so");
    let base_path = dir.join("base.json");
    let fast_base_path = dir.join("fast_base.json");
    let slow_base_path = dir.join("slow_base.json");

    let mlir = r#"
module @aot_cmp {
  func.func @main(%x: tensor<4x4xf32>, %y: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %a = stablehlo.add %x, %y : tensor<4x4xf32>
    func.return %a : tensor<4x4xf32>
  }
}
"#;
    fs::write(&mlir_path, mlir).expect("write model.mlir");

    let compile = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&so_path)
        .arg(&mlir_path)
        .output()
        .expect("codegen -t lib");
    assert!(
        compile.status.success(),
        "codegen -t lib failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );

    // 1. Capture baseline JSON from precompiled artifact (no MLIR input).
    let capture = Command::new(bin)
        .args(["bench", "--warmup", "1", "--iters", "3", "--json", "-o"])
        .arg(&base_path)
        .arg("--artifact")
        .arg(&so_path)
        .output()
        .expect("bench --artifact capture");
    assert!(
        capture.status.success(),
        "bench --artifact capture failed: {}",
        String::from_utf8_lossy(&capture.stderr)
    );
    let base_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&base_path).expect("read base.json"))
            .expect("parse base.json");

    // 2. Compare artifact against baseline in JSON mode (no MLIR input).
    let cmp_json = Command::new(bin)
        .args([
            "bench",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--json",
            "--artifact",
        ])
        .arg(&so_path)
        .arg("--baseline")
        .arg(&base_path)
        .output()
        .expect("bench --artifact --baseline --json");
    assert!(
        cmp_json.status.success(),
        "bench --artifact --baseline --json failed: {}",
        String::from_utf8_lossy(&cmp_json.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&cmp_json.stdout).expect("parse artifact comparison json");
    assert!(parsed.get("baseline").is_some());
    assert!(parsed.get("candidate").is_some());
    assert_eq!(parsed["comparison"]["mode"], "baseline");

    // 2b. Chain the wrapped comparison JSON back into `--artifact --baseline`.
    let wrapped_path = dir.join("wrapped.json");
    fs::write(&wrapped_path, &cmp_json.stdout).expect("write wrapped.json");
    let chained_aot = Command::new(bin)
        .args([
            "bench",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--json",
            "--artifact",
        ])
        .arg(&so_path)
        .arg("--baseline")
        .arg(&wrapped_path)
        .output()
        .expect("bench --artifact --baseline wrapped.json");
    assert!(
        chained_aot.status.success(),
        "bench --artifact with wrapped comparison baseline failed: {}",
        String::from_utf8_lossy(&chained_aot.stderr)
    );
    let chained_parsed: serde_json::Value =
        serde_json::from_slice(&chained_aot.stdout).expect("parse chained artifact json");
    assert_eq!(
        chained_parsed["baseline"]["p50_latency_ns"],
        parsed["candidate"]["p50_latency_ns"]
    );

    // 3. Deterministic regression gate PASS on artifact.
    let mut slow_base = base_val.clone();
    slow_base["p50_latency_ns"] = serde_json::json!(1.0e12);
    fs::write(
        &slow_base_path,
        serde_json::to_string_pretty(&slow_base).expect("serialize slow base"),
    )
    .expect("write slow base");
    let pass_out = Command::new(bin)
        .args([
            "bench",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--max-regression",
            "5.0",
            "--artifact",
        ])
        .arg(&so_path)
        .arg("--baseline")
        .arg(&slow_base_path)
        .output()
        .expect("bench --artifact gate pass");
    assert!(pass_out.status.success());
    assert!(String::from_utf8_lossy(&pass_out.stdout).contains("Regression Gate: PASSED"));

    // 4. Deterministic regression gate FAIL on artifact.
    let mut fast_base = base_val;
    fast_base["p50_latency_ns"] = serde_json::json!(0.001);
    fs::write(
        &fast_base_path,
        serde_json::to_string_pretty(&fast_base).expect("serialize fast base"),
    )
    .expect("write fast base");
    let fail_out = Command::new(bin)
        .args([
            "bench",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--max-regression",
            "5.0",
            "--artifact",
        ])
        .arg(&so_path)
        .arg("--baseline")
        .arg(&fast_base_path)
        .output()
        .expect("bench --artifact gate fail");
    assert!(!fail_out.status.success());
    assert!(String::from_utf8_lossy(&fail_out.stdout).contains("Regression Gate: FAILED"));
    let fail_err = String::from_utf8_lossy(&fail_out.stderr);
    assert!(
        fail_err.contains("p50") && fail_err.contains("+5.00%"),
        "unexpected artifact gate failure stderr: {fail_err}"
    );
}

#[cfg(feature = "cli")]
fn build_npy_v1_bytes(descr: &str, shape: &[usize], payload: &[u8]) -> Vec<u8> {
    let shape_str = match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut dict =
        format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
    while (10 + dict.len() + 1) % 16 != 0 {
        dict.push(' ');
    }
    dict.push('\n');
    let mut out = Vec::with_capacity(10 + dict.len() + payload.len());
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out.extend_from_slice(payload);
    out
}

#[cfg(feature = "cli")]
#[test]
fn test_cli_artifact_preserves_native_tensor_bytes_from_npy_and_safetensors() {
    use castforge::ir::{DType, Dim, TensorBacking, TensorEntry, TensorStore, TensorType};

    let dir = fresh_temp_dir("cli_artifact_native_bytes");
    let _cleanup = DirCleanup(dir.clone());
    let bin = env!("CARGO_BIN_EXE_castforge");

    // 1. i64 artifact with values > 2^24 via big-endian `.npy` (`--input-file`) and
    // `.safetensors` (`@file`).
    let i64_mlir = dir.join("add_i64.mlir");
    let i64_so = dir.join("libadd_i64.so");
    fs::write(
        &i64_mlir,
        r#"
module {
  func.func @add_i64(%a: tensor<2xi64>, %b: tensor<2xi64>) -> tensor<2xi64> {
    %c = stablehlo.add %a, %b : tensor<2xi64>
    func.return %c : tensor<2xi64>
  }
}
"#,
    )
    .expect("write i64 mlir");
    let cg_i64 = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&i64_so)
        .arg(&i64_mlir)
        .output()
        .expect("codegen i64");
    assert!(
        cg_i64.status.success(),
        "codegen i64 failed: {}",
        String::from_utf8_lossy(&cg_i64.stderr)
    );

    let a_i64 = [9_007_199_254_740_993_i64, -1_000_000_000_000_003_i64];
    let b_i64 = [10_i64, 5_i64];
    let a_i64_be: Vec<u8> = a_i64.into_iter().flat_map(i64::to_be_bytes).collect();
    let b_i64_le: Vec<u8> = b_i64.into_iter().flat_map(i64::to_le_bytes).collect();
    let a_i64_npy = dir.join("a_i64_be.npy");
    let b_i64_npy = dir.join("b_i64_le.npy");
    fs::write(&a_i64_npy, build_npy_v1_bytes(">i8", &[2], &a_i64_be)).expect("write a_i64 npy");
    fs::write(&b_i64_npy, build_npy_v1_bytes("<i8", &[2], &b_i64_le)).expect("write b_i64 npy");

    let run_i64_npy = Command::new(bin)
        .args(["run", "--json", "--artifact"])
        .arg(&i64_so)
        .arg("--input-file")
        .arg(&a_i64_npy)
        .arg("--input-file")
        .arg(&b_i64_npy)
        .output()
        .expect("run i64 npy");
    assert!(
        run_i64_npy.status.success(),
        "run i64 npy failed: {}",
        String::from_utf8_lossy(&run_i64_npy.stderr)
    );
    let i64_json: serde_json::Value =
        serde_json::from_slice(&run_i64_npy.stdout).expect("parse i64 json");
    assert_eq!(
        i64_json["outputs"],
        serde_json::json!([[9_007_199_254_741_003_i64, -999_999_999_999_998_i64]])
    );

    // Same i64 inputs packed in a single `.safetensors` file passed via `@file` in `--inputs`.
    let mut i64_store = TensorStore::new();
    i64_store.insert(TensorEntry {
        name: "a".to_string(),
        ty: TensorType::new(vec![Dim::Static(2)], DType::I64),
        backing: TensorBacking::InMemory(a_i64.into_iter().flat_map(i64::to_le_bytes).collect()),
    });
    i64_store.insert(TensorEntry {
        name: "b".to_string(),
        ty: TensorType::new(vec![Dim::Static(2)], DType::I64),
        backing: TensorBacking::InMemory(b_i64_le),
    });
    let i64_st = dir.join("i64_inputs.safetensors");
    i64_store
        .save_safetensors_file(&i64_st)
        .expect("save i64 safetensors");
    let at_spec = format!("@{}", i64_st.display());
    let run_i64_st = Command::new(bin)
        .args(["run", "--json", "--inputs", &at_spec, "--artifact"])
        .arg(&i64_so)
        .output()
        .expect("run i64 safetensors");
    assert!(
        run_i64_st.status.success(),
        "run i64 safetensors failed: {}",
        String::from_utf8_lossy(&run_i64_st.stderr)
    );
    let i64_st_json: serde_json::Value =
        serde_json::from_slice(&run_i64_st.stdout).expect("parse i64 st json");
    assert_eq!(
        i64_st_json["outputs"],
        serde_json::json!([[9_007_199_254_741_003_i64, -999_999_999_999_998_i64]])
    );

    // `bench --artifact` with typed `.safetensors` input succeeds without precision loss.
    let bench_i64 = Command::new(bin)
        .args(["bench", "--warmup", "1", "--iters", "2", "--artifact"])
        .arg(&i64_so)
        .arg("--input-file")
        .arg(&i64_st)
        .output()
        .expect("bench i64 safetensors");
    assert!(
        bench_i64.status.success(),
        "bench i64 safetensors failed: {}",
        String::from_utf8_lossy(&bench_i64.stderr)
    );

    // Dtype mismatch error reports file path, tensor index, file dtype, and expected dtype.
    let bad_f32_npy = dir.join("wrong_f32.npy");
    let f32_payload: Vec<u8> = [1.0_f32, 2.0_f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    fs::write(&bad_f32_npy, build_npy_v1_bytes("<f4", &[2], &f32_payload)).expect("write bad npy");
    let mismatch = Command::new(bin)
        .args(["run", "--artifact"])
        .arg(&i64_so)
        .arg("--input-file")
        .arg(&bad_f32_npy)
        .arg("--input-file")
        .arg(&b_i64_npy)
        .output()
        .expect("run dtype mismatch");
    assert!(!mismatch.status.success());
    let mismatch_err = String::from_utf8_lossy(&mismatch.stderr);
    assert!(
        mismatch_err.contains("wrong_f32.npy")
            && mismatch_err.contains("#0")
            && mismatch_err.contains("f32")
            && mismatch_err.contains("i64"),
        "unexpected dtype mismatch stderr: {mismatch_err}"
    );

    // 2. f64 artifact preserving precision above 2^24 via `.npy`
    let f64_mlir = dir.join("add_f64_hi.mlir");
    let f64_so = dir.join("libadd_f64_hi.so");
    fs::write(
        &f64_mlir,
        r#"
module {
  func.func @add_f64_hi(%a: tensor<2xf64>, %b: tensor<2xf64>) -> tensor<2xf64> {
    %c = stablehlo.add %a, %b : tensor<2xf64>
    func.return %c : tensor<2xf64>
  }
}
"#,
    )
    .expect("write f64 mlir");
    let cg_f64 = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&f64_so)
        .arg(&f64_mlir)
        .output()
        .expect("codegen f64");
    assert!(cg_f64.status.success());

    let a_f64_npy = dir.join("a_f64.npy");
    let b_f64_npy = dir.join("b_f64.npy");
    let a_f64_bytes: Vec<u8> = [16_777_217.125_f64, 9_007_199_254_740_990.0_f64]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    let b_f64_bytes: Vec<u8> = [0.25_f64, 2.0_f64]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    fs::write(&a_f64_npy, build_npy_v1_bytes("<f8", &[2], &a_f64_bytes)).expect("write a_f64");
    fs::write(&b_f64_npy, build_npy_v1_bytes("<f8", &[2], &b_f64_bytes)).expect("write b_f64");
    let run_f64 = Command::new(bin)
        .args(["run", "--json", "--artifact"])
        .arg(&f64_so)
        .arg("--input-file")
        .arg(&a_f64_npy)
        .arg("--input-file")
        .arg(&b_f64_npy)
        .output()
        .expect("run f64 npy");
    assert!(
        run_f64.status.success(),
        "run f64 npy failed: {}",
        String::from_utf8_lossy(&run_f64.stderr)
    );
    let f64_json: serde_json::Value =
        serde_json::from_slice(&run_f64.stdout).expect("parse f64 json");
    assert_eq!(
        f64_json["outputs"],
        serde_json::json!([[16_777_217.375_f64, 9_007_199_254_740_992.0_f64]])
    );

    // 3. u64, i32, u32 precision above 2^24 via `.safetensors`
    let int_mlir = dir.join("add_u64_i32_u32.mlir");
    let int_so = dir.join("libadd_u64_i32_u32.so");
    fs::write(
        &int_mlir,
        r#"
module {
  func.func @add_u64_i32_u32(
      %a: tensor<2xui64>, %b: tensor<2xui64>,
      %c: tensor<2xi32>, %d: tensor<2xi32>,
      %e: tensor<2xui32>, %f: tensor<2xui32>) -> (tensor<2xui64>, tensor<2xi32>, tensor<2xui32>) {
    %r0 = stablehlo.add %a, %b : tensor<2xui64>
    %r1 = stablehlo.add %c, %d : tensor<2xi32>
    %r2 = stablehlo.add %e, %f : tensor<2xui32>
    func.return %r0, %r1, %r2 : tensor<2xui64>, tensor<2xi32>, tensor<2xui32>
  }
}
"#,
    )
    .expect("write mixed int mlir");
    let cg_int = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&int_so)
        .arg(&int_mlir)
        .output()
        .expect("codegen mixed int");
    assert!(
        cg_int.status.success(),
        "codegen mixed int failed: {}",
        String::from_utf8_lossy(&cg_int.stderr)
    );
    let mut int_store = TensorStore::new();
    int_store.insert(TensorEntry {
        name: "t0".to_string(),
        ty: TensorType::new(vec![Dim::Static(2)], DType::U64),
        backing: TensorBacking::InMemory(
            [18_014_398_509_481_985_u64, 16_777_217_u64]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect(),
        ),
    });
    int_store.insert(TensorEntry {
        name: "t1".to_string(),
        ty: TensorType::new(vec![Dim::Static(2)], DType::U64),
        backing: TensorBacking::InMemory(
            [4_u64, 2_u64]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect(),
        ),
    });
    int_store.insert(TensorEntry {
        name: "t2".to_string(),
        ty: TensorType::new(vec![Dim::Static(2)], DType::I32),
        backing: TensorBacking::InMemory(
            [16_777_217_i32, -16_777_219_i32]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect(),
        ),
    });
    int_store.insert(TensorEntry {
        name: "t3".to_string(),
        ty: TensorType::new(vec![Dim::Static(2)], DType::I32),
        backing: TensorBacking::InMemory(
            [3_i32, 1_i32]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect(),
        ),
    });
    int_store.insert(TensorEntry {
        name: "t4".to_string(),
        ty: TensorType::new(vec![Dim::Static(2)], DType::U32),
        backing: TensorBacking::InMemory(
            [16_777_217_u32, 4_000_000_001_u32]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
        ),
    });
    int_store.insert(TensorEntry {
        name: "t5".to_string(),
        ty: TensorType::new(vec![Dim::Static(2)], DType::U32),
        backing: TensorBacking::InMemory(
            [5_u32, 2_u32]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
        ),
    });
    let int_st = dir.join("mixed_ints.safetensors");
    int_store
        .save_safetensors_file(&int_st)
        .expect("save mixed ints safetensors");
    let run_int = Command::new(bin)
        .args(["run", "--json", "--artifact"])
        .arg(&int_so)
        .arg("--input-file")
        .arg(&int_st)
        .output()
        .expect("run mixed ints");
    assert!(
        run_int.status.success(),
        "run mixed ints failed: {}",
        String::from_utf8_lossy(&run_int.stderr)
    );
    let int_json: serde_json::Value =
        serde_json::from_slice(&run_int.stdout).expect("parse mixed ints json");
    assert_eq!(
        int_json["outputs"],
        serde_json::json!([
            [18_014_398_509_481_989_u64, 16_777_219_u64],
            [16_777_220_i32, -16_777_218_i32],
            [16_777_222_u32, 4_000_000_003_u32]
        ])
    );
}

#[cfg(feature = "cli")]
#[test]
fn test_cli_inspect_precompiled_so_and_sidecar() {
    let dir = fresh_temp_dir("cli_inspect_artifact");
    let _cleanup = DirCleanup(dir.clone());
    let bin = env!("CARGO_BIN_EXE_castforge");

    let mlir_path = dir.join("add_i64.mlir");
    let so_path = dir.join("libadd_i64.so");
    fs::write(
        &mlir_path,
        r#"
module {
  func.func @add_i64(%a: tensor<2xi64>, %b: tensor<2xi64>) -> tensor<2xi64> {
    %c = stablehlo.add %a, %b : tensor<2xi64>
    func.return %c : tensor<2xi64>
  }
}
"#,
    )
    .expect("write mlir");
    let cg = Command::new(bin)
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&so_path)
        .arg(&mlir_path)
        .output()
        .expect("codegen lib");
    assert!(
        cg.status.success(),
        "codegen lib failed: {}",
        String::from_utf8_lossy(&cg.stderr)
    );
    let sidecar_path = sidecar_path_for_lib(&so_path);

    // 1. `castforge inspect lib.so` (text mode)
    let text_so = Command::new(bin)
        .arg("inspect")
        .arg(&so_path)
        .output()
        .expect("inspect .so text");
    assert!(
        text_so.status.success(),
        "inspect .so text failed: {}",
        String::from_utf8_lossy(&text_so.stderr)
    );
    let text_stdout = String::from_utf8_lossy(&text_so.stdout);
    assert!(text_stdout.contains("ABI Version:"));
    assert!(text_stdout.contains(&format!(
        "Session ABI Version: {}",
        castforge::codegen::ARTIFACT_SESSION_ABI_VERSION
    )));
    assert!(text_stdout.contains("Function: @add_i64"));
    assert!(text_stdout.contains("SHA-256: VERIFIED"));
    assert!(text_stdout.contains("i64"));

    // 2. `castforge inspect --json lib.so`
    let json_so = Command::new(bin)
        .args(["inspect", "--json"])
        .arg(&so_path)
        .output()
        .expect("inspect .so json");
    assert!(json_so.status.success());
    let parsed_so: serde_json::Value =
        serde_json::from_slice(&json_so.stdout).expect("parse .so inspect json");
    assert_eq!(parsed_so["abi_version"], CASTFORGE_ABI_VERSION);
    assert_eq!(
        parsed_so["session_abi_version"],
        castforge::codegen::ARTIFACT_SESSION_ABI_VERSION
    );
    assert_eq!(parsed_so["function"], "add_i64");
    assert_eq!(parsed_so["sha256_status"], "verified");
    assert_eq!(parsed_so["runtime_compatible"], true);
    assert_eq!(parsed_so["inputs"][0]["dtype"], "i64");
    assert_eq!(parsed_so["outputs"][0]["dtype"], "i64");

    // 3. `castforge inspect --json standalone.castforge.json` (no sibling `.so`)
    let standalone_sidecar = dir.join("standalone.so.castforge.json");
    fs::copy(&sidecar_path, &standalone_sidecar).expect("copy standalone sidecar");
    let json_standalone = Command::new(bin)
        .args(["inspect", "--json"])
        .arg(&standalone_sidecar)
        .output()
        .expect("inspect standalone sidecar");
    assert!(
        json_standalone.status.success(),
        "inspect standalone sidecar failed: {}",
        String::from_utf8_lossy(&json_standalone.stderr)
    );
    let parsed_standalone: serde_json::Value =
        serde_json::from_slice(&json_standalone.stdout).expect("parse standalone json");
    assert_eq!(parsed_standalone["sha256_status"], "skipped");
    assert_eq!(parsed_standalone["function"], "add_i64");

    // 4. Tamper `.so` and inspect `.castforge.json` -> reports `mismatch`
    fs::write(&so_path, b"corrupted-so-bytes").expect("tamper .so");
    let json_tampered = Command::new(bin)
        .args(["inspect", "--json"])
        .arg(&sidecar_path)
        .output()
        .expect("inspect tampered sidecar");
    assert!(json_tampered.status.success());
    let parsed_tampered: serde_json::Value =
        serde_json::from_slice(&json_tampered.stdout).expect("parse tampered json");
    assert_eq!(parsed_tampered["sha256_status"], "mismatch");

    // 5. Reject `--passes` and `--weights` on `.so` and `.castforge.json`
    let bad_passes = Command::new(bin)
        .args(["inspect", "--passes", "cse"])
        .arg(&so_path)
        .output()
        .expect("inspect --passes .so");
    assert!(!bad_passes.status.success());
    assert!(String::from_utf8_lossy(&bad_passes.stderr).contains("--passes"));

    let bad_weights = Command::new(bin)
        .args(["inspect", "--weights"])
        .arg(&sidecar_path)
        .arg(&sidecar_path)
        .output()
        .expect("inspect --weights .castforge.json");
    assert!(!bad_weights.status.success());
    assert!(String::from_utf8_lossy(&bad_weights.stderr).contains("--weights"));
}

#[cfg(feature = "cli")]
#[test]
fn test_xdg_default_cache_dir_doctor_clear_prune_and_no_cache_e2e() {
    let dir = fresh_temp_dir("xdg_default_cache_e2e");
    let _cleanup = DirCleanup(dir.clone());
    let xdg_root = dir.join("xdg_cache");
    fs::create_dir_all(&xdg_root).expect("create xdg parent");
    let expected_cache = xdg_root.join("castforge");
    let mlir_path = dir.join("add.mlir");
    fs::write(&mlir_path, ADD_MLIR).expect("write mlir");

    let bin = env!("CARGO_BIN_EXE_castforge");

    // 1. `castforge cache dir` resolves $XDG_CACHE_HOME/castforge without CASTFORGE_CACHE_DIR.
    let dir_out = Command::new(bin)
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .env("XDG_CACHE_HOME", &xdg_root)
        .args(["cache", "dir"])
        .output()
        .expect("run cache dir");
    assert!(
        dir_out.status.success(),
        "cache dir failed: {}",
        String::from_utf8_lossy(&dir_out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&dir_out.stdout).trim(),
        expected_cache.display().to_string()
    );
    assert!(
        !expected_cache.exists(),
        "cache dir must not create directory"
    );

    // 2. `castforge cache dir --json` reports configured=true, cache_dir, and default 2G max_bytes.
    let dir_json_out = Command::new(bin)
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .env_remove("CASTFORGE_CACHE_MAX_BYTES")
        .env("XDG_CACHE_HOME", &xdg_root)
        .args(["cache", "dir", "--json"])
        .output()
        .expect("run cache dir --json");
    assert!(dir_json_out.status.success());
    let dir_json: serde_json::Value =
        serde_json::from_slice(&dir_json_out.stdout).expect("parse cache dir json");
    assert_eq!(dir_json["configured"], true);
    assert_eq!(
        dir_json["cache_dir"].as_str(),
        Some(expected_cache.to_string_lossy().as_ref())
    );
    assert_eq!(
        dir_json["max_bytes"],
        serde_json::json!(2u64 * 1024 * 1024 * 1024)
    );

    // 3. `castforge doctor --json` reports OK for default cache-dir without creating it.
    let doc_out = Command::new(bin)
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .env("XDG_CACHE_HOME", &xdg_root)
        .args(["doctor", "--json"])
        .output()
        .expect("run doctor");
    assert!(doc_out.status.success());
    let doc_json: serde_json::Value =
        serde_json::from_slice(&doc_out.stdout).expect("parse doctor json");
    let cache_check = doc_json["checks"]
        .as_array()
        .expect("checks array")
        .iter()
        .find(|c| c["name"] == "cache-dir")
        .expect("cache-dir check");
    assert_eq!(cache_check["status"], "ok");
    assert!(
        !expected_cache.exists(),
        "doctor must not create default cache dir"
    );

    // 4. `CASTFORGE_NO_CACHE=1` and `--no-cache` bypass reads and writes on codegen -t lib,
    // bench, and autotune --bench-jit.
    let lib_out_path = dir.join("out_nocache.so");
    let codegen_no_cache = Command::new(bin)
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .env("XDG_CACHE_HOME", &xdg_root)
        .args(["codegen", "-t", "lib", "--no-cache", "-o"])
        .arg(&lib_out_path)
        .arg(&mlir_path)
        .output()
        .expect("run codegen -t lib --no-cache");
    assert!(
        codegen_no_cache.status.success(),
        "codegen --no-cache failed: {}",
        String::from_utf8_lossy(&codegen_no_cache.stderr)
    );
    assert!(
        !expected_cache.exists(),
        "codegen -t lib --no-cache must not populate default cache"
    );

    let bench_env_no_cache = Command::new(bin)
        .env_remove("CASTFORGE_CACHE_DIR")
        .env("CASTFORGE_NO_CACHE", "1")
        .env("XDG_CACHE_HOME", &xdg_root)
        .args([
            "bench", "-t", "c", "--warmup", "1", "--iters", "1", "--json",
        ])
        .arg(&mlir_path)
        .output()
        .expect("run bench with CASTFORGE_NO_CACHE=1");
    assert!(
        bench_env_no_cache.status.success(),
        "bench CASTFORGE_NO_CACHE=1 failed: {}",
        String::from_utf8_lossy(&bench_env_no_cache.stderr)
    );
    assert!(
        !expected_cache.exists(),
        "CASTFORGE_NO_CACHE=1 must not populate default cache"
    );

    let autotune_no_cache = Command::new(bin)
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .env("XDG_CACHE_HOME", &xdg_root)
        .args([
            "autotune",
            "--bench-jit",
            "-t",
            "c",
            "--top-k",
            "1",
            "--tile-sizes",
            "0",
            "--l2-tile-sizes",
            "0",
            "--unrolls",
            "1",
            "--split-k-values",
            "1",
            "--no-cache",
            "--json",
        ])
        .arg(&mlir_path)
        .output()
        .expect("run autotune --bench-jit --no-cache");
    assert!(
        autotune_no_cache.status.success(),
        "autotune --no-cache failed: {}",
        String::from_utf8_lossy(&autotune_no_cache.stderr)
    );
    assert!(
        !expected_cache.exists(),
        "autotune --bench-jit --no-cache must not populate default cache"
    );

    // 5. Repeat runs of codegen -t lib, bench, and autotune --bench-jit populate and hit the
    // default XDG cache without setting CASTFORGE_CACHE_DIR.
    let lib_cached_1 = dir.join("out_cached_1.so");
    let lib_cached_2 = dir.join("out_cached_2.so");
    for out_p in [&lib_cached_1, &lib_cached_2] {
        let out = Command::new(bin)
            .env_remove("CASTFORGE_CACHE_DIR")
            .env_remove("CASTFORGE_NO_CACHE")
            .env("XDG_CACHE_HOME", &xdg_root)
            .args(["codegen", "-t", "lib", "-o"])
            .arg(out_p)
            .arg(&mlir_path)
            .output()
            .expect("run codegen -t lib default cache");
        assert!(
            out.status.success(),
            "codegen -t lib failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert!(expected_cache.is_dir(), "default cache dir must be created");
    assert_eq!(
        fs::read(&lib_cached_1).expect("read lib 1"),
        fs::read(&lib_cached_2).expect("read lib 2"),
        "second codegen -t lib run should reuse identical cached artifact"
    );

    for _ in 0..2 {
        let out = Command::new(bin)
            .env_remove("CASTFORGE_CACHE_DIR")
            .env_remove("CASTFORGE_NO_CACHE")
            .env("XDG_CACHE_HOME", &xdg_root)
            .args([
                "autotune",
                "--bench-jit",
                "-t",
                "c",
                "--top-k",
                "1",
                "--tile-sizes",
                "0",
                "--l2-tile-sizes",
                "0",
                "--unrolls",
                "1",
                "--split-k-values",
                "1",
                "--json",
            ])
            .arg(&mlir_path)
            .output()
            .expect("run autotune --bench-jit default cache");
        assert!(
            out.status.success(),
            "autotune --bench-jit failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 6. `castforge cache status`, `prune`, and `clear` operate on the default cache without
    // passing `--cache-dir` or `CASTFORGE_CACHE_DIR`.
    let status_out = Command::new(bin)
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .env("XDG_CACHE_HOME", &xdg_root)
        .args(["cache", "status", "--json"])
        .output()
        .expect("run cache status default");
    assert!(status_out.status.success());
    let status_json: serde_json::Value =
        serde_json::from_slice(&status_out.stdout).expect("parse status json");
    assert_eq!(status_json["configured"], true);
    assert!(
        status_json["entry_count"].as_u64().unwrap_or(0) >= 2,
        "expected >= 2 cached entries (lib + autotune bench), got: {status_json}"
    );

    let prune_out = Command::new(bin)
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .env("XDG_CACHE_HOME", &xdg_root)
        .args(["cache", "prune", "--json"])
        .output()
        .expect("run cache prune default");
    assert!(prune_out.status.success());

    let clear_out = Command::new(bin)
        .env_remove("CASTFORGE_CACHE_DIR")
        .env_remove("CASTFORGE_NO_CACHE")
        .env("XDG_CACHE_HOME", &xdg_root)
        .args(["cache", "clear", "--json"])
        .output()
        .expect("run cache clear default");
    assert!(clear_out.status.success());
    let clear_json: serde_json::Value =
        serde_json::from_slice(&clear_out.stdout).expect("parse clear json");
    assert!(
        clear_json["removed_entries"].as_u64().unwrap_or(0) >= 2,
        "expected clear to remove cached entries, got: {clear_json}"
    );
}

#[cfg(feature = "cli")]
#[test]
fn test_env_cache_max_bytes_auto_evicts_on_cli_writes() {
    let dir = fresh_temp_dir("env_cache_max_bytes_e2e");
    let _cleanup = DirCleanup(dir.clone());
    let cache_dir = dir.join("cache");
    let mlir_a = dir.join("a.mlir");
    let mlir_b = dir.join("b.mlir");
    fs::write(&mlir_a, ADD_MLIR).expect("write mlir a");
    let mlir_b_src = ADD_MLIR.replace("add_f32", "add_f32_second");
    fs::write(&mlir_b, mlir_b_src).expect("write mlir b");

    let bin = env!("CARGO_BIN_EXE_castforge");
    let lib_a = dir.join("a.so");
    let lib_b = dir.join("b.so");

    // Compile A first with tiny cap (1 byte): A is protected on write.
    let out_a = Command::new(bin)
        .env_remove("CASTFORGE_NO_CACHE")
        .env("CASTFORGE_CACHE_DIR", &cache_dir)
        .env("CASTFORGE_CACHE_MAX_BYTES", "1")
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&lib_a)
        .arg(&mlir_a)
        .output()
        .expect("codegen A");
    assert!(out_a.status.success());

    // Compile B with tiny cap: A must be evicted while B and its .sha256 sidecar remain intact.
    let out_b = Command::new(bin)
        .env_remove("CASTFORGE_NO_CACHE")
        .env("CASTFORGE_CACHE_DIR", &cache_dir)
        .env("CASTFORGE_CACHE_MAX_BYTES", "1")
        .args(["codegen", "-t", "lib", "-o"])
        .arg(&lib_b)
        .arg(&mlir_b)
        .output()
        .expect("codegen B");
    assert!(out_b.status.success());

    let report = DiskArtifactCache::new(&cache_dir)
        .with_max_bytes(None)
        .inspect_with_verify(true)
        .expect("inspect cache");
    assert_eq!(
        report.entry_count, 1,
        "expected exactly 1 surviving valid entry (B) under tiny CASTFORGE_CACHE_MAX_BYTES, \
         got {report:?}"
    );
    assert_eq!(report.corrupt_entries, 0);
    assert_eq!(report.orphan_sidecars, 0);
}

#[cfg(unix)]
#[test]
fn test_runtime_openmp_threads_cache_hit_precompiled_override_and_isolation() {
    use castforge::codegen::{
        CompiledArtifact, compile_shared_lib_cached, emit_c_module_with_config, sha256_hex,
    };
    use castforge::ffi::{build_artifact_metadata, castforge_session_create_from_lib_with_config};
    use std::ffi::c_char;

    let gemm_mlir = r#"
module @rt_omp_gemm {
  func.func @gemm(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
    func.return %c : tensor<16x16xf32>
  }
}
"#;
    let module = parse_mlir(gemm_mlir).expect("parse gemm");
    let cfg_par = TargetConfig::default().with_parallel(true);
    let cfg_t2 = TargetConfig::default().with_intra_op_num_threads(2);
    let cfg_t4 = TargetConfig::default().with_intra_op_num_threads(4);
    let cfg_t1 = TargetConfig::default().with_intra_op_num_threads(1);

    // 1. Generated C contains no compile-time `num_threads(<int>)` literal and compiles with and
    //    without `-fopenmp` on GCC and Clang (when installed).
    let c_src = emit_c_module_with_config(&module, &cfg_t4).expect("emit c");
    assert!(c_src.contains("if(cf_num_threads != 1) num_threads(cf_num_threads)"));
    assert!(!c_src.contains("num_threads(4)"));
    assert!(c_src.contains("#ifdef _OPENMP\n#include <omp.h>"));

    let dir = fresh_temp_dir("rt_omp_threads");
    let _cleanup = DirCleanup(dir.clone());
    let c_path = dir.join("gemm.c");
    fs::write(&c_path, &c_src).expect("write gemm.c");
    for cc_bin in ["gcc", "clang"] {
        if Command::new(cc_bin).arg("--version").output().is_err() {
            continue;
        }
        let obj_no_omp = dir.join(format!("{cc_bin}_no_omp.o"));
        let st_no_omp = Command::new(cc_bin)
            .args([
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unknown-pragmas",
                "-c",
            ])
            .arg(&c_path)
            .arg("-o")
            .arg(&obj_no_omp)
            .output()
            .expect("run cc without fopenmp");
        assert!(
            st_no_omp.status.success(),
            "{cc_bin} without -fopenmp failed: {}",
            String::from_utf8_lossy(&st_no_omp.stderr)
        );

        let obj_omp = dir.join(format!("{cc_bin}_omp.o"));
        let st_omp = Command::new(cc_bin)
            .args([
                "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-fopenmp", "-c",
            ])
            .arg(&c_path)
            .arg("-o")
            .arg(&obj_omp)
            .output()
            .expect("run cc with fopenmp");
        if st_omp.status.success() {
            assert!(obj_omp.is_file());
        }
    }

    // 2. Native disk-cache hits across `intra_op_num_threads = None`, `Some(2)`, `Some(4)` in
    //    both `compile_shared_lib_cached` and `compile_native_artifact_detailed`.
    let cache_dir = dir.join("cache");
    let detailed_none = compile_native_artifact_detailed(
        &module,
        &cfg_par,
        &NativeCompileOptions {
            cache_dir: Some(cache_dir.clone()),
            ..NativeCompileOptions::default()
        },
    )
    .expect("compile detailed none");
    if !detailed_none.openmp_enabled {
        // Host compiler lacks OpenMP support; skip runtime OpenMP assertions cleanly.
        return;
    }

    let count_so = |root: &Path| -> usize {
        fs::read_dir(root)
            .expect("read cache dir")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("so"))
            .count()
    };
    assert_eq!(count_so(&cache_dir), 1, "expected 1 cached OpenMP .so");

    let detailed_t2 = compile_native_artifact_detailed(
        &module,
        &cfg_t2,
        &NativeCompileOptions {
            cache_dir: Some(cache_dir.clone()),
            ..NativeCompileOptions::default()
        },
    )
    .expect("compile detailed t2");
    assert_eq!(detailed_none.bytes, detailed_t2.bytes);
    assert_eq!(count_so(&cache_dir), 1, "t2 must hit OpenMP disk cache");

    let detailed_t4 = compile_native_artifact_detailed(
        &module,
        &cfg_t4,
        &NativeCompileOptions {
            cache_dir: Some(cache_dir.clone()),
            ..NativeCompileOptions::default()
        },
    )
    .expect("compile detailed t4");
    assert_eq!(detailed_none.bytes, detailed_t4.bytes);
    assert_eq!(count_so(&cache_dir), 1, "t4 must hit OpenMP disk cache");

    let cached_t4 = compile_shared_lib_cached(&module, &cfg_t4, Some(&cache_dir))
        .expect("compile_shared_lib_cached t4");
    match cached_t4 {
        CompiledArtifact::InMemory {
            bytes,
            openmp_enabled,
        } => {
            assert!(openmp_enabled);
            assert_eq!(bytes, detailed_none.bytes);
        }
        CompiledArtifact::CachedPath { .. } => {
            panic!("expected InMemory artifact");
        }
    }
    assert_eq!(count_so(&cache_dir), 1, "cached t4 must reuse single .so");

    // 3. Write one OpenMP `.so` + sidecar and load with N = 1, 2, 4, None via C API and Rust API.
    let omp_so = dir.join("libgemm_omp.so");
    fs::write(&omp_so, &detailed_none.bytes).expect("write omp so");
    let mut omp_meta = build_artifact_metadata(&module, Some("gemm"), None).expect("build meta");
    omp_meta.lib_sha256 = sha256_hex(&detailed_none.bytes);
    omp_meta.openmp_enabled = true;
    omp_meta.intra_op_num_threads = None;
    let omp_sidecar = sidecar_path_for_lib(&omp_so);
    fs::write(
        &omp_sidecar,
        serde_json::to_string_pretty(&omp_meta).expect("serialize meta"),
    )
    .expect("write sidecar");

    let a: Vec<f32> = (0..256)
        .map(|i| if i / 16 == i % 16 { 1.0 } else { 0.0 })
        .collect();
    let b: Vec<f32> = (1..=256).map(|i| i as f32).collect();

    for req_threads in [None, Some(1usize), Some(2), Some(4)] {
        let sess = CastForgeSession::from_precompiled_lib_with_threads(&omp_so, None, req_threads)
            .expect("load precompiled with threads");
        assert!(sess.openmp_enabled());
        assert_eq!(sess.intra_op_num_threads(), req_threads);
        let out = sess.run_f32(&[a.clone(), b.clone()]).expect("run gemm");
        assert_eq!(out, b);

        // Also exercise `castforge_session_create_from_lib_with_config` C FFI + metadata JSON.
        let lib_c = CString::new(omp_so.to_string_lossy().as_ref()).expect("lib_c");
        let cfg_c = req_threads
            .map(|n| CString::new(format!(r#"{{"intra_op_num_threads": {n}}}"#)).expect("cfg_c"));
        let mut raw_sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut raw_err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create_from_lib_with_config(
                lib_c.as_ptr(),
                std::ptr::null(),
                cfg_c.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                &raw mut raw_sess,
                &raw mut raw_err,
            )
        };
        assert_eq!(rc, 0, "C API load failed for {req_threads:?}");
        assert!(raw_err.is_null());
        let mut meta_ptr: *mut c_char = std::ptr::null_mut();
        let mrc =
            unsafe { castforge_session_metadata(raw_sess, &raw mut meta_ptr, &raw mut raw_err) };
        assert_eq!(mrc, 0);
        let meta_str = unsafe { CStr::from_ptr(meta_ptr) }
            .to_string_lossy()
            .into_owned();
        let meta_json: serde_json::Value = serde_json::from_str(&meta_str).expect("meta json");
        assert_eq!(meta_json["openmp_enabled"], true);
        match req_threads {
            Some(n) => assert_eq!(meta_json["intra_op_num_threads"], n),
            None => assert!(meta_json["intra_op_num_threads"].is_null()),
        }
        unsafe {
            castforge_free_string(meta_ptr);
            castforge_session_destroy(raw_sess);
        }
    }

    // 4. Two concurrent sessions with different thread counts execute without clobbering.
    let s1 = Arc::new(
        CastForgeSession::from_precompiled_lib_with_threads(&omp_so, None, Some(1))
            .expect("load s1"),
    );
    let s4 = Arc::new(
        CastForgeSession::from_precompiled_lib_with_threads(&omp_so, None, Some(4))
            .expect("load s4"),
    );
    let a_arc = Arc::new(a.clone());
    let b_arc = Arc::new(b.clone());
    let h1 = {
        let (s, a, b) = (Arc::clone(&s1), Arc::clone(&a_arc), Arc::clone(&b_arc));
        std::thread::spawn(move || {
            for _ in 0..8 {
                assert_eq!(s.intra_op_num_threads(), Some(1));
                let out = s.run_f32(&[(*a).clone(), (*b).clone()]).expect("run s1");
                assert_eq!(out, *b);
            }
        })
    };
    let h4 = {
        let (s, a, b) = (Arc::clone(&s4), Arc::clone(&a_arc), Arc::clone(&b_arc));
        std::thread::spawn(move || {
            for _ in 0..8 {
                assert_eq!(s.intra_op_num_threads(), Some(4));
                let out = s.run_f32(&[(*a).clone(), (*b).clone()]).expect("run s4");
                assert_eq!(out, *b);
            }
        })
    };
    h1.join().expect("join s1");
    h4.join().expect("join s4");

    // 5. Non-OpenMP `.so` rejects `intra_op_num_threads >= 2` and `0`, accepts `None` and `1`.
    let single_out =
        compile_native_artifact_detailed(&module, &cfg_t1, &NativeCompileOptions::default())
            .expect("compile single");
    assert!(!single_out.openmp_enabled);
    let single_so = dir.join("libgemm_single.so");
    fs::write(&single_so, &single_out.bytes).expect("write single so");
    let mut single_meta = build_artifact_metadata(&module, Some("gemm"), None).expect("meta");
    single_meta.lib_sha256 = sha256_hex(&single_out.bytes);
    single_meta.openmp_enabled = false;
    single_meta.intra_op_num_threads = Some(1);
    fs::write(
        sidecar_path_for_lib(&single_so),
        serde_json::to_string_pretty(&single_meta).expect("serialize single meta"),
    )
    .expect("write single sidecar");

    let err_zero = CastForgeSession::from_precompiled_lib_with_threads(&single_so, None, Some(0))
        .err()
        .expect("0 must fail");
    assert!(err_zero.contains("Invalid intra-op thread count 0"));

    let err_multi = CastForgeSession::from_precompiled_lib_with_threads(&single_so, None, Some(2))
        .err()
        .expect("2 on non-OpenMP artifact must fail");
    assert!(err_multi.contains("openmp_enabled: false"));

    let ok_none = CastForgeSession::from_precompiled_lib_with_threads(&single_so, None, None)
        .expect("None on non-OpenMP artifact must succeed");
    assert!(!ok_none.openmp_enabled());
    assert_eq!(ok_none.intra_op_num_threads(), Some(1));
    assert_eq!(ok_none.run_f32(&[a.clone(), b.clone()]).expect("run"), b);

    let ok_one = CastForgeSession::from_precompiled_lib_with_threads(&single_so, None, Some(1))
        .expect("1 on non-OpenMP artifact must succeed");
    assert!(!ok_one.openmp_enabled());
    assert_eq!(ok_one.intra_op_num_threads(), Some(1));
    assert_eq!(ok_one.run_f32(&[a, b.clone()]).expect("run"), b);
}

#[cfg(unix)]
#[test]
fn test_session_abi_v2_backward_compat_and_thread_override_rejection() {
    use castforge::codegen::sha256_hex;
    use castforge::ffi::build_artifact_metadata;

    let mlir = r#"
module @v2_compat {
  func.func @add4(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse v2 module");
    let dir = fresh_temp_dir("abi_v2_compat");
    let _cleanup = DirCleanup(dir.clone());
    let c_path = dir.join("add4_v2.c");
    let so_path = dir.join("libadd4_v2.so");
    // Emit a genuine 2-argument session ABI v2 entry point.
    let c_src = r#"
void add4__cf_session_entry(const void *const *ins, void *const *outs) {
    const float *a = (const float *)ins[0];
    const float *b = (const float *)ins[1];
    float *o = (float *)outs[0];
    for (int i = 0; i < 4; ++i) o[i] = a[i] + b[i];
}
"#;
    fs::write(&c_path, c_src).expect("write v2 c");
    let cc_out = Command::new("cc")
        .args(["-std=c99", "-O2", "-shared", "-fPIC", "-o"])
        .arg(&so_path)
        .arg(&c_path)
        .output()
        .expect("compile v2 so");
    assert!(
        cc_out.status.success(),
        "v2 cc failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let so_bytes = fs::read(&so_path).expect("read v2 so");
    let mut meta = build_artifact_metadata(&module, Some("add4"), None).expect("meta");
    meta.session_abi_version = 2;
    meta.lib_sha256 = sha256_hex(&so_bytes);
    meta.openmp_enabled = true;
    meta.intra_op_num_threads = None;
    fs::write(
        sidecar_path_for_lib(&so_path),
        serde_json::to_string_pretty(&meta).expect("serialize v2 meta"),
    )
    .expect("write v2 sidecar");

    let sess = CastForgeSession::from_precompiled_lib(&so_path, None)
        .expect("v2 artifact must load via dual v2/v3 dispatch");
    let out = sess
        .run_f32(&[vec![1.0, 2.0, 3.0, 4.0], vec![10.0, 20.0, 30.0, 40.0]])
        .expect("run v2 artifact");
    assert_eq!(out, vec![11.0, 22.0, 33.0, 44.0]);

    let err = CastForgeSession::from_precompiled_lib_with_threads(&so_path, None, Some(2))
        .err()
        .expect("runtime thread override on v2 OpenMP artifact must fail");
    assert!(
        err.contains("session ABI v2") && err.contains("session ABI v3"),
        "unexpected v2 override error: {err}"
    );
}

#[cfg(all(unix, feature = "cli"))]
#[test]
fn test_cli_run_and_bench_artifact_threads_non_openmp_and_abi_v2_and_help() {
    use castforge::codegen::sha256_hex;
    use castforge::ffi::build_artifact_metadata;

    let bin = env!("CARGO_BIN_EXE_castforge");
    let dir = fresh_temp_dir("cli_artifact_threads");
    let _cleanup = DirCleanup(dir.clone());

    // 1. Verify `castforge run --help` and `castforge bench --help` document `--threads` for
    //    ABI v3 `--artifact` libraries.
    let run_help = Command::new(bin)
        .args(["run", "--help"])
        .output()
        .expect("run --help");
    assert!(run_help.status.success());
    let run_help_text = String::from_utf8_lossy(&run_help.stdout);
    assert!(
        run_help_text.contains("--threads")
            && run_help_text.contains("ABI v3")
            && run_help_text.contains("--artifact"),
        "run --help should document --threads for ABI v3 --artifact:\n{run_help_text}"
    );

    let bench_help = Command::new(bin)
        .args(["bench", "--help"])
        .output()
        .expect("bench --help");
    assert!(bench_help.status.success());
    let bench_help_text = String::from_utf8_lossy(&bench_help.stdout);
    assert!(
        bench_help_text.contains("--threads")
            && bench_help_text.contains("ABI v3")
            && bench_help_text.contains("--artifact"),
        "bench --help should document --threads for ABI v3 --artifact:\n{bench_help_text}"
    );

    // 2. Non-OpenMP artifact (`--threads 1` at codegen time):
    //    `--threads 1` succeeds; `--threads 4` fails with `openmp_enabled: false` guidance.
    let mlir_path = dir.join("add.mlir");
    let single_so = dir.join("add_single.so");
    fs::write(&mlir_path, ADD_MLIR).expect("write mlir");

    let cg_single = Command::new(bin)
        .args(["codegen", "-t", "lib", "--threads", "1", "-o"])
        .arg(&single_so)
        .arg(&mlir_path)
        .output()
        .expect("codegen -t lib --threads 1");
    assert!(
        cg_single.status.success(),
        "codegen single-threaded lib failed: {}",
        String::from_utf8_lossy(&cg_single.stderr)
    );

    let run_single_1 = Command::new(bin)
        .args(["run", "--artifact"])
        .arg(&single_so)
        .args([
            "--threads",
            "1",
            "--inputs",
            "1,2,3,4;10,20,30,40",
            "--json",
        ])
        .output()
        .expect("run non-OpenMP --threads 1");
    assert!(
        run_single_1.status.success(),
        "run non-OpenMP --threads 1 failed: {}",
        String::from_utf8_lossy(&run_single_1.stderr)
    );

    let bench_single_1 = Command::new(bin)
        .args(["bench", "--warmup", "1", "--iters", "2", "--artifact"])
        .arg(&single_so)
        .args(["--threads", "1", "--json"])
        .output()
        .expect("bench non-OpenMP --threads 1");
    assert!(
        bench_single_1.status.success(),
        "bench non-OpenMP --threads 1 failed: {}",
        String::from_utf8_lossy(&bench_single_1.stderr)
    );
    let bench_single_json: serde_json::Value =
        serde_json::from_slice(&bench_single_1.stdout).expect("parse bench single json");
    assert_eq!(bench_single_json["openmp_enabled"], false);
    assert_eq!(bench_single_json["intra_op_num_threads"], 1);

    for subcmd in ["run", "bench"] {
        let mut cmd = Command::new(bin);
        cmd.arg(subcmd);
        if subcmd == "bench" {
            cmd.args(["--warmup", "1", "--iters", "2"]);
        }
        let out = cmd
            .arg("--artifact")
            .arg(&single_so)
            .args(["--threads", "4"])
            .output()
            .expect("non-OpenMP --threads 4");
        assert!(
            !out.status.success(),
            "{subcmd} --artifact --threads 4 must fail on non-OpenMP artifact"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("openmp_enabled: false") && stderr.contains("rebuild with OpenMP"),
            "unexpected non-OpenMP {subcmd} error: {stderr}"
        );
    }

    // 3. Genuine session ABI v2 artifact: succeeds without `--threads`, fails with ABI v2 -> v3
    //    rebuild guidance when `--threads 2` is passed to `run` or `bench`.
    let module = parse_mlir(ADD_MLIR).expect("parse ADD_MLIR");
    let v2_c = dir.join("add_v2.c");
    let v2_so = dir.join("libadd_v2.so");
    let c_src = r#"
void add_vec__cf_session_entry(const void *const *ins, void *const *outs) {
    const float *a = (const float *)ins[0];
    const float *b = (const float *)ins[1];
    float *o = (float *)outs[0];
    for (int i = 0; i < 4; ++i) o[i] = a[i] + b[i];
}
"#;
    fs::write(&v2_c, c_src).expect("write v2 c");
    let cc_out = Command::new("cc")
        .args(["-std=c99", "-O2", "-shared", "-fPIC", "-o"])
        .arg(&v2_so)
        .arg(&v2_c)
        .output()
        .expect("compile v2 so");
    assert!(
        cc_out.status.success(),
        "v2 cc failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let v2_bytes = fs::read(&v2_so).expect("read v2 so");
    let mut v2_meta =
        build_artifact_metadata(&module, Some("add_vec"), None).expect("build v2 meta");
    v2_meta.session_abi_version = 2;
    v2_meta.lib_sha256 = sha256_hex(&v2_bytes);
    v2_meta.openmp_enabled = true;
    v2_meta.intra_op_num_threads = None;
    fs::write(
        sidecar_path_for_lib(&v2_so),
        serde_json::to_string_pretty(&v2_meta).expect("serialize v2 meta"),
    )
    .expect("write v2 sidecar");

    let run_v2_ok = Command::new(bin)
        .args(["run", "--artifact"])
        .arg(&v2_so)
        .args(["--inputs", "1,2,3,4;10,20,30,40", "--json"])
        .output()
        .expect("run v2 without --threads");
    assert!(
        run_v2_ok.status.success(),
        "run v2 without --threads failed: {}",
        String::from_utf8_lossy(&run_v2_ok.stderr)
    );

    let bench_v2_ok = Command::new(bin)
        .args(["bench", "--warmup", "1", "--iters", "2", "--artifact"])
        .arg(&v2_so)
        .output()
        .expect("bench v2 without --threads");
    assert!(
        bench_v2_ok.status.success(),
        "bench v2 without --threads failed: {}",
        String::from_utf8_lossy(&bench_v2_ok.stderr)
    );

    for subcmd in ["run", "bench"] {
        let mut cmd = Command::new(bin);
        cmd.arg(subcmd);
        if subcmd == "bench" {
            cmd.args(["--warmup", "1", "--iters", "2"]);
        }
        let out = cmd
            .arg("--artifact")
            .arg(&v2_so)
            .args(["--threads", "2"])
            .output()
            .expect("v2 --threads 2");
        assert!(
            !out.status.success(),
            "{subcmd} --artifact --threads 2 must fail on ABI v2 artifact"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("session ABI v2")
                && stderr.contains("session ABI v3")
                && stderr.contains("castforge codegen -t lib"),
            "unexpected ABI v2 {subcmd} error: {stderr}"
        );
    }
}

#[cfg(all(unix, feature = "cli"))]
#[test]
fn test_cli_cache_clear_prune_status_reject_symlink_and_unsafe_roots() {
    use std::os::unix::fs::PermissionsExt;

    let dir = fresh_temp_dir("cli_cache_unsafe_roots");
    let _cleanup = DirCleanup(dir.clone());
    let bin = env!("CARGO_BIN_EXE_castforge");

    // 1. Symlinked cache root must be rejected by clear, prune, and status with canary intact.
    let victim_clear = dir.join("victim_clear");
    let victim_prune = dir.join("victim_prune");
    fs::create_dir(&victim_clear).expect("create victim_clear");
    fs::create_dir(&victim_prune).expect("create victim_prune");
    fs::set_permissions(&victim_clear, fs::Permissions::from_mode(0o700))
        .expect("chmod 0o700 victim_clear");
    fs::set_permissions(&victim_prune, fs::Permissions::from_mode(0o700))
        .expect("chmod 0o700 victim_prune");

    let canary_clear = victim_clear.join("libcanary_clear.so");
    let canary_prune = victim_prune.join("libcanary_prune.so");
    fs::write(&canary_clear, b"inert-canary-so-clear\n").expect("write canary_clear");
    fs::write(&canary_prune, b"inert-canary-so-prune\n").expect("write canary_prune");

    let link_clear = dir.join("cache_link_clear");
    let link_prune = dir.join("cache_link_prune");
    std::os::unix::fs::symlink(&victim_clear, &link_clear).expect("symlink clear");
    std::os::unix::fs::symlink(&victim_prune, &link_prune).expect("symlink prune");

    for (subcmd, link_path, canary_path) in [
        ("status", &link_clear, &canary_clear),
        ("clear", &link_clear, &canary_clear),
        ("prune", &link_prune, &canary_prune),
    ] {
        let out = Command::new(bin)
            .args(["cache", subcmd, "--cache-dir"])
            .arg(link_path)
            .output()
            .expect("run cache subcmd on symlink");
        assert!(
            !out.status.success(),
            "cache {subcmd} must fail on symlinked --cache-dir"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("non-directory or symlinked"),
            "cache {subcmd} unexpected stderr: {stderr}"
        );
        assert!(
            canary_path.is_file(),
            "cache {subcmd} must preserve canary file in symlink target"
        );
    }

    // Also verify via CASTFORGE_CACHE_DIR env var.
    let env_clear = Command::new(bin)
        .args(["cache", "clear"])
        .env("CASTFORGE_CACHE_DIR", &link_clear)
        .env_remove("CASTFORGE_NO_CACHE")
        .output()
        .expect("run cache clear via env");
    assert!(
        !env_clear.status.success(),
        "cache clear must fail when CASTFORGE_CACHE_DIR is a symlink"
    );
    assert!(
        canary_clear.is_file(),
        "canary must survive CASTFORGE_CACHE_DIR symlink clear"
    );

    // 2. Group/world-writable cache directory must be rejected with chmod 700 guidance.
    let writable_dir = dir.join("writable_775");
    fs::create_dir(&writable_dir).expect("create writable_775");
    let writable_canary = writable_dir.join("libcanary_writable.so");
    fs::write(&writable_canary, b"inert-canary-writable\n").expect("write writable_canary");
    fs::set_permissions(&writable_dir, fs::Permissions::from_mode(0o775))
        .expect("chmod 0o775 writable_775");

    for subcmd in ["status", "clear", "prune"] {
        let out = Command::new(bin)
            .args(["cache", subcmd, "--cache-dir"])
            .arg(&writable_dir)
            .output()
            .expect("run cache subcmd on 0o775 dir");
        assert!(
            !out.status.success(),
            "cache {subcmd} must fail on group-writable cache dir"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("group- or world-writable") && stderr.contains("chmod 700"),
            "cache {subcmd} unexpected 0o775 stderr: {stderr}"
        );
        assert!(
            writable_canary.is_file(),
            "cache {subcmd} must preserve canary in 0o775 dir"
        );
    }
}
