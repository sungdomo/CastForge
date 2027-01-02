//! Regression tests for caller-owned activation arenas across C99 (direct & Loop-IR),
//! Rust (direct & Loop-IR), and FFI `CompiledExecutionWorkspace` (ABI v4 + legacy v2/v3).

use castforge::codegen::{
    ARTIFACT_SESSION_ABI_VERSION, CodegenTarget, TargetConfig, compile_shared_lib,
    emit_c_from_loop_ir, emit_c_header, emit_c_module_with_config, emit_rust_module_with_config,
    evaluate_module, generate_code, sha256_hex, sidecar_path_for_lib, try_lower_to_loop_ir,
};
use castforge::ffi::{CastForgeSession, build_artifact_metadata};
use castforge::ir::parse_mlir;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

const LARGE_DIRECT_F32_MLIR: &str = r#"
module @large_direct_arena {
  func.func @forward(%x: tensor<70000xf32>) -> tensor<70000xf32> {
    %c = stablehlo.constant dense<1.5> : tensor<70000xf32>
    %t1 = stablehlo.add %x, %c : tensor<70000xf32>
    %t2 = stablehlo.multiply %t1, %t1 : tensor<70000xf32>
    %t3 = stablehlo.add %t2, %x : tensor<70000xf32>
    func.return %t3 : tensor<70000xf32>
  }
}
"#;

const LARGE_LOOP_IR_MIXED_MLIR: &str = r#"
module @large_loop_arena {
  func.func @forward(%x: tensor<70000xf32>, %mask: tensor<70000xi32>) -> tensor<70000xf32> {
    %t1 = stablehlo.add %x, %x : tensor<70000xf32>
    %t2 = stablehlo.multiply %t1, %x : tensor<70000xf32>
    %m_f = stablehlo.convert %mask : (tensor<70000xi32>) -> tensor<70000xf32>
    %out = stablehlo.add %t2, %m_f : tensor<70000xf32>
    func.return %out : tensor<70000xf32>
  }
}
"#;

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fresh_temp_dir(tag: &str) -> TempDirGuard {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "castforge_arena_{tag}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    TempDirGuard(dir)
}

fn find_c_compiler() -> Option<&'static str> {
    ["cc", "gcc", "clang"]
        .into_iter()
        .find(|bin| Command::new(bin).arg("--version").output().is_ok())
}

#[test]
fn test_c99_direct_and_loop_ir_caller_arena_zero_calloc_in_steady_state() {
    let Some(cc) = find_c_compiler() else {
        return;
    };
    let dir = fresh_temp_dir("c99_zero_calloc");

    // 1. Direct C99 path (f32 signature, >256 KiB arena + folded large splat constant)
    let direct_mod = parse_mlir(LARGE_DIRECT_F32_MLIR).expect("parse direct mlir");
    let direct_c = generate_code(&direct_mod, CodegenTarget::C).expect("emit direct C99");
    let direct_h = emit_c_header(&direct_mod).expect("emit direct header");
    assert!(direct_c.contains("FORWARD_WORKSPACE_F32_ELEMS"));
    assert!(direct_c.contains("void forward_with_workspace("));
    assert!(direct_c.contains("float* arena, size_t arena_elems"));
    assert!(direct_h.contains("FORWARD_WORKSPACE_F32_ELEMS"));
    assert!(direct_h.contains("forward_with_workspace("));
    assert_eq!(
        direct_c.matches("calloc(").count(),
        1,
        "folded splat + arena should emit only one fallback calloc:\n{direct_c}"
    );

    // Strip #include <stdlib.h> from generated code so our test harness can interpose calloc/free
    // after including <stdlib.h> itself.
    let direct_c_hooked = direct_c.replace("#include <stdlib.h>", "");
    let direct_harness = format!(
        r#"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

static int g_calloc_calls = 0;
static int g_free_calls = 0;

static void* cf_test_calloc(size_t n, size_t sz) {{
    g_calloc_calls++;
    return calloc(n, sz);
}}
static void cf_test_free(void* p) {{
    g_free_calls++;
    free(p);
}}

#define calloc(n, sz) cf_test_calloc((n), (sz))
#define free(p) cf_test_free((p))

{direct_c_hooked}

#undef calloc
#undef free

int main(void) {{
    const size_t n = 70000;
    float* x1 = (float*)calloc(n, sizeof(float));
    float* x2 = (float*)calloc(n, sizeof(float));
    float* out_ref = (float*)calloc(n, sizeof(float));
    float* out_ws = (float*)calloc(n, sizeof(float));
    float* out_abi = (float*)calloc(n, sizeof(float));
    float* out_fb = (float*)calloc(n, sizeof(float));
    float* ws = (float*)calloc(FORWARD_WORKSPACE_F32_ELEMS, sizeof(float));
    if (!x1 || !x2 || !out_ref || !out_ws || !out_abi || !out_fb || !ws) return 1;
    if (FORWARD_WORKSPACE_F32_ELEMS <= 65536) return 2;

    for (size_t i = 0; i < n; ++i) {{
        x1[i] = (float)(i % 13) * 0.25f - 1.0f;
        x2[i] = (float)(i % 17) * 0.5f + 0.5f;
    }}

    // Poison workspace before every call to prove no stale-data leakage.
    for (size_t i = 0; i < FORWARD_WORKSPACE_F32_ELEMS; ++i) ws[i] = 99999.0f;
    g_calloc_calls = 0;
    g_free_calls = 0;
    forward_with_workspace(x1, out_ws, ws, FORWARD_WORKSPACE_F32_ELEMS);
    if (g_calloc_calls != 0 || g_free_calls != 0) {{
        fprintf(stderr, "direct ws1 allocs: %d/%d\n", g_calloc_calls, g_free_calls);
        return 3;
    }}

    const void* ins2[1] = {{ x2 }};
    void* outs2[1] = {{ out_abi }};
    for (size_t i = 0; i < FORWARD_WORKSPACE_F32_ELEMS; ++i) ws[i] = -77777.0f;
    forward__cf_session_entry(ins2, outs2, 1, ws, FORWARD_WORKSPACE_F32_ELEMS);
    if (g_calloc_calls != 0 || g_free_calls != 0) {{
        fprintf(stderr, "direct abi4 allocs: %d/%d\n", g_calloc_calls, g_free_calls);
        return 4;
    }}

    // Compare against legacy entry point (fresh fallback allocation).
    forward(x1, out_ref);
    for (size_t i = 0; i < n; ++i) {{
        if (fabsf(out_ws[i] - out_ref[i]) > 1e-5f) return 5;
    }}
    forward(x2, out_ref);
    for (size_t i = 0; i < n; ++i) {{
        if (fabsf(out_abi[i] - out_ref[i]) > 1e-5f) return 6;
    }}

    // Undersized workspace must safely fall back without OOB writes.
    g_calloc_calls = 0;
    g_free_calls = 0;
    forward_with_workspace(x2, out_fb, ws, 16);
    if (g_calloc_calls != 1 || g_free_calls != 1) {{
        fprintf(stderr, "direct fallback allocs: %d/%d\n", g_calloc_calls, g_free_calls);
        return 7;
    }}
    for (size_t i = 0; i < n; ++i) {{
        if (fabsf(out_fb[i] - out_ref[i]) > 1e-5f) return 8;
    }}

    free(x1); free(x2); free(out_ref); free(out_ws); free(out_abi); free(out_fb); free(ws);
    return 0;
}}
"#
    );

    let direct_src = dir.0.join("direct_test.c");
    let direct_bin = dir.0.join("direct_test");
    fs::write(&direct_src, direct_harness).expect("write direct harness");
    let compile = Command::new(cc)
        .args(["-std=c99", "-O2", "-Wall", "-Werror", "-o"])
        .arg(&direct_bin)
        .arg(&direct_src)
        .arg("-lm")
        .output()
        .expect("compile direct C99");
    assert!(
        compile.status.success(),
        "direct C99 compile failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&direct_bin).output().expect("run direct C99");
    assert!(
        run.status.success(),
        "direct C99 test failed (status {:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );

    // 2. Loop-IR C99 path (native non-f32 signature with >256 KiB f32 arena)
    let loop_mod = parse_mlir(LARGE_LOOP_IR_MIXED_MLIR).expect("parse loop mlir");
    let loop_c = generate_code(&loop_mod, CodegenTarget::C).expect("emit loop C99");
    assert!(loop_c.contains("FORWARD_WORKSPACE_F32_ELEMS"));
    assert!(loop_c.contains("void forward_with_workspace("));
    assert!(loop_c.contains("int32_t intra_op_num_threads, float* arena, size_t arena_elems"));

    let loop_c_hooked = loop_c.replace("#include <stdlib.h>", "");
    let loop_harness = format!(
        r#"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

static int g_calloc_calls = 0;
static int g_free_calls = 0;

static void* cf_test_calloc(size_t n, size_t sz) {{
    g_calloc_calls++;
    return calloc(n, sz);
}}
static void cf_test_free(void* p) {{
    g_free_calls++;
    free(p);
}}

#define calloc(n, sz) cf_test_calloc((n), (sz))
#define free(p) cf_test_free((p))

{loop_c_hooked}

#undef calloc
#undef free

int main(void) {{
    const size_t n = 70000;
    float* x = (float*)calloc(n, sizeof(float));
    int32_t* mask = (int32_t*)calloc(n, sizeof(int32_t));
    float* out_ref = (float*)calloc(n, sizeof(float));
    float* out_ws = (float*)calloc(n, sizeof(float));
    float* out_abi = (float*)calloc(n, sizeof(float));
    float* ws = (float*)calloc(FORWARD_WORKSPACE_F32_ELEMS, sizeof(float));
    if (!x || !mask || !out_ref || !out_ws || !out_abi || !ws) return 1;
    if (FORWARD_WORKSPACE_F32_ELEMS <= 65536) return 2;

    for (size_t i = 0; i < n; ++i) {{
        x[i] = (float)(i % 11) * 0.25f;
        mask[i] = (int32_t)(i % 5);
    }}
    for (size_t i = 0; i < FORWARD_WORKSPACE_F32_ELEMS; ++i) ws[i] = 12345.0f;

    g_calloc_calls = 0;
    g_free_calls = 0;
    forward_with_workspace(x, mask, out_ws, ws, FORWARD_WORKSPACE_F32_ELEMS);
    const void* ins[2] = {{ x, mask }};
    void* outs[1] = {{ out_abi }};
    forward__cf_session_entry(ins, outs, 1, ws, FORWARD_WORKSPACE_F32_ELEMS);
    if (g_calloc_calls != 0 || g_free_calls != 0) {{
        fprintf(stderr, "loop-ir allocs: %d/%d\n", g_calloc_calls, g_free_calls);
        return 3;
    }}

    forward(x, mask, out_ref);
    for (size_t i = 0; i < n; ++i) {{
        if (fabsf(out_ws[i] - out_ref[i]) > 1e-5f) return 4;
        if (fabsf(out_abi[i] - out_ref[i]) > 1e-5f) return 5;
    }}

    free(x); free(mask); free(out_ref); free(out_ws); free(out_abi); free(ws);
    return 0;
}}
"#
    );

    let loop_src = dir.0.join("loop_test.c");
    let loop_bin = dir.0.join("loop_test");
    fs::write(&loop_src, loop_harness).expect("write loop harness");
    let compile = Command::new(cc)
        .args(["-std=c99", "-O2", "-Wall", "-Werror", "-o"])
        .arg(&loop_bin)
        .arg(&loop_src)
        .arg("-lm")
        .output()
        .expect("compile loop C99");
    assert!(
        compile.status.success(),
        "loop C99 compile failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&loop_bin).output().expect("run loop C99");
    assert!(
        run.status.success(),
        "loop C99 test failed (status {:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn test_rust_direct_and_loop_ir_workspace_zero_heap_alloc_in_steady_state() {
    if Command::new("rustc").arg("--version").output().is_err() {
        return;
    }
    let dir = fresh_temp_dir("rust_zero_alloc");

    // 1. Direct Rust (>256 KiB arena, without giant splat constant)
    let direct_mlir = r#"
module @large_rust_direct {
  func.func @forward(%x: tensor<70000xf32>) -> tensor<70000xf32> {
    %t1 = stablehlo.add %x, %x : tensor<70000xf32>
    %t2 = stablehlo.multiply %t1, %x : tensor<70000xf32>
    %t3 = stablehlo.add %t2, %t1 : tensor<70000xf32>
    func.return %t3 : tensor<70000xf32>
  }
}
"#;
    let direct_mod = parse_mlir(direct_mlir).expect("parse direct rust mlir");
    let direct_rs = generate_code(&direct_mod, CodegenTarget::Rust).expect("emit direct rust");
    assert!(direct_rs.contains("pub const FORWARD_WORKSPACE_F32_ELEMS: usize ="));
    assert!(direct_rs.contains("pub fn forward_with_workspace("));

    let direct_harness = format!(
        r#"{direct_rs}

use std::alloc::{{GlobalAlloc, Layout, System}};
use std::sync::atomic::{{AtomicUsize, Ordering}};

struct CountingAlloc;
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {{
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {{
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe {{ System.alloc(layout) }}
    }}
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {{
        unsafe {{ System.dealloc(ptr, layout) }}
    }}
}}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn main() {{
    assert!(FORWARD_WORKSPACE_F32_ELEMS > 65_536);
    let mut x1 = Box::new([0.0_f32; 70_000]);
    let mut x2 = Box::new([0.0_f32; 70_000]);
    for i in 0..70_000 {{
        x1[i] = (i % 13) as f32 * 0.25 - 1.0;
        x2[i] = (i % 17) as f32 * 0.5 + 0.5;
    }}
    let mut ws = vec![f32::NAN; FORWARD_WORKSPACE_F32_ELEMS];

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    let out1 = forward_with_workspace(&x1, &mut ws);
    ws.fill(f32::NAN);
    let out2 = forward_with_workspace(&x2, &mut ws);
    let steady_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(steady_allocs, 0, "expected 0 heap allocs, got {{steady_allocs}}");

    let ref1 = forward(&x1);
    let ref2 = forward(&x2);
    assert_eq!(out1, ref1);
    assert_eq!(out2, ref2);

    // Undersized workspace must panic cleanly upfront.
    let small_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {{
        let _ = forward_with_workspace(&x1, &mut ws[..16]);
    }}));
    assert!(small_res.is_err());
}}
"#
    );

    let direct_src = dir.0.join("direct_rust.rs");
    let direct_bin = dir.0.join("direct_rust");
    fs::write(&direct_src, direct_harness).expect("write direct rust");
    let compile = Command::new("rustc")
        .args(["-O", "--edition=2024", "-o"])
        .arg(&direct_bin)
        .arg(&direct_src)
        .output()
        .expect("compile direct rust");
    assert!(
        compile.status.success(),
        "direct rust compile failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&direct_bin).output().expect("run direct rust");
    assert!(
        run.status.success(),
        "direct rust run failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );

    // 2. Loop-IR Rust (native non-f32 signature with >256 KiB f32 arena)
    let loop_mod = parse_mlir(LARGE_LOOP_IR_MIXED_MLIR).expect("parse loop rust mlir");
    let loop_rs = generate_code(&loop_mod, CodegenTarget::Rust).expect("emit loop rust");
    assert!(loop_rs.contains("pub const FORWARD_WORKSPACE_F32_ELEMS: usize ="));
    assert!(loop_rs.contains("pub fn forward_with_workspace("));

    let loop_harness = format!(
        r#"{loop_rs}

use std::alloc::{{GlobalAlloc, Layout, System}};
use std::sync::atomic::{{AtomicUsize, Ordering}};

struct CountingAlloc;
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {{
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {{
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe {{ System.alloc(layout) }}
    }}
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {{
        unsafe {{ System.dealloc(ptr, layout) }}
    }}
}}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn main() {{
    assert!(FORWARD_WORKSPACE_F32_ELEMS > 65_536);
    let mut x = Box::new([0.0_f32; 70_000]);
    let mut mask = Box::new([0_i32; 70_000]);
    for i in 0..70_000 {{
        x[i] = (i % 11) as f32 * 0.25;
        mask[i] = (i % 5) as i32;
    }}
    let mut ws = vec![f32::NAN; FORWARD_WORKSPACE_F32_ELEMS];

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    let out_ws = forward_with_workspace(&x, &mask, &mut ws);
    let steady_allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(steady_allocs, 0, "expected 0 heap allocs, got {{steady_allocs}}");

    let out_ref = forward(&x, &mask);
    assert_eq!(out_ws, out_ref);
}}
"#
    );

    let loop_src = dir.0.join("loop_rust.rs");
    let loop_bin = dir.0.join("loop_rust");
    fs::write(&loop_src, loop_harness).expect("write loop rust");
    let compile = Command::new("rustc")
        .args(["-O", "--edition=2024", "-o"])
        .arg(&loop_bin)
        .arg(&loop_src)
        .output()
        .expect("compile loop rust");
    assert!(
        compile.status.success(),
        "loop rust compile failed: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&loop_bin).output().expect("run loop rust");
    assert!(
        run.status.success(),
        "loop rust run failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn test_ffi_compiled_workspace_reuses_arena_and_abi_v4_precompiled_roundtrip() {
    if find_c_compiler().is_none() {
        return;
    }
    let dir = fresh_temp_dir("ffi_abi_v4");
    let module = parse_mlir(LARGE_DIRECT_F32_MLIR).expect("parse mlir");
    let cfg = TargetConfig::default();

    let mut x1 = vec![0.0_f32; 70_000];
    let mut x2 = vec![0.0_f32; 70_000];
    for i in 0..70_000 {
        x1[i] = (i % 13) as f32 * 0.25 - 1.0;
        x2[i] = (i % 19) as f32 * 0.5 + 0.25;
    }
    let x1_bytes: Vec<u8> = x1.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x2_bytes: Vec<u8> = x2.iter().flat_map(|v| v.to_le_bytes()).collect();

    let exp1 = evaluate_module(&module, &[x1]).expect("eval x1")[0].clone();
    let exp2 = evaluate_module(&module, &[x2]).expect("eval x2")[0].clone();

    // 1. Precompiled ABI v4 .so + sidecar round-trip
    let so_bytes = compile_shared_lib(&module, &cfg).expect("compile shared lib");
    let so_path = dir.0.join("liblarge_direct.so");
    fs::write(&so_path, &so_bytes).expect("write so");

    let mut meta = build_artifact_metadata(&module, Some("forward"), None).expect("build meta");
    assert_eq!(meta.session_abi_version, ARTIFACT_SESSION_ABI_VERSION);
    assert_eq!(meta.session_abi_version, 4);
    assert!(
        meta.arena_f32_len > 65_536,
        "expected arena_f32_len > 65536, got {}",
        meta.arena_f32_len
    );
    meta.lib_sha256 = sha256_hex(&so_bytes);
    let sidecar = sidecar_path_for_lib(&so_path);
    fs::write(
        &sidecar,
        serde_json::to_string_pretty(&meta).expect("serialize meta"),
    )
    .expect("write sidecar");

    let session = CastForgeSession::from_precompiled_lib(&so_path, None).expect("load abi v4 lib");
    assert_eq!(session.arena_f32_len(), meta.arena_f32_len);
    let mut ws = session
        .create_compiled_workspace()
        .expect("create workspace");
    assert_eq!(ws.arena_f32_len(), meta.arena_f32_len);

    session
        .run_typed_with_workspace(&[x1_bytes.as_slice()], &mut ws)
        .expect("run x1");
    let out1 = ws.output_to_f32_vec(0).expect("decode out1");
    for (a, b) in out1.iter().zip(exp1.iter()) {
        assert!((a - b).abs() < 1e-4, "x1 mismatch: {a} vs {b}");
    }

    session
        .run_typed_with_workspace(&[x2_bytes.as_slice()], &mut ws)
        .expect("run x2");
    let out2 = ws.output_to_f32_vec(0).expect("decode out2");
    for (a, b) in out2.iter().zip(exp2.iter()) {
        assert!((a - b).abs() < 1e-4, "x2 mismatch: {a} vs {b}");
    }

    // Re-running x1 on the same workspace must match exp1 identically (no stale-data leakage).
    session
        .run_typed_with_workspace(&[x1_bytes.as_slice()], &mut ws)
        .expect("re-run x1");
    let out1_again = ws.output_to_f32_vec(0).expect("decode out1 again");
    assert_eq!(out1, out1_again);
}

#[test]
fn test_pooled_arena_numerical_equivalence_and_concurrency_across_all_paths() {
    use castforge::ffi::{
        CastForgeDType, CastForgeTensor, castforge_free_tensors, castforge_session_create,
        castforge_session_destroy, castforge_session_run, castforge_session_run_into,
    };
    use std::ffi::{CString, c_char};
    use std::sync::{Arc, Barrier};

    if find_c_compiler().is_none() {
        return;
    }

    // 1. Static >256 KiB model: repeated & concurrent calls across run_f32, castforge_session_run,
    //    and castforge_session_run_into with alternating inputs to verify no stale-arena leakage.
    let dir = fresh_temp_dir("pooled_concurrent_static");
    let module = parse_mlir(LARGE_DIRECT_F32_MLIR).expect("parse mlir");
    let cfg = TargetConfig::default();
    let so_bytes = compile_shared_lib(&module, &cfg).expect("compile shared lib");
    let so_path = dir.0.join("libpooled_static.so");
    fs::write(&so_path, &so_bytes).expect("write so");

    let mut meta = build_artifact_metadata(&module, Some("forward"), None).expect("build meta");
    assert!(meta.arena_f32_len > 65_536);
    meta.lib_sha256 = sha256_hex(&so_bytes);
    fs::write(
        sidecar_path_for_lib(&so_path),
        serde_json::to_string_pretty(&meta).expect("serialize meta"),
    )
    .expect("write sidecar");

    let session = Arc::new(
        CastForgeSession::from_precompiled_lib(&so_path, None).expect("load precompiled session"),
    );

    let num_threads = 12usize; // Exceeds DEFAULT_ARENA_POOL_CAP (8) to exercise cap + drop path.
    let barrier = Arc::new(Barrier::new(num_threads));
    let mut handles = Vec::with_capacity(num_threads);
    for tid in 0..num_threads {
        let sess = Arc::clone(&session);
        let bar = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            let offset = (tid as f32) * 0.125 - 0.5;
            let x: Vec<f32> = (0..70_000)
                .map(|i| ((i % 13) as f32) * 0.25 + offset)
                .collect();
            let expected: Vec<f32> = x
                .iter()
                .map(|&v| {
                    let t1 = v + 1.5;
                    t1 * t1 + v
                })
                .collect();
            let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut shape = [70_000_i64];

            bar.wait();

            for _ in 0..3 {
                // a) run_f32
                let out_f32 = sess.run_f32(std::slice::from_ref(&x)).expect("run_f32");
                for (a, b) in out_f32.iter().zip(expected.iter()) {
                    assert!((a - b).abs() < 1e-4, "tid={tid} run_f32: {a} vs {b}");
                }

                // b) castforge_session_run
                let mut in_t = CastForgeTensor {
                    data: x_bytes.as_ptr().cast_mut(),
                    byte_len: x_bytes.len(),
                    shape: shape.as_mut_ptr(),
                    rank: 1,
                    dtype: CastForgeDType::F32 as i32,
                };
                let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
                let mut out_count = 0usize;
                let mut err: *mut c_char = std::ptr::null_mut();
                let rc = unsafe {
                    castforge_session_run(
                        Arc::as_ptr(&sess),
                        &raw mut in_t,
                        1,
                        &raw mut out_ptr,
                        &raw mut out_count,
                        &raw mut err,
                    )
                };
                assert_eq!(rc, 0, "tid={tid} castforge_session_run failed");
                assert_eq!(out_count, 1);
                let run_bytes =
                    unsafe { std::slice::from_raw_parts((*out_ptr).data, (*out_ptr).byte_len) };
                for (&chunk, &exp) in run_bytes.as_chunks::<4>().0.iter().zip(expected.iter()) {
                    let val = f32::from_le_bytes(chunk);
                    assert!((val - exp).abs() < 1e-4, "tid={tid} run: {val} vs {exp}");
                }
                unsafe { castforge_free_tensors(out_ptr, out_count) };

                // c) castforge_session_run_into
                let mut out_into = vec![0u8; x_bytes.len()];
                let mut out_t = CastForgeTensor {
                    data: out_into.as_mut_ptr(),
                    byte_len: out_into.len(),
                    shape: shape.as_mut_ptr(),
                    rank: 1,
                    dtype: CastForgeDType::F32 as i32,
                };
                let rc_into = unsafe {
                    castforge_session_run_into(
                        Arc::as_ptr(&sess),
                        &raw mut in_t,
                        1,
                        &raw mut out_t,
                        1,
                        &raw mut err,
                    )
                };
                assert_eq!(rc_into, 0, "tid={tid} castforge_session_run_into failed");
                for (&chunk, &exp) in out_into.as_chunks::<4>().0.iter().zip(expected.iter()) {
                    let val = f32::from_le_bytes(chunk);
                    assert!(
                        (val - exp).abs() < 1e-4,
                        "tid={tid} run_into: {val} vs {exp}"
                    );
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread join");
    }

    // 2. Shape-JIT dynamic model (>256 KiB activation arena per specialized batch size).
    let jit_mlir = CString::new(
        "module @pooled_shape_jit {\n\
           func.func @forward(%x: tensor<?x35000xf32>) -> tensor<?x35000xf32> {\n\
             %t1 = stablehlo.add %x, %x : tensor<?x35000xf32>\n\
             %t2 = stablehlo.multiply %t1, %x : tensor<?x35000xf32>\n\
             %t3 = stablehlo.add %t2, %t1 : tensor<?x35000xf32>\n\
             func.return %t3 : tensor<?x35000xf32>\n\
           }\n\
         }\n",
    )
    .expect("jit mlir cstr");
    let jit_cfg = CString::new(r#"{"execution_mode":"compiled"}"#).expect("jit cfg");
    let mut jit_sess: *mut CastForgeSession = std::ptr::null_mut();
    let mut err: *mut c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_create(
            jit_mlir.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            jit_cfg.as_ptr(),
            &raw mut jit_sess,
            &raw mut err,
        )
    };
    assert_eq!(rc, 0, "shape-JIT session create failed");

    for &(batch, scale) in &[(2_i64, 0.25_f32), (3_i64, 0.5_f32), (2_i64, 0.75_f32)] {
        let elems = (batch as usize) * 35_000;
        let x: Vec<f32> = (0..elems)
            .map(|i| ((i % 11) as f32) * scale - 1.0)
            .collect();
        let expected: Vec<f32> = x
            .iter()
            .map(|&v| {
                let t1 = v + v;
                t1 * v + t1
            })
            .collect();
        let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut shape = [batch, 35_000_i64];
        let mut in_t = CastForgeTensor {
            data: x_bytes.as_ptr().cast_mut(),
            byte_len: x_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 2,
            dtype: CastForgeDType::F32 as i32,
        };

        // Repeat twice per batch to exercise warm pooled arena reuse in shape-JIT entry.
        for _ in 0..2 {
            let mut out_bytes = vec![0u8; x_bytes.len()];
            let mut out_t = CastForgeTensor {
                data: out_bytes.as_mut_ptr(),
                byte_len: out_bytes.len(),
                shape: shape.as_mut_ptr(),
                rank: 2,
                dtype: CastForgeDType::F32 as i32,
            };
            let rc_into = unsafe {
                castforge_session_run_into(
                    jit_sess,
                    &raw mut in_t,
                    1,
                    &raw mut out_t,
                    1,
                    &raw mut err,
                )
            };
            assert_eq!(rc_into, 0, "shape-JIT run_into failed for batch={batch}");
            for (&chunk, &exp) in out_bytes.as_chunks::<4>().0.iter().zip(expected.iter()) {
                let val = f32::from_le_bytes(chunk);
                assert!(
                    (val - exp).abs() < 1e-4,
                    "shape-JIT batch={batch} mismatch: {val} vs {exp}"
                );
            }
        }
    }

    unsafe { castforge_session_destroy(jit_sess) };
}

#[test]
fn test_small_stack_arena_no_zero_fill_and_no_double_alloc() {
    let mlir = r#"
module @small_stack_arena {
  func.func @forward(%x: tensor<16xf32>) -> tensor<16xf32> {
    %t1 = stablehlo.add %x, %x : tensor<16xf32>
    %t2 = stablehlo.multiply %t1, %x : tensor<16xf32>
    %t3 = stablehlo.add %t2, %t1 : tensor<16xf32>
    func.return %t3 : tensor<16xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse mlir");
    let cfg = TargetConfig::default();

    // Direct C99: stack arena must be declared only once (in __cf_stack_fallback), never doubled.
    let c_code = emit_c_module_with_config(&module, &cfg).expect("emit direct C99");
    assert!(
        !c_code.contains("cf_stack_arena"),
        "direct C99 must not emit duplicate cf_stack_arena:\n{c_code}"
    );
    assert!(
        c_code.contains("forward__cf_stack_fallback"),
        "direct C99 should isolate <=256 KiB stack fallback:\n{c_code}"
    );
    assert_eq!(
        c_code.matches("float arena[").count(),
        1,
        "direct C99 must declare stack arena exactly once:\n{c_code}"
    );

    // Loop-IR C99: stack arena must not zero-fill with `= {0}` and must be declared only once.
    let loop_mod = try_lower_to_loop_ir(&module, &cfg).expect("lower loop ir");
    let loop_c = emit_c_from_loop_ir(&loop_mod).expect("emit loop-ir C99");
    assert!(
        !loop_c.contains("= {0};"),
        "Loop-IR C99 must not unconditionally zero-fill stack cf_arena:\n{loop_c}"
    );
    assert!(
        loop_c.contains("forward__cf_stack_fallback"),
        "Loop-IR C99 should isolate <=256 KiB stack fallback:\n{loop_c}"
    );
    assert_eq!(
        loop_c.matches("float cf_arena[").count(),
        1,
        "Loop-IR C99 must declare stack cf_arena exactly once:\n{loop_c}"
    );

    // Compile and run both direct C99 and Loop-IR C99 with -Wall -Wextra -Werror
    let dir = fresh_temp_dir("small_stack_arena");
    for (tag, code) in [("direct", &c_code), ("loop_ir", &loop_c)] {
        let c_path = dir.0.join(format!("{tag}.c"));
        let bin_path = dir.0.join(format!("{tag}_bin"));
        let harness = format!(
            r#"{code}
#include <stdio.h>
#include <math.h>
int main(void) {{
    float x[16], out_legacy[16], out_ws[16], ws[FORWARD_WORKSPACE_F32_ELEMS + 4];
    for (int i = 0; i < 16; ++i) x[i] = (float)(i + 1) * 0.25f;
    for (size_t i = 0; i < FORWARD_WORKSPACE_F32_ELEMS + 4; ++i) ws[i] = NAN;
    forward(x, out_legacy);
    forward_with_workspace(x, out_ws, ws, FORWARD_WORKSPACE_F32_ELEMS);
    for (int i = 0; i < 16; ++i) {{
        float exp_v = (2.0f * x[i]) * x[i] + (2.0f * x[i]);
        if (fabsf(out_legacy[i] - exp_v) > 1e-5f || fabsf(out_ws[i] - exp_v) > 1e-5f) {{
            fprintf(stderr, "mismatch at %d: legacy=%f ws=%f exp=%f\n",
                    i, out_legacy[i], out_ws[i], exp_v);
            return 1;
        }}
    }}
    return 0;
}}
"#
        );
        fs::write(&c_path, harness).expect("write c harness");
        let cc_out = Command::new("cc")
            .args(["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-o"])
            .arg(&bin_path)
            .arg(&c_path)
            .arg("-lm")
            .output()
            .expect("invoke cc");
        assert!(
            cc_out.status.success(),
            "{tag} cc failed:\n{}",
            String::from_utf8_lossy(&cc_out.stderr)
        );
        let run_out = Command::new(&bin_path).output().expect("run binary");
        assert!(
            run_out.status.success(),
            "{tag} run failed:\n{}",
            String::from_utf8_lossy(&run_out.stderr)
        );
    }
}

#[test]
fn test_reserved_workspace_and_arena_elems_identifiers_compile_cleanly() {
    let mlir = r#"
module @reserved_ws_ids {
  func.func @forward(%workspace: tensor<4xf32>, %arena_elems: tensor<4xf32>) -> tensor<4xf32> {
    %s = stablehlo.add %workspace, %arena_elems : tensor<4xf32>
    %p = stablehlo.multiply %s, %workspace : tensor<4xf32>
    func.return %p : tensor<4xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse mlir");
    let cfg = TargetConfig::default();

    let c_code = emit_c_module_with_config(&module, &cfg).expect("emit C99");
    assert!(c_code.contains("v_workspace"), "C99 must escape workspace");
    assert!(
        c_code.contains("v_arena_elems"),
        "C99 must escape arena_elems"
    );

    let rs_code = emit_rust_module_with_config(&module, &cfg).expect("emit Rust");
    assert!(
        rs_code.contains("v_workspace"),
        "Rust must escape workspace"
    );
    assert!(
        rs_code.contains("v_arena_elems"),
        "Rust must escape arena_elems"
    );

    let dir = fresh_temp_dir("reserved_ws_ids");
    let c_path = dir.0.join("reserved.c");
    let c_obj = dir.0.join("reserved.o");
    fs::write(&c_path, &c_code).expect("write c");
    let cc_out = Command::new("cc")
        .args(["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"])
        .arg(&c_obj)
        .arg(&c_path)
        .output()
        .expect("compile c");
    assert!(
        cc_out.status.success(),
        "C99 with %workspace/%arena_elems failed:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let rs_path = dir.0.join("reserved.rs");
    let rs_lib = dir.0.join("libreserved.rlib");
    fs::write(&rs_path, &rs_code).expect("write rs");
    let rustc_out = Command::new("rustc")
        .args(["--edition=2021", "--crate-type=lib", "-D", "warnings", "-o"])
        .arg(&rs_lib)
        .arg(&rs_path)
        .output()
        .expect("compile rs");
    assert!(
        rustc_out.status.success(),
        "Rust with %workspace/%arena_elems failed:\n{}",
        String::from_utf8_lossy(&rustc_out.stderr)
    );
}

#[test]
#[ignore = "microbenchmark for before/after >256 KiB activation arena latency"]
fn bench_steady_state_large_arena_workspace_latency() {
    let mlir = r#"
module @bench_large_arena {
  func.func @forward(%x: tensor<262144xf32>) -> tensor<262144xf32> {
    %t1 = stablehlo.add %x, %x : tensor<262144xf32>
    %t2 = stablehlo.multiply %t1, %x : tensor<262144xf32>
    %t3 = stablehlo.add %t2, %t1 : tensor<262144xf32>
    func.return %t3 : tensor<262144xf32>
  }
}
"#;
    let dir = fresh_temp_dir("bench_large_arena");
    let module = parse_mlir(mlir).expect("parse bench mlir");
    let cfg = TargetConfig::default();
    let so_bytes = compile_shared_lib(&module, &cfg).expect("compile bench so");
    let so_path = dir.0.join("libbench_large_arena.so");
    fs::write(&so_path, &so_bytes).expect("write bench so");

    let mut meta = build_artifact_metadata(&module, Some("forward"), None).expect("meta");
    meta.lib_sha256 = sha256_hex(&so_bytes);
    let sidecar = sidecar_path_for_lib(&so_path);
    fs::write(&sidecar, serde_json::to_string_pretty(&meta).expect("json")).expect("write sidecar");

    let session = CastForgeSession::from_precompiled_lib(&so_path, None).expect("load bench");
    let mut ws = session
        .create_compiled_workspace()
        .expect("create bench ws");

    let x: Vec<f32> = (0..262_144).map(|i| (i % 17) as f32 * 0.125).collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Warmup
    for _ in 0..10 {
        session
            .run_typed_with_workspace(&[x_bytes.as_slice()], &mut ws)
            .expect("warmup");
    }

    let iters = 200u32;
    let start = std::time::Instant::now();
    for _ in 0..iters {
        session
            .run_typed_with_workspace(&[x_bytes.as_slice()], &mut ws)
            .expect("bench iter");
    }
    let elapsed = start.elapsed();
    let avg_us = elapsed.as_secs_f64() * 1e6 / f64::from(iters);
    eprintln!(
        "bench_steady_state_large_arena_workspace_latency: iters={iters}, \
         total_ms={:.2}, avg_us={avg_us:.1}, arena_f32_len={}",
        elapsed.as_secs_f64() * 1e3,
        ws.arena_f32_len()
    );
}

#[cfg(target_os = "linux")]
fn read_self_minor_page_faults() -> u64 {
    let Ok(stat) = fs::read_to_string("/proc/self/stat") else {
        return 0;
    };
    let Some((_, rest)) = stat.rsplit_once(") ") else {
        return 0;
    };
    rest.split_whitespace()
        .nth(7)
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0)
}

#[cfg(not(target_os = "linux"))]
fn read_self_minor_page_faults() -> u64 {
    0
}

#[test]
#[ignore = "microbenchmark for before/after pooled activation arena latency and page faults"]
fn bench_pooled_activation_arena_paths() {
    use castforge::ffi::{
        CastForgeDType, CastForgeTensor, castforge_free_tensors, castforge_session_run,
        castforge_session_run_into,
    };
    use std::ffi::c_char;

    if find_c_compiler().is_none() {
        return;
    }
    let mlir = r#"
module @bench_pooled_arena {
  func.func @forward(%x: tensor<524288xf32>) -> tensor<524288xf32> {
    %t1 = stablehlo.add %x, %x : tensor<524288xf32>
    %t2 = stablehlo.multiply %t1, %x : tensor<524288xf32>
    %t3 = stablehlo.add %t2, %t1 : tensor<524288xf32>
    func.return %t3 : tensor<524288xf32>
  }
}
"#;
    let dir = fresh_temp_dir("bench_pooled_arena");
    let module = parse_mlir(mlir).expect("parse bench mlir");
    let cfg = TargetConfig::default();
    let so_bytes = compile_shared_lib(&module, &cfg).expect("compile bench so");
    let so_path = dir.0.join("libbench_pooled_arena.so");
    fs::write(&so_path, &so_bytes).expect("write bench so");

    let mut meta = build_artifact_metadata(&module, Some("forward"), None).expect("meta");
    meta.lib_sha256 = sha256_hex(&so_bytes);
    let sidecar = sidecar_path_for_lib(&so_path);
    fs::write(&sidecar, serde_json::to_string_pretty(&meta).expect("json")).expect("write sidecar");

    let session = CastForgeSession::from_precompiled_lib(&so_path, None).expect("load bench");
    let arena_elems = session.arena_f32_len();
    assert!(
        arena_elems > 65_536,
        "expected multi-megabyte arena, got {arena_elems} f32 elems"
    );

    let x: Vec<f32> = (0..524_288).map(|i| (i % 17) as f32 * 0.125).collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut out_bytes = vec![0u8; x_bytes.len()];
    let mut shape = [524_288_i64];

    let iters = 100u32;

    // 1. castforge_session_run_into
    for _ in 0..5 {
        let mut in_t = CastForgeTensor {
            data: x_bytes.as_ptr().cast_mut(),
            byte_len: x_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        };
        let mut out_t = CastForgeTensor {
            data: out_bytes.as_mut_ptr(),
            byte_len: out_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        };
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_run_into(
                &raw const session,
                &raw mut in_t,
                1,
                &raw mut out_t,
                1,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0);
    }
    let flt0 = read_self_minor_page_faults();
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        let mut in_t = CastForgeTensor {
            data: x_bytes.as_ptr().cast_mut(),
            byte_len: x_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        };
        let mut out_t = CastForgeTensor {
            data: out_bytes.as_mut_ptr(),
            byte_len: out_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        };
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_run_into(
                &raw const session,
                &raw mut in_t,
                1,
                &raw mut out_t,
                1,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0);
    }
    let dt_into = t0.elapsed();
    let flt_into = read_self_minor_page_faults().saturating_sub(flt0);

    // 2. castforge_session_run
    for _ in 0..5 {
        let mut in_t = CastForgeTensor {
            data: x_bytes.as_ptr().cast_mut(),
            byte_len: x_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        };
        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_count = 0usize;
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_run(
                &raw const session,
                &raw mut in_t,
                1,
                &raw mut out_ptr,
                &raw mut out_count,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0);
        unsafe { castforge_free_tensors(out_ptr, out_count) };
    }
    let flt0 = read_self_minor_page_faults();
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        let mut in_t = CastForgeTensor {
            data: x_bytes.as_ptr().cast_mut(),
            byte_len: x_bytes.len(),
            shape: shape.as_mut_ptr(),
            rank: 1,
            dtype: CastForgeDType::F32 as i32,
        };
        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_count = 0usize;
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_run(
                &raw const session,
                &raw mut in_t,
                1,
                &raw mut out_ptr,
                &raw mut out_count,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0);
        unsafe { castforge_free_tensors(out_ptr, out_count) };
    }
    let dt_run = t0.elapsed();
    let flt_run = read_self_minor_page_faults().saturating_sub(flt0);

    // 3. CastForgeSession::run_f32
    let f32_inputs = vec![x];
    for _ in 0..5 {
        let _ = session.run_f32(&f32_inputs).expect("warmup run_f32");
    }
    let flt0 = read_self_minor_page_faults();
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        let _ = session.run_f32(&f32_inputs).expect("bench run_f32");
    }
    let dt_f32 = t0.elapsed();
    let flt_f32 = read_self_minor_page_faults().saturating_sub(flt0);

    // 4. CastForgeSession::run_typed_with_workspace (reference baseline)
    let mut ws = session
        .create_compiled_workspace()
        .expect("create bench ws");
    for _ in 0..5 {
        session
            .run_typed_with_workspace(&[x_bytes.as_slice()], &mut ws)
            .expect("warmup ws");
    }
    let flt0 = read_self_minor_page_faults();
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        session
            .run_typed_with_workspace(&[x_bytes.as_slice()], &mut ws)
            .expect("bench ws");
    }
    let dt_ws = t0.elapsed();
    let flt_ws = read_self_minor_page_faults().saturating_sub(flt0);

    let arena_mib = (arena_elems * 4) as f64 / (1024.0 * 1024.0);
    eprintln!(
        "bench_pooled_activation_arena_paths (iters={iters}, arena={arena_elems} f32 = \
         {arena_mib:.2} MiB):\n  \
         castforge_session_run_into: avg_us={:.1}, minor_faults={flt_into}\n  \
         castforge_session_run:      avg_us={:.1}, minor_faults={flt_run}\n  \
         run_f32:                    avg_us={:.1}, minor_faults={flt_f32}\n  \
         run_typed_with_workspace:   avg_us={:.1}, minor_faults={flt_ws}",
        dt_into.as_secs_f64() * 1e6 / f64::from(iters),
        dt_run.as_secs_f64() * 1e6 / f64::from(iters),
        dt_f32.as_secs_f64() * 1e6 / f64::from(iters),
        dt_ws.as_secs_f64() * 1e6 / f64::from(iters),
    );
}
