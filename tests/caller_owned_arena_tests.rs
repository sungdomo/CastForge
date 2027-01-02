//! Regression tests for caller-owned activation arenas across C99 (direct & Loop-IR),
//! Rust (direct & Loop-IR), and FFI `CompiledExecutionWorkspace` (ABI v4 + legacy v2/v3).

use castforge::codegen::{
    ARTIFACT_SESSION_ABI_VERSION, CodegenTarget, TargetConfig, compile_shared_lib,
    emit_c_from_loop_ir, emit_c_header, emit_c_header_with_config, emit_c_module_with_config,
    emit_rust_module_with_config, evaluate_module, generate_code, sha256_hex, sidecar_path_for_lib,
    try_lower_to_loop_ir,
};
use castforge::ffi::{
    CastForgeDType, CastForgeSession, CastForgeTensor, build_artifact_metadata,
    build_artifact_metadata_with_config, castforge_free_tensors, castforge_session_create_from_lib,
    castforge_session_destroy, castforge_session_run, castforge_session_run_into,
};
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
    assert!(direct_c.contains("int32_t forward_with_workspace("));
    assert!(direct_c.contains("float* arena, size_t arena_elems"));
    assert!(direct_h.contains("#include <stdint.h>"));
    assert!(direct_h.contains("FORWARD_WORKSPACE_F32_ELEMS"));
    assert!(direct_h.contains("int32_t forward_with_workspace("));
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
static int g_fail_calloc = 0;

static void* cf_test_calloc(size_t n, size_t sz) {{
    g_calloc_calls++;
    if (g_fail_calloc) return NULL;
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
    if (forward_with_workspace(x1, out_ws, ws, FORWARD_WORKSPACE_F32_ELEMS) != 0) return 30;
    if (g_calloc_calls != 0 || g_free_calls != 0) {{
        fprintf(stderr, "direct ws1 allocs: %d/%d\n", g_calloc_calls, g_free_calls);
        return 3;
    }}

    const void* ins2[1] = {{ x2 }};
    void* outs2[1] = {{ out_abi }};
    for (size_t i = 0; i < FORWARD_WORKSPACE_F32_ELEMS; ++i) ws[i] = -77777.0f;
    if (forward__cf_session_entry(ins2, outs2, 1, ws, FORWARD_WORKSPACE_F32_ELEMS) != 0) return 40;
    if (g_calloc_calls != 0 || g_free_calls != 0) {{
        fprintf(stderr, "direct abi5 allocs: %d/%d\n", g_calloc_calls, g_free_calls);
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

    // Undersized non-NULL workspace must return -2 with zero heap allocations.
    g_calloc_calls = 0;
    g_free_calls = 0;
    if (forward_with_workspace(x2, out_fb, ws, 16) != -2) return 7;
    if (forward__cf_session_entry(ins2, outs2, 1, ws, 16) != -2) return 8;
    if (g_calloc_calls != 0 || g_free_calls != 0) {{
        fprintf(stderr, "direct undersized allocs: %d/%d\n", g_calloc_calls, g_free_calls);
        return 9;
    }}

    // Simulated calloc OOM on NULL workspace must return -1.
    g_fail_calloc = 1;
    if (forward_with_workspace(x2, out_fb, NULL, 0) != -1) return 10;
    if (forward__cf_session_entry(ins2, outs2, 1, NULL, 0) != -1) return 11;
    g_fail_calloc = 0;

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
    assert!(loop_c.contains("int32_t forward_with_workspace("));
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
static int g_fail_calloc = 0;

static void* cf_test_calloc(size_t n, size_t sz) {{
    g_calloc_calls++;
    if (g_fail_calloc) return NULL;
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
    if (forward_with_workspace(x, mask, out_ws, ws, FORWARD_WORKSPACE_F32_ELEMS) != 0) return 30;
    const void* ins[2] = {{ x, mask }};
    void* outs[1] = {{ out_abi }};
    if (forward__cf_session_entry(ins, outs, 1, ws, FORWARD_WORKSPACE_F32_ELEMS) != 0) return 31;
    if (g_calloc_calls != 0 || g_free_calls != 0) {{
        fprintf(stderr, "loop-ir allocs: %d/%d\n", g_calloc_calls, g_free_calls);
        return 3;
    }}

    forward(x, mask, out_ref);
    for (size_t i = 0; i < n; ++i) {{
        if (fabsf(out_ws[i] - out_ref[i]) > 1e-5f) return 4;
        if (fabsf(out_abi[i] - out_ref[i]) > 1e-5f) return 5;
    }}

    // Undersized non-NULL workspace must return -2 with zero heap allocations.
    g_calloc_calls = 0;
    g_free_calls = 0;
    if (forward_with_workspace(x, mask, out_ws, ws, 16) != -2) return 6;
    if (forward__cf_session_entry(ins, outs, 1, ws, 16) != -2) return 7;
    if (g_calloc_calls != 0 || g_free_calls != 0) return 8;

    // Simulated calloc OOM on NULL workspace must return -1.
    g_fail_calloc = 1;
    if (forward_with_workspace(x, mask, out_ws, NULL, 0) != -1) return 9;
    if (forward__cf_session_entry(ins, outs, 1, NULL, 0) != -1) return 10;
    g_fail_calloc = 0;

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
    assert_eq!(meta.session_abi_version, 5);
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
    if (forward_with_workspace(x, out_ws, ws, FORWARD_WORKSPACE_F32_ELEMS) != 0) return 2;
    if (forward_with_workspace(x, out_ws, ws, 1) != -2) return 3;
    const void* ins[1] = {{ x }};
    void* outs[1] = {{ out_ws }};
    if (forward__cf_session_entry(ins, outs, 1, ws, 1) != -2) return 4;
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

#[test]
fn test_ffi_session_arena_pooling_and_v5_error_propagation() {
    let Some(cc) = find_c_compiler() else {
        return;
    };
    let dir = fresh_temp_dir("ffi_arena_pool_v5");
    let mlir = r#"
module @pool_probe {
  func.func @probe(%x: tensor<4xf32>) -> tensor<4xf32> {
    func.return %x : tensor<4xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse probe mlir");

    // Custom ABI v5 shared library that verifies non-NULL 64-byte-aligned pooled arena delivery,
    // pointer reuse across sequential calls, and returns -1/-2 error codes on sentinel inputs.
    let c_src = r#"
#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>

static _Atomic uintptr_t g_last_arena_addr = 0;
static _Atomic uint64_t g_reuse_count = 0;

int32_t probe__cf_session_entry(
    const void* const* inputs,
    void* const* outputs,
    int32_t intra_op_num_threads,
    float* arena,
    size_t arena_elems)
{
    (void)intra_op_num_threads;
    const float* x = (const float*)inputs[0];
    float* y = (float*)outputs[0];

    if (x[0] == -1.0f) return -1;
    if (x[0] == -2.0f) return -2;

    if (arena == NULL) return -10;
    if (((uintptr_t)arena % 64u) != 0u) return -11;
    if (arena_elems < 70000u) return -2;

    uintptr_t addr = (uintptr_t)arena;
    uintptr_t prev = atomic_exchange(&g_last_arena_addr, addr);
    if (prev == addr) {
        atomic_fetch_add(&g_reuse_count, 1u);
    }

    for (size_t i = 0; i < 4u; ++i) {
        arena[i] = x[i] * 2.0f;
        y[i] = arena[i];
    }
    y[3] = (float)atomic_load(&g_reuse_count);
    return 0;
}
"#;
    let c_path = dir.0.join("probe_v5.c");
    let so_path = dir.0.join("libprobe_v5.so");
    fs::write(&c_path, c_src).expect("write probe_v5.c");
    let cc_out = Command::new(cc)
        .args(["-std=c11", "-shared", "-fPIC", "-O2", "-o"])
        .arg(&so_path)
        .arg(&c_path)
        .output()
        .expect("compile probe_v5.so");
    assert!(
        cc_out.status.success(),
        "compile probe_v5.so failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let so_bytes = fs::read(&so_path).expect("read probe_v5.so");
    let mut meta = build_artifact_metadata(&module, Some("probe"), None).expect("build meta");
    meta.session_abi_version = 5;
    meta.arena_f32_len = 70_000;
    meta.lib_sha256 = sha256_hex(&so_bytes);
    let sidecar = sidecar_path_for_lib(&so_path);
    fs::write(
        &sidecar,
        serde_json::to_string_pretty(&meta).expect("serialize meta"),
    )
    .expect("write sidecar");

    // 1. Rust single-output f32 path reuses pooled arena
    let session = CastForgeSession::from_precompiled_lib(&so_path, None).expect("load v5 probe");
    let out1 = session
        .run_f32(&[vec![1.0_f32, 2.0, 3.0, 0.0]])
        .expect("first run");
    assert_eq!(out1[0], 2.0);
    let out2 = session
        .run_f32(&[vec![2.0_f32, 3.0, 4.0, 0.0]])
        .expect("second run");
    assert_eq!(out2[0], 4.0);
    assert!(
        out2[3] >= 1.0,
        "expected pooled arena pointer reuse on second run, got reuse_count={}",
        out2[3]
    );

    // 2. Concurrent multi-threaded runs succeed safely with pooled arenas
    let session = std::sync::Arc::new(session);
    let mut handles = Vec::new();
    for tid in 0..4u32 {
        let s = std::sync::Arc::clone(&session);
        handles.push(std::thread::spawn(move || {
            for step in 0..8u32 {
                let v = (tid * 10 + step + 1) as f32;
                let out = s
                    .run_f32(&[vec![v, v + 1.0, v + 2.0, 0.0]])
                    .expect("thread run");
                assert_eq!(out[0], v * 2.0);
            }
        }));
    }
    for h in handles {
        h.join().expect("join thread");
    }

    // 3. Rust error propagation for -1 (OOM) and -2 (undersized workspace)
    let err_oom = session
        .run_f32(&[vec![-1.0_f32, 0.0, 0.0, 0.0]])
        .expect_err("OOM status -1 must fail");
    assert!(
        err_oom.contains("out of memory"),
        "unexpected OOM error: {err_oom}"
    );
    let err_under = session
        .run_f32(&[vec![-2.0_f32, 0.0, 0.0, 0.0]])
        .expect_err("undersized status -2 must fail");
    assert!(
        err_under.contains("undersized"),
        "unexpected undersized error: {err_under}"
    );

    // 4. C FFI castforge_session_run & castforge_session_run_into pooling + error propagation
    let lib_cstr = std::ffi::CString::new(so_path.to_str().expect("utf8 path")).expect("cstr path");
    let mut raw_sess: *mut CastForgeSession = std::ptr::null_mut();
    let mut raw_err: *mut std::ffi::c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_create_from_lib(
            lib_cstr.as_ptr(),
            std::ptr::null(),
            &raw mut raw_sess,
            &raw mut raw_err,
        )
    };
    assert_eq!(rc, 0, "create_from_lib failed");
    assert!(!raw_sess.is_null());

    let mut in_data = [3.0_f32, 4.0, 5.0, 0.0];
    let mut shape = [4_i64];
    let in_tensor = CastForgeTensor {
        data: in_data.as_mut_ptr().cast::<u8>(),
        byte_len: size_of_val(&in_data),
        shape: shape.as_mut_ptr(),
        rank: 1,
        dtype: CastForgeDType::F32 as i32,
    };

    // castforge_session_run (2 calls -> pooled arena reused)
    let mut prev_reuse = 0.0_f32;
    for iter in 0..2 {
        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_count: usize = 0;
        let rc = unsafe {
            castforge_session_run(
                raw_sess,
                &raw const in_tensor,
                1,
                &raw mut out_ptr,
                &raw mut out_count,
                &raw mut raw_err,
            )
        };
        assert_eq!(rc, 0, "castforge_session_run iter {iter} failed");
        assert_eq!(out_count, 1);
        let out_slice = unsafe { std::slice::from_raw_parts((*out_ptr).data.cast::<f32>(), 4) };
        assert_eq!(out_slice[0], 6.0);
        if iter == 1 {
            assert!(
                out_slice[3] > prev_reuse,
                "expected castforge_session_run to reuse pooled arena"
            );
        }
        prev_reuse = out_slice[3];
        unsafe { castforge_free_tensors(out_ptr, out_count) };
    }

    // castforge_session_run_into (used by Python IOBinding; 2 calls -> pooled arena reused)
    let mut out_buf = [0.0_f32; 4];
    let mut out_tensor = CastForgeTensor {
        data: out_buf.as_mut_ptr().cast::<u8>(),
        byte_len: size_of_val(&out_buf),
        shape: shape.as_mut_ptr(),
        rank: 1,
        dtype: CastForgeDType::F32 as i32,
    };
    for iter in 0..2 {
        let rc = unsafe {
            castforge_session_run_into(
                raw_sess,
                &raw const in_tensor,
                1,
                &raw mut out_tensor,
                1,
                &raw mut raw_err,
            )
        };
        assert_eq!(rc, 0, "castforge_session_run_into iter {iter} failed");
        assert_eq!(out_buf[0], 6.0);
        if iter == 1 {
            assert!(
                out_buf[3] > prev_reuse,
                "expected castforge_session_run_into to reuse pooled arena"
            );
        }
        prev_reuse = out_buf[3];
    }

    // C FFI error propagation for -1 on castforge_session_run_into
    in_data[0] = -1.0_f32;
    let err_in_tensor = CastForgeTensor {
        data: in_data.as_mut_ptr().cast::<u8>(),
        byte_len: size_of_val(&in_data),
        shape: shape.as_mut_ptr(),
        rank: 1,
        dtype: CastForgeDType::F32 as i32,
    };
    let rc_err = unsafe {
        castforge_session_run_into(
            raw_sess,
            &raw const err_in_tensor,
            1,
            &raw mut out_tensor,
            1,
            &raw mut raw_err,
        )
    };
    assert_ne!(rc_err, 0, "expected non-zero C FFI return code on OOM");
    assert!(!raw_err.is_null(), "expected out_error message on OOM");
    let err_msg = unsafe { std::ffi::CStr::from_ptr(raw_err) }
        .to_string_lossy()
        .into_owned();
    assert!(
        err_msg.contains("out of memory"),
        "unexpected C FFI OOM error: {err_msg}"
    );
    unsafe {
        castforge::ffi::castforge_free_string(raw_err);
        castforge_session_destroy(raw_sess);
    }
}

#[test]
fn test_abi_v4_void_session_entry_backward_compatibility() {
    let Some(cc) = find_c_compiler() else {
        return;
    };
    let dir = fresh_temp_dir("abi_v4_compat");
    let mlir = r#"
module @abi_v4_compat {
  func.func @add4(%x: tensor<4xf32>) -> tensor<4xf32> {
    func.return %x : tensor<4xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse mlir");
    let c_src = r#"
#include <stddef.h>
#include <stdint.h>

void add4__cf_session_entry(
    const void* const* inputs,
    void* const* outputs,
    int32_t intra_op_num_threads,
    float* arena,
    size_t arena_elems)
{
    (void)intra_op_num_threads;
    const float* x = (const float*)inputs[0];
    float* y = (float*)outputs[0];
    float bonus = (arena != NULL && arena_elems >= 70000u) ? 1.0f : 0.0f;
    for (size_t i = 0; i < 4u; ++i) {
        y[i] = x[i] + bonus;
    }
}
"#;
    let c_path = dir.0.join("add4_v4.c");
    let so_path = dir.0.join("libadd4_v4.so");
    fs::write(&c_path, c_src).expect("write add4_v4.c");
    let cc_out = Command::new(cc)
        .args(["-std=c99", "-shared", "-fPIC", "-O2", "-o"])
        .arg(&so_path)
        .arg(&c_path)
        .output()
        .expect("compile add4_v4.so");
    assert!(cc_out.status.success());

    let so_bytes = fs::read(&so_path).expect("read add4_v4.so");
    let mut meta = build_artifact_metadata(&module, Some("add4"), None).expect("build meta");
    meta.session_abi_version = 4;
    meta.arena_f32_len = 70_000;
    meta.lib_sha256 = sha256_hex(&so_bytes);
    let sidecar = sidecar_path_for_lib(&so_path);
    fs::write(
        &sidecar,
        serde_json::to_string_pretty(&meta).expect("serialize meta"),
    )
    .expect("write sidecar");

    let session = CastForgeSession::from_precompiled_lib(&so_path, None).expect("load abi v4 lib");
    let out = session
        .run_f32(&[vec![1.0_f32, 2.0, 3.0, 4.0]])
        .expect("run abi v4 lib");
    assert_eq!(out, vec![2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn test_non_default_target_config_metadata_and_header_compile() {
    let Some(cc) = find_c_compiler() else {
        return;
    };
    let dir = fresh_temp_dir("target_cfg_meta");
    let module = parse_mlir(LARGE_LOOP_IR_MIXED_MLIR).expect("parse mlir");
    let cfg = TargetConfig {
        tile_m: 16,
        tile_n: 16,
        tile_k: 16,
        vectorize: false,
        unroll_factor: 2,
        ..TargetConfig::default()
    };

    let meta = build_artifact_metadata_with_config(&module, Some("forward"), None, &cfg)
        .expect("build meta with config");
    let hdr = emit_c_header_with_config(&module, &cfg).expect("emit header with config");
    let c_src = emit_c_module_with_config(&module, &cfg).expect("emit c with config");

    let expected_define = format!(
        "#define FORWARD_WORKSPACE_F32_ELEMS ((size_t){}ULL)",
        meta.arena_f32_len
    );
    assert!(
        hdr.contains(&expected_define),
        "header workspace define mismatch:\n{hdr}"
    );
    assert!(
        c_src.contains(&expected_define),
        "C source workspace define mismatch:\n{c_src}"
    );
    assert!(
        hdr.contains("int32_t forward_with_workspace("),
        "header must declare int32_t forward_with_workspace:\n{hdr}"
    );

    // Verify generated header + generated C file compile together cleanly with -Werror.
    let h_path = dir.0.join("forward.h");
    let c_path = dir.0.join("forward.c");
    let main_path = dir.0.join("main.c");
    let bin_path = dir.0.join("main_bin");
    fs::write(&h_path, &hdr).expect("write header");
    fs::write(&c_path, &c_src).expect("write c");
    fs::write(
        &main_path,
        r#"
#include "forward.h"
#include <stdlib.h>
int main(void) {
    float* ws = (float*)calloc(FORWARD_WORKSPACE_F32_ELEMS, sizeof(float));
    if (!ws) return 1;
    free(ws);
    return 0;
}
"#,
    )
    .expect("write main.c");
    let compile = Command::new(cc)
        .args(["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(&dir.0)
        .arg(&main_path)
        .arg(&c_path)
        .args(["-lm", "-o"])
        .arg(&bin_path)
        .output()
        .expect("compile header + c");
    assert!(
        compile.status.success(),
        "header + C compile failed:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );
}
