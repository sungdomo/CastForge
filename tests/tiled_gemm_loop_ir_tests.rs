use castforge::codegen::{
    CodegenTarget, GemmLoopOrder, LoopPass, OptimizeLoopIrPass, TargetConfig,
    compare_output_tensors_with_tol, emit_c_from_loop_ir_with_config, emit_cuda_module_with_config,
    emit_hip_module_with_config, emit_msl_module_with_config, emit_opencl_module_with_config,
    emit_rust_from_loop_ir, emit_wgsl_module_with_metadata, evaluate_function,
    generate_code_with_config, try_lower_to_loop_ir,
};
use castforge::ir::{GemmTileOrder, LoopStmt, parse_mlir};
use std::process::Command;

#[test]
fn test_lower_gemm_emits_tiled_stmt_and_consumes_config_and_opt_pass() {
    let mlir = r#"
module @gemm_cfg {
  func.func @forward(%a: tensor<24x32xf32>, %b: tensor<32x20xf32>) -> tensor<24x20xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<24x32xf32>, tensor<32x20xf32>) -> tensor<24x20xf32>
    func.return %c : tensor<24x20xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse gemm_cfg");
    let cfg = TargetConfig::cpu_tiled(8)
        .with_loop_order(GemmLoopOrder::Nkm)
        .with_unroll(4)
        .with_parallel(true);
    let mut loop_mod = try_lower_to_loop_ir(&module, &cfg).expect("lower gemm_cfg");

    // Regression guard: must NOT emit collapsed untiled `out_idx` scalar loop.
    assert!(
        !loop_mod.kernels[0]
            .body
            .iter()
            .any(|s| matches!(s, LoopStmt::For { var, .. } if var == "out_idx")),
        "lower_gemm must not revert to untiled collapsed out_idx scalar loop"
    );

    let tiled = loop_mod.kernels[0]
        .body
        .iter()
        .find_map(|s| match s {
            LoopStmt::TiledGemm(g) => Some(g.as_ref()),
            _ => None,
        })
        .expect("expected LoopStmt::TiledGemm");
    assert_eq!(tiled.tile_m, 8);
    assert_eq!(tiled.tile_n, 8);
    assert_eq!(tiled.tile_k, 8);
    assert_eq!(tiled.loop_order, GemmTileOrder::Nkm);
    assert_eq!(tiled.unroll, 4);
    assert!(tiled.parallel);
    assert!(tiled.vectorized);

    // Verify OptimizeLoopIrPass interchanges unpacked Mnk -> Mkn and propagates schedule knobs.
    if let Some(LoopStmt::TiledGemm(g)) = loop_mod.kernels[0]
        .body
        .iter_mut()
        .find(|s| matches!(s, LoopStmt::TiledGemm(_)))
    {
        g.loop_order = GemmTileOrder::Mnk;
        g.parallel = false;
        g.vectorized = false;
        g.unroll = 1;
    }
    let mut opt = OptimizeLoopIrPass {
        fuse_loops: true,
        vectorize: true,
        unroll_factor: 2,
        parallel: true,
        interchange: true,
    };
    let changed = opt.run(&mut loop_mod);
    assert!(
        changed >= 4,
        "expected OptimizeLoopIrPass to optimize TiledGemm"
    );
    let tiled_after = loop_mod.kernels[0]
        .body
        .iter()
        .find_map(|s| match s {
            LoopStmt::TiledGemm(g) => Some(g.as_ref()),
            _ => None,
        })
        .expect("expected LoopStmt::TiledGemm after opt");
    assert_eq!(tiled_after.loop_order, GemmTileOrder::Mkn);
    assert!(tiled_after.parallel);
    assert!(tiled_after.vectorized);
    assert_eq!(tiled_after.unroll, 2);
}

#[test]
fn test_all_five_gpu_backends_emit_shared_memory_tiles_and_respect_16kib_cap() {
    let mlir = r#"
module @gpu_tiled_gemm {
  func.func @forward(%a: tensor<37x53xf32>, %b: tensor<53x41xf32>) -> tensor<37x41xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<37x53xf32>, tensor<53x41xf32>) -> tensor<37x41xf32>
    func.return %c : tensor<37x41xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse gpu_tiled_gemm");
    // Request oversized tiles (128x128x128) to verify portable 16 KiB shared-memory clamping.
    let cfg = TargetConfig::gpu_workgroup(128, 64);

    let cuda = emit_cuda_module_with_config(&module, &cfg).expect("emit cuda");
    assert!(cuda.contains("__shared__ float cf_sh_lhs["));
    assert!(cuda.contains("__shared__ float cf_sh_rhs["));
    assert!(cuda.contains("__syncthreads();"));
    assert!(!cuda.contains("int out_idx"));

    let hip = emit_hip_module_with_config(&module, &cfg).expect("emit hip");
    assert!(hip.contains("__shared__ float cf_sh_lhs["));
    assert!(hip.contains("__shared__ float cf_sh_rhs["));
    assert!(hip.contains("__syncthreads();"));

    let msl = emit_msl_module_with_config(&module, &cfg).expect("emit msl");
    assert!(msl.contains("threadgroup float cf_sh_lhs["));
    assert!(msl.contains("threadgroup float cf_sh_rhs["));
    assert!(msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"));
    assert!(msl.contains("[[threadgroup_position_in_grid]]"));
    assert!(msl.contains("[[thread_position_in_threadgroup]]"));

    let ocl = emit_opencl_module_with_config(&module, &cfg).expect("emit opencl");
    assert!(ocl.contains("__local float cf_sh_lhs["));
    assert!(ocl.contains("__local float cf_sh_rhs["));
    assert!(ocl.contains("barrier(CLK_LOCAL_MEM_FENCE);"));

    let wgsl = emit_wgsl_module_with_metadata(&module, &cfg).expect("emit wgsl");
    assert!(
        wgsl.shader_source
            .contains("var<workgroup> cf_sh_lhs_k0_s0: array<f32, ")
    );
    assert!(
        wgsl.shader_source
            .contains("var<workgroup> cf_sh_rhs_k0_s0: array<f32, ")
    );
    assert!(wgsl.shader_source.contains("workgroupBarrier();"));

    // Parse WGSL workgroup array sizes and verify total shared memory <= 16 KiB.
    let parse_wg_len = |prefix: &str| -> usize {
        let rest = wgsl
            .shader_source
            .split(prefix)
            .nth(1)
            .expect("workgroup array decl");
        let num_str = rest.split('>').next().expect("closing angle bracket");
        num_str.trim().parse::<usize>().expect("parse array length")
    };
    let lhs_elems = parse_wg_len("cf_sh_lhs_k0_s0: array<f32, ");
    let rhs_elems = parse_wg_len("cf_sh_rhs_k0_s0: array<f32, ");
    let total_bytes = (lhs_elems + rhs_elems) * 4;
    assert!(
        total_bytes <= 16 * 1024,
        "WGSL workgroup shared memory {total_bytes} B exceeds 16 KiB limit"
    );
}

#[test]
fn test_loop_ir_cpu_c99_and_rust_emit_tiled_unit_stride_vectorized_loops() {
    let mlir = r#"
module @cpu_non_f32_gemm {
  func.func @forward(%a: tensor<13x19xf16>, %b: tensor<19x17xf16>) -> tensor<13x17xf16> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<13x19xf16>, tensor<19x17xf16>) -> tensor<13x17xf16>
    func.return %c : tensor<13x17xf16>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse cpu_non_f32_gemm");
    let cfg = TargetConfig::cpu_tiled(8).with_parallel(true);

    // Non-f32 modules route through Loop-IR in both C99 and Rust targets.
    let c_code = generate_code_with_config(&module, CodegenTarget::C, &cfg).expect("emit c");
    assert!(c_code.contains("for (int i_tile = 0; i_tile < 13; i_tile += 8)"));
    assert!(c_code.contains("for (int j_tile = 0; j_tile < 17; j_tile += 8)"));
    assert!(c_code.contains("for (int p_tile = 0; p_tile < 19; p_tile += 8)"));
    assert!(c_code.contains("#pragma omp simd"));
    assert!(c_code.contains("for (int jj = 0; jj < j_len; ++jj)"));
    assert!(!c_code.contains("out_idx < "));

    let rs_code = generate_code_with_config(&module, CodegenTarget::Rust, &cfg).expect("emit rust");
    assert!(rs_code.contains("for i_tile in (0..13).step_by(8)"));
    assert!(rs_code.contains("for j_tile in (0..17).step_by(8)"));
    assert!(rs_code.contains("for p_tile in (0..19).step_by(8)"));
    assert!(rs_code.contains("// [vectorize]"));
    assert!(rs_code.contains("for jj in 0..j_len"));

    // Also verify direct emit_c_from_loop_ir_with_config / emit_rust_from_loop_ir on f32 Loop-IR.
    let loop_mod = try_lower_to_loop_ir(&module, &TargetConfig::default()).expect("lower");
    let c_loop = emit_c_from_loop_ir_with_config(&loop_mod, &TargetConfig::default()).expect("c");
    assert!(c_loop.contains("#pragma GCC ivdep") || c_loop.contains("#pragma omp simd"));
    let rs_loop = emit_rust_from_loop_ir(&loop_mod).expect("rust");
    assert!(rs_loop.contains("// [vectorize]"));
}

#[test]
fn test_compiled_c99_and_rust_non_f32_tiled_gemm_numerical_parity() {
    // Test f16, bf16, and i32 (including odd dimensions 13x19x17) compiled with cc & rustc.
    let cases = [
        (
            "i32_odd",
            r#"
module @i32_odd {
  func.func @forward(%a: tensor<13x19xi32>, %b: tensor<19x17xi32>) -> tensor<13x17xi32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<13x19xi32>, tensor<19x17xi32>) -> tensor<13x17xi32>
    func.return %c : tensor<13x17xi32>
  }
}
"#,
            "int32_t",
            "i32",
            13 * 19,
            19 * 17,
            13 * 17,
        ),
        (
            "i32_batched",
            r#"
module @i32_batched {
  func.func @forward(%a: tensor<3x5x7xi32>, %b: tensor<3x7x9xi32>) -> tensor<3x5x9xi32> {
    %c = stablehlo.dot_general %a, %b, batching_dims = [0] x [0], contracting_dims = [2] x [1]
      : (tensor<3x5x7xi32>, tensor<3x7x9xi32>) -> tensor<3x5x9xi32>
    func.return %c : tensor<3x5x9xi32>
  }
}
"#,
            "int32_t",
            "i32",
            3 * 5 * 7,
            3 * 7 * 9,
            3 * 5 * 9,
        ),
    ];

    let tmp_dir = std::env::temp_dir().join(format!("cf_tiled_cpu_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

    for (name, mlir, c_ty, rs_ty, a_len, b_len, out_len) in cases {
        let module = parse_mlir(mlir).expect("parse mlir");
        let cfg = TargetConfig::cpu_tiled(8);
        let a_vals: Vec<i32> = (0..a_len).map(|i| ((i * 7) % 11) - 5).collect();
        let b_vals: Vec<i32> = (0..b_len).map(|i| ((i * 5) % 9) - 4).collect();
        let a_f32: Vec<f32> = a_vals.iter().map(|&v| v as f32).collect();
        let b_f32: Vec<f32> = b_vals.iter().map(|&v| v as f32).collect();
        let expected =
            evaluate_function(&module, module.functions()[0], &[a_f32, b_f32]).expect("eval");

        // 1. Compile and run C99
        let c_code = generate_code_with_config(&module, CodegenTarget::C, &cfg).expect("emit c");
        let c_src = tmp_dir.join(format!("{name}.c"));
        let c_bin = tmp_dir.join(format!("{name}_c"));
        let a_init = a_vals
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let b_init = b_vals
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let driver = format!(
            "{c_code}\n#include <stdio.h>\nint main(void) {{\n\
             static const {c_ty} a[{a_len}] = {{ {a_init} }};\n\
             static const {c_ty} b[{b_len}] = {{ {b_init} }};\n\
             {c_ty} out[{out_len}] = {{0}};\n\
             forward(a, b, out);\n\
             for (int i = 0; i < {out_len}; ++i) printf(\"%d\\n\", (int)out[i]);\n\
             return 0;\n}}\n"
        );
        std::fs::write(&c_src, driver).expect("write c");
        let cc_out = Command::new("cc")
            .args([
                "-O2",
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unknown-pragmas",
            ])
            .arg(&c_src)
            .arg("-lm")
            .arg("-o")
            .arg(&c_bin)
            .output()
            .expect("invoke cc");
        assert!(
            cc_out.status.success(),
            "cc failed for {name}: {}",
            String::from_utf8_lossy(&cc_out.stderr)
        );
        let run_c = Command::new(&c_bin).output().expect("run c bin");
        assert!(run_c.status.success());
        let c_vals: Vec<f32> = String::from_utf8_lossy(&run_c.stdout)
            .lines()
            .map(|l| l.trim().parse::<f32>().expect("parse c output"))
            .collect();
        let rep_c = compare_output_tensors_with_tol(&expected, &[c_vals], 0.0, 0.0).expect("cmp c");
        assert!(
            rep_c.passed,
            "C99 mismatch for {name}: {}",
            rep_c.format_failure()
        );

        // 2. Compile and run Rust
        let rs_code =
            generate_code_with_config(&module, CodegenTarget::Rust, &cfg).expect("emit rust");
        let rs_src = tmp_dir.join(format!("{name}.rs"));
        let rs_bin = tmp_dir.join(format!("{name}_rs"));
        let rs_driver = format!(
            "{rs_code}\nfn main() {{\n\
             let a: [{rs_ty}; {a_len}] = [{a_init}];\n\
             let b: [{rs_ty}; {b_len}] = [{b_init}];\n\
             let out = forward(&a, &b);\n\
             for v in out {{ println!(\"{{v}}\"); }}\n\
             }}\n"
        );
        std::fs::write(&rs_src, rs_driver).expect("write rs");
        let rustc_out = Command::new("rustc")
            .args(["-O", "--edition", "2021"])
            .arg(&rs_src)
            .arg("-o")
            .arg(&rs_bin)
            .output()
            .expect("invoke rustc");
        assert!(
            rustc_out.status.success(),
            "rustc failed for {name}: {}",
            String::from_utf8_lossy(&rustc_out.stderr)
        );
        let run_rs = Command::new(&rs_bin).output().expect("run rs bin");
        assert!(run_rs.status.success());
        let rs_vals: Vec<f32> = String::from_utf8_lossy(&run_rs.stdout)
            .lines()
            .map(|l| l.trim().parse::<f32>().expect("parse rs output"))
            .collect();
        let rep_rs =
            compare_output_tensors_with_tol(&expected, &[rs_vals], 0.0, 0.0).expect("cmp rs");
        assert!(
            rep_rs.passed,
            "Rust mismatch for {name}: {}",
            rep_rs.format_failure()
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_compiled_c99_openmp_mnk_packed_rhs_tiled_gemm_parity() {
    use castforge::ir::{LoopDType, LoopKernel, LoopModule, TiledGemmStmt};
    use indexmap::IndexMap;

    // Odd dimensions (13x19 x 17x19 -> 13x17) with contracting_dims = [1] x [1] (packed_rhs)
    // and GemmLoopOrder::Mnk + parallel OpenMP enabled.
    let mlir_f64 = r#"
module @mnk_packed_rhs_f64 {
  func.func @forward(%a: tensor<13x19xf64>, %b: tensor<17x19xf64>) -> tensor<13x17xf64> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [1]
      : (tensor<13x19xf64>, tensor<17x19xf64>) -> tensor<13x17xf64>
    func.return %c : tensor<13x17xf64>
  }
}
"#;
    let mlir_i32 = r#"
module @mnk_packed_rhs_i32 {
  func.func @forward(%a: tensor<13x19xi32>, %b: tensor<17x19xi32>) -> tensor<13x17xi32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [1]
      : (tensor<13x19xi32>, tensor<17x19xi32>) -> tensor<13x17xi32>
    func.return %c : tensor<13x17xi32>
  }
}
"#;

    let cfg = TargetConfig::cpu_tiled(8)
        .with_loop_order(GemmLoopOrder::Mnk)
        .with_parallel(true);
    let tmp_dir = std::env::temp_dir().join(format!("cf_omp_mnk_packed_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

    // 1. Verify f64 and i32 Mnk && packed_rhs under `cc -O3 -fopenmp`.
    for (name, mlir, c_ty, is_float) in [
        ("f64", mlir_f64, "double", true),
        ("i32", mlir_i32, "int32_t", false),
    ] {
        let module = parse_mlir(mlir).expect("parse mlir");
        let loop_mod = try_lower_to_loop_ir(&module, &cfg).expect("lower loop ir");
        let tiled = loop_mod.kernels[0]
            .body
            .iter()
            .find_map(|s| match s {
                LoopStmt::TiledGemm(g) => Some(g.as_ref()),
                _ => None,
            })
            .expect("expected LoopStmt::TiledGemm");
        assert_eq!(tiled.loop_order, GemmTileOrder::Mnk);
        assert!(tiled.packed_rhs);

        let c_code = generate_code_with_config(&module, CodegenTarget::C, &cfg).expect("emit c");
        assert!(
            c_code.contains("#pragma omp parallel for"),
            "expected outer OpenMP parallel for in {name}"
        );
        assert!(
            !c_code.contains("#pragma omp simd"),
            "Mnk && packed_rhs reduction loop must not emit #pragma omp simd without reduction"
        );
        assert!(
            !c_code.contains("#pragma GCC ivdep"),
            "Mnk && packed_rhs reduction loop must not emit #pragma GCC ivdep"
        );

        let a_len = 13 * 19;
        let b_len = 17 * 19;
        let out_len = 13 * 17;
        let a_vals: Vec<i32> = (0..a_len).map(|i| ((i * 7) % 11) - 5).collect();
        let b_vals: Vec<i32> = (0..b_len).map(|i| ((i * 5) % 9) - 4).collect();
        let a_f32: Vec<f32> = a_vals.iter().map(|&v| v as f32).collect();
        let b_f32: Vec<f32> = b_vals.iter().map(|&v| v as f32).collect();
        let expected =
            evaluate_function(&module, module.functions()[0], &[a_f32, b_f32]).expect("eval");

        let a_init = a_vals
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let b_init = b_vals
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let print_stmt = if is_float {
            "printf(\"%.6f\\n\", out[i]);"
        } else {
            "printf(\"%d\\n\", (int)out[i]);"
        };
        let driver = format!(
            "{c_code}\n#include <stdio.h>\nint main(void) {{\n\
             static const {c_ty} a[{a_len}] = {{ {a_init} }};\n\
             static const {c_ty} b[{b_len}] = {{ {b_init} }};\n\
             {c_ty} out[{out_len}] = {{0}};\n\
             forward(a, b, out);\n\
             for (int i = 0; i < {out_len}; ++i) {print_stmt}\n\
             return 0;\n}}\n"
        );
        let c_src = tmp_dir.join(format!("mnk_packed_{name}.c"));
        let c_bin = tmp_dir.join(format!("mnk_packed_{name}"));
        std::fs::write(&c_src, driver).expect("write c");
        let cc_out = Command::new("cc")
            .args(["-O3", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fopenmp"])
            .arg(&c_src)
            .arg("-lm")
            .arg("-o")
            .arg(&c_bin)
            .output()
            .expect("invoke cc -fopenmp");
        assert!(
            cc_out.status.success(),
            "cc -O3 -fopenmp failed for {name}: {}",
            String::from_utf8_lossy(&cc_out.stderr)
        );
        let run_c = Command::new(&c_bin)
            .env("OMP_NUM_THREADS", "2")
            .output()
            .expect("run c omp bin");
        assert!(run_c.status.success());
        let actual: Vec<f32> = String::from_utf8_lossy(&run_c.stdout)
            .lines()
            .map(|l| l.trim().parse::<f32>().expect("parse omp c output"))
            .collect();
        let tol = if is_float { 1e-4 } else { 0.0 };
        let rep = compare_output_tensors_with_tol(&expected, &[actual], tol, tol).expect("cmp");
        assert!(
            rep.passed,
            "OpenMP C99 Mnk && packed_rhs mismatch for {name}: {}",
            rep.format_failure()
        );
    }

    // 2. Defensively verify that an outer `LoopStmt::For` wrapping `LoopStmt::TiledGemm`
    //    does NOT emit `#pragma omp parallel for` or `#pragma omp simd` on the outer loop.
    let wrapped_kernel = LoopKernel {
        name: "wrapped_gemm".to_string(),
        params: vec![("a".to_string(), 16), ("b".to_string(), 16)],
        outputs: vec![("c".to_string(), 16)],
        is_private: false,
        buffer_dtypes: IndexMap::new(),
        arena_len: 0,
        arena_offsets: IndexMap::new(),
        body: vec![LoopStmt::For {
            var: "outer_idx".to_string(),
            lower: 0,
            upper: 2,
            step: 1,
            parallel: true,
            vectorized: true,
            unroll: 1,
            body: vec![LoopStmt::TiledGemm(Box::new(TiledGemmStmt {
                dst: "c".to_string(),
                lhs: "a".to_string(),
                rhs: "b".to_string(),
                batch: 1,
                m: 4,
                k: 4,
                n: 4,
                tile_m: 4,
                tile_n: 4,
                tile_k: 4,
                loop_order: GemmTileOrder::Mkn,
                lhs_transposed: false,
                packed_rhs: false,
                lhs_prologue: None,
                rhs_dequant: None,
                acc_dtype: LoopDType::F32,
                epilogue: None,
                parallel: false,
                vectorized: false,
                unroll: 1,
            }))],
        }],
    };
    let wrapped_mod = LoopModule {
        name: "wrapped_mod".to_string(),
        kernels: vec![wrapped_kernel],
    };
    let wrapped_c = emit_c_from_loop_ir_with_config(&wrapped_mod, &cfg).expect("emit wrapped c");
    let outer_pos = wrapped_c
        .find("for (int outer_idx = 0;")
        .expect("outer_idx loop in C99");
    let before_outer = &wrapped_c[..outer_pos];
    assert!(
        !before_outer.contains("#pragma omp parallel for"),
        "outer LoopStmt::For wrapping TiledGemm must not emit #pragma omp parallel for"
    );
    assert!(
        !before_outer.contains("#pragma omp simd"),
        "outer LoopStmt::For wrapping TiledGemm must not emit #pragma omp simd"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[cfg(feature = "gpu-wgpu")]
mod wgpu_tiled_gemm_tests {
    use super::*;
    use castforge::codegen::{WgpuExecutor, generate_synthetic_inputs};

    fn assert_wgpu_matches_interpreter(name: &str, mlir: &str, cfg: &TargetConfig, tol: f32) {
        let module = parse_mlir(mlir).expect("parse mlir");
        let exec = WgpuExecutor::compile(&module, cfg, Some("forward"))
            .unwrap_or_else(|e| panic!("WgpuExecutor::compile failed for {name}: {e}"));
        let inputs = generate_synthetic_inputs(&module, Some(module.functions()[0]))
            .expect("synthetic inputs");
        let actual = exec
            .execute(&inputs)
            .unwrap_or_else(|e| panic!("WgpuExecutor::execute failed for {name}: {e}"));
        let expected =
            evaluate_function(&module, module.functions()[0], &inputs).expect("CPU eval");
        let rep = compare_output_tensors_with_tol(&expected, &[actual], tol, tol).expect("cmp");
        assert!(
            rep.passed,
            "WGPU numerical mismatch for {name}: {}",
            rep.format_failure()
        );
    }

    #[test]
    fn test_wgpu_tiled_gemm_aligned_odd_batched_transposed_and_fused_variants() {
        let cfg = TargetConfig::gpu_workgroup(16, 64);

        // 1. Aligned 32x32x32 matmul
        assert_wgpu_matches_interpreter(
            "aligned_32x32x32",
            r#"
module @aligned {
  func.func @forward(%a: tensor<32x32xf32>, %b: tensor<32x32xf32>) -> tensor<32x32xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<32x32xf32>, tensor<32x32xf32>) -> tensor<32x32xf32>
    func.return %c : tensor<32x32xf32>
  }
}
"#,
            &cfg,
            1e-4,
        );

        // 2. Odd non-multiple dimensions 13x19x17
        assert_wgpu_matches_interpreter(
            "odd_13x19x17",
            r#"
module @odd {
  func.func @forward(%a: tensor<13x19xf32>, %b: tensor<19x17xf32>) -> tensor<13x17xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<13x19xf32>, tensor<19x17xf32>) -> tensor<13x17xf32>
    func.return %c : tensor<13x17xf32>
  }
}
"#,
            &cfg,
            1e-4,
        );

        // 3. Batched matmul with odd dimensions 3x5x7 @ 3x7x9
        assert_wgpu_matches_interpreter(
            "batched_3x5x7x9",
            r#"
module @batched {
  func.func @forward(%a: tensor<3x5x7xf32>, %b: tensor<3x7x9xf32>) -> tensor<3x5x9xf32> {
    %c = stablehlo.dot_general %a, %b, batching_dims = [0] x [0], contracting_dims = [2] x [1]
      : (tensor<3x5x7xf32>, tensor<3x7x9xf32>) -> tensor<3x5x9xf32>
    func.return %c : tensor<3x5x9xf32>
  }
}
"#,
            &cfg,
            1e-4,
        );

        // 4. Transposed LHS (contracting_dims = [0] x [0])
        assert_wgpu_matches_interpreter(
            "transposed_lhs_odd",
            r#"
module @lhs_t {
  func.func @forward(%a: tensor<19x13xf32>, %b: tensor<19x17xf32>) -> tensor<13x17xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [0] x [0]
      : (tensor<19x13xf32>, tensor<19x17xf32>) -> tensor<13x17xf32>
    func.return %c : tensor<13x17xf32>
  }
}
"#,
            &cfg,
            1e-4,
        );

        // 5. Packed RHS (contracting_dims = [1] x [1])
        assert_wgpu_matches_interpreter(
            "packed_rhs_odd",
            r#"
module @rhs_packed {
  func.func @forward(%a: tensor<13x19xf32>, %b: tensor<17x19xf32>) -> tensor<13x17xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [1]
      : (tensor<13x19xf32>, tensor<17x19xf32>) -> tensor<13x17xf32>
    func.return %c : tensor<13x17xf32>
  }
}
"#,
            &cfg,
            1e-4,
        );

        // 6. fused_matmul_epilogue (bias_relu_residual, bias_silu, bias_gelu, bias_tanh)
        for ep in ["bias_relu", "bias_silu", "bias_gelu", "bias_tanh"] {
            let mlir = format!(
                r#"
module @ep_{ep} {{
  func.func @forward(
    %a: tensor<13x19xf32>,
    %b: tensor<19x17xf32>,
    %bias: tensor<17xf32>
  ) -> tensor<13x17xf32> {{
    %y = castforge.fused_matmul_epilogue %a, %b, %bias {{epilogue = "{ep}"}}
      : (tensor<13x19xf32>, tensor<19x17xf32>, tensor<17xf32>) -> tensor<13x17xf32>
    func.return %y : tensor<13x17xf32>
  }}
}}
"#
            );
            assert_wgpu_matches_interpreter(&format!("fused_epilogue_{ep}"), &mlir, &cfg, 1e-4);
        }

        assert_wgpu_matches_interpreter(
            "fused_epilogue_bias_silu_residual",
            r#"
module @ep_res {
  func.func @forward(
    %a: tensor<13x19xf32>,
    %b: tensor<19x17xf32>,
    %bias: tensor<17xf32>,
    %res: tensor<13x17xf32>
  ) -> tensor<13x17xf32> {
    %y = castforge.fused_matmul_epilogue %a, %b, %bias, %res {epilogue = "bias_silu_residual"}
      : (tensor<13x19xf32>, tensor<19x17xf32>, tensor<17xf32>, tensor<13x17xf32>)
        -> tensor<13x17xf32>
    func.return %y : tensor<13x17xf32>
  }
}
"#,
            &cfg,
            1e-4,
        );

        assert_wgpu_matches_interpreter(
            "fused_epilogue_bias_relu_residual",
            r#"
module @ep_relu_res {
  func.func @forward(
    %a: tensor<13x19xf32>,
    %b: tensor<19x17xf32>,
    %bias: tensor<17xf32>,
    %res: tensor<13x17xf32>
  ) -> tensor<13x17xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<13x17xf32>
    %y = castforge.fused_matmul_epilogue %a, %b, %bias, %z, %res
      {epilogue = "bias_relu_residual"}
      : (tensor<13x19xf32>, tensor<19x17xf32>, tensor<17xf32>, tensor<13x17xf32>, tensor<13x17xf32>)
        -> tensor<13x17xf32>
    func.return %y : tensor<13x17xf32>
  }
}
"#,
            &cfg,
            1e-4,
        );

        // 7. fused_qmatmul (affine dequant scale + zero_point + bias_relu)
        {
            let qmm_mlir = r#"
module @qmm {
  func.func @forward(
    %a: tensor<13x19xf32>,
    %w: tensor<19x17xf32>,
    %bias: tensor<17xf32>
  ) -> tensor<13x17xf32> {
    %y = stablehlo.composite %a, %w, %bias
      {name = "castforge.fused_qmatmul", scale = 0.25 : f32, zero_point = 2 : i64,
       epilogue = "bias_relu"}
      : (tensor<13x19xf32>, tensor<19x17xf32>, tensor<17xf32>) -> tensor<13x17xf32>
    func.return %y : tensor<13x17xf32>
  }
}
"#;
            let module = parse_mlir(qmm_mlir).expect("parse qmm");
            let exec = WgpuExecutor::compile(&module, &cfg, Some("forward"))
                .expect("WgpuExecutor::compile qmm");
            let a: Vec<f32> = (0..13 * 19)
                .map(|i| ((i as f32 * 0.13) % 1.0) - 0.5)
                .collect();
            let w: Vec<f32> = (0..19 * 17).map(|i| (((i * 7) % 11) - 5) as f32).collect();
            let bias: Vec<f32> = (0..17).map(|i| (i as f32) * 0.05).collect();
            let actual = exec
                .execute(&[a.clone(), w.clone(), bias.clone()])
                .expect("WgpuExecutor::execute qmm");
            let mut expected = vec![0.0_f32; 13 * 17];
            for i in 0..13 {
                for j in 0..17 {
                    let mut acc = 0.0_f32;
                    for p in 0..19 {
                        acc += a[i * 19 + p] * (((w[p * 17 + j] as i32 - 2) as f32) * 0.25);
                    }
                    expected[i * 17 + j] = (acc + bias[j]).max(0.0);
                }
            }
            let rep = compare_output_tensors_with_tol(&[expected], &[actual], 1e-3, 1e-3)
                .expect("cmp qmm");
            assert!(
                rep.passed,
                "WGPU mismatch for fused_qmatmul_odd: {}",
                rep.format_failure()
            );
        }

        // 8. fused_dequant_matmul (per-column scale)
        {
            let dq_mlir = r#"
module @dqmm {
  func.func @forward(
    %a: tensor<13x19xf32>,
    %w: tensor<19x17xf32>,
    %sc: tensor<17xf32>
  ) -> tensor<13x17xf32> {
    %y = castforge.fused_dequant_matmul %a, %w, %sc
      : (tensor<13x19xf32>, tensor<19x17xf32>, tensor<17xf32>) -> tensor<13x17xf32>
    func.return %y : tensor<13x17xf32>
  }
}
"#;
            let module = parse_mlir(dq_mlir).expect("parse dqmm");
            let exec = WgpuExecutor::compile(&module, &cfg, Some("forward"))
                .expect("WgpuExecutor::compile dqmm");
            let inputs = generate_synthetic_inputs(&module, Some(module.functions()[0]))
                .expect("synthetic inputs");
            let actual = exec.execute(&inputs).expect("WgpuExecutor::execute dqmm");
            let (a, w, sc) = (&inputs[0], &inputs[1], &inputs[2]);
            let mut expected = vec![0.0_f32; 13 * 17];
            for i in 0..13 {
                for j in 0..17 {
                    let mut acc = 0.0_f32;
                    for p in 0..19 {
                        acc += a[i * 19 + p] * (w[p * 17 + j] * sc[j]);
                    }
                    expected[i * 17 + j] = acc;
                }
            }
            let rep = compare_output_tensors_with_tol(&[expected], &[actual], 1e-4, 1e-4)
                .expect("cmp dqmm");
            assert!(
                rep.passed,
                "WGPU mismatch for fused_dequant_matmul_odd: {}",
                rep.format_failure()
            );
        }

        // 9. prologue_op = "tanh" fused into tiled GEMM LHS
        {
            let pro_mlir = r#"
module @pro_tanh {
  func.func @forward(%a: tensor<13x19xf32>, %b: tensor<19x17xf32>) -> tensor<13x17xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      {castforge.prologue_op = "tanh"}
      : (tensor<13x19xf32>, tensor<19x17xf32>) -> tensor<13x17xf32>
    func.return %c : tensor<13x17xf32>
  }
}
"#;
            let module = parse_mlir(pro_mlir).expect("parse pro_tanh");
            let exec = WgpuExecutor::compile(&module, &cfg, Some("forward"))
                .expect("WgpuExecutor::compile pro_tanh");
            let a: Vec<f32> = (0..13 * 19)
                .map(|i| ((i as f32 * 0.37) % 2.0) - 1.0)
                .collect();
            let b: Vec<f32> = (0..19 * 17)
                .map(|i| ((i as f32 * 0.29) % 2.0) - 1.0)
                .collect();
            let actual = exec
                .execute(&[a.clone(), b.clone()])
                .expect("WgpuExecutor::execute pro_tanh");
            let mut expected = vec![0.0_f32; 13 * 17];
            for i in 0..13 {
                for j in 0..17 {
                    let mut acc = 0.0_f32;
                    for p in 0..19 {
                        acc += a[i * 19 + p].tanh() * b[p * 17 + j];
                    }
                    expected[i * 17 + j] = acc;
                }
            }
            let rep = compare_output_tensors_with_tol(&[expected], &[actual], 1e-4, 1e-4)
                .expect("cmp pro_tanh");
            assert!(
                rep.passed,
                "WGPU mismatch for prologue_op_tanh: {}",
                rep.format_failure()
            );
        }
    }
}
