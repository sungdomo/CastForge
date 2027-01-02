use castforge::codegen::{
    BottleneckKind, CodegenTarget, GemmLoopOrder, HardwareRoofline, SimdIsa, TargetConfig,
    analyze_module_cost_with_roofline, build_memory_plan, evaluate_module, generate_code,
    generate_code_with_config, verify_module_numerics,
};
use castforge::ir::{parse_mlir, print_mlir};
use castforge::passes::{PassManager, PassRegistry};

#[test]
fn test_end_to_end_pipeline_to_rust_c_and_wgsl_codegen() {
    let mlir = r#"
module @weight_surgery_demo {
  func.func @forward(%x: tensor<2x3xf32>) -> tensor<2x4xf32> {
    %w_a = stablehlo.constant dense<[
      [1.0, 0.05, 2.0, -0.02],
      [0.8, -0.01, 1.5, 0.03],
      [1.2, 0.02, 2.5, -0.01]
    ]> : tensor<3x4xf32>
    %w_b = stablehlo.constant dense<[
      [1.4, -0.03, 1.8, 0.01],
      [1.0, 0.02, 1.7, -0.02],
      [0.9, 0.01, 2.1, 0.04]
    ]> : tensor<3x4xf32>
    %w_merged = stablehlo.custom_call %w_a, %w_b {call_target_name = "castforge.merge"}
      : (tensor<3x4xf32>, tensor<3x4xf32>) -> tensor<3x4xf32>
    %out = stablehlo.dot_general %x, %w_merged
      {lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]}
      : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    return %out : tensor<2x4xf32>
  }
}
"#;

    let registry = PassRegistry::with_builtin_passes();
    let mut module = parse_mlir(mlir).expect("parse failed");
    let mut pm = PassManager::from_pipeline_str(
        &registry,
        "merge-weights(method=slerp,t=0.5),fold-weights(mode=prune,sparsity=0.5),quantize(bits=8)",
    )
    .expect("pipeline build failed");
    pm.run(&mut module).expect("passes failed");

    let plan = build_memory_plan(&module);
    // Quantized 3x2 i8 weight buffer = 6 bytes!
    assert_eq!(plan.total_constant_bytes, 6);

    let rust_code = generate_code(&module, CodegenTarget::Rust).expect("rust codegen failed");
    assert!(rust_code.contains("pub fn forward(x: &[f32; 6]) -> [f32; 4]"));
    assert!(rust_code.contains("let w_merged: [i8; 6]"));

    let c_code = generate_code(&module, CodegenTarget::C).expect("c codegen failed");
    assert!(c_code.contains("void forward(const float* restrict x, float* restrict out_buf)"));

    let wgsl_code = generate_code(&module, CodegenTarget::Wgsl).expect("wgsl codegen failed");
    assert!(wgsl_code.contains("@compute @workgroup_size(64)"));
}

#[test]
fn test_liveness_and_arena_buffer_reuse_savings() {
    let mlir = r#"
module @arena_reuse_demo {
  func.func @chain(%x: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %t1 = stablehlo.exponential %x : tensor<4x4xf32>
    %t2 = stablehlo.tanh %t1 : tensor<4x4xf32>
    %t3 = stablehlo.rsqrt %t2 : tensor<4x4xf32>
    %t4 = stablehlo.exponential %t3 : tensor<4x4xf32>
    func.return %t4 : tensor<4x4xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse chain mlir");
    let plan = build_memory_plan(&module);

    // 1 input arg (64 B) + 4 intermediate 4x4xf32 activations (4 * 64 B = 256 B) = 320 B naive
    assert_eq!(plan.naive_activation_bytes, 320);
    // With liveness-guided ping-pong reuse, only 2 arena slots (2 * 64 B = 128 B) are needed
    // for the 4 sequential temporaries (%t3 reuses %t1's slot; %t4 reuses %t2's slot)!
    assert_eq!(plan.reusable_slot_count, 2);
    assert_eq!(plan.total_activation_bytes, 192);
    assert_eq!(plan.saved_activation_bytes(), 128);

    let rust_code = generate_code(&module, CodegenTarget::Rust).expect("rust codegen");
    assert!(rust_code.contains("Saved: 128 B across 2 arena slots"));
    assert!(rust_code.contains("let mut arena = [0.0_f32; 32];"));
    assert!(rust_code.contains("// [arena] t1: slot #0 @ offset 0 B"));
    assert!(rust_code.contains("// [arena] t3: slot #0 @ offset 0 B"));
    assert!(rust_code.contains("arena[16 + i] = (arena[i]).tanh();"));
    assert!(rust_code.contains("arena[i] = 1.0_f32 / (arena[16 + i]).sqrt();"));

    let c_code = generate_code(&module, CodegenTarget::C).expect("c codegen");
    assert!(c_code.contains("float arena[32];"));
    assert!(c_code.contains("float* const t1 = &arena[0];"));
    assert!(c_code.contains("float* const t2 = &arena[16];"));
    assert!(c_code.contains("float* const t3 = &arena[0];"));
    assert!(c_code.contains("float* const t4 = &arena[16];"));
}

#[test]
fn test_ir_interpreter_and_numeric_verification_across_ai_optimizations() {
    let mlir = r#"
module @numeric_verify_demo {
  func.func @norm_linear_relu(
    %x: tensor<2x2xf32>,
    %bias: tensor<2x2xf32>
  ) -> tensor<2x2xf32> {
    %scale = stablehlo.constant dense<[[2.0, 0.5], [2.0, 0.5]]> : tensor<2x2xf32>
    %w = stablehlo.constant dense<[[1.0, -1.0], [2.0, 4.0]]> : tensor<2x2xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<2x2xf32>
    %normed = stablehlo.multiply %x, %scale : tensor<2x2xf32>
    %mm = stablehlo.dot_general %normed, %w, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %added = stablehlo.add %mm, %bias : tensor<2x2xf32>
    %act = stablehlo.maximum %added, %zero : tensor<2x2xf32>
    func.return %act : tensor<2x2xf32>
  }
}
"#;
    let before = parse_mlir(mlir).expect("parse mlir");
    let mut after = before.clone();

    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(
        &registry,
        "fold-weights,fuse-gemm(kind=epilogue),simplify-algebraic(mode=constants),dce",
    )
    .expect("build pipeline");
    pm.run(&mut after).expect("run pipeline");

    let rep = verify_module_numerics(&before, &after, 1e-5).expect("verify numerics");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);
    assert!(rep.max_abs_diff < 1e-6);

    // Check explicit evaluation on known inputs
    let x = vec![1.0_f32, 2.0, 3.0, 4.0];
    let bias = vec![0.5_f32, -10.0, 0.0, 1.0];
    let out = evaluate_module(&after, &[x, bias]).expect("eval module");
    assert_eq!(out.len(), 1);
    assert_eq!(out[0], vec![4.5_f32, 0.0, 10.0, 3.0]);
}

#[test]
fn test_tiled_and_workgroup_parameterized_codegen() {
    let mlir = r#"
module @tiled_gemm_demo {
  func.func @matmul(%x: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %w = stablehlo.constant dense<1.0> : tensor<4x4xf32>
    %out = stablehlo.dot_general %x, %w : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    func.return %out : tensor<4x4xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse tiled gemm mlir");
    let cpu_cfg = TargetConfig::cpu_tiled(2);
    let rust_tiled =
        generate_code_with_config(&module, CodegenTarget::Rust, &cpu_cfg).expect("tiled rust");
    assert!(rust_tiled.contains("// Hardware Config: Tiled GEMM (2x2x2)"));
    assert!(rust_tiled.contains("for m0 in (0..4).step_by(2)"));
    assert!(rust_tiled.contains("for k0 in (0..4).step_by(2)"));

    let c_tiled = generate_code_with_config(&module, CodegenTarget::C, &cpu_cfg).expect("tiled c");
    assert!(c_tiled.contains("for (int m0 = 0; m0 < 4; m0 += 2)"));
    assert!(c_tiled.contains("for (int k0 = 0; k0 < 4; k0 += 2)"));

    let gpu_cfg = TargetConfig::gpu_workgroup(4, 128);
    let wgsl_tiled =
        generate_code_with_config(&module, CodegenTarget::Wgsl, &gpu_cfg).expect("tiled wgsl");
    assert!(wgsl_tiled.contains("@compute @workgroup_size(128)"));
    assert!(wgsl_tiled.contains("_wgsl(@builtin(workgroup_id)"));
    assert!(wgsl_tiled.contains("workgroupBarrier()"));
}

#[test]
fn test_roofline_cost_model_before_and_after_fusion() {
    let mlir = r#"
module @roofline_demo {
  func.func @mlp_block(
    %x: tensor<16x64xf32>,
    %w: tensor<64x64xf32>,
    %b: tensor<16x64xf32>
  ) -> tensor<16x64xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<16x64xf32>
    %mm = stablehlo.dot_general %x, %w : (tensor<16x64xf32>, tensor<64x64xf32>) -> tensor<16x64xf32>
    %add = stablehlo.add %mm, %b : tensor<16x64xf32>
    %relu = stablehlo.maximum %add, %zero : tensor<16x64xf32>
    func.return %relu : tensor<16x64xf32>
  }
}
"#;
    let before_mod = parse_mlir(mlir).expect("parse roofline mlir");
    let mut after_mod = before_mod.clone();
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(&registry, "fuse-gemm(kind=epilogue),dce")
        .expect("pipeline");
    pm.run(&mut after_mod).expect("run fusion");

    let roofline = HardwareRoofline::new(200.0, 50.0); // ridge point = 4.0 FLOP/Byte
    let before_cost = analyze_module_cost_with_roofline(&before_mod, &roofline);
    let after_cost = analyze_module_cost_with_roofline(&after_mod, &roofline);

    assert_eq!(before_cost.total_flops, after_cost.total_flops);
    assert!(after_cost.total_memory_traffic_bytes < before_cost.total_memory_traffic_bytes);
    assert!(after_cost.arithmetic_intensity > before_cost.arithmetic_intensity);
    assert_eq!(after_cost.overall_bottleneck, BottleneckKind::ComputeBound);
    assert!(after_cost.estimated_latency_ns < before_cost.estimated_latency_ns);
    assert!(
        after_cost
            .summary_table()
            .contains("castforge.fused_matmul_epilogue")
    );
}

#[test]
fn test_bufferize_inplace_reduces_arena_to_single_slot() {
    let mlir = r#"
module @inplace_demo {
  func.func @chain(%x: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %c = stablehlo.constant dense<1.0> : tensor<4x4xf32>
    %t1 = stablehlo.add %x, %c : tensor<4x4xf32>
    %t2 = stablehlo.multiply %t1, %c : tensor<4x4xf32>
    %t3 = stablehlo.tanh %t2 : tensor<4x4xf32>
    %t4 = stablehlo.maximum %t3, %c : tensor<4x4xf32>
    func.return %t4 : tensor<4x4xf32>
  }
}
"#;
    let baseline = parse_mlir(mlir).expect("parse inplace mlir");
    let baseline_plan = build_memory_plan(&baseline);
    assert_eq!(baseline_plan.reusable_slot_count, 2);
    assert_eq!(baseline_plan.arena_workspace_bytes, 128);

    let mut inplace_mod = baseline;
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(&registry, "optimize-memory(mode=inplace)")
        .expect("inplace pipeline");
    let res = pm.run(&mut inplace_mod).expect("run optimize-memory");
    assert!(res[0].changed);

    let inplace_plan = build_memory_plan(&inplace_mod);
    assert_eq!(inplace_plan.inplace_reuse_count, 3);
    assert_eq!(inplace_plan.reusable_slot_count, 1);
    assert_eq!(inplace_plan.arena_workspace_bytes, 64);

    let rust_code = generate_code(&inplace_mod, CodegenTarget::Rust).expect("rust inplace");
    assert!(rust_code.contains("[arena:inplace]"));
    assert!(rust_code.contains("let mut arena = [0.0_f32; 16]; // 64 B"));

    let c_code = generate_code(&inplace_mod, CodegenTarget::C).expect("c inplace");
    assert!(c_code.contains("[arena:inplace]"));
    assert!(c_code.contains("float arena[16]; /* 64 B"));
}

#[test]
fn test_simd_intrinsics_calibrate_quantize_and_schedule_streams() {
    let mlir = r#"
module @parallel_branches {
  func.func @main(
    %x: tensor<2x4xf32>,
    %w0: tensor<4x4xf32>,
    %w1: tensor<4x4xf32>
  ) -> tensor<2x4xf32> {
    %b0 = stablehlo.dot_general %x, %w0, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %b1 = stablehlo.dot_general %x, %w1, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %out = stablehlo.add %b0, %b1 : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    let before = parse_mlir(mlir).expect("parse parallel_branches");
    let mut after = before.clone();
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(
        &registry,
        "quantize(scheme=w8a8,bits=8,samples=4),shard-distributed(mode=streams,streams=2)",
    )
    .expect("calibrate + streams pipeline");
    let res = pm.run(&mut after).expect("run calibrate + streams");
    assert!(res[0].changed);
    assert!(res[1].changed);

    let ir = print_mlir(&after);
    assert!(ir.contains("castforge.static_quantize"));
    assert!(ir.contains("castforge.stream_wait"));

    // Verify numerical accuracy within INT8 quantization error bound
    let rep = verify_module_numerics(&before, &after, 2e-2).expect("verify w8a8 + streams");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);

    // Verify AVX2 & NEON hardware intrinsic emission + stream/quant codegen
    let cfg_avx2 = TargetConfig::default().with_simd_isa(SimdIsa::Avx2);
    let rust_avx2 =
        generate_code_with_config(&after, CodegenTarget::Rust, &cfg_avx2).expect("rust avx2");
    assert!(rust_avx2.contains("_mm256_fmadd_ps"));
    assert!(rust_avx2.contains("[stream:launch(stream_id=0)]"));
    assert!(rust_avx2.contains("[stream:launch(stream_id=1)]"));
    assert!(rust_avx2.contains("[stream:wait(wait_stream=1, target_stream=0)]"));
    assert!(rust_avx2.contains("[quant:w8a8_static("));

    let c_avx2 = generate_code_with_config(&after, CodegenTarget::C, &cfg_avx2).expect("c avx2");
    assert!(c_avx2.contains("#include <immintrin.h>"));
    assert!(c_avx2.contains("_mm256_fmadd_ps"));
    assert!(c_avx2.contains("[stream:wait(wait_stream=1, target_stream=0)]"));
    assert!(c_avx2.contains("[quant:w8a8_static("));

    let cfg_neon = TargetConfig::default().with_simd_isa(SimdIsa::Neon);
    let c_neon = generate_code_with_config(&after, CodegenTarget::C, &cfg_neon).expect("c neon");
    assert!(c_neon.contains("#include <arm_neon.h>"));
    assert!(c_neon.contains("vfmaq_f32"));

    // Verify decompose-composites lowers static_quantize and stream_wait cleanly
    let mut decomposed = after.clone();
    let mut dec_pm = PassManager::from_pipeline_str(&registry, "fuse-elementwise(mode=decompose)")
        .expect("decompose");
    dec_pm.run(&mut decomposed).expect("run decompose");
    let dec_rep = verify_module_numerics(&before, &decomposed, 1e-5).expect("verify decomposed");
    assert!(dec_rep.passed);
}

#[test]
fn test_multi_arch_simd_profiles_and_pluggable_backend_registry() {
    use castforge::codegen::{BackendRegistry, CodegenBackend, LoopModule};

    let mlir = r#"
module @multi_arch_demo {
  func.func @main(%x: tensor<2x4xf32>, %w: tensor<4x4xf32>) -> tensor<2x4xf32> {
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse multi_arch_demo");

    // 1. Multi-arch hardware profiles (`x86_64-avx512`, `aarch64-sve`, `riscv64-rvv`, `wasm32`)
    for (arch, expected_isa, expected_intr, expected_lanes) in [
        ("x86_64-avx512", "avx512", "_mm512_fmadd_ps", 16),
        ("aarch64-sve", "sve", "svmla_f32_x", 8),
        ("riscv64-rvv", "rvv", "__riscv_vfmacc_vv_f32m1", 8),
        ("wasm32-simd128", "wasm_simd128", "f32x4_add_mul", 4),
    ] {
        let cfg = TargetConfig::for_arch(arch)
            .with_loop_order(GemmLoopOrder::Mnk)
            .with_unroll(1);
        assert_eq!(cfg.simd_isa.as_str(), expected_isa);
        assert_eq!(cfg.simd_isa.intrinsic_name(), expected_intr);
        assert_eq!(cfg.simd_width, expected_lanes);
        let c_code = generate_code_with_config(
            &module,
            CodegenTarget::C,
            &TargetConfig::default().with_simd_isa(cfg.simd_isa),
        )
        .expect("emit C for arch");
        assert!(c_code.contains(expected_intr));
        let rs_code = generate_code_with_config(
            &module,
            CodegenTarget::Rust,
            &TargetConfig::default().with_simd_isa(cfg.simd_isa),
        )
        .expect("emit Rust for arch");
        assert!(rs_code.contains(expected_intr));
    }

    // 2. Built-in AMD ROCm HIP (`codegen-hip`) and Khronos OpenCL (`codegen-opencl`) targets
    let hip_code = generate_code(&module, CodegenTarget::Hip).expect("emit hip");
    assert!(hip_code.contains("#include <hip/hip_runtime.h>"));
    assert!(hip_code.contains("hipLaunchKernelGGL(main_hip_kernel"));

    let ocl_code = generate_code(&module, CodegenTarget::OpenCl).expect("emit opencl");
    assert!(ocl_code.contains("__kernel void main_opencl_kernel("));
    assert!(ocl_code.contains("__local"));
    assert!(ocl_code.contains("barrier(CLK_LOCAL_MEM_FENCE)"));
    assert!(ocl_code.contains("get_group_id(0)"));
    assert!(ocl_code.contains("get_local_id(0)"));

    // 3. Pluggable `CodegenBackend` + `BackendRegistry` for adding a new target in ~15 lines
    struct CustomHalideBackend;
    impl CodegenBackend for CustomHalideBackend {
        fn name(&self) -> &'static str {
            "halide"
        }
        fn file_extension(&self) -> &'static str {
            "hl.cpp"
        }
        fn description(&self) -> &'static str {
            "Custom Halide/DSL backend registered dynamically via BackendRegistry"
        }
        fn emit_from_loop_ir(
            &self,
            loop_mod: &LoopModule,
            _config: &TargetConfig,
        ) -> anyhow::Result<String> {
            Ok(format!(
                "// Halide DSL for {} ({} kernels)\n{}",
                loop_mod.name,
                loop_mod.kernels.len(),
                loop_mod
            ))
        }
    }

    let mut backends = BackendRegistry::with_builtin_backends();
    assert_eq!(backends.list().count(), 7);
    backends.register(Box::new(CustomHalideBackend));
    assert_eq!(backends.list().count(), 8);

    let halide_src = backends
        .generate("halide", &module, &TargetConfig::default())
        .expect("generate custom halide target");
    assert!(halide_src.contains("// Halide DSL for multi_arch_demo (1 kernels)"));
    assert!(halide_src.contains("kernel @main("));
}

#[test]
fn test_sota_commutative_cse_refcount_dce_and_extended_eval() {
    use castforge::passes::prune_2d_columns_by_l1;

    // 1. Zero-dimension and short-slice safety in prune_2d_columns_by_l1
    let (pruned_empty, kept_empty) = prune_2d_columns_by_l1(&[], 0, 0, 4);
    assert!(pruned_empty.is_empty());
    assert!(kept_empty.is_empty());

    // 2. Commutative CSE & attribute-order-independent CSE + O(N) reference-counted DCE
    let mlir = r#"
module @sota_cse_dce {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %sum1 = stablehlo.add %a, %b : tensor<4xf32>
    %sum2 = stablehlo.add %b, %a : tensor<4xf32>
    %prod = stablehlo.multiply %sum1, %sum2 : tensor<4xf32>
    %dead1 = stablehlo.negate %prod : tensor<4xf32>
    %dead2 = stablehlo.abs %dead1 : tensor<4xf32>
    %dead3 = stablehlo.cosine %dead2 : tensor<4xf32>
    func.return %prod : tensor<4xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).expect("parse mlir");
    let use_counts = module.compute_use_counts();
    assert!(!use_counts.is_empty());

    let mut pm = PassManager::new()
        .add_pass(castforge::passes::CsePass::default())
        .add_pass(castforge::passes::DeadCodeEliminationPass::default());
    let results = pm.run(&mut module).expect("run cse + dce");
    assert_eq!(
        results[0].ops_removed, 1,
        "commutative add(%b, %a) deduplicated"
    );
    assert_eq!(
        results[1].ops_removed, 3,
        "3-op dead chain removed in single sweep"
    );

    // 3. Reference interpreter coverage for iota, negate, abs, cosine, sine, reverse
    let eval_mlir = r#"
module @eval_extended {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %iot = "stablehlo.iota"() {iota_dimension = 0 : i64} : () -> tensor<4xf32>
    %sum = stablehlo.add %x, %iot : tensor<4xf32>
    %neg = stablehlo.negate %sum : tensor<4xf32>
    %ab = stablehlo.abs %neg : tensor<4xf32>
    %rev = "stablehlo.reverse"(%ab) {dimensions = array<i64: 0>} : (tensor<4xf32>) -> tensor<4xf32>
    func.return %rev : tensor<4xf32>
  }
}
"#;
    let eval_mod = parse_mlir(eval_mlir).expect("parse eval_mlir");
    let out =
        evaluate_module(&eval_mod, &[vec![1.0, 2.0, 3.0, 4.0]]).expect("evaluate extended ops");
    assert_eq!(out[0], vec![7.0, 5.0, 3.0, 1.0]);
}

#[test]
fn test_iterative_cli_ir_codegen_audit_fixes() {
    // 1. Batched 3D GEMM cost model FLOPs & compare/select/nan_guard/static_quantize FLOPs
    let cost_mlir = concat!(
        "module @cost_audit {\n",
        "  func.func @forward(%a: tensor<2x3x4xf32>, %b: tensor<2x4x5xf32>) ",
        "-> tensor<2x3x5xf32> {\n",
        "    %mm = \"stablehlo.dot_general\"(%a, %b) ",
        "{lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], ",
        "lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]} ",
        ": (tensor<2x3x4xf32>, tensor<2x4x5xf32>) -> tensor<2x3x5xf32>\n",
        "    %cmp = \"stablehlo.compare\"(%mm, %mm) {comparison_direction = \"GT\"} ",
        ": (tensor<2x3x5xf32>, tensor<2x3x5xf32>) -> tensor<2x3x5xi1>\n",
        "    %sel = \"stablehlo.select\"(%cmp, %mm, %mm) ",
        ": (tensor<2x3x5xi1>, tensor<2x3x5xf32>, tensor<2x3x5xf32>) -> tensor<2x3x5xf32>\n",
        "    %ng = \"castforge.nan_guard\"(%sel) {clamp_max = 65504.0} ",
        ": (tensor<2x3x5xf32>) -> tensor<2x3x5xf32>\n",
        "    %sq = \"castforge.static_quantize\"(%ng) {bits = 8, scale = 0.01} ",
        ": (tensor<2x3x5xf32>) -> tensor<2x3x5xf32>\n",
        "    func.return %sq : tensor<2x3x5xf32>\n",
        "  }\n",
        "}\n"
    );
    let cost_mod = parse_mlir(cost_mlir).expect("parse cost_audit");
    let cost_rep = castforge::codegen::analyze_module_cost(&cost_mod);
    // 3D dot_general: 2 * (2*3*5) * 4 = 240 FLOPs
    // compare (30) + select (30) + nan_guard (30) + static_quantize (90) = 180 FLOPs
    assert_eq!(cost_rep.total_flops, 240 + 180);

    // 2. Reduce along axis 0 on 2D tensor + 2D strided Slice + 2D Concatenate + Iota
    let ops_mlir = concat!(
        "module @ops_2d {\n",
        "  func.func @forward(%x: tensor<2x3xf32>) -> tensor<3xf32> {\n",
        "    %z = stablehlo.constant dense<0.0> : tensor<f32>\n",
        "    %red0 = stablehlo.reduce %x, %z ",
        "{dimensions = [0], reducer = \"stablehlo.maximum\"} ",
        ": (tensor<2x3xf32>, tensor<f32>) -> tensor<3xf32>\n",
        "    func.return %red0 : tensor<3xf32>\n",
        "  }\n",
        "}\n"
    );
    let ops_mod = parse_mlir(ops_mlir).expect("parse ops_2d");
    // Input [[1, 5, 2], [4, 3, 6]] -> max along axis 0 -> [4, 5, 6]
    let eval_out =
        evaluate_module(&ops_mod, &[vec![1.0, 5.0, 2.0, 4.0, 3.0, 6.0]]).expect("eval red0");
    assert_eq!(eval_out[0], vec![4.0, 5.0, 6.0]);
    let c_code = generate_code(&ops_mod, CodegenTarget::C).expect("c red0");
    assert!(c_code.contains("[k * 3 + o]"));
    let rs_code = generate_code(&ops_mod, CodegenTarget::Rust).expect("rust red0");
    assert!(rs_code.contains("[k * 3 + o]"));
    let wgsl_code = generate_code(&ops_mod, CodegenTarget::Wgsl).expect("wgsl red0");
    assert!(wgsl_code.contains("@compute @workgroup_size("));
    assert!(wgsl_code.contains("max("));
    assert!(wgsl_code.contains("3u"));

    // 3. Nested region liveness in compute_block_liveness & viz graph recursion
    let while_mlir = concat!(
        "module @while_live {\n",
        "  func.func @forward(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    %step = stablehlo.constant dense<[1.0, 1.0]> : tensor<2xf32>\n",
        "    %w = \"stablehlo.while\"(%x) : (tensor<2xf32>) -> tensor<2xf32> {\n",
        "      %c = \"stablehlo.compare\"(%x, %step) {comparison_direction = \"LT\"} ",
        ": (tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>\n",
        "      %next = stablehlo.add %x, %step : tensor<2xf32>\n",
        "      func.return %next : tensor<2xf32>\n",
        "    }\n",
        "    func.return %w : tensor<2xf32>\n",
        "  }\n",
        "}\n"
    );
    let while_mod = parse_mlir(while_mlir).expect("parse while_live");
    let fn_id = while_mod.functions()[0];
    let blk_id = while_mod.regions[while_mod.ops[fn_id].regions[0]].blocks[0];
    let intervals = castforge::codegen::compute_block_liveness(&while_mod, blk_id);
    // %step is defined at step 1 and used inside the nested regions of %w at step 2
    let step_iv = intervals
        .iter()
        .find(|iv| iv.first_def == 1)
        .expect("step iv");
    assert_eq!(step_iv.last_use, 2);
    let viz_json =
        castforge::ir::viz::render_module(&while_mod, castforge::ir::viz::VizFormat::Json);
    assert!(viz_json.contains("stablehlo.compare"));

    // 4. ONNX ReduceMax/ReduceMin/ReduceProd & Slice/Pad round-trip
    let onnx_rt_mlir = concat!(
        "module @onnx_rt {\n",
        "  func.func @forward(%x: tensor<2x2xf32>) -> tensor<2xf32> {\n",
        "    %z = stablehlo.constant dense<1.0> : tensor<f32>\n",
        "    %sl = stablehlo.slice %x ",
        "{start_indices = [0, 0], limit_indices = [2, 2], strides = [1, 1]} ",
        ": (tensor<2x2xf32>) -> tensor<2x2xf32>\n",
        "    %r = stablehlo.reduce %sl, %z ",
        "{dimensions = [1], reducer = \"stablehlo.multiply\"} ",
        ": (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>\n",
        "    func.return %r : tensor<2xf32>\n",
        "  }\n",
        "}\n"
    );
    let onnx_orig = parse_mlir(onnx_rt_mlir).expect("parse onnx_rt");
    let onnx_json = castforge::ir::export_onnx_json(&onnx_orig).expect("export onnx");
    let onnx_reimp = castforge::ir::import_onnx_json(&onnx_json).expect("reimport onnx");
    let rep_onnx =
        verify_module_numerics(&onnx_orig, &onnx_reimp, 1e-5).expect("verify onnx roundtrip");
    assert!(rep_onnx.passed);
}

fn format_c_array_literal(vals: &[f32]) -> String {
    vals.iter()
        .map(|v| format!("{v:.8}f"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_rust_array_literal(vals: &[f32]) -> String {
    vals.iter()
        .map(|v| format!("{v:.8}_f32"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn compile_and_verify_c_rust_sources(
    tag: &str,
    expected: &[f32],
    c_src: &str,
    rs_src: &str,
    inputs: &[Vec<f32>],
    out_len: usize,
    tol: f32,
) {
    use std::process::Command;

    assert_eq!(expected.len(), out_len);
    let pid = std::process::id();

    if Command::new("cc").arg("--version").output().is_ok() {
        use std::fmt::Write as _;
        let mut decls = String::new();
        let mut args = Vec::new();
        for (idx, inp) in inputs.iter().enumerate() {
            let _ = writeln!(
                decls,
                "  float in_{idx}[{}] = {{{}}};",
                inp.len(),
                format_c_array_literal(inp)
            );
            args.push(format!("in_{idx}"));
        }
        args.push("out".to_string());
        let harness = format!(
            "#include <stdio.h>\n{c_src}\n\
             int main(void) {{\n\
             {decls}\
               float out[{out_len}] = {{0}};\n\
               forward({});\n\
               for (int idx_p = 0; idx_p < {out_len}; ++idx_p) {{\n\
                 printf(\"%.6f\\n\", out[idx_p]);\n\
               }}\n\
               return 0;\n\
             }}\n",
            args.join(", ")
        );
        let c_file = std::env::temp_dir().join(format!("cf_p6_{pid}_{tag}.c"));
        let bin_file = std::env::temp_dir().join(format!("cf_p6_{pid}_{tag}_c.out"));
        std::fs::write(&c_file, harness).expect("write c harness");
        let comp = Command::new("cc")
            .args([
                "-std=c99",
                "-O2",
                "-Wall",
                "-Werror",
                "-o",
                bin_file.to_str().expect("c bin utf8"),
                c_file.to_str().expect("c file utf8"),
                "-lm",
            ])
            .output()
            .expect("compile c");
        let _ = std::fs::remove_file(&c_file);
        assert!(
            comp.status.success(),
            "cc failed for {tag}: {}\n{c_src}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = Command::new(&bin_file).output().expect("run c binary");
        let _ = std::fs::remove_file(&bin_file);
        assert!(run.status.success(), "c runtime failure for {tag}");
        let got: Vec<f32> = String::from_utf8_lossy(&run.stdout)
            .split_whitespace()
            .map(|s| s.parse::<f32>().expect("parse c output float"))
            .collect();
        assert_eq!(got.len(), out_len, "C output len mismatch for {tag}");
        for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "C parity mismatch at {tag}[{i}]: {a} vs {b}"
            );
        }
    }

    if Command::new("rustc").arg("--version").output().is_ok() {
        use std::fmt::Write as _;
        let mut decls = String::new();
        let mut args = Vec::new();
        for (idx, inp) in inputs.iter().enumerate() {
            let _ = writeln!(
                decls,
                "    let in_{idx}: [f32; {}] = [{}];",
                inp.len(),
                format_rust_array_literal(inp)
            );
            args.push(format!("&in_{idx}"));
        }
        let harness = format!(
            "{rs_src}\n\
             fn main() {{\n\
             {decls}\
                 let out = forward({});\n\
                 for v in out.iter() {{\n\
                     println!(\"{{:.6}}\", v);\n\
                 }}\n\
             }}\n",
            args.join(", ")
        );
        let rs_file = std::env::temp_dir().join(format!("cf_p6_{pid}_{tag}.rs"));
        let bin_file = std::env::temp_dir().join(format!("cf_p6_{pid}_{tag}_rs.out"));
        std::fs::write(&rs_file, harness).expect("write rs harness");
        let comp = Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "-D",
                "warnings",
                "-o",
                bin_file.to_str().expect("rs bin utf8"),
                rs_file.to_str().expect("rs file utf8"),
            ])
            .output()
            .expect("compile rust");
        let _ = std::fs::remove_file(&rs_file);
        assert!(
            comp.status.success(),
            "rustc failed for {tag}: {}\n{rs_src}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = Command::new(&bin_file).output().expect("run rust binary");
        let _ = std::fs::remove_file(&bin_file);
        assert!(run.status.success(), "rust runtime failure for {tag}");
        let got: Vec<f32> = String::from_utf8_lossy(&run.stdout)
            .split_whitespace()
            .map(|s| s.parse::<f32>().expect("parse rust output float"))
            .collect();
        assert_eq!(got.len(), out_len, "Rust output len mismatch for {tag}");
        for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "Rust parity mismatch at {tag}[{i}]: {a} vs {b}"
            );
        }
    }
}

fn verify_compiled_c_and_rust_parity(
    tag: &str,
    mlir: &str,
    inputs: &[Vec<f32>],
    out_len: usize,
    tol: f32,
) {
    let module = parse_mlir(mlir).expect("parse parity mlir");
    let expected = &evaluate_module(&module, inputs).expect("eval parity mlir")[0];
    let c_src = generate_code(&module, CodegenTarget::C).expect("emit c parity");
    let rs_src = generate_code(&module, CodegenTarget::Rust).expect("emit rust parity");
    compile_and_verify_c_rust_sources(tag, expected, &c_src, &rs_src, inputs, out_len, tol);
}

fn verify_loop_ir_compiled_parity(
    tag: &str,
    mlir: &str,
    inputs: &[Vec<f32>],
    out_len: usize,
    tol: f32,
) {
    use castforge::codegen::{emit_c_from_loop_ir, emit_rust_from_loop_ir, emit_wgsl_from_loop_ir};
    use castforge::passes::loops::try_lower_to_loop_ir;

    let module = parse_mlir(mlir).expect("parse loop_ir parity mlir");
    let expected = &evaluate_module(&module, inputs).expect("eval loop_ir parity mlir")[0];
    let loop_mod = try_lower_to_loop_ir(&module, &TargetConfig::default()).expect("lower loop_ir");
    let c_src = emit_c_from_loop_ir(&loop_mod).expect("emit c from loop_ir");
    let rs_src = emit_rust_from_loop_ir(&loop_mod).expect("emit rust from loop_ir");
    let wgsl_src = emit_wgsl_from_loop_ir(&loop_mod).expect("emit wgsl from loop_ir");
    let ltag = format!("loop_{tag}");
    assert_valid_wgsl_structure(&wgsl_src, &ltag);
    let direct_wgsl = generate_code(&module, CodegenTarget::Wgsl).expect("emit direct wgsl");
    assert_valid_wgsl_structure(&direct_wgsl, tag);
    compile_and_verify_c_rust_sources(&ltag, expected, &c_src, &rs_src, inputs, out_len, tol);
}

fn assert_valid_wgsl_structure(wgsl: &str, tag: &str) {
    assert!(wgsl.contains("fn "), "missing WGSL fn in {tag}");
    assert!(
        wgsl.contains("@compute @workgroup_size("),
        "missing @compute @workgroup_size in WGSL {tag}"
    );
    assert!(
        wgsl.contains("var<storage, read"),
        "missing storage buffer binding in WGSL {tag}"
    );
    let mut brace_depth = 0isize;
    let mut paren_depth = 0isize;
    let mut seen_bindings = std::collections::BTreeSet::new();

    for line in wgsl.lines() {
        let code = line.split("//").next().unwrap_or("");
        if code.contains("var<storage,") {
            let valid_ty = code.contains("array<f32>")
                || code.contains("array<i32>")
                || code.contains("array<u32>");
            assert!(
                valid_ty,
                "invalid WGSL storage element type in {tag}: {line}"
            );
        }
        for ch in code.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => {
                    brace_depth -= 1;
                    assert!(brace_depth >= 0, "unbalanced '}}' in WGSL {tag}");
                }
                '(' => paren_depth += 1,
                ')' => {
                    paren_depth -= 1;
                    assert!(paren_depth >= 0, "unbalanced ')' in WGSL {tag}");
                }
                _ => {}
            }
        }
        for bad in [
            "float ", "expf(", "fmaxf(", "fminf(", "sqrtf(", "tanhf(", "restrict", "0.0f",
        ] {
            assert!(
                !code.contains(bad),
                "C token `{bad}` leaked into WGSL {tag}: {line}"
            );
        }
        if let Some(g_idx) = code.find("@group(")
            && let Some(b_idx) = code.find("@binding(")
        {
            let g_part = &code[g_idx + 7..];
            let b_part = &code[b_idx + 9..];
            if let (Some(g_end), Some(b_end)) = (g_part.find(')'), b_part.find(')'))
                && let (Ok(g), Ok(b)) = (
                    g_part[..g_end].trim().parse::<u32>(),
                    b_part[..b_end].trim().parse::<u32>(),
                )
            {
                assert!(
                    seen_bindings.insert((g, b)),
                    "duplicate @group({g}) @binding({b}) in WGSL {tag}"
                );
            }
        }
    }
    assert_eq!(brace_depth, 0, "unclosed '{{' in WGSL {tag}");
    assert_eq!(paren_depth, 0, "unclosed '(' in WGSL {tag}");
}

#[test]
fn test_phase6_ssa_identifier_collision_safety() {
    let mlir = concat!(
        "module @colliding_ssa {\n",
        "  func.func @forward(",
        "%i: tensor<2x2xf32>, ",
        "%v_i: tensor<2x2xf32>, ",
        "%m: tensor<2x2xf32>, ",
        "%acc: tensor<2x2xf32>, ",
        "%x: tensor<1x2x2x1xf32>",
        ") -> tensor<2x2xf32> {\n",
        "    %dot = stablehlo.dot_general %i, %v_i ",
        ": (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>\n",
        "    %sum = stablehlo.add %dot, %m : tensor<2x2xf32>\n",
        "    %im = stablehlo.composite %x ",
        "{name = \"castforge.im2col\", kh = 2 : i64, kw = 2 : i64, ",
        "stride_h = 1 : i64, stride_w = 1 : i64, pad_h = 0 : i64, ",
        "pad_w = 0 : i64, oh = 1 : i64, ow = 1 : i64} ",
        ": (tensor<1x2x2x1xf32>) -> tensor<1x4xf32>\n",
        "    %im_sum = stablehlo.reduce %im, %acc ",
        "{dimensions = [1], reducer = \"stablehlo.add\"} ",
        ": (tensor<1x4xf32>, tensor<2x2xf32>) -> tensor<1xf32>\n",
        "    %k = stablehlo.constant dense<0.5> : tensor<2x2xf32>\n",
        "    %zero = stablehlo.constant dense<0.0> : tensor<2x2xf32>\n",
        "    %col = stablehlo.add %sum, %acc : tensor<2x2xf32>\n",
        "    %b_im = stablehlo.broadcast_in_dim %im_sum, dims = [0] ",
        ": (tensor<1xf32>) -> tensor<2x2xf32>\n",
        "    %with_k = stablehlo.add %k, %zero : tensor<2x2xf32>\n",
        "    %col_k = stablehlo.add %col, %with_k : tensor<2x2xf32>\n",
        "    %out = stablehlo.add %col_k, %b_im : tensor<2x2xf32>\n",
        "    func.return %out : tensor<2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let inputs = vec![
        vec![1.0, 2.0, 3.0, 4.0],
        vec![0.5, -1.0, 1.5, 2.0],
        vec![0.1, 0.2, 0.3, 0.4],
        vec![1.0, 0.0, 0.0, 1.0],
        vec![2.0, -0.5, 1.0, 3.0],
    ];
    verify_compiled_c_and_rust_parity("ssa_collision", mlir, &inputs, 4, 1e-4);
}

#[test]
fn test_phase6_heap_arena_fallback_and_per_op_config_isolation() {
    use std::process::Command;

    // 1. Small workspace preserves stack allocation without <stdlib.h>
    let small_mlir = r#"
module @small_ws {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %a = stablehlo.exponential %x : tensor<4xf32>
    %b = stablehlo.tanh %a : tensor<4xf32>
    func.return %b : tensor<4xf32>
  }
}
"#;
    let small_mod = parse_mlir(small_mlir).expect("parse small_ws");
    let small_c = generate_code(&small_mod, CodegenTarget::C).expect("small c");
    assert!(!small_c.contains("#include <stdlib.h>"));
    assert!(small_c.contains("float arena["));

    // 2. Large workspace (> 65_536 f32 elements) uses heap calloc/free in C and vec! in Rust
    let large_mlir = r#"
module @large_ws {
  func.func @forward(%x: tensor<300x300xf32>) -> tensor<300xf32> {
    %c0 = stablehlo.constant dense<0.0> : tensor<f32>
    %a = stablehlo.tanh %x : tensor<300x300xf32>
    %b = stablehlo.add %a, %x : tensor<300x300xf32>
    %r = stablehlo.reduce %b, %c0 {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<300x300xf32>, tensor<f32>) -> tensor<300xf32>
    func.return %r : tensor<300xf32>
  }
}
"#;
    let large_mod = parse_mlir(large_mlir).expect("parse large_ws");
    let large_c = generate_code(&large_mod, CodegenTarget::C).expect("large c");
    let large_rs = generate_code(&large_mod, CodegenTarget::Rust).expect("large rs");
    assert!(large_c.contains("#include <stdlib.h>"));
    assert!(large_c.contains("(float*)calloc("));
    assert!(large_c.contains("free(arena);"));
    assert!(large_rs.contains("vec![0.0_f32;"));

    let large_in = vec![vec![0.25_f32; 90_000]];
    let large_expected = &evaluate_module(&large_mod, &large_in).expect("eval large")[0];
    let pid = std::process::id();
    if Command::new("cc").arg("--version").output().is_ok() {
        let harness = format!(
            "#include <stdio.h>\n{large_c}\n\
             int main(void) {{\n\
               float* x = (float*)calloc(90000, sizeof(float));\n\
               for (int idx_i = 0; idx_i < 90000; ++idx_i) x[idx_i] = 0.25f;\n\
               float out[300] = {{0}};\n\
               forward(x, out);\n\
               printf(\"%.5f %.5f\\n\", out[0], out[299]);\n\
               free(x);\n\
               return 0;\n\
             }}\n"
        );
        let c_file = std::env::temp_dir().join(format!("cf_p6_{pid}_large.c"));
        let bin_file = std::env::temp_dir().join(format!("cf_p6_{pid}_large_c.out"));
        std::fs::write(&c_file, harness).expect("write large c");
        let comp = Command::new("cc")
            .args([
                "-std=c99",
                "-O2",
                "-Wall",
                "-Werror",
                "-o",
                bin_file.to_str().expect("bin"),
                c_file.to_str().expect("c"),
                "-lm",
            ])
            .output()
            .expect("cc large");
        let _ = std::fs::remove_file(&c_file);
        assert!(
            comp.status.success(),
            "large cc failed: {}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = Command::new(&bin_file).output().expect("run large c");
        let _ = std::fs::remove_file(&bin_file);
        assert!(run.status.success());
        let nums: Vec<f32> = String::from_utf8_lossy(&run.stdout)
            .split_whitespace()
            .map(|s| s.parse::<f32>().expect("float"))
            .collect();
        assert!((nums[0] - large_expected[0]).abs() < 1e-3);
        assert!((nums[1] - large_expected[299]).abs() < 1e-3);
    }
    if Command::new("rustc").arg("--version").output().is_ok() {
        let harness = format!(
            "{large_rs}\n\
             fn main() {{\n\
                 let x = vec![0.25_f32; 90000];\n\
                 let arr: &[f32; 90000] = x.as_slice().try_into().expect(\"len\");\n\
                 let out = forward(arr);\n\
                 println!(\"{{:.5}} {{:.5}}\", out[0], out[299]);\n\
             }}\n"
        );
        let rs_file = std::env::temp_dir().join(format!("cf_p6_{pid}_large.rs"));
        let bin_file = std::env::temp_dir().join(format!("cf_p6_{pid}_large_rs.out"));
        std::fs::write(&rs_file, harness).expect("write large rs");
        let comp = Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "-D",
                "warnings",
                "-o",
                bin_file.to_str().expect("bin"),
                rs_file.to_str().expect("rs"),
            ])
            .output()
            .expect("rustc large");
        let _ = std::fs::remove_file(&rs_file);
        assert!(
            comp.status.success(),
            "large rustc failed: {}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = Command::new(&bin_file).output().expect("run large rs");
        let _ = std::fs::remove_file(&bin_file);
        assert!(run.status.success());
        let nums: Vec<f32> = String::from_utf8_lossy(&run.stdout)
            .split_whitespace()
            .map(|s| s.parse::<f32>().expect("float"))
            .collect();
        assert!((nums[0] - large_expected[0]).abs() < 1e-3);
        assert!((nums[1] - large_expected[299]).abs() < 1e-3);
    }

    // 3. Per-op schedule isolation: loop_split_k on first dot_general must not leak to second
    let iso_mlir = concat!(
        "module @per_op_iso {\n",
        "  func.func @forward(%a: tensor<2x4xf32>, %b: tensor<4x2xf32>) -> tensor<2x2xf32> {\n",
        "    %d0 = stablehlo.dot_general %a, %b {loop_split_k = 2 : i64} ",
        ": (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32>\n",
        "    %d1 = stablehlo.dot_general %d0, %a ",
        ": (tensor<2x2xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>\n",
        "    %c0 = stablehlo.constant dense<0.0> : tensor<f32>\n",
        "    %r = stablehlo.reduce %d1, %c0 {dimensions = [1], reducer = \"stablehlo.add\"} ",
        ": (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>\n",
        "    %out = stablehlo.broadcast_in_dim %r, dims = [0] ",
        ": (tensor<2xf32>) -> tensor<2x2xf32>\n",
        "    func.return %out : tensor<2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let iso_mod = parse_mlir(iso_mlir).expect("parse iso_mlir");
    let iso_c = generate_code(&iso_mod, CodegenTarget::C).expect("iso c");
    let iso_rs = generate_code(&iso_mod, CodegenTarget::Rust).expect("iso rs");
    assert_eq!(iso_c.matches("loop:split_k").count(), 1);
    assert_eq!(iso_rs.matches("loop:split_k").count(), 1);
}

#[test]
fn test_phase6_nd_reduce_scatter_conv_dot_reverse_compiled_parity() {
    // 1. 3D middle-axis reduce [2, 3, 2] over dimensions = [1]
    let nd_reduce_mlir = r#"
module @nd_reduce_mod {
  func.func @forward(%x: tensor<2x3x2xf32>) -> tensor<2x2xf32> {
    %c0 = stablehlo.constant dense<0.0> : tensor<f32>
    %r = stablehlo.reduce %x, %c0 {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x3x2xf32>, tensor<f32>) -> tensor<2x2xf32>
    func.return %r : tensor<2x2xf32>
  }
}
"#;
    let nd_in = vec![(1..=12).map(|v| v as f32).collect::<Vec<_>>()];
    verify_compiled_c_and_rust_parity("nd_reduce", nd_reduce_mlir, &nd_in, 4, 1e-5);

    // 2. Scatter with add update_computation
    let scatter_add_mlir = r#"
module @scatter_add_mod {
  func.func @forward(%idx: tensor<2xf32>, %upd: tensor<2x2xf32>) -> tensor<3x2xf32> {
    %tbl = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]> : tensor<3x2xf32>
    %res = "stablehlo.scatter"(%tbl, %idx, %upd) {update_computation = "add"}
      : (tensor<3x2xf32>, tensor<2xf32>, tensor<2x2xf32>) -> tensor<3x2xf32>
    func.return %res : tensor<3x2xf32>
  }
}
"#;
    verify_compiled_c_and_rust_parity(
        "scatter_add",
        scatter_add_mlir,
        &[vec![0.0, 2.0], vec![10.0, 20.0, 30.0, 40.0]],
        6,
        1e-5,
    );

    // 3. 4D Convolution with stride, padding, dilation, and feature_group_count = 2
    let conv_attr_mlir = concat!(
        "module @conv_attr_mod {\n",
        "  func.func @forward(",
        "%x: tensor<1x3x3x2xf32>, %w: tensor<2x2x1x2xf32>",
        ") -> tensor<1x2x2x2xf32> {\n",
        "    %y = \"stablehlo.convolution\"(%x, %w) {",
        "window_strides = array<i64: 1, 1>, ",
        "padding = array<i64: 1, 1, 1, 1>, ",
        "rhs_dilation = array<i64: 2, 2>, ",
        "feature_group_count = 2 : i64",
        "} : (tensor<1x3x3x2xf32>, tensor<2x2x1x2xf32>) -> tensor<1x2x2x2xf32>\n",
        "    func.return %y : tensor<1x2x2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let conv_x: Vec<f32> = (1..=18).map(|v| v as f32 * 0.25).collect();
    let conv_w = vec![1.0, -1.0, 0.5, 2.0, -0.5, 1.5, 0.25, -0.75];
    verify_compiled_c_and_rust_parity("conv4d_attr", conv_attr_mlir, &[conv_x, conv_w], 8, 1e-4);

    // 4. 2D DotGeneral with lhs_contracting_dimensions = [0] + 2D reverse over axis 1
    let dot_rev_mlir = concat!(
        "module @dot_rev_mod {\n",
        "  func.func @forward(",
        "%a: tensor<3x2xf32>, %b: tensor<3x2xf32>",
        ") -> tensor<2x2xf32> {\n",
        "    %d = stablehlo.dot_general %a, %b {",
        "lhs_contracting_dimensions = array<i64: 0>, ",
        "rhs_contracting_dimensions = array<i64: 0>",
        "} : (tensor<3x2xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>\n",
        "    %rev = \"stablehlo.reverse\"(%d) {dimensions = array<i64: 1>} ",
        ": (tensor<2x2xf32>) -> tensor<2x2xf32>\n",
        "    func.return %rev : tensor<2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = vec![0.5, 1.0, -1.0, 2.0, 1.5, -0.5];
    verify_compiled_c_and_rust_parity("dot_lhs0_rev", dot_rev_mlir, &[a, b], 4, 1e-5);

    // 5. Batched 3D DotGeneral [2, 3, 2] x [2, 3, 4] contracting axis 1
    let bdot_mlir = concat!(
        "module @bdot_mod {\n",
        "  func.func @forward(",
        "%a: tensor<2x3x2xf32>, %b: tensor<2x3x4xf32>",
        ") -> tensor<2x2x4xf32> {\n",
        "    %d = stablehlo.dot_general %a, %b {",
        "lhs_batching_dimensions = array<i64: 0>, ",
        "rhs_batching_dimensions = array<i64: 0>, ",
        "lhs_contracting_dimensions = array<i64: 1>, ",
        "rhs_contracting_dimensions = array<i64: 1>",
        "} : (tensor<2x3x2xf32>, tensor<2x3x4xf32>) -> tensor<2x2x4xf32>\n",
        "    func.return %d : tensor<2x2x4xf32>\n",
        "  }\n",
        "}\n",
    );
    let ba: Vec<f32> = (1..=12).map(|v| v as f32 * 0.25).collect();
    let bb: Vec<f32> = (1..=24).map(|v| (v as f32 - 12.0) * 0.1).collect();
    verify_compiled_c_and_rust_parity("bdot_lhs_cfirst", bdot_mlir, &[ba, bb], 16, 1e-4);
}

#[test]
fn test_phase10_gpu_multi_stage_global_buffers_and_wgsl_helpers_literals() {
    // 1. Multi-op graph lowers to multi-kernel global-buffer stages across CUDA/HIP/MSL/OpenCL/WGSL
    let multi_op_mlir = r#"
module @multi_stage_gpu {
  func.func @forward(%x: tensor<2x4xf32>, %w: tensor<4x4xf32>) -> tensor<2x4xf32> {
    %t1 = stablehlo.tanh %x : tensor<2x4xf32>
    %mm = stablehlo.dot_general %t1, %w : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    func.return %mm : tensor<2x4xf32>
  }
}
"#;
    let multi_mod = parse_mlir(multi_op_mlir).expect("parse multi_stage_gpu");
    let loop_mod = castforge::codegen::lower_to_loop_ir(&multi_mod, &TargetConfig::default());

    let cuda_src = generate_code(&multi_mod, CodegenTarget::Cuda).expect("cuda multi");
    assert!(cuda_src.contains("forward_stage_0_cuda_kernel("));
    assert!(cuda_src.contains("forward_cuda_kernel("));
    assert!(cuda_src.contains("cudaMalloc("));
    assert!(cuda_src.contains("cudaFree("));
    assert!(!cuda_src.contains("float t1["));

    let hip_src = generate_code(&multi_mod, CodegenTarget::Hip).expect("hip multi");
    assert!(hip_src.contains("forward_stage_0_hip_kernel("));
    assert!(hip_src.contains("forward_hip_kernel("));
    assert!(hip_src.contains("hipMalloc("));
    assert!(hip_src.contains("hipFree("));
    assert!(!hip_src.contains("float t1["));

    let msl_src = generate_code(&multi_mod, CodegenTarget::Msl).expect("msl multi");
    assert!(msl_src.contains("kernel void forward_stage_0_msl_kernel("));
    assert!(msl_src.contains("kernel void forward_msl_kernel("));
    assert!(msl_src.contains("// Dispatch schedule for forward:"));
    assert!(!msl_src.contains("float t1["));

    let ocl_src = generate_code(&multi_mod, CodegenTarget::OpenCl).expect("opencl multi");
    assert!(ocl_src.contains("__kernel void forward_stage_0_opencl_kernel("));
    assert!(ocl_src.contains("__kernel void forward_opencl_kernel("));
    assert!(ocl_src.contains("/* Dispatch schedule for forward:"));
    assert!(!ocl_src.contains("float t1["));

    let loop_wgsl = castforge::codegen::emit_wgsl_from_loop_ir(&loop_mod).expect("loop wgsl multi");
    assert!(loop_wgsl.contains("var<storage, read_write> cf_arena: array<f32>;"));
    assert!(!loop_wgsl.contains("var<storage, read_write> t1: array<f32>;"));
    assert!(loop_wgsl.contains("// Dispatch schedule for forward: workspaces=[cf_arena:"));
    assert!(loop_wgsl.contains("fn forward_stage_0_wgsl("));
    assert!(loop_wgsl.contains("fn forward_wgsl("));
    assert!(!loop_wgsl.contains("var t1: array<f32,"));

    // 2. Multi-function WGSL module emits helpers, calls them from main, and keeps small floats
    let helper_mlir = concat!(
        "module @wgsl_multi_fn {\n",
        "  func.func private @helper(%a: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %c = stablehlo.constant dense<1e-7> : tensor<4xf32>\n",
        "    %sum = stablehlo.add %a, %c : tensor<4xf32>\n",
        "    func.return %sum : tensor<4xf32>\n",
        "  }\n",
        "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %h = func.call @helper(%x) : (tensor<4xf32>) -> tensor<4xf32>\n",
        "    %y = stablehlo.tanh %h : tensor<4xf32>\n",
        "    func.return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let helper_mod = parse_mlir(helper_mlir).expect("parse wgsl_multi_fn");
    let wgsl_multi = generate_code(&helper_mod, CodegenTarget::Wgsl).expect("wgsl multi fn");
    assert!(wgsl_multi.contains("fn helper(a: array<f32, 4>) -> array<f32, 4>"));
    assert!(wgsl_multi.contains("1e-7") || wgsl_multi.contains("1e-07"));
    assert!(
        wgsl_multi.contains("var v_h: array<f32, 4> = helper("),
        "WGSL missing helper call:\n{wgsl_multi}"
    );

    // 3. WGSL rejects unresolved external weight resource
    let missing_wgsl_mlir = concat!(
        "module @wgsl_missing {\n",
        "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %w = stablehlo.constant dense_resource<missing_w> : tensor<4xf32>\n",
        "    %y = stablehlo.add %x, %w : tensor<4xf32>\n",
        "    func.return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let missing_wgsl_mod = parse_mlir(missing_wgsl_mlir).expect("parse wgsl missing");
    assert!(generate_code(&missing_wgsl_mod, CodegenTarget::Wgsl).is_err());
}

#[test]
fn test_epic3_typed_loop_ir_compiled_c_and_rust_parity() {
    use castforge::passes::loops::try_lower_to_loop_ir;

    // 1. Fused RMSNorm + Fused Softmax compiled C99 & Rust parity
    let norm_soft_mlir = r#"
module @epic3_norm_soft {
  func.func @forward(%x: tensor<2x4xf32>, %w: tensor<4xf32>) -> tensor<2x4xf32> {
    %n = "castforge.fused_rmsnorm"(%x, %w) : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>
    %s = "castforge.fused_softmax"(%n) : (tensor<2x4xf32>) -> tensor<2x4xf32>
    func.return %s : tensor<2x4xf32>
  }
}
"#;
    let x_ns = vec![0.5, -1.0, 1.5, 2.0, -0.25, 0.75, 1.25, -1.5];
    let w_ns = vec![1.0, 0.5, 1.25, 0.75];
    verify_compiled_c_and_rust_parity(
        "e3_norm_soft",
        norm_soft_mlir,
        &[x_ns.clone(), w_ns.clone()],
        8,
        1e-4,
    );
    verify_loop_ir_compiled_parity("e3_norm_soft", norm_soft_mlir, &[x_ns, w_ns], 8, 1e-4);

    // 2. Fused attention compiled C99 & Rust parity
    let attn_mlir = r#"
module @epic3_attn {
  func.func @forward(
    %q: tensor<2x2xf32>, %k: tensor<2x2xf32>, %v: tensor<2x2xf32>
  ) -> tensor<2x2xf32> {
    %a = "castforge.fused_attention"(%q, %k, %v)
      : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %a : tensor<2x2xf32>
  }
}
"#;
    let q = vec![1.0, 0.5, -0.5, 1.0];
    let k = vec![0.5, 1.0, 1.0, -0.5];
    let v = vec![1.0, 2.0, 3.0, 4.0];
    verify_compiled_c_and_rust_parity(
        "e3_attn",
        attn_mlir,
        &[q.clone(), k.clone(), v.clone()],
        4,
        1e-4,
    );
    verify_loop_ir_compiled_parity("e3_attn", attn_mlir, &[q, k, v], 4, 1e-4);

    // 3. Gather + slice + 2D pad (non-zero edge_padding_low) + concatenate via LoopIR parity
    let shape_ops_mlir = concat!(
        "module @epic3_shape_ops {\n",
        "  func.func @forward(%tbl: tensor<4x2xf32>, %idx: tensor<2xf32>) -> tensor<2x4xf32> {\n",
        "    %g = \"stablehlo.gather\"(%tbl, %idx) {slice_sizes = array<i64: 1, 2>} : ",
        "(tensor<4x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>\n",
        "    %sl = \"stablehlo.slice\"(%tbl) {start_indices = array<i64: 1, 0>, ",
        "limit_indices = array<i64: 2, 2>} : (tensor<4x2xf32>) -> tensor<1x2xf32>\n",
        "    %pv = stablehlo.constant dense<-1.0> : tensor<f32>\n",
        "    %pad = \"stablehlo.pad\"(%sl, %pv) {edge_padding_low = array<i64: 1, 0>, ",
        "edge_padding_high = array<i64: 0, 0>, interior_padding = array<i64: 0, 0>} : ",
        "(tensor<1x2xf32>, tensor<f32>) -> tensor<2x2xf32>\n",
        "    %cat = \"stablehlo.concatenate\"(%g, %pad) {dimension = 1 : i64} : ",
        "(tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>\n",
        "    func.return %cat : tensor<2x4xf32>\n",
        "  }\n",
        "}\n",
    );
    let tbl = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let idx = vec![3.0, 0.0];
    verify_compiled_c_and_rust_parity(
        "e3_shape_ops",
        shape_ops_mlir,
        &[tbl.clone(), idx.clone()],
        8,
        1e-4,
    );
    verify_loop_ir_compiled_parity("e3_shape_ops", shape_ops_mlir, &[tbl, idx], 8, 1e-4);

    // 4. Helper call + transpose + broadcast compiled C99 & Rust parity
    let call_bcast_mlir = concat!(
        "module @epic3_call_bcast {\n",
        "  func.func @forward(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {\n",
        "    %h = func.call @scale_bias(%x) : (tensor<2x2xf32>) -> tensor<2x2xf32>\n",
        "    %t = stablehlo.transpose %h, dims = [1, 0] : ",
        "(tensor<2x2xf32>) -> tensor<2x2xf32>\n",
        "    func.return %t : tensor<2x2xf32>\n",
        "  }\n",
        "  func.func private @scale_bias(%a: tensor<2x2xf32>) -> tensor<2x2xf32> {\n",
        "    %k = stablehlo.constant dense<2.0> : tensor<f32>\n",
        "    %kb = stablehlo.broadcast_in_dim %k, dims = [] : ",
        "(tensor<f32>) -> tensor<2x2xf32>\n",
        "    %m = stablehlo.multiply %a, %kb : tensor<2x2xf32>\n",
        "    func.return %m : tensor<2x2xf32>\n",
        "  }\n",
        "}\n",
    );
    verify_compiled_c_and_rust_parity(
        "e3_call_bcast",
        call_bcast_mlir,
        &[vec![1.0, 2.0, 3.0, 4.0]],
        4,
        1e-4,
    );
    verify_loop_ir_compiled_parity(
        "e3_call_bcast",
        call_bcast_mlir,
        &[vec![1.0, 2.0, 3.0, 4.0]],
        4,
        1e-4,
    );
    let parsed_call = parse_mlir(call_bcast_mlir).expect("parse call bcast");
    let loop_mod = try_lower_to_loop_ir(&parsed_call, &TargetConfig::default()).expect("lower");
    assert_eq!(loop_mod.kernels.len(), 2);
    assert!(loop_mod.kernels[1].is_private);

    // 5. Strict error rejection for unsupported op and missing external resource
    let bad_op_mlir = r#"
module @epic3_bad_op {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %y = stablehlo.unknown_experimental_op %x : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
    let bad_mod = parse_mlir(bad_op_mlir).expect("parse bad op");
    assert!(try_lower_to_loop_ir(&bad_mod, &TargetConfig::default()).is_err());
    for tgt in [
        CodegenTarget::Cuda,
        CodegenTarget::Hip,
        CodegenTarget::Msl,
        CodegenTarget::OpenCl,
    ] {
        assert!(
            generate_code(&bad_mod, tgt).is_err(),
            "expected {tgt:?} error"
        );
    }

    let missing_res_mlir = r#"
module @epic3_missing_res {
  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
    %w = stablehlo.constant dense_resource<missing_w> : tensor<4xf32>
    %y = stablehlo.add %x, %w : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
    let missing_mod = parse_mlir(missing_res_mlir).expect("parse missing res");
    assert!(try_lower_to_loop_ir(&missing_mod, &TargetConfig::default()).is_err());
    for tgt in [
        CodegenTarget::Cuda,
        CodegenTarget::Hip,
        CodegenTarget::Msl,
        CodegenTarget::OpenCl,
    ] {
        assert!(
            generate_code(&missing_mod, tgt).is_err(),
            "expected {tgt:?} missing weight error"
        );
    }
}

fn compile_and_run_c_and_rust(
    tag: &str,
    c_src: &str,
    c_main: &str,
    rs_src: &str,
    rs_main: &str,
) -> (Vec<String>, Vec<String>) {
    use std::process::Command;

    let pid = std::process::id();
    let mut c_tokens = Vec::new();
    if Command::new("cc").arg("--version").output().is_ok() {
        let c_file = std::env::temp_dir().join(format!("cf_dt_{pid}_{tag}.c"));
        let c_bin = std::env::temp_dir().join(format!("cf_dt_{pid}_{tag}_c.out"));
        std::fs::write(&c_file, format!("{c_src}\n{c_main}")).expect("write c dt");
        let comp = Command::new("cc")
            .args([
                "-std=c99",
                "-O2",
                "-Wall",
                "-Werror",
                "-o",
                c_bin.to_str().expect("c_bin utf8"),
                c_file.to_str().expect("c_file utf8"),
                "-lm",
            ])
            .output()
            .expect("compile c dt");
        let _ = std::fs::remove_file(&c_file);
        assert!(
            comp.status.success(),
            "cc failed for {tag}: {}\n{c_src}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = Command::new(&c_bin).output().expect("run c dt");
        let _ = std::fs::remove_file(&c_bin);
        assert!(run.status.success(), "c runtime failed for {tag}");
        c_tokens = String::from_utf8_lossy(&run.stdout)
            .split_whitespace()
            .map(str::to_string)
            .collect();
    }

    let mut rs_tokens = Vec::new();
    if Command::new("rustc").arg("--version").output().is_ok() {
        let rs_file = std::env::temp_dir().join(format!("cf_dt_{pid}_{tag}.rs"));
        let rs_bin = std::env::temp_dir().join(format!("cf_dt_{pid}_{tag}_rs.out"));
        std::fs::write(&rs_file, format!("{rs_src}\n{rs_main}")).expect("write rs dt");
        let comp = Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "-D",
                "warnings",
                "-o",
                rs_bin.to_str().expect("rs_bin utf8"),
                rs_file.to_str().expect("rs_file utf8"),
            ])
            .output()
            .expect("compile rs dt");
        let _ = std::fs::remove_file(&rs_file);
        assert!(
            comp.status.success(),
            "rustc failed for {tag}: {}\n{rs_src}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = Command::new(&rs_bin).output().expect("run rs dt");
        let _ = std::fs::remove_file(&rs_bin);
        assert!(run.status.success(), "rust runtime failed for {tag}");
        rs_tokens = String::from_utf8_lossy(&run.stdout)
            .split_whitespace()
            .map(str::to_string)
            .collect();
    }

    (c_tokens, rs_tokens)
}

#[test]
fn test_native_multi_dtype_compiled_c_rust_and_gpu_codegen() {
    use castforge::codegen::emit_c_header;
    use castforge::ir::tensor_store::{f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits};

    // 1. Native f64 preserving full 64-bit precision (`1.0 + 1e-12`)
    let f64_mlir = r#"
module @dt_f64 {
  func.func @forward(%x: tensor<2xf64>) -> tensor<2xf64> {
    %eps = stablehlo.constant dense<1.0e-12> : tensor<2xf64>
    %two = stablehlo.constant dense<2.0> : tensor<2xf64>
    %s = stablehlo.add %x, %eps : tensor<2xf64>
    %y = stablehlo.multiply %s, %two : tensor<2xf64>
    func.return %y : tensor<2xf64>
  }
}
"#;
    let m64 = parse_mlir(f64_mlir).expect("parse f64");
    let c64 = generate_code(&m64, CodegenTarget::C).expect("c f64");
    let r64 = generate_code(&m64, CodegenTarget::Rust).expect("rust f64");
    assert!(c64.contains("const double* restrict ") && r64.contains(": &[f64; 2]"));
    let (c_out64, r_out64) = compile_and_run_c_and_rust(
        "f64",
        &c64,
        concat!(
            "#include <stdio.h>\n",
            "int main(void) { double x[2]={1.0, 2.5}; double o[2]={0}; ",
            "forward(x, o); printf(\"%.13f %.13f\\n\", o[0], o[1]); return 0; }\n"
        ),
        &r64,
        "fn main() { let x=[1.0_f64, 2.5_f64]; let o=forward(&x); \
         println!(\"{:.13} {:.13}\", o[0], o[1]); }\n",
    );
    assert_eq!(c_out64, vec!["2.0000000000020", "5.0000000000020"]);
    assert_eq!(r_out64, vec!["2.0000000000020", "5.0000000000020"]);

    // 2. Native i32 & i64 exact integer arithmetic above 2^24 (`16_777_217 + 2 = 16_777_219`)
    let i32_mlir = r#"
module @dt_i32 {
  func.func @forward(%a: tensor<2xi32>) -> tensor<2xi32> {
    %k = stablehlo.constant dense<2> : tensor<2xi32>
    %s = stablehlo.add %a, %k : tensor<2xi32>
    func.return %s : tensor<2xi32>
  }
}
"#;
    let m32 = parse_mlir(i32_mlir).expect("parse i32");
    let c32 = generate_code(&m32, CodegenTarget::C).expect("c i32");
    let r32 = generate_code(&m32, CodegenTarget::Rust).expect("rust i32");
    assert!(c32.contains("int32_t ") && r32.contains("-> [i32; 2]"));
    let (c_out32, r_out32) = compile_and_run_c_and_rust(
        "i32",
        &c32,
        concat!(
            "#include <stdio.h>\n",
            "int main(void) { int32_t x[2]={16777217, -5}; int32_t o[2]={0}; ",
            "forward(x, o); printf(\"%d %d\\n\", (int)o[0], (int)o[1]); return 0; }\n"
        ),
        &r32,
        "fn main() { let x=[16_777_217_i32, -5_i32]; let o=forward(&x); \
         println!(\"{} {}\", o[0], o[1]); }\n",
    );
    assert_eq!(c_out32, vec!["16777219", "-3"]);
    assert_eq!(r_out32, vec!["16777219", "-3"]);

    let i64_mlir = r#"
module @dt_i64 {
  func.func @forward(%a: tensor<2xi64>) -> tensor<2xi64> {
    %k = stablehlo.constant dense<3> : tensor<2xi64>
    %s = stablehlo.multiply %a, %k : tensor<2xi64>
    func.return %s : tensor<2xi64>
  }
}
"#;
    let m64i = parse_mlir(i64_mlir).expect("parse i64");
    let c64i = generate_code(&m64i, CodegenTarget::C).expect("c i64");
    let r64i = generate_code(&m64i, CodegenTarget::Rust).expect("rust i64");
    let (c_out64i, r_out64i) = compile_and_run_c_and_rust(
        "i64",
        &c64i,
        concat!(
            "#include <stdio.h>\n",
            "int main(void) { int64_t x[2]={3000000000LL, -7LL}; int64_t o[2]={0}; ",
            "forward(x, o); printf(\"%lld %lld\\n\", (long long)o[0], (long long)o[1]); ",
            "return 0; }\n"
        ),
        &r64i,
        "fn main() { let x=[3_000_000_000_i64, -7_i64]; let o=forward(&x); \
         println!(\"{} {}\", o[0], o[1]); }\n",
    );
    assert_eq!(c_out64i, vec!["9000000000", "-21"]);
    assert_eq!(r_out64i, vec!["9000000000", "-21"]);

    // 3. Native f16 & bf16 with exact IEEE bit conversions
    let f16_mlir = r#"
module @dt_f16 {
  func.func @forward(%a: tensor<2xf16>) -> tensor<2xf16> {
    %k = stablehlo.constant dense<1.5> : tensor<2xf16>
    %s = stablehlo.add %a, %k : tensor<2xf16>
    func.return %s : tensor<2xf16>
  }
}
"#;
    let mf16 = parse_mlir(f16_mlir).expect("parse f16");
    let cf16 = generate_code(&mf16, CodegenTarget::C).expect("c f16");
    let rf16 = generate_code(&mf16, CodegenTarget::Rust).expect("rust f16");
    let h_in0 = f32_to_f16_bits(2.0);
    let h_in1 = f32_to_f16_bits(-0.5);
    let (c_h, r_h) = compile_and_run_c_and_rust(
        "f16",
        &cf16,
        &format!(
            "#include <stdio.h>\nint main(void) {{ uint16_t x[2]={{{h_in0}u, {h_in1}u}}; \
             uint16_t o[2]={{0}}; forward(x, o); printf(\"%u %u\\n\", o[0], o[1]); return 0; }}\n"
        ),
        &rf16,
        &format!(
            "fn main() {{ let x=[{h_in0}_u16, {h_in1}_u16]; let o=forward(&x); \
             println!(\"{{}} {{}}\", o[0], o[1]); }}\n"
        ),
    );
    assert_eq!(c_h, r_h);
    assert!(
        (f16_bits_to_f32(c_h[0].parse::<u16>().expect("u16")) - 3.5).abs() < 1e-3
            && (f16_bits_to_f32(c_h[1].parse::<u16>().expect("u16")) - 1.0).abs() < 1e-3
    );

    let bf16_mlir = r#"
module @dt_bf16 {
  func.func @forward(%a: tensor<2xbf16>) -> tensor<2xbf16> {
    %k = stablehlo.constant dense<2.0> : tensor<2xbf16>
    %s = stablehlo.multiply %a, %k : tensor<2xbf16>
    func.return %s : tensor<2xbf16>
  }
}
"#;
    let mbf16 = parse_mlir(bf16_mlir).expect("parse bf16");
    let cbf16 = generate_code(&mbf16, CodegenTarget::C).expect("c bf16");
    let rbf16 = generate_code(&mbf16, CodegenTarget::Rust).expect("rust bf16");
    let b_in0 = f32_to_bf16_bits(1.5);
    let b_in1 = f32_to_bf16_bits(-3.0);
    let b_exp0 = f32_to_bf16_bits(3.0).to_string();
    let b_exp1 = f32_to_bf16_bits(-6.0).to_string();
    let (c_b, r_b) = compile_and_run_c_and_rust(
        "bf16",
        &cbf16,
        &format!(
            "#include <stdio.h>\nint main(void) {{ uint16_t x[2]={{{b_in0}u, {b_in1}u}}; \
             uint16_t o[2]={{0}}; forward(x, o); printf(\"%u %u\\n\", o[0], o[1]); return 0; }}\n"
        ),
        &rbf16,
        &format!(
            "fn main() {{ let x=[{b_in0}_u16, {b_in1}_u16]; let o=forward(&x); \
             println!(\"{{}} {{}}\", o[0], o[1]); }}\n"
        ),
    );
    assert_eq!(c_b, vec![b_exp0.clone(), b_exp1.clone()]);
    assert_eq!(r_b, vec![b_exp0, b_exp1]);

    // 4. Cross-dtype convert (`i8 -> f32 -> f16`), typed C header, and GPU/WGSL signatures
    let conv_mlir = r#"
module @dt_conv {
  func.func @forward(%x: tensor<2xi8>) -> tensor<2xf16> {
    %f = stablehlo.convert %x : (tensor<2xi8>) -> tensor<2xf32>
    %h = stablehlo.convert %f : (tensor<2xf32>) -> tensor<2xf16>
    func.return %h : tensor<2xf16>
  }
}
"#;
    let mconv = parse_mlir(conv_mlir).expect("parse conv");
    let cconv = generate_code(&mconv, CodegenTarget::C).expect("c conv");
    let rconv = generate_code(&mconv, CodegenTarget::Rust).expect("rust conv");
    let hdr = emit_c_header(&mconv).expect("emit typed c header");
    assert!(hdr.contains("#include <stdint.h>"));
    assert!(hdr.contains("const int8_t ") && hdr.contains("uint16_t "));
    let (c_cv, r_cv) = compile_and_run_c_and_rust(
        "i8_to_f16",
        &cconv,
        concat!(
            "#include <stdio.h>\n",
            "int main(void) { int8_t x[2]={-4, 7}; uint16_t o[2]={0}; ",
            "forward(x, o); printf(\"%u %u\\n\", o[0], o[1]); return 0; }\n"
        ),
        &rconv,
        "fn main() { let x=[-4_i8, 7_i8]; let o=forward(&x); \
         println!(\"{} {}\", o[0], o[1]); }\n",
    );
    let h_neg4 = f32_to_f16_bits(-4.0).to_string();
    let h_7 = f32_to_f16_bits(7.0).to_string();
    assert_eq!(c_cv, vec![h_neg4.clone(), h_7.clone()]);
    assert_eq!(r_cv, vec![h_neg4, h_7]);

    let cuda_i32 = generate_code(&m32, CodegenTarget::Cuda).expect("cuda i32");
    let hip_f64 = generate_code(&m64, CodegenTarget::Hip).expect("hip f64");
    let msl_i32 = generate_code(&m32, CodegenTarget::Msl).expect("msl i32");
    let ocl_f16 = generate_code(&mf16, CodegenTarget::OpenCl).expect("opencl f16");
    let wgsl_i32 = generate_code(&m32, CodegenTarget::Wgsl).expect("wgsl i32");
    assert!(cuda_i32.contains("const int32_t* __restrict__"));
    assert!(hip_f64.contains("const double* __restrict__"));
    assert!(msl_i32.contains("device const int*"));
    assert!(ocl_f16.contains("__global const ushort*"));
    assert_valid_wgsl_structure(&wgsl_i32, "dt_i32");
    assert!(wgsl_i32.contains("array<i32>"));
}

#[test]
fn test_commit4_simd_loop_ir_arena_parity_and_parallel_o3_wgsl() {
    use castforge::codegen::{
        CodegenTarget, SimdIsa, TargetConfig, emit_c_from_loop_ir, emit_rust_from_loop_ir,
        evaluate_module, generate_code_with_config, generate_synthetic_inputs,
        jit_execute_and_benchmark, try_lower_to_loop_ir,
    };

    // 1. Direct C99 and Rust GEMM actually invoke AVX2 SIMD helpers (not dead code)
    let gemm_src = r#"
module @simd_gemm {
  func.func @forward(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>) -> tensor<4x16xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
    func.return %c : tensor<4x16xf32>
  }
}
"#;
    let gemm_mod = parse_mlir(gemm_src).expect("parse simd_gemm");
    let simd_cfg = TargetConfig::default().with_simd_isa(SimdIsa::Avx2);
    let c_simd = generate_code_with_config(&gemm_mod, CodegenTarget::C, &simd_cfg).expect("c simd");
    let r_simd =
        generate_code_with_config(&gemm_mod, CodegenTarget::Rust, &simd_cfg).expect("rust simd");
    assert!(c_simd.contains("castforge_avx2_fmadd_sv8("));
    assert!(r_simd.contains("castforge_avx2_fmadd_sv8("));
    assert!(!r_simd.contains("let a_v ="));
    assert!(!r_simd.contains("let mut b_v ="));

    let c_jit = jit_execute_and_benchmark(&gemm_mod, CodegenTarget::C, &simd_cfg, 2, 5)
        .expect("jit c simd");
    assert!(c_jit.numerics_verified, "c diff={}", c_jit.max_abs_diff);
    let r_jit = jit_execute_and_benchmark(&gemm_mod, CodegenTarget::Rust, &simd_cfg, 2, 5)
        .expect("jit rust simd");
    assert!(r_jit.numerics_verified, "rust diff={}", r_jit.max_abs_diff);

    // 2. O3 llama_block.mlir LoopIR arena reuse in C99 & Rust with compiled numerical parity
    let reg = PassRegistry::with_builtin_passes();
    let mut llama = parse_mlir(include_str!("../examples/llama_block.mlir")).expect("parse llama");
    let mut pm = PassManager::from_pipeline_str(&reg, "O3").expect("O3");
    pm.run(&mut llama).expect("run O3");
    let cfg = TargetConfig::default();
    let loop_mod = try_lower_to_loop_ir(&llama, &cfg).expect("lower O3 llama");
    assert!(loop_mod.kernels[0].arena_len > 0);
    assert!(!loop_mod.kernels[0].arena_offsets.is_empty());

    let c_loop = emit_c_from_loop_ir(&loop_mod).expect("emit c loop");
    let r_loop = emit_rust_from_loop_ir(&loop_mod).expect("emit rust loop");
    assert!(c_loop.contains("cf_arena["));
    assert!(r_loop.contains("cf_arena["));

    let inputs = generate_synthetic_inputs(&llama, None).expect("synth inputs");
    let expected = evaluate_module(&llama, &inputs).expect("eval O3 llama")[0].clone();

    use std::fmt::Write as _;

    let mut c_main = String::from("#include <stdio.h>\nint main(void) {\n");
    let mut c_args = Vec::new();
    let mut r_main = String::from("fn main() {\n");
    let mut r_args = Vec::new();
    for (idx, vals) in inputs.iter().enumerate() {
        let c_lit: Vec<String> = vals.iter().map(|v| format!("{v:.6}f")).collect();
        let r_lit: Vec<String> = vals.iter().map(|v| format!("{v:.6}_f32")).collect();
        let _ = writeln!(
            c_main,
            "  float a{idx}[{}] = {{{}}};",
            vals.len(),
            c_lit.join(", ")
        );
        let _ = writeln!(
            r_main,
            "  let a{idx}: [f32; {}] = [{}];",
            vals.len(),
            r_lit.join(", ")
        );
        c_args.push(format!("a{idx}"));
        r_args.push(format!("&a{idx}"));
    }
    let _ = writeln!(
        c_main,
        "  float out[{}] = {{0}}; forward({}, out);",
        expected.len(),
        c_args.join(", ")
    );
    let _ = writeln!(
        c_main,
        "  for (int i = 0; i < {}; ++i) printf(\"%.6f \", out[i]);",
        expected.len()
    );
    c_main.push_str("  printf(\"\\n\"); return 0; }\n");
    let _ = writeln!(r_main, "  let out = forward({});", r_args.join(", "));
    r_main.push_str("  for v in out { print!(\"{v:.6} \"); } println!();\n}\n");

    let (c_out, r_out) =
        compile_and_run_c_and_rust("o3_llama_arena", &c_loop, &c_main, &r_loop, &r_main);
    assert_eq!(c_out.len(), expected.len());
    assert_eq!(r_out.len(), expected.len());
    for i in 0..expected.len() {
        let cv: f32 = c_out[i].parse().expect("c float");
        let rv: f32 = r_out[i].parse().expect("r float");
        assert!(
            (cv - expected[i]).abs() < 1e-4,
            "C loop arena diff at {i}: {cv} vs {}",
            expected[i]
        );
        assert!(
            (rv - expected[i]).abs() < 1e-4,
            "Rust loop arena diff at {i}: {rv} vs {}",
            expected[i]
        );
    }

    // 3. Parallel multi-stage O3 WGSL validation
    let wgsl_o3 = generate_code_with_config(&llama, CodegenTarget::Wgsl, &cfg).expect("o3 wgsl");
    assert!(!wgsl_o3.contains("var norm: array<f32, 8>;"));
    assert!(wgsl_o3.contains("@compute @workgroup_size("));
    assert!(wgsl_o3.contains("forward_stage_0_wgsl"));
    assert!(!wgsl_o3.contains("attn_scores_"));
    assert!(wgsl_o3.contains("attn_stile_"));
    assert!(wgsl_o3.contains("(kj * 4u) + dv"));
    assert!(wgsl_o3.contains("fused_gated_mlp"));
}

#[test]
fn test_gpu_c_dialect_unification_all_backends() {
    use castforge::codegen::{
        emit_cuda_from_loop_ir, emit_hip_from_loop_ir, emit_msl_from_loop_ir,
        emit_opencl_from_loop_ir, try_lower_to_loop_ir,
    };
    use castforge::passes::{PassManager, PassRegistry};

    let cfg = TargetConfig::default();

    // 1. Single-stage F32: CUDA and HIP both emit status-returning launchers; MSL uses [[buffer]]
    let f32_mod = parse_mlir(
        r#"
module @single_f32 {
  func.func @forward(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
    %c = stablehlo.add %a, %b : tensor<8xf32>
    func.return %c : tensor<8xf32>
  }
}
"#,
    )
    .expect("parse f32");
    let f32_loop = try_lower_to_loop_ir(&f32_mod, &cfg).expect("lower f32");
    let cuda_f32 = emit_cuda_from_loop_ir(&f32_loop, &cfg).expect("cuda f32");
    let hip_f32 = emit_hip_from_loop_ir(&f32_loop, &cfg).expect("hip f32");
    let msl_f32 = emit_msl_from_loop_ir(&f32_loop).expect("msl f32");
    let ocl_f32 = emit_opencl_from_loop_ir(&f32_loop).expect("ocl f32");

    assert!(cuda_f32.contains("extern \"C\" __global__ void forward_cuda_kernel("));
    assert!(cuda_f32.contains("extern \"C\" cudaError_t forward_cuda_launch("));
    assert!(cuda_f32.contains("cudaError_t cf_err = cudaSuccess;"));
    assert!(cuda_f32.contains("cf_err = cudaGetLastError();"));
    assert!(cuda_f32.contains("return cf_err;"));
    assert!(cuda_f32.contains("const int tid = blockIdx.x * blockDim.x + threadIdx.x;"));
    assert!(cuda_f32.contains("blockDim.x * gridDim.x"));

    assert!(hip_f32.contains("extern \"C\" __global__ void forward_hip_kernel("));
    assert!(hip_f32.contains("extern \"C\" hipError_t forward_hip_launch("));
    assert!(hip_f32.contains("hipError_t cf_err = hipSuccess;"));
    assert!(hip_f32.contains("cf_err = hipGetLastError();"));
    assert!(hip_f32.contains("return cf_err;"));
    assert!(hip_f32.contains("const int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);"));
    assert!(hip_f32.contains("hipLaunchKernelGGL(forward_hip_kernel, dim3(blocks),"));

    assert!(msl_f32.contains(
        "using namespace metal;\n\n\
         // Dispatch schedule for forward: threads_per_threadgroup=64\n\
         [[max_total_threads_per_threadgroup(64)]]\n\
         kernel void forward_msl_kernel("
    ));
    assert!(msl_f32.contains("device const float* a [[buffer(0)]]"));
    assert!(msl_f32.contains("uint gid [[thread_position_in_grid]]"));

    assert!(ocl_f32.starts_with(
        "/* Auto-generated by CastForge OpenCL C Backend */\n\
         __attribute__((work_group_size_hint(64, 1, 1)))\n\
         __kernel"
    ));
    assert!(ocl_f32.contains("__global const float* restrict a"));
    assert!(ocl_f32.contains("const int gid = (int)get_global_id(0);"));

    // 2. Multi-stage with 2 workspaces: rollback loops, schedule comments, and launch syntax
    let ws_mod = parse_mlir(
        r#"
module @multi_ws {
  func.func @forward(%x: tensor<2x4xf32>, %w: tensor<4x4xf32>) -> tensor<2x4xf32> {
    %t1 = stablehlo.tanh %x : tensor<2x4xf32>
    %t2 = stablehlo.dot_general %t1, %w : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %t3 = stablehlo.exponential %t2 : tensor<2x4xf32>
    func.return %t3 : tensor<2x4xf32>
  }
}
"#,
    )
    .expect("parse multi_ws");
    let ws_loop = try_lower_to_loop_ir(&ws_mod, &cfg).expect("lower multi_ws");
    let cuda_ws = emit_cuda_from_loop_ir(&ws_loop, &cfg).expect("cuda ws");
    let hip_ws = emit_hip_from_loop_ir(&ws_loop, &cfg).expect("hip ws");
    let msl_ws = emit_msl_from_loop_ir(&ws_loop).expect("msl ws");
    let ocl_ws = emit_opencl_from_loop_ir(&ws_loop).expect("ocl ws");

    assert!(cuda_ws.contains("extern \"C\" cudaError_t forward_cuda_launch("));
    assert!(hip_ws.contains("extern \"C\" hipError_t forward_hip_launch("));
    assert_eq!(cuda_ws.matches("cudaMalloc(").count(), 1);
    assert_eq!(cuda_ws.matches("cudaFree(").count(), 1);
    assert!(cuda_ws.contains("if (cf_arena) cudaFree(cf_arena);"));
    assert!(cuda_ws.contains("float* t1 = cf_arena + "));
    assert!(cuda_ws.contains("float* t2 = cf_arena + "));
    assert_eq!(hip_ws.matches("hipMalloc(").count(), 1);
    assert_eq!(hip_ws.matches("hipFree(").count(), 1);
    assert!(hip_ws.contains("if (cf_arena) (void)hipFree(cf_arena);"));
    let expected_arena = format!("cf_arena:{}xf32", ws_loop.kernels[0].arena_len);
    assert!(msl_ws.contains(&format!(
        "// Dispatch schedule for forward: workspaces=[{expected_arena}]"
    )));
    assert!(ocl_ws.contains(&format!(
        "/* Dispatch schedule for forward: workspaces=[{expected_arena}] */"
    )));
    assert!(msl_ws.contains("device float* t1 = cf_arena + "));
    assert!(ocl_ws.contains("__global float* t1 = cf_arena + "));

    // 3. F16, BF16, and I32: stdint/string includes and MSL native half (no f16 helpers)
    let f16_mod = parse_mlir(
        r#"
module @f16_mod {
  func.func @half_add(%a: tensor<8xf16>, %b: tensor<8xf16>) -> tensor<8xf16> {
    %c = stablehlo.add %a, %b : tensor<8xf16>
    func.return %c : tensor<8xf16>
  }
}
"#,
    )
    .expect("parse f16");
    let f16_loop = try_lower_to_loop_ir(&f16_mod, &cfg).expect("lower f16");
    let cuda_f16 = emit_cuda_from_loop_ir(&f16_loop, &cfg).expect("cuda f16");
    let msl_f16 = emit_msl_from_loop_ir(&f16_loop).expect("msl f16");
    let ocl_f16 = emit_opencl_from_loop_ir(&f16_loop).expect("ocl f16");
    assert!(cuda_f16.contains("#include <stdint.h>"));
    assert!(cuda_f16.contains("#include <string.h>"));
    assert!(msl_f16.contains("device const half* a [[buffer(0)]]"));
    assert!(!msl_f16.contains("cf_f16_to_f32"));
    assert!(ocl_f16.contains("cf_f16_to_f32"));

    let bf16_mod = parse_mlir(
        r#"
module @bf16_mod {
  func.func @bf16_add(%a: tensor<8xbf16>, %b: tensor<8xbf16>) -> tensor<8xbf16> {
    %c = stablehlo.add %a, %b : tensor<8xbf16>
    func.return %c : tensor<8xbf16>
  }
}
"#,
    )
    .expect("parse bf16");
    let bf16_loop = try_lower_to_loop_ir(&bf16_mod, &cfg).expect("lower bf16");
    let hip_bf16 = emit_hip_from_loop_ir(&bf16_loop, &cfg).expect("hip bf16");
    let msl_bf16 = emit_msl_from_loop_ir(&bf16_loop).expect("msl bf16");
    assert!(hip_bf16.contains("#include <string.h>"));
    assert!(msl_bf16.contains("cf_bf16_to_f32"));

    let i32_mod = parse_mlir(
        r#"
module @i32_mod {
  func.func @int_add(%a: tensor<8xi32>, %b: tensor<8xi32>) -> tensor<8xi32> {
    %c = stablehlo.add %a, %b : tensor<8xi32>
    func.return %c : tensor<8xi32>
  }
}
"#,
    )
    .expect("parse i32");
    let i32_loop = try_lower_to_loop_ir(&i32_mod, &cfg).expect("lower i32");
    let cuda_i32 = emit_cuda_from_loop_ir(&i32_loop, &cfg).expect("cuda i32");
    assert!(cuda_i32.contains("#include <stdint.h>"));
    assert!(!cuda_i32.contains("#include <string.h>"));

    // 4. Profiled single-stage: CUDA enables launcher & NVTX; HIP enables ROCTX
    let mut prof_mod = parse_mlir(
        r#"
module @prof_mod {
  func.func @main(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %c = stablehlo.add %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#,
    )
    .expect("parse prof");
    let pass_reg = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(&pass_reg, "instrument-profiling(filter=all)")
        .expect("pipeline");
    pm.run(&mut prof_mod).expect("run prof");
    let prof_loop = try_lower_to_loop_ir(&prof_mod, &cfg).expect("lower prof");
    let cuda_prof = emit_cuda_from_loop_ir(&prof_loop, &cfg).expect("cuda prof");
    let hip_prof = emit_hip_from_loop_ir(&prof_loop, &cfg).expect("hip prof");
    assert!(cuda_prof.contains("#include <nvToolsExt.h>"));
    assert!(cuda_prof.contains("extern \"C\" cudaError_t main_cuda_launch("));
    assert!(cuda_prof.contains("nvtxRangePushA(\"main:stablehlo.add\");"));
    assert!(hip_prof.contains("#include <roctx.h>"));
    assert!(hip_prof.contains("extern \"C\" hipError_t main_hip_launch("));
    assert!(hip_prof.contains("roctxRangePushA(\"main:stablehlo.add\");"));
}

#[test]
fn test_cost_model_and_viz_multiblock_nested_regions_cycles_and_escaping() {
    use castforge::codegen::analyze_module_cost;
    use castforge::ir::{build_graph_json, render_dot, render_mermaid};

    // 1. Nested-region `stablehlo.while` coverage in profiler, Mermaid, DOT, and GraphJson
    let while_mlir = concat!(
        "module @while_cov {\n",
        "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %w = stablehlo.while %x : (tensor<4xf32>) -> tensor<4xf32> {\n",
        "    ^bb0(%arg0: tensor<4xf32>):\n",
        "      %lim = stablehlo.constant dense<10.0> : tensor<4xf32>\n",
        "      %cond = stablehlo.compare %arg0, %lim, LT\n",
        "        : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>\n",
        "      stablehlo.return %cond : tensor<4xi1>\n",
        "    } {\n",
        "    ^bb0(%arg1: tensor<4xf32>):\n",
        "      %one = stablehlo.constant dense<1.0> : tensor<4xf32>\n",
        "      %next = stablehlo.add %arg1, %one : tensor<4xf32>\n",
        "      stablehlo.return %next : tensor<4xf32>\n",
        "    }\n",
        "    func.return %w : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let while_mod = parse_mlir(while_mlir).expect("parse while module");
    let while_cost = analyze_module_cost(&while_mod);
    assert!(
        while_cost
            .ops
            .iter()
            .any(|o| o.op_name == "stablehlo.compare"),
        "missing inner compare in cost report: {:?}",
        while_cost.ops
    );
    assert!(
        while_cost.ops.iter().any(|o| o.op_name == "stablehlo.add"),
        "missing inner add in cost report: {:?}",
        while_cost.ops
    );
    assert_eq!(while_cost.total_flops, 8);

    let while_json = build_graph_json(&while_mod);
    let while_mmd = render_mermaid(&while_mod);
    let while_dot = render_dot(&while_mod);
    assert!(
        while_json
            .nodes
            .iter()
            .any(|n| n.op_name == "stablehlo.add")
    );
    assert!(while_mmd.contains("%next = stablehlo.add"));
    assert!(while_mmd.contains("%cond = stablehlo.compare"));
    assert!(while_dot.contains("%next = stablehlo.add"));
    assert!(while_dot.contains("%cond = stablehlo.compare"));

    // 2. Multi-block (^bb1 / ^bb2) coverage in profiler, Mermaid, DOT, and GraphJson
    let mb_mlir = concat!(
        "module @multi_block {\n",
        "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    \"cf.br\"(%x) : (tensor<4xf32>) -> ()\n",
        "  ^bb1(%a: tensor<4xf32>):\n",
        "    %b = stablehlo.multiply %a, %a : tensor<4xf32>\n",
        "    \"cf.br\"(%b) : (tensor<4xf32>) -> ()\n",
        "  ^bb2(%c: tensor<4xf32>):\n",
        "    %d = stablehlo.add %c, %c : tensor<4xf32>\n",
        "    func.return %d : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let mb_mod = parse_mlir(mb_mlir).expect("parse multi-block module");
    let mb_cost = analyze_module_cost(&mb_mod);
    assert!(
        mb_cost
            .ops
            .iter()
            .any(|o| o.op_name == "stablehlo.multiply")
    );
    assert!(mb_cost.ops.iter().any(|o| o.op_name == "stablehlo.add"));
    assert_eq!(mb_cost.total_flops, 8);

    let mb_json = build_graph_json(&mb_mod);
    let mb_mmd = render_mermaid(&mb_mod);
    let mb_dot = render_dot(&mb_mod);
    assert!(mb_json.nodes.iter().any(|n| n.op_name == "stablehlo.add"));
    assert!(mb_mmd.contains("^bb1"));
    assert!(mb_mmd.contains("^bb2"));
    assert!(mb_mmd.contains("%b = stablehlo.multiply"));
    assert!(mb_mmd.contains("%d = stablehlo.add"));
    assert!(mb_dot.contains("^bb1"));
    assert!(mb_dot.contains("^bb2"));
    assert!(mb_dot.contains("%b = stablehlo.multiply"));
    assert!(mb_dot.contains("%d = stablehlo.add"));

    // 3. Direct & mutual recursive call cycles terminate cleanly without infinite recursion
    let cycle_mlir = concat!(
        "module @call_cycles {\n",
        "  func.func private @ping(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %p = stablehlo.add %x, %x : tensor<4xf32>\n",
        "    %r = func.call @pong(%p) : (tensor<4xf32>) -> tensor<4xf32>\n",
        "    func.return %r : tensor<4xf32>\n",
        "  }\n",
        "  func.func private @pong(%y: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %q = stablehlo.multiply %y, %y : tensor<4xf32>\n",
        "    %r = func.call @ping(%q) : (tensor<4xf32>) -> tensor<4xf32>\n",
        "    func.return %r : tensor<4xf32>\n",
        "  }\n",
        "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %res = func.call @ping(%x) : (tensor<4xf32>) -> tensor<4xf32>\n",
        "    func.return %res : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let cycle_mod = parse_mlir(cycle_mlir).expect("parse cycle module");
    let cycle_cost = analyze_module_cost(&cycle_mod);
    // ping (4) + pong (4) + cycle back-edge (0) = 8 FLOPs
    assert_eq!(cycle_cost.total_flops, 8);
    assert!(
        cycle_cost
            .ops
            .iter()
            .any(|o| o.op_name == "func.call(@ping)")
    );

    // 4. All-private functions fallback
    let priv_mlir = concat!(
        "module @all_private {\n",
        "  func.func private @helper(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %y = stablehlo.add %x, %x : tensor<4xf32>\n",
        "    func.return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let priv_mod = parse_mlir(priv_mlir).expect("parse all-private module");
    let priv_cost = analyze_module_cost(&priv_mod);
    assert_eq!(priv_cost.total_flops, 4);

    // 5. sanitize_graph_id collision disambiguation + Mermaid `|` escaping
    let mut col_mod = parse_mlir(concat!(
        "module @collisions {\n",
        "  func.func @a(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    %y = stablehlo.add %x, %x : tensor<2xf32>\n",
        "    func.return %y : tensor<2xf32>\n",
        "  }\n",
        "  func.func @b(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    %y = stablehlo.multiply %x, %x : tensor<2xf32>\n",
        "    func.return %y : tensor<2xf32>\n",
        "  }\n",
        "}\n",
    ))
    .expect("parse collision module");
    let fns = col_mod.functions();
    col_mod.ops[fns[0]].attributes.insert(
        "sym_name".to_string(),
        castforge::ir::Attribute::String("foo-bar".to_string()),
    );
    col_mod.ops[fns[1]].attributes.insert(
        "sym_name".to_string(),
        castforge::ir::Attribute::String("foo_bar|pipe".to_string()),
    );
    // Also test exact collision after sanitization: "foo-bar" vs "foo_bar"
    let mmd_pipe = render_mermaid(&col_mod);
    assert!(mmd_pipe.contains("foo_bar#124;pipe"), "got:\n{mmd_pipe}");

    col_mod.ops[fns[1]].attributes.insert(
        "sym_name".to_string(),
        castforge::ir::Attribute::String("foo_bar".to_string()),
    );
    let mmd_col = render_mermaid(&col_mod);
    assert!(mmd_col.contains("subgraph fn_foo_bar["), "got:\n{mmd_col}");
    assert!(
        mmd_col.contains("subgraph fn_foo_bar_2["),
        "got:\n{mmd_col}"
    );
    let dot_col = render_dot(&col_mod);
    assert!(
        dot_col.contains("subgraph cluster_foo_bar {"),
        "got:\n{dot_col}"
    );
    assert!(
        dot_col.contains("subgraph cluster_foo_bar_2 {"),
        "got:\n{dot_col}"
    );
}

#[test]
fn test_cost_model_diamond_call_graph_memoizes_flops() {
    use castforge::codegen::analyze_module_cost;
    use std::fmt::Write;

    let mut mlir = String::from(
        "module @diamond {\n\
         \x20 func.func private @f0(%x: tensor<4xf32>) -> tensor<4xf32> {\n\
         \x20   %y = stablehlo.add %x, %x : tensor<4xf32>\n\
         \x20   func.return %y : tensor<4xf32>\n\
         \x20 }\n",
    );
    for i in 1..=25usize {
        let prev = i - 1;
        let vis = if i == 25 { "" } else { "private " };
        let _ = writeln!(
            mlir,
            "  func.func {vis}@f{i}(%x: tensor<4xf32>) -> tensor<4xf32> {{\n\
             \x20   %a = func.call @f{prev}(%x) : (tensor<4xf32>) -> tensor<4xf32>\n\
             \x20   %b = func.call @f{prev}(%a) : (tensor<4xf32>) -> tensor<4xf32>\n\
             \x20   func.return %b : tensor<4xf32>\n\
             \x20 }}"
        );
    }
    mlir.push_str("}\n");

    let module = parse_mlir(&mlir).expect("parse diamond module");
    let report = analyze_module_cost(&module);
    // 25 levels, each calling previous twice; @f0 performs 4 FLOPs (tensor<4xf32> add).
    assert_eq!(report.total_flops, (1u64 << 25) * 4);
}

#[test]
fn test_rust_simd_gemm_contiguous_mkn_arena_and_tail_parity() {
    use castforge::codegen::{
        CodegenTarget, SimdIsa, TargetConfig, generate_code_with_config, jit_execute_and_benchmark,
    };

    // Multi-op graph with arena-resident LHS/RHS/output and non-multiple-of-8/4 N=13 tail.
    let mlir_src = r#"
module @arena_tail_gemm {
  func.func @forward(
    %a: tensor<4x6xf32>,
    %b: tensor<6x13xf32>,
    %bias: tensor<4x13xf32>
  ) -> tensor<4x13xf32> {
    %a1 = stablehlo.add %a, %a : tensor<4x6xf32>
    %b1 = stablehlo.add %b, %b : tensor<6x13xf32>
    %mm = stablehlo.dot_general %a1, %b1, contracting_dims = [1] x [0]
      : (tensor<4x6xf32>, tensor<6x13xf32>) -> tensor<4x13xf32>
    %out = stablehlo.add %mm, %bias : tensor<4x13xf32>
    func.return %out : tensor<4x13xf32>
  }
}
"#;
    let module = parse_mlir(mlir_src).expect("parse arena_tail_gemm");

    for (isa, helper, tail_range) in [
        (SimdIsa::Avx2, "castforge_avx2_fmadd_sv8(", "for n in 8..13"),
        (
            SimdIsa::Neon,
            "castforge_neon_fmadd_sv4(",
            "for n in 12..13",
        ),
    ] {
        let cfg = TargetConfig::default().with_simd_isa(isa);
        let rust_code =
            generate_code_with_config(&module, CodegenTarget::Rust, &cfg).expect("rust codegen");
        assert!(
            rust_code.contains(helper),
            "expected {helper} in generated Rust for {isa:?}"
        );
        assert!(
            rust_code.contains(tail_range),
            "expected scalar tail loop `{tail_range}` for {isa:?}"
        );
        assert!(
            rust_code.contains("arena.as_mut_ptr()"),
            "expected arena raw pointer derivation for arena-resident operands"
        );
        assert!(
            !rust_code.contains("let a_v =") && !rust_code.contains("let mut b_v ="),
            "regression: found stack-gather a_v/b_v arrays in generated Rust for {isa:?}"
        );

        let jit = jit_execute_and_benchmark(&module, CodegenTarget::Rust, &cfg, 2, 5)
            .expect("jit rust arena tail gemm");
        assert!(
            jit.numerics_verified,
            "{isa:?} arena/tail max_abs_diff={}",
            jit.max_abs_diff
        );
    }
}

#[test]
fn test_gpu_stage_param_filtering_and_linear_host_cleanup() {
    use castforge::codegen::{
        emit_cuda_from_loop_ir, emit_hip_from_loop_ir, emit_msl_from_loop_ir,
        emit_opencl_from_loop_ir, try_lower_to_loop_ir,
    };
    use castforge::passes::{PassManager, PassRegistry};
    use std::fmt::Write as _;

    // Build a 34-stage chain (W = 33 workspaces >= 32) so unfiltered MSL would exceed 31 buffers.
    let num_workspaces = 33usize;
    let mut mlir = String::from(
        "module @deep_chain {\n  func.func @forward(%x: tensor<8xf32>) -> tensor<8xf32> {\n",
    );
    let mut prev = String::from("%x");
    for i in 0..=num_workspaces {
        let op = if i % 2 == 0 {
            "stablehlo.tanh"
        } else {
            "stablehlo.exponential"
        };
        let next = format!("%t{i}");
        writeln!(mlir, "    {next} = {op} {prev} : tensor<8xf32>").expect("write op");
        prev = next;
    }
    writeln!(mlir, "    func.return {prev} : tensor<8xf32>\n  }}\n}}").expect("write return");

    let cfg = TargetConfig::default();
    let module = parse_mlir(&mlir).expect("parse deep_chain");
    let loop_mod = try_lower_to_loop_ir(&module, &cfg).expect("lower deep_chain");

    let cuda = emit_cuda_from_loop_ir(&loop_mod, &cfg).expect("emit cuda");
    let hip = emit_hip_from_loop_ir(&loop_mod, &cfg).expect("emit hip");
    let msl = emit_msl_from_loop_ir(&loop_mod).expect("emit msl");
    let ocl = emit_opencl_from_loop_ir(&loop_mod).expect("emit opencl");

    // 1. All f32 workspaces pool into a single cf_arena allocation with linear cf_cleanup label.
    assert_eq!(cuda.matches("cudaFree(").count(), 1);
    assert_eq!(hip.matches("(void)hipFree(").count(), 1);
    assert!(cuda.contains("goto cf_cleanup;") && cuda.contains("cf_cleanup:\n"));
    assert!(hip.contains("goto cf_cleanup;") && hip.contains("cf_cleanup:\n"));

    // 2. Every CUDA/HIP/OpenCL stage signature only binds its live buffers (<= 2 per stage).
    for (label, src, prefix) in [
        ("cuda", &cuda, "extern \"C\" __global__ void forward_"),
        ("hip", &hip, "extern \"C\" __global__ void forward_"),
        ("opencl", &ocl, "__kernel void forward_"),
    ] {
        let mut stage_count = 0usize;
        for line in src.lines() {
            if line.starts_with(prefix) {
                stage_count += 1;
                let open = line.find('(').expect("sig open paren");
                let close = line.rfind(')').expect("sig close paren");
                let params: Vec<&str> = line[open + 1..close]
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                assert!(
                    (1..=2).contains(&params.len()),
                    "{label} stage signature should only bind 1-2 live buffers: {line}"
                );
            }
        }
        assert_eq!(stage_count, num_workspaces + 1);
    }

    // 3. CUDA and HIP stage launch calls pass only the live buffer pointers (<= 2 per stage).
    let mut cuda_launches = 0usize;
    for line in cuda.lines() {
        if let Some(pos) = line.find(">>>(") {
            cuda_launches += 1;
            let rest = &line[pos + 4..];
            let end = rest.find(");").expect("launch close");
            let args: Vec<&str> = rest[..end]
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            assert!(
                (1..=2).contains(&args.len()),
                "cuda launch should only pass 1-2 buffers: {line}"
            );
        }
    }
    assert_eq!(cuda_launches, num_workspaces + 1);

    let mut hip_launches = 0usize;
    for line in hip.lines() {
        if let Some(pos) = line.find("hipLaunchKernelGGL(") {
            hip_launches += 1;
            let rest = &line[pos + "hipLaunchKernelGGL(".len()..];
            let end = rest.find(");").expect("hip launch close");
            let parts: Vec<&str> = rest[..end].split(',').map(str::trim).collect();
            // fn_name, dim3(grid), dim3(threads), 0, 0, arg0[, arg1] => 6-7 parts
            assert!(
                (6..=7).contains(&parts.len()),
                "hip launch should only pass 1-2 kernel args: {line}"
            );
        }
    }
    assert_eq!(hip_launches, num_workspaces + 1);

    // 4. MSL resets [[buffer(0)]] per stage and keeps every [[buffer(idx)]] < 31.
    let mut msl_stages = 0usize;
    for line in msl.lines() {
        if line.starts_with("kernel void forward_") {
            msl_stages += 1;
            assert!(
                line.contains("[[buffer(0)]]"),
                "msl stage must reset buffer index to 0: {line}"
            );
            let mut cursor = line;
            while let Some(idx_pos) = cursor.find("[[buffer(") {
                let after = &cursor[idx_pos + "[[buffer(".len()..];
                let end = after.find(")]]").expect("buffer attr close");
                let buf_idx: usize = after[..end].parse().expect("parse buffer index");
                assert!(
                    buf_idx < 31,
                    "msl buffer index {buf_idx} exceeded Metal 31-buffer limit: {line}"
                );
                cursor = &after[end..];
            }
        }
    }
    assert_eq!(msl_stages, num_workspaces + 1);

    // 5. Profiled multi-stage launcher keeps NVTX/ROCTX push/pop balanced before cf_cleanup:.
    let mut prof_mod = module;
    let pass_reg = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(&pass_reg, "instrument-profiling(filter=all)")
        .expect("profiling pipeline");
    pm.run(&mut prof_mod).expect("run profiling");
    let prof_loop = try_lower_to_loop_ir(&prof_mod, &cfg).expect("lower profiled");
    let cuda_prof = emit_cuda_from_loop_ir(&prof_loop, &cfg).expect("cuda profiled");
    let hip_prof = emit_hip_from_loop_ir(&prof_loop, &cfg).expect("hip profiled");

    for (label, src, malloc_fn, push_fn, pop_fn) in [
        (
            "cuda",
            &cuda_prof,
            "cudaMalloc",
            "nvtxRangePushA",
            "nvtxRangePop",
        ),
        (
            "hip",
            &hip_prof,
            "hipMalloc",
            "roctxRangePushA",
            "roctxRangePop",
        ),
    ] {
        let create_start = src
            .find(&format!("forward_{label}_create("))
            .expect("create start");
        let run_start = src
            .find(&format!("forward_{label}_run("))
            .expect("run start");
        let launch_start = src
            .find(&format!("forward_{label}_launch("))
            .expect("launch start");
        let create_body = &src[create_start..run_start];
        let run_body = &src[run_start..launch_start];
        let last_malloc = create_body.rfind(malloc_fn).expect("last malloc");
        let cleanup_pos = create_body.find("cf_cleanup:").expect("cf_cleanup label");
        assert!(
            last_malloc < cleanup_pos,
            "{label} allocations must precede cf_cleanup in _create"
        );
        let push_pos = run_body.find(push_fn).expect("push pos");
        let pop_pos = run_body.find(pop_fn).expect("pop pos");
        assert!(
            push_pos < pop_pos && !run_body.contains(malloc_fn),
            "{label} profiling push/pop must wrap _run without allocations"
        );
    }
}

#[test]
fn test_gpu_host_const_upload_and_single_arena_llama_8l() {
    use castforge::codegen::{emit_cuda_module_with_config, emit_hip_module_with_config};
    use castforge::ir::import_hf_config_json_with_options;

    let llama_8l_cfg = r#"{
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
    let module =
        import_hf_config_json_with_options(llama_8l_cfg, None, true).expect("import 8L LLaMA");
    let cfg = TargetConfig::default();

    let cuda = emit_cuda_module_with_config(&module, &cfg).expect("emit cuda 8L LLaMA");
    let cuda_mallocs = cuda.matches("cudaMalloc(").count();
    let cuda_frees = cuda.matches("cudaFree(").count();
    assert!(
        cuda_mallocs <= 2,
        "expected <= 2 cudaMalloc calls on 8L LLaMA, got {cuda_mallocs}"
    );
    assert!(
        cuda_frees <= 2,
        "expected <= 2 cudaFree calls on 8L LLaMA, got {cuda_frees}"
    );
    assert!(
        !cuda.contains("const float _cf_data[1024]"),
        "CUDA kernels must not contain 1024-element local constant arrays"
    );
    assert!(
        !cuda.contains("const float _cf_data["),
        "CUDA kernels must not contain per-thread local constant arrays"
    );
    assert!(
        cuda.contains("cudaMemcpy(") && cuda.contains("cudaMemcpyHostToDevice"),
        "CUDA host launcher must upload dense constants via cudaMemcpy"
    );
    assert!(
        cuda.contains("float* __restrict__ cf_arena")
            && cuda.contains("const unsigned char* __restrict__ cf_consts"),
        "CUDA stage kernels must accept cf_arena and cf_consts"
    );
    assert!(
        cuda.contains("extern \"C\" cudaError_t forward_cuda_launch("),
        "CUDA stateless host launcher ABI must return cudaError_t"
    );

    let hip = emit_hip_module_with_config(&module, &cfg).expect("emit hip 8L LLaMA");
    let hip_mallocs = hip.matches("hipMalloc(").count();
    let hip_frees = hip.matches("hipFree(").count();
    assert!(
        hip_mallocs <= 2,
        "expected <= 2 hipMalloc calls on 8L LLaMA, got {hip_mallocs}"
    );
    assert!(
        hip_frees <= 2,
        "expected <= 2 hipFree calls on 8L LLaMA, got {hip_frees}"
    );
    assert!(
        !hip.contains("const float _cf_data[1024]") && !hip.contains("const float _cf_data["),
        "HIP kernels must not contain per-thread local constant arrays"
    );
    assert!(
        hip.contains("hipMemcpy(") && hip.contains("hipMemcpyHostToDevice"),
        "HIP host launcher must upload dense constants via hipMemcpy"
    );
    assert!(
        hip.contains("extern \"C\" hipError_t forward_hip_launch("),
        "HIP stateless host launcher ABI must return hipError_t"
    );
}

#[test]
fn test_gpu_const_fill_splat_mixed_dtype_and_msl_opencl_gid_guard() {
    use castforge::codegen::{
        emit_cuda_module_with_config, emit_hip_module_with_config, emit_msl_module_with_config,
        emit_opencl_module_with_config,
    };

    let mlir = r#"
module @const_fill_gpu_guards {
  func.func @forward(%x: tensor<8xf32>, %idx_in: tensor<8xi32>) -> tensor<8xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<8xf32>
    %s = stablehlo.constant dense<2.5> : tensor<8xf32>
    %d = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
    %i_one = stablehlo.constant dense<1> : tensor<8xi32>
    %i_sum = stablehlo.add %idx_in, %i_one : tensor<8xi32>
    %i_f32 = stablehlo.convert %i_sum : (tensor<8xi32>) -> tensor<8xf32>
    %t1 = stablehlo.add %x, %z : tensor<8xf32>
    %t2 = stablehlo.add %t1, %s : tensor<8xf32>
    %t3 = stablehlo.add %t2, %d : tensor<8xf32>
    %out = stablehlo.add %t3, %i_f32 : tensor<8xf32>
    func.return %out : tensor<8xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse const_fill_gpu_guards");
    let cfg = TargetConfig::default();

    let cuda = emit_cuda_module_with_config(&module, &cfg).expect("cuda mixed");
    // 3 device allocs: cf_arena (f32 intermediates), cf_consts (packed constants), i_sum (i32)
    assert_eq!(cuda.matches("cudaMalloc(").count(), 3, "cuda:\n{cuda}");
    assert_eq!(cuda.matches("cudaFree(").count(), 3, "cuda:\n{cuda}");
    assert!(cuda.contains("cudaMemset(cf_consts +"), "cuda:\n{cuda}");
    assert!(cuda.contains("cudaMemcpy(cf_consts +"), "cuda:\n{cuda}");
    assert!(cuda.contains("int32_t* i_sum = nullptr;"), "cuda:\n{cuda}");
    assert!(
        !cuda.contains("const float _cf_data["),
        "no in-kernel const array in cuda:\n{cuda}"
    );

    let hip = emit_hip_module_with_config(&module, &cfg).expect("hip mixed");
    assert_eq!(hip.matches("hipMalloc(").count(), 3, "hip:\n{hip}");
    assert_eq!(hip.matches("hipFree(").count(), 3, "hip:\n{hip}");
    assert!(hip.contains("hipMemset(cf_consts +"), "hip:\n{hip}");
    assert!(hip.contains("hipMemcpy(cf_consts +"), "hip:\n{hip}");

    let msl = emit_msl_module_with_config(&module, &cfg).expect("msl mixed");
    assert!(
        msl.contains("if (gid < 8u)"),
        "MSL ConstFill must guard writes by gid:\n{msl}"
    );
    assert!(
        !msl.contains("for (int _ci = 0;"),
        "MSL must not emit unguarded per-thread _ci loops:\n{msl}"
    );
    assert!(
        msl.contains("cf_arena:") && msl.contains("i_sum:8xi32"),
        "MSL dispatch schedule must list cf_arena and non-arena buffers:\n{msl}"
    );

    let ocl = emit_opencl_module_with_config(&module, &cfg).expect("opencl mixed");
    assert!(
        ocl.contains("for (int _ci = gid; _ci < 8; _ci += (int)get_global_size(0))"),
        "OpenCL ConstFill must stride writes by gid:\n{ocl}"
    );
    assert!(
        !ocl.contains("for (int _ci = 0;"),
        "OpenCL must not emit unguarded per-thread _ci loops:\n{ocl}"
    );
    assert!(
        ocl.contains("cf_arena:") && ocl.contains("i_sum:8xi32"),
        "OpenCL dispatch schedule must list cf_arena and non-arena buffers:\n{ocl}"
    );
}

#[test]
fn test_viz_label_and_category_color_parity_across_renderers() {
    use castforge::ir::{VizFormat, build_graph_json, render_dot, render_mermaid, render_module};

    let mlir = concat!(
        "module @viz_parity {\n",
        "  func.func private @sub(%a: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    func.return %a : tensor<4xf32>\n",
        "  }\n",
        "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %c = stablehlo.constant dense<1.0> : tensor<4xf32>\n",
        "    %s = stablehlo.reshape %c : (tensor<4xf32>) -> tensor<2x2xf32>\n",
        "    %m = stablehlo.custom_call %x, %c {call_target_name = \"castforge.merge\"} ",
        ": (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>\n",
        "    %p, %q = stablehlo.custom_call %m {call_target_name = \"castforge.split\"} ",
        ": (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xi32>)\n",
        "    %k = stablehlo.composite %p {name = \"castforge.rmsnorm\"} ",
        ": (tensor<4xf32>) -> tensor<4xf32>\n",
        "    %r = func.call @sub(%k) : (tensor<4xf32>) -> tensor<4xf32>\n",
        "    func.return %r : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );

    let module = parse_mlir(mlir).expect("parse viz_parity");
    let graph = build_graph_json(&module);
    let mmd = render_mermaid(&module);
    let dot = render_dot(&module);
    let html = render_module(&module, VizFormat::Html);

    for expected_label in [
        "%m = stablehlo.custom_call (castforge.merge)",
        "%p, %q = stablehlo.custom_call (castforge.split)",
        "%k = stablehlo.composite (castforge.rmsnorm)",
        "%r = func.call (@sub)",
    ] {
        assert!(
            graph.nodes.iter().any(|n| n.label == expected_label),
            "GraphJson missing label `{expected_label}`"
        );
        assert!(
            mmd.contains(expected_label),
            "Mermaid missing label `{expected_label}`"
        );
        assert!(
            dot.contains(expected_label),
            "DOT missing label `{expected_label}`"
        );
    }

    // Category color parity: constant = amber, shape = purple across Mermaid, DOT, HTML
    assert!(mmd.contains("classDef constant fill:#fef3c7,stroke:#d97706"));
    assert!(mmd.contains("classDef shape fill:#f3e8ff,stroke:#9333ea"));
    assert!(dot.contains("fillcolor=\"#fef3c7\""));
    assert!(dot.contains("fillcolor=\"#f3e8ff\""));
    assert!(html.contains(concat!(
        ".cat-constant { border-color: var(--cat-constant-border); ",
        "background: var(--cat-constant-bg); }",
    )));
    assert!(html.contains(concat!(
        ".cat-shape { border-color: var(--cat-shape-border); ",
        "background: var(--cat-shape-bg); }",
    )));
    assert!(html.contains("--cat-constant-border: #f59e0b;"));
    assert!(html.contains("--cat-constant-bg: #382509;"));
    assert!(html.contains("--cat-constant-bg: #fef3c7;"));
    assert!(html.contains("--cat-shape-border: #a855f7;"));
    assert!(html.contains("--cat-shape-bg: #2a1442;"));
    assert!(html.contains("--cat-shape-bg: #f3e8ff;"));
}

#[test]
fn test_per_op_profiling_codegen_jit_and_eval_profiler() {
    use castforge::codegen::{
        CodegenTarget, OpProfiler, TargetConfig, evaluate_module_profiled, format_op_profile_table,
        generate_code_with_config, generate_synthetic_inputs, jit_execute_and_benchmark,
        serialize_chrome_trace_json, trace_spans_from_records,
    };

    let mlir = concat!(
        "module @prof_test {\n",
        "  func.func @forward(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {\n",
        "    %mm = stablehlo.dot_general %a, %b\n",
        "      : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>\n",
        "    %out = stablehlo.add %mm, %a : tensor<4x4xf32>\n",
        "    func.return %out : tensor<4x4xf32>\n",
        "  }\n",
        "}\n",
    );
    let module = parse_mlir(mlir).expect("parse prof_test");

    // Uninstrumented default emits zero profiler helpers
    let plain_rust =
        generate_code_with_config(&module, CodegenTarget::Rust, &TargetConfig::default())
            .expect("plain rust");
    let plain_c = generate_code_with_config(&module, CodegenTarget::C, &TargetConfig::default())
        .expect("plain c");
    assert!(!plain_rust.contains("castforge_prof_record"));
    assert!(!plain_c.contains("castforge_prof_record"));

    // Instrumented Rust & C99 JIT profiling
    let prof_cfg = TargetConfig::default().with_profile_ops(true);
    let prof_c =
        generate_code_with_config(&module, CodegenTarget::C, &prof_cfg).expect("profiled c");
    let posix_pos = prof_c
        .find("#define _POSIX_C_SOURCE")
        .expect("_POSIX_C_SOURCE defined in profiled C");
    let first_include_pos = prof_c
        .find("#include <")
        .expect("at least one #include in profiled C");
    assert!(
        posix_pos < first_include_pos,
        "_POSIX_C_SOURCE must appear before first #include <...>"
    );
    let pid = std::process::id();
    let c_path = std::env::temp_dir().join(format!("castforge_prof_posix_order_{pid}.c"));
    let obj_path = std::env::temp_dir().join(format!("castforge_prof_posix_order_{pid}.o"));
    std::fs::write(&c_path, &prof_c).expect("write profiled C");
    let cc_out = std::process::Command::new("cc")
        .args([
            "-std=c99",
            "-Wall",
            "-Werror",
            "-c",
            c_path.to_str().expect("c path"),
            "-o",
            obj_path.to_str().expect("obj path"),
        ])
        .output();
    let _ = std::fs::remove_file(&c_path);
    let _ = std::fs::remove_file(&obj_path);
    if let Ok(out) = cc_out {
        assert!(
            out.status.success(),
            "profiled C failed strict -std=c99 -Wall -Werror -c: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    for target in [CodegenTarget::Rust, CodegenTarget::C] {
        let jit = jit_execute_and_benchmark(&module, target, &prof_cfg, 1, 4)
            .expect("profiled jit benchmark");
        assert!(jit.numerics_verified);
        let recs = jit.op_profiles.as_deref().expect("op_profiles populated");
        assert_eq!(recs.len(), 2);
        assert!(recs.iter().all(|r| r.calls == 4));
        let table = format_op_profile_table(recs, Some(jit.avg_latency_ns));
        assert!(table.contains("stablehlo.dot_general"));
        assert!(table.contains("stablehlo.add"));
        let spans = trace_spans_from_records(recs, target.as_str());
        let trace_json = serialize_chrome_trace_json(&spans, target.as_str()).expect("trace json");
        assert!(trace_json.contains("\"traceEvents\""));
    }

    // Interpreter OpProfiler
    let inputs = generate_synthetic_inputs(&module, None).expect("synth inputs");
    let mut profiler = OpProfiler::new();
    let outs = evaluate_module_profiled(&module, &inputs, &mut profiler).expect("profiled eval");
    assert_eq!(outs.len(), 1);
    let eval_recs = profiler.build_records();
    assert_eq!(eval_recs.len(), 2);
    assert!(eval_recs.iter().all(|r| r.calls == 1));
    assert_eq!(profiler.trace_spans().len(), 2);
}

#[test]
fn test_backends_surface_typed_ggml_and_external_io_errors() {
    use castforge::codegen::{emit_c_module, emit_rust_module, emit_wgsl_module, evaluate_module};
    use castforge::ir::{
        DType, Dim, GgmlBlockStorage, GgmlType, TensorBacking, TensorEntry, TensorType,
    };

    let dir =
        std::env::temp_dir().join(format!("castforge_backend_res_errs_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let missing_path = dir.join("missing_backend.bin");
    let trunc_path = dir.join("trunc_backend.bin");
    std::fs::write(&trunc_path, [1u8, 2u8]).expect("write truncated file");

    let f32_mlir = r#"
module @err_f32 {
  func.func @forward(%x: tensor<256xf32>) -> tensor<256xf32> {
    %w = stablehlo.constant dense_resource<w> : tensor<256xf32>
    %y = stablehlo.add %x, %w : tensor<256xf32>
    func.return %y : tensor<256xf32>
  }
}
"#;
    let f32_ty = TensorType::new(vec![Dim::Static(256)], DType::F32);
    let f32_inputs = vec![vec![1.0f32; 256]];

    // 1. Valid IQ4_XS/TQ1_0 succeed; truncated payloads surface decode_ggml_blocks diagnostics.
    for (ggml_type, ty_name, bytes) in [
        (GgmlType::IQ4_XS, "IQ4_XS", 136usize),
        (GgmlType::TQ1_0, "TQ1_0", 54usize),
    ] {
        let mut m_ok = parse_mlir(f32_mlir).expect("parse f32_mlir");
        m_ok.tensor_store.insert(TensorEntry {
            name: "w".to_string(),
            ty: f32_ty.clone(),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type,
                storage: GgmlBlockStorage::InMemory(vec![0u8; bytes]),
            },
        });
        evaluate_module(&m_ok, &f32_inputs).expect("eval must succeed on valid IQ/TQ");
        emit_c_module(&m_ok).expect("C codegen must succeed on valid IQ/TQ");
        emit_rust_module(&m_ok).expect("Rust codegen must succeed on valid IQ/TQ");
        emit_wgsl_module(&m_ok).expect("WGSL codegen must succeed on valid IQ/TQ");

        let mut m = parse_mlir(f32_mlir).expect("parse f32_mlir");
        m.tensor_store.insert(TensorEntry {
            name: "w".to_string(),
            ty: f32_ty.clone(),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type,
                storage: GgmlBlockStorage::InMemory(vec![0u8; bytes - 1]),
            },
        });
        let errs = [
            evaluate_module(&m, &f32_inputs)
                .expect_err("eval must fail on truncated IQ/TQ")
                .to_string(),
            emit_c_module(&m)
                .expect_err("C codegen must fail on truncated IQ/TQ")
                .to_string(),
            emit_rust_module(&m)
                .expect_err("Rust codegen must fail on truncated IQ/TQ")
                .to_string(),
            emit_wgsl_module(&m)
                .expect_err("WGSL codegen must fail on truncated IQ/TQ")
                .to_string(),
        ];
        for msg in errs {
            assert!(msg.contains(ty_name), "missing {ty_name} in: {msg}");
            assert!(
                !msg.contains("Unresolved external weight resource"),
                "misleading error surfaced: {msg}"
            );
        }
    }

    // 2. Missing and truncated external f32 weight files surface path and OS I/O error.
    for path in [&missing_path, &trunc_path] {
        let mut m = parse_mlir(f32_mlir).expect("parse f32_mlir");
        m.tensor_store.insert(TensorEntry {
            name: "w".to_string(),
            ty: f32_ty.clone(),
            backing: TensorBacking::ExternalFile {
                path: path.clone(),
                offset: 0,
                length: 1024,
            },
        });
        let path_s = path.display().to_string();
        let errs = [
            evaluate_module(&m, &f32_inputs)
                .expect_err("eval must fail on broken file")
                .to_string(),
            emit_c_module(&m)
                .expect_err("C codegen must fail on broken file")
                .to_string(),
            emit_rust_module(&m)
                .expect_err("Rust codegen must fail on broken file")
                .to_string(),
            emit_wgsl_module(&m)
                .expect_err("WGSL codegen must fail on broken file")
                .to_string(),
        ];
        for msg in errs {
            assert!(msg.contains(&path_s), "missing path in: {msg}");
            assert!(
                !msg.contains("Unresolved external weight resource"),
                "misleading error surfaced: {msg}"
            );
        }
    }

    // 3. Broken external quantized i8 weight file surfaces path across all four backends.
    let q_mlir = concat!(
        "module @err_q {\n",
        "  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %wq = stablehlo.constant dense_resource<wq> : ",
        "tensor<4x!quant.uniform<i8:f32, 0.5:0>>\n",
        "    %w = stablehlo.uniform_dequantize %wq : ",
        "(tensor<4x!quant.uniform<i8:f32, 0.5:0>>) -> tensor<4xf32>\n",
        "    %y = stablehlo.add %x, %w : tensor<4xf32>\n",
        "    func.return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let q_inputs = vec![vec![1.0f32; 4]];
    let q_ty = TensorType::new(
        vec![Dim::Static(4)],
        DType::QuantUniform {
            storage_type: Box::new(DType::I8),
            expressed_type: Box::new(DType::F32),
            scale: "0.5".to_string(),
            zero_point: 0,
        },
    );
    let mut q_mod = parse_mlir(q_mlir).expect("parse q_mlir");
    q_mod.tensor_store.insert(TensorEntry {
        name: "wq".to_string(),
        ty: q_ty,
        backing: TensorBacking::ExternalFile {
            path: trunc_path.clone(),
            offset: 0,
            length: 4,
        },
    });
    let trunc_s = trunc_path.display().to_string();
    for msg in [
        evaluate_module(&q_mod, &q_inputs)
            .expect_err("eval must fail on truncated i8 file")
            .to_string(),
        emit_c_module(&q_mod)
            .expect_err("C codegen must fail on truncated i8 file")
            .to_string(),
        emit_rust_module(&q_mod)
            .expect_err("Rust codegen must fail on truncated i8 file")
            .to_string(),
        emit_wgsl_module(&q_mod)
            .expect_err("WGSL codegen must fail on truncated i8 file")
            .to_string(),
    ] {
        assert!(msg.contains(&trunc_s), "missing path in: {msg}");
        assert!(
            !msg.contains("Unresolved external weight resource"),
            "misleading error surfaced: {msg}"
        );
    }

    // 4. Absent key still produces the clear unresolved-resource message.
    let absent_mod = parse_mlir(f32_mlir).expect("parse absent mlir");
    let absent_msg = evaluate_module(&absent_mod, &f32_inputs)
        .expect_err("absent resource must fail")
        .to_string();
    assert!(
        absent_msg.contains("Unresolved external weight resource `w`"),
        "got: {absent_msg}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_target_catalog_consistency_and_centralized_parsers() {
    // 1. Every arch_profile name, alias, and simd_isa in config/targets.toml must pass
    //    TargetConfig::try_for_arch and SimdIsa::try_parse.
    let catalog = castforge::codegen::config::target_catalog();
    assert!(!catalog.arch_profile.is_empty());
    for profile in &catalog.arch_profile {
        let primary = TargetConfig::try_for_arch(&profile.arch)
            .unwrap_or_else(|e| panic!("catalog arch `{}` failed: {e}", profile.arch));
        assert_eq!(primary, TargetConfig::for_arch(&profile.arch));
        for alias in &profile.aliases {
            let resolved = TargetConfig::try_for_arch(alias)
                .unwrap_or_else(|e| panic!("catalog alias `{alias}` failed: {e}"));
            assert_eq!(resolved, TargetConfig::for_arch(alias));
            assert_eq!(
                resolved, primary,
                "alias `{alias}` diverged from `{}`",
                profile.arch
            );
        }
        let isa = SimdIsa::try_parse(&profile.simd_isa)
            .unwrap_or_else(|e| panic!("catalog simd_isa `{}` failed: {e}", profile.simd_isa));
        assert_eq!(SimdIsa::parse(&profile.simd_isa), isa);
    }

    // 2. Every SimdIsa variant round-trips through as_str() -> try_parse() and parse().
    for isa in [
        SimdIsa::Scalar,
        SimdIsa::Avx2,
        SimdIsa::Avx512,
        SimdIsa::Neon,
        SimdIsa::Sve,
        SimdIsa::Rvv,
        SimdIsa::WasmSimd128,
    ] {
        assert_eq!(SimdIsa::try_parse(isa.as_str()).expect("roundtrip"), isa);
        assert_eq!(SimdIsa::parse(isa.as_str()), isa);
    }

    // 3. All unified strict SimdIsa aliases (including the 7 previously FFI-only aliases).
    let simd_cases = [
        ("scalar", SimdIsa::Scalar),
        ("none", SimdIsa::Scalar),
        ("avx2", SimdIsa::Avx2),
        ("fma", SimdIsa::Avx2),
        ("x86-avx2", SimdIsa::Avx2),
        ("x86_64-avx2", SimdIsa::Avx2),
        ("avx512", SimdIsa::Avx512),
        ("avx-512", SimdIsa::Avx512),
        ("avx512f", SimdIsa::Avx512),
        ("x86-avx512", SimdIsa::Avx512),
        ("x86_64-avx512", SimdIsa::Avx512),
        ("neon", SimdIsa::Neon),
        ("asimd", SimdIsa::Neon),
        ("aarch64-neon", SimdIsa::Neon),
        ("arm64", SimdIsa::Neon),
        ("sve", SimdIsa::Sve),
        ("sve2", SimdIsa::Sve),
        ("armv9", SimdIsa::Sve),
        ("aarch64-sve", SimdIsa::Sve),
        ("rvv", SimdIsa::Rvv),
        ("riscv", SimdIsa::Rvv),
        ("riscv-v", SimdIsa::Rvv),
        ("riscv64-rvv", SimdIsa::Rvv),
        ("wasm", SimdIsa::WasmSimd128),
        ("wasm32", SimdIsa::WasmSimd128),
        ("simd128", SimdIsa::WasmSimd128),
        ("wasm-simd128", SimdIsa::WasmSimd128),
        ("wasm_simd128", SimdIsa::WasmSimd128),
        ("wasmsimd128", SimdIsa::WasmSimd128),
        ("wasm32-simd128", SimdIsa::WasmSimd128),
    ];
    for (alias, expected) in simd_cases {
        assert_eq!(SimdIsa::try_parse(alias).expect(alias), expected);
        assert_eq!(SimdIsa::parse(alias), expected);
    }

    // Legacy lenient-only SimdIsa aliases remain accepted by parse() and rejected by try_parse().
    for (legacy, expected) in [
        ("x86_64", SimdIsa::Avx2),
        ("aarch64", SimdIsa::Neon),
        ("riscv64", SimdIsa::Rvv),
    ] {
        assert!(SimdIsa::try_parse(legacy).is_err());
        assert_eq!(SimdIsa::parse(legacy), expected);
    }
    assert_eq!(SimdIsa::parse("unknown-isa"), SimdIsa::Scalar);
    let isa_err = SimdIsa::try_parse("avx22")
        .expect_err("typo should fail")
        .to_string();
    assert!(isa_err.contains("Unknown SIMD ISA `avx22`"));
    assert!(isa_err.contains("Did you mean `avx2`?"));

    // 4. All GemmLoopOrder aliases, lenient fallback, and did-you-mean error hints.
    for (alias, expected) in [
        ("mnk", GemmLoopOrder::Mnk),
        ("ijk", GemmLoopOrder::Mnk),
        ("mkn", GemmLoopOrder::Mkn),
        ("ikj", GemmLoopOrder::Mkn),
        ("broadcast-a", GemmLoopOrder::Mkn),
        ("broadcast_a", GemmLoopOrder::Mkn),
        ("nkm", GemmLoopOrder::Nkm),
        ("jki", GemmLoopOrder::Nkm),
    ] {
        assert_eq!(GemmLoopOrder::try_parse(alias).expect(alias), expected);
        assert_eq!(GemmLoopOrder::parse(alias), expected);
    }
    assert_eq!(GemmLoopOrder::parse("unknown-order"), GemmLoopOrder::Mnk);
    let order_err = GemmLoopOrder::try_parse("mkk")
        .expect_err("typo should fail")
        .to_string();
    assert!(order_err.contains("Unknown loop order `mkk`"));
    assert!(order_err.contains("Did you mean"));

    // 5. All 56 TargetConfig::try_for_arch aliases including scalar/generic/default/host/opencl/
    //    webgpu/wgsl, plus fallback and did-you-mean hints.
    let all_arch_aliases = [
        "scalar",
        "generic",
        "default",
        "host",
        "x86_64-avx512",
        "avx512",
        "avx-512",
        "x86_64-avx2",
        "x86_64",
        "avx2",
        "aarch64-sve",
        "sve",
        "sve2",
        "armv9",
        "aarch64-neon",
        "aarch64",
        "arm64",
        "neon",
        "riscv64-rvv",
        "riscv64",
        "rvv",
        "wasm32-simd128",
        "wasm32",
        "wasm",
        "cuda-sm80",
        "nvidia-ampere",
        "cuda",
        "a100",
        "sm80",
        "nvidia-hopper",
        "hopper",
        "sm90",
        "h100",
        "nvidia-blackwell",
        "blackwell",
        "sm100",
        "b200",
        "rocm-gfx90a",
        "amd-cdna3",
        "hip",
        "rocm",
        "mi250",
        "mi300",
        "mi300x",
        "metal-apple",
        "apple-m-series",
        "metal",
        "msl",
        "m1",
        "m2",
        "m3",
        "m3-max",
        "m4",
        "opencl",
        "webgpu",
        "wgsl",
    ];
    assert_eq!(all_arch_aliases.len(), 56);
    for alias in all_arch_aliases {
        let strict = TargetConfig::try_for_arch(alias).expect(alias);
        assert_eq!(strict, TargetConfig::for_arch(alias));
    }
    assert_eq!(
        TargetConfig::try_for_arch("webgpu").expect("webgpu"),
        TargetConfig::gpu_workgroup(16, 64)
    );
    assert_eq!(
        TargetConfig::try_for_arch("opencl").expect("opencl"),
        TargetConfig::gpu_workgroup(16, 64)
    );
    assert_eq!(
        TargetConfig::try_for_arch("wgsl").expect("wgsl"),
        TargetConfig::gpu_workgroup(16, 64)
    );
    assert_eq!(
        TargetConfig::for_arch("unknown-arch"),
        TargetConfig::default()
    );
    let arch_err = TargetConfig::try_for_arch("webgp")
        .expect_err("typo should fail")
        .to_string();
    assert!(arch_err.contains("Unknown hardware architecture profile `webgp`"));
    assert!(arch_err.contains("Did you mean `webgpu`?"));
}

#[test]
fn test_cuda_hip_launcher_status_codes_and_error_propagation() {
    use castforge::codegen::{emit_cuda_module_with_config, emit_hip_module_with_config};
    use castforge::passes::{PassManager, PassRegistry};

    let cfg = TargetConfig::default();

    // 1. Single-stage kernel without workspaces: both CUDA and HIP emit status launchers.
    let single_mlir = r#"
module @single_status {
  func.func @forward(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
    %c = stablehlo.add %a, %b : tensor<8xf32>
    func.return %c : tensor<8xf32>
  }
}
"#;
    let single_mod = parse_mlir(single_mlir).expect("parse single");
    let single_cuda = emit_cuda_module_with_config(&single_mod, &cfg).expect("single cuda");
    let single_hip = emit_hip_module_with_config(&single_mod, &cfg).expect("single hip");

    for (label, src, err_ty, ok, get_err, sync_fn) in [
        (
            "cuda",
            &single_cuda,
            "cudaError_t",
            "cudaSuccess",
            "cudaGetLastError",
            "cudaDeviceSynchronize",
        ),
        (
            "hip",
            &single_hip,
            "hipError_t",
            "hipSuccess",
            "hipGetLastError",
            "hipDeviceSynchronize",
        ),
    ] {
        assert!(
            src.contains(&format!("extern \"C\" {err_ty} forward_{label}_launch(")),
            "{label} missing single-stage launcher:\n{src}"
        );
        assert!(
            src.contains(&format!("{err_ty} cf_err = {ok};")),
            "{label} missing cf_err init:\n{src}"
        );
        assert!(
            src.contains(&format!("cf_err = {get_err}();")),
            "{label} missing last-error check:\n{src}"
        );
        assert!(
            src.contains("return cf_err;"),
            "{label} missing return cf_err:\n{src}"
        );
        assert!(
            !src.contains("cf_cleanup:"),
            "{label} single-stage without allocs should not emit unused cf_cleanup:\n{src}"
        );
        assert!(
            !src.contains(sync_fn),
            "{label} must not emit {sync_fn}:\n{src}"
        );
    }

    // 2. Multi-stage profiled kernel with dense const, zero splat, small splat, chunked splat,
    //    and mixed-dtype workspaces (cf_arena + cf_consts + non-arena i32 workspace).
    let multi_mlir = r#"
module @multi_status {
  func.func @forward(%x: tensor<300xf32>, %idx: tensor<300xi32>) -> tensor<300xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<300xf32>
    %one = stablehlo.constant dense<1.0> : tensor<300xf32>
    %small = stablehlo.constant dense<2.0> : tensor<4xf32>
    %d = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
    %s0 = stablehlo.add %small, %d : tensor<4xf32>
    %idx1 = stablehlo.add %idx, %idx : tensor<300xi32>
    %idx2 = stablehlo.add %idx1, %idx : tensor<300xi32>
    %a = stablehlo.add %x, %z : tensor<300xf32>
    %b = stablehlo.add %a, %one : tensor<300xf32>
    %c = stablehlo.tanh %b : tensor<300xf32>
    func.return %c : tensor<300xf32>
  }
}
"#;
    let mut multi_mod = parse_mlir(multi_mlir).expect("parse multi");
    let pass_reg = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(&pass_reg, "instrument-profiling(filter=all)")
        .expect("profiling pipeline");
    pm.run(&mut multi_mod).expect("run profiling");

    let multi_cuda = emit_cuda_module_with_config(&multi_mod, &cfg).expect("multi cuda");
    let multi_hip = emit_hip_module_with_config(&multi_mod, &cfg).expect("multi hip");

    for (label, src, err_ty, ok, malloc_fn, memcpy_fn, memset_fn, get_err, pop_fn, free_pfx) in [
        (
            "cuda",
            &multi_cuda,
            "cudaError_t",
            "cudaSuccess",
            "cudaMalloc",
            "cudaMemcpy",
            "cudaMemset",
            "cudaGetLastError",
            "nvtxRangePop",
            "cudaFree",
        ),
        (
            "hip",
            &multi_hip,
            "hipError_t",
            "hipSuccess",
            "hipMalloc",
            "hipMemcpy",
            "hipMemset",
            "hipGetLastError",
            "roctxRangePop",
            "(void)hipFree",
        ),
    ] {
        let destroy_start = src
            .find(&format!("extern \"C\" void forward_{label}_destroy("))
            .expect("destroy start");
        let create_start = src
            .find(&format!("extern \"C\" {err_ty} forward_{label}_create("))
            .expect("create start");
        let run_start = src
            .find(&format!("extern \"C\" {err_ty} forward_{label}_run("))
            .expect("run start");
        let launch_start = src
            .find(&format!("extern \"C\" {err_ty} forward_{label}_launch("))
            .expect("launcher start");
        let destroy_fn = &src[destroy_start..create_start];
        let create_fn = &src[create_start..run_start];
        let run_fn = &src[run_start..launch_start];
        let launch_fn = &src[launch_start..];

        assert!(
            create_fn.contains(&format!("{err_ty} cf_err = {ok};")),
            "{label} _create missing cf_err init"
        );
        // Every malloc, memcpy, and memset call lives in _create and assigns into cf_err.
        assert_eq!(
            create_fn.matches(&format!("{malloc_fn}(")).count(),
            create_fn.matches(&format!("cf_err = {malloc_fn}(")).count(),
            "{label} every {malloc_fn} must assign to cf_err:\n{create_fn}"
        );
        assert_eq!(
            create_fn.matches(&format!("{memcpy_fn}(")).count(),
            create_fn.matches(&format!("cf_err = {memcpy_fn}(")).count(),
            "{label} every {memcpy_fn} must assign to cf_err:\n{create_fn}"
        );
        assert_eq!(
            create_fn.matches(&format!("{memset_fn}(")).count(),
            create_fn.matches(&format!("cf_err = {memset_fn}(")).count(),
            "{label} every {memset_fn} must assign to cf_err:\n{create_fn}"
        );
        assert!(
            create_fn.contains(&format!("cf_err = {memset_fn}("))
                && create_fn.contains(&format!("cf_err = {memcpy_fn}(")),
            "{label} expected both memset and memcpy uploads in _create:\n{create_fn}"
        );
        let cleanup_pos = create_fn.find("cf_cleanup:\n").expect("cf_cleanup");
        let ret_pos = create_fn.rfind("return cf_err;").expect("return cf_err");
        assert!(
            cleanup_pos < ret_pos,
            "{label} return cf_err must follow cf_cleanup in _create:\n{create_fn}"
        );
        let create_cleanup = &create_fn[cleanup_pos..ret_pos];
        assert!(
            !create_cleanup.contains("cf_err =")
                && create_cleanup.contains(&format!("forward_{label}_destroy(handle);")),
            "{label} _create cleanup must invoke _destroy without overwriting cf_err:\n\
             {create_cleanup}"
        );

        // Steady-state _run executes zero malloc/memcpy/memset/free calls, aborts remaining stages
        // via do { ... break; } while (0);, and invokes prof_pop_fn before returning.
        assert!(
            !run_fn.contains(&format!("{malloc_fn}("))
                && !run_fn.contains(&format!("{memcpy_fn}("))
                && !run_fn.contains(&format!("{memset_fn}("))
                && !run_fn.contains(free_pfx),
            "{label} _run must not allocate, copy, memset, or free:\n{run_fn}"
        );
        let do_pos = run_fn.find("do {\n").expect("do loop");
        let while_pos = run_fn.find("} while (0);\n").expect("while(0)");
        let pop_pos = run_fn.find(&format!("{pop_fn}();")).expect("prof pop");
        let run_ret_pos = run_fn.rfind("return cf_err;").expect("run return cf_err");
        assert!(
            do_pos < while_pos && while_pos < pop_pos && pop_pos < run_ret_pos,
            "{label} prof_pop must execute after launch loop and before return in _run:\n{run_fn}"
        );
        let loop_body = &run_fn[do_pos..while_pos];
        let err_checks = loop_body.matches(&format!("cf_err = {get_err}();")).count();
        let breaks = loop_body.matches("break;").count();
        assert!(
            err_checks >= 2 && err_checks == breaks,
            "{label} every stage must check {get_err}() and break on error:\n{loop_body}"
        );

        // _destroy frees in reverse allocation order without touching cf_err.
        assert!(
            !destroy_fn.contains("cf_err ="),
            "{label} _destroy must not overwrite cf_err:\n{destroy_fn}"
        );
        assert!(
            destroy_fn.contains(&format!("if (cf_consts) {free_pfx}(cf_consts);"))
                && destroy_fn.contains(&format!("if (cf_arena) {free_pfx}(cf_arena);")),
            "{label} _destroy must free allocated buffers:\n{destroy_fn}"
        );
        let consts_free = destroy_fn.find("cf_consts").expect("free cf_consts");
        let arena_free = destroy_fn.find("cf_arena").expect("free cf_arena");
        assert!(
            consts_free < arena_free,
            "{label} _destroy must free buffers in reverse allocation order:\n{destroy_fn}"
        );

        // _launch delegates cleanly to _create, _run, and _destroy.
        assert!(
            launch_fn.contains(&format!("forward_{label}_create(&cf_handle)"))
                && launch_fn.contains(&format!("forward_{label}_run(&cf_handle"))
                && launch_fn.contains(&format!("forward_{label}_destroy(&cf_handle)")),
            "{label} _launch must delegate to _create/_run/_destroy:\n{launch_fn}"
        );
    }
}

#[test]
fn test_gpu_workgroup_size_propagation_and_validation() {
    use castforge::codegen::{
        BackendRegistry, MAX_GPU_WORKGROUP_SIZE, emit_cuda_from_loop_ir, emit_hip_from_loop_ir,
        emit_msl_from_loop_ir_with_config, emit_opencl_from_loop_ir_with_config,
        try_lower_to_loop_ir, validate_workgroup_size,
    };

    // 1. Validation rejects 0 and values > MAX_GPU_WORKGROUP_SIZE with actionable errors.
    let err_zero = validate_workgroup_size(0).expect_err("0 should be rejected");
    assert!(
        err_zero.to_string().contains("Invalid workgroup size 0"),
        "unexpected error: {err_zero}"
    );
    let err_huge = validate_workgroup_size(MAX_GPU_WORKGROUP_SIZE + 1)
        .expect_err("out-of-range size should be rejected");
    assert!(
        err_huge.to_string().contains("1..=1024"),
        "unexpected error: {err_huge}"
    );
    for valid in [1, 32, 64, 128, 256, MAX_GPU_WORKGROUP_SIZE] {
        assert_eq!(
            validate_workgroup_size(valid).expect("valid workgroup size"),
            valid
        );
    }

    // 2. Multi-stage graph propagates workgroup sizes 32 and 128 across all 5 GPU backends.
    let mlir = r#"
module @wg_test {
  func.func @forward(%x: tensor<2x4xf32>, %w: tensor<4x4xf32>) -> tensor<2x4xf32> {
    %t1 = stablehlo.tanh %x : tensor<2x4xf32>
    %t2 = stablehlo.dot_general %t1, %w : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %t3 = stablehlo.exponential %t2 : tensor<2x4xf32>
    func.return %t3 : tensor<2x4xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse wg_test");
    let registry = BackendRegistry::with_builtin_backends();

    for wg in [16u32, 32u32, 128u32] {
        let cfg = TargetConfig {
            wgsl_workgroup_size: wg,
            ..TargetConfig::default()
        };
        let loop_mod = try_lower_to_loop_ir(&module, &cfg).expect("lower wg_test");

        let wgsl = generate_code_with_config(&module, CodegenTarget::Wgsl, &cfg).expect("wgsl");
        assert!(wgsl.contains(&format!("@compute @workgroup_size({wg})")));
        assert!(wgsl.contains(&format!("workgroup_size={wg}")));

        let cuda = emit_cuda_from_loop_ir(&loop_mod, &cfg).expect("cuda");
        assert!(
            cuda.contains(&format!("const unsigned int threads = {wg}u;")),
            "CUDA did not honor workgroup size {wg}:\n{cuda}"
        );

        let hip = emit_hip_from_loop_ir(&loop_mod, &cfg).expect("hip");
        assert!(
            hip.contains(&format!("const unsigned int threads = {wg}u;")),
            "HIP did not honor workgroup size {wg}:\n{hip}"
        );

        let msl_direct = emit_msl_from_loop_ir_with_config(&loop_mod, &cfg).expect("msl direct");
        let msl_backend = registry
            .get("msl")
            .expect("msl backend")
            .emit_from_loop_ir(&loop_mod, &cfg)
            .expect("msl backend emit");
        assert_eq!(msl_direct, msl_backend);
        assert!(msl_direct.contains(&format!("[[max_total_threads_per_threadgroup({wg})]]")));
        assert!(msl_direct.contains(&format!("threads_per_threadgroup={wg}")));

        let ocl_direct = emit_opencl_from_loop_ir_with_config(&loop_mod, &cfg).expect("ocl direct");
        let ocl_backend = registry
            .get("opencl")
            .expect("opencl backend")
            .emit_from_loop_ir(&loop_mod, &cfg)
            .expect("opencl backend emit");
        assert_eq!(ocl_direct, ocl_backend);
        assert!(ocl_direct.contains(&format!(
            "__attribute__((work_group_size_hint({wg}, 1, 1)))"
        )));
    }
}

#[test]
fn test_wgsl_cf_arena_pooling_const_fill_and_single_stage_compat() {
    use castforge::codegen::targets::emit_wgsl_from_loop_ir_with_workgroup;
    use castforge::codegen::try_lower_to_loop_ir;
    use std::fmt::Write as _;

    // 1. Single-stage kernel without workspaces keeps identical binding layout & entry point.
    let single_mlir = r#"
module @single_wgsl {
  func.func @forward(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
    %c = stablehlo.add %a, %b : tensor<8xf32>
    func.return %c : tensor<8xf32>
  }
}
"#;
    let single_mod = parse_mlir(single_mlir).expect("parse single_wgsl");
    let single_wgsl = generate_code(&single_mod, CodegenTarget::Wgsl).expect("single wgsl");
    assert!(single_wgsl.contains("@group(0) @binding(0) var<storage, read> a: array<f32>;"));
    assert!(single_wgsl.contains("@group(0) @binding(1) var<storage, read> v_b: array<f32>;"));
    assert!(
        single_wgsl.contains("@group(0) @binding(2) var<storage, read_write> v_c: array<f32>;")
    );
    assert!(!single_wgsl.contains("cf_arena"));
    assert!(!single_wgsl.contains("Dispatch schedule"));
    assert!(single_wgsl.contains("fn forward_wgsl("));

    // 2. Multi-stage chain with 10 f32 intermediates + ConstFill collapses into 1 cf_arena binding.
    let mut mlir = String::from(
        "module @wgsl_arena_chain {\n\
           func.func @forward(%x: tensor<8xf32>) -> tensor<8xf32> {\n\
             %c_splat = stablehlo.constant dense<2.0> : tensor<8xf32>\n\
             %c_dense = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> \
             : tensor<8xf32>\n\
             %s0 = stablehlo.add %x, %c_splat : tensor<8xf32>\n\
             %s1 = stablehlo.multiply %s0, %c_dense : tensor<8xf32>\n",
    );
    let mut prev = String::from("%s1");
    for i in 0..8 {
        let op = if i % 2 == 0 {
            "stablehlo.tanh"
        } else {
            "stablehlo.exponential"
        };
        let next = format!("%t{i}");
        writeln!(mlir, "    {next} = {op} {prev} : tensor<8xf32>").expect("write op");
        prev = next;
    }
    writeln!(mlir, "    func.return {prev} : tensor<8xf32>\n  }}\n}}").expect("write return");

    let cfg = TargetConfig {
        wgsl_workgroup_size: 32,
        ..TargetConfig::default()
    };
    let multi_mod = parse_mlir(&mlir).expect("parse wgsl_arena_chain");
    let loop_mod = try_lower_to_loop_ir(&multi_mod, &cfg).expect("lower wgsl_arena_chain");
    let wgsl = emit_wgsl_from_loop_ir_with_workgroup(&loop_mod, 32).expect("emit wgsl arena");

    // Total storage bindings: x (0), cf_consts (1), cf_arena (2), t7 (3) => 4 (<= 8).
    // All 9 activation workspaces (s0, s1, t0..t6) collapse into cf_arena, and both constants
    // (c_splat, c_dense) hoist into the single read-only cf_consts binding.
    let binding_count = wgsl.matches("@binding(").count();
    assert_eq!(
        binding_count, 4,
        "expected 4 storage bindings (input, cf_consts, cf_arena, output), got {binding_count}:\n\
         {wgsl}"
    );
    assert_eq!(
        wgsl.matches("var<storage, read> cf_consts: array<u32>;")
            .count(),
        1
    );
    assert_eq!(
        wgsl.matches("var<storage, read_write> cf_arena: array<f32>;")
            .count(),
        1
    );
    let expected_arena = format!("cf_arena:{}xf32", loop_mod.kernels[0].arena_len);
    assert!(wgsl.contains(&format!(
        "// Dispatch schedule for forward: workspaces=[{expected_arena}], workgroup_size=32"
    )));
    assert!(wgsl.contains("cf_arena[idx]"));
    assert!(wgsl.contains("cf_arena[8u + (idx)]"));
    assert!(wgsl.contains("bitcast<f32>(cf_consts[idx])"));
    assert!(wgsl.contains("bitcast<f32>(cf_consts[8u + (idx)])"));
    assert!(wgsl.contains("@compute @workgroup_size(32)"));

    // 3. Direct emit_wgsl_loop_stmt test verifying unhoisted ConstFill (Splat at offset 0 &
    //    Dense at offset 8) rewrites cleanly into cf_arena with gid.x bounds guards.
    let mut arena_map = std::collections::HashMap::new();
    arena_map.insert("c_splat", 0usize);
    arena_map.insert("c_dense", 8usize);
    let mut unhoisted_arena_wgsl = String::new();
    for stmt in &loop_mod.kernels[0].body {
        if matches!(stmt, castforge::ir::LoopStmt::ConstFill { .. }) {
            castforge::codegen::targets::loop_emit::emit_wgsl_loop_stmt(
                stmt,
                "t7",
                1,
                true,
                &loop_mod.kernels[0].buffer_dtypes,
                Some(("cf_arena", &arena_map)),
                &mut unhoisted_arena_wgsl,
            )
            .expect("emit unhoisted arena ConstFill");
        }
    }
    assert!(
        unhoisted_arena_wgsl.contains("if (gid.x < 8u) { cf_arena[gid.x] = 2.0; }"),
        "expected gid.x-guarded splat fill:\n{unhoisted_arena_wgsl}"
    );
    assert!(
        unhoisted_arena_wgsl.contains("cf_arena[8u + gid.x] = _cf_data[gid.x];"),
        "expected gid.x-guarded dense fill:\n{unhoisted_arena_wgsl}"
    );
    assert!(
        !unhoisted_arena_wgsl.contains("for (var _ci"),
        "unhoisted WGSL ConstFill must not emit unguarded per-thread loops:\n\
         {unhoisted_arena_wgsl}"
    );

    // 4. Multi-kernel WGSL module disambiguates module-scope arena and const bindings per group.
    let mut k0 = loop_mod.kernels[0].clone();
    k0.name = "kernel_a".into();
    let mut k1 = loop_mod.kernels[0].clone();
    k1.name = "kernel_b".into();
    let two_kernel_mod = castforge::codegen::LoopModule {
        name: "multi_kernel_arena".into(),
        kernels: vec![k0, k1],
    };
    let wgsl_two =
        emit_wgsl_from_loop_ir_with_workgroup(&two_kernel_mod, 32).expect("emit two kernels");
    assert_eq!(
        wgsl_two
            .matches("var<storage, read> cf_consts: array<u32>;")
            .count(),
        1,
        "group 0 must declare cf_consts once:\n{wgsl_two}"
    );
    assert_eq!(
        wgsl_two
            .matches("var<storage, read> cf_consts_1: array<u32>;")
            .count(),
        1,
        "group 1 must declare cf_consts_1 once:\n{wgsl_two}"
    );
    assert_eq!(
        wgsl_two
            .matches("var<storage, read_write> cf_arena: array<f32>;")
            .count(),
        1,
        "group 0 must declare cf_arena once:\n{wgsl_two}"
    );
    assert_eq!(
        wgsl_two
            .matches("var<storage, read_write> cf_arena_1: array<f32>;")
            .count(),
        1,
        "group 1 must declare cf_arena_1 once:\n{wgsl_two}"
    );
    assert!(wgsl_two.contains("cf_arena_1[idx]"));
    assert!(wgsl_two.contains("cf_arena_1[8u + (idx)]"));
    assert!(wgsl_two.contains(&format!(
        "// Dispatch schedule for kernel_b: workspaces=[cf_arena_1:{}xf32]",
        loop_mod.kernels[0].arena_len
    )));
}

#[test]
fn test_c99_fused_attention_heap_fallback_and_stack_fast_path() {
    use std::process::Command;

    // 1. Small d_v (<= 65_536) preserves stack accumulator without <stdlib.h>.
    let small_mlir = concat!(
        "module @small_attn {\n",
        "  func.func @forward(\n",
        "    %q: tensor<2x2xf32>, %k: tensor<2x2xf32>, %v: tensor<2x4xf32>\n",
        "  ) -> tensor<2x4xf32> {\n",
        "    %o = stablehlo.composite %q, %k, %v\n",
        "      {name = \"castforge.fused_attention\", scale = 1.0 : f32}\n",
        "      : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>\n",
        "    func.return %o : tensor<2x4xf32>\n",
        "  }\n",
        "}\n",
    );
    let small_mod = parse_mlir(small_mlir).expect("parse small_attn");
    let small_c = generate_code(&small_mod, CodegenTarget::C).expect("small_attn c");
    assert!(!small_c.contains("#include <stdlib.h>"));
    assert!(small_c.contains("float o_acc[4] = {0};"));
    assert!(!small_c.contains("calloc(4, sizeof(float))"));

    // 2. Large d_v (> 65_536) with seq_q = 2 uses heap calloc/free, OOM cleanup, and row reset.
    let large_mlir = concat!(
        "module @large_attn {\n",
        "  func.func @forward(\n",
        "    %q: tensor<2x1xf32>, %k: tensor<1x2xf32>, %v: tensor<2x70000xf32>\n",
        "  ) -> tensor<2x70000xf32> {\n",
        "    %o = stablehlo.composite %q, %k, %v\n",
        "      {name = \"castforge.fused_attention\", scale = 1.0 : f32}\n",
        "      : (tensor<2x1xf32>, tensor<1x2xf32>, tensor<2x70000xf32>)\n",
        "      -> tensor<2x70000xf32>\n",
        "    func.return %o : tensor<2x70000xf32>\n",
        "  }\n",
        "}\n",
    );
    let large_mod = parse_mlir(large_mlir).expect("parse large_attn");
    let large_c = generate_code(&large_mod, CodegenTarget::C).expect("large_attn c");
    assert!(large_c.contains("#include <stdlib.h>"));
    assert!(large_c.contains("float* o_acc = (float*)calloc(70000, sizeof(float));"));
    assert!(large_c.contains("free(o_acc);"));
    assert!(large_c.contains("if (r > 0) { for (int d = 0; d < 70000; ++d) o_acc[d] = 0.0f; }"));
    assert!(!large_c.contains("float o_acc[70000]"));
    assert!(large_c.contains(
        "if (!o_acc) {\n            if (cf_arena_owned) free(arena);\n            return -1;"
    ));

    // 3. Compile and execute large_attn with C99 -Wall -Werror and verify multi-row parity.
    if Command::new("cc").arg("--version").output().is_ok() {
        let q = vec![2.0_f32, -2.0_f32];
        let k = vec![1.0_f32, -1.0_f32];
        let mut v = vec![0.0_f32; 2 * 70_000];
        for d in 0..70_000 {
            v[d] = 1.0 + (d % 7) as f32;
            v[70_000 + d] = 10.0 + (d % 5) as f32;
        }
        let expected = &evaluate_module(&large_mod, &[q, k, v]).expect("eval large_attn")[0];
        let pid = std::process::id();
        let harness = format!(
            "#include <stdio.h>\n{large_c}\n\
             int main(void) {{\n\
               float q[2] = {{2.0f, -2.0f}};\n\
               float k[2] = {{1.0f, -1.0f}};\n\
               float* v = (float*)calloc(140000, sizeof(float));\n\
               float* out = (float*)calloc(140000, sizeof(float));\n\
               if (!v || !out) return 1;\n\
               for (int d = 0; d < 70000; ++d) {{\n\
                 v[d] = 1.0f + (float)(d % 7);\n\
                 v[70000 + d] = 10.0f + (float)(d % 5);\n\
               }}\n\
               forward(q, k, v, out);\n\
               printf(\"%.5f %.5f %.5f %.5f\\n\",\n\
                      out[0], out[69999], out[70000], out[139999]);\n\
               free(v);\n\
               free(out);\n\
               return 0;\n\
             }}\n"
        );
        let c_file = std::env::temp_dir().join(format!("cf_attn_heap_{pid}.c"));
        let bin_file = std::env::temp_dir().join(format!("cf_attn_heap_{pid}.out"));
        std::fs::write(&c_file, harness).expect("write attn c");
        let comp = Command::new("cc")
            .args([
                "-std=c99",
                "-O2",
                "-Wall",
                "-Werror",
                "-o",
                bin_file.to_str().expect("bin"),
                c_file.to_str().expect("c"),
                "-lm",
            ])
            .output()
            .expect("cc attn");
        let _ = std::fs::remove_file(&c_file);
        assert!(
            comp.status.success(),
            "large_attn cc failed: {}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = Command::new(&bin_file).output().expect("run attn");
        let _ = std::fs::remove_file(&bin_file);
        assert!(run.status.success(), "large_attn binary failed");
        let nums: Vec<f32> = String::from_utf8_lossy(&run.stdout)
            .split_whitespace()
            .map(|s| s.parse::<f32>().expect("parse float"))
            .collect();
        assert_eq!(nums.len(), 4);
        for (actual, exp) in [
            (nums[0], expected[0]),
            (nums[1], expected[69_999]),
            (nums[2], expected[70_000]),
            (nums[3], expected[139_999]),
        ] {
            assert!(
                (actual - exp).abs() < 1e-3,
                "mismatch: actual={actual}, expected={exp}"
            );
        }
    }

    // 4. d_v == 0 must not emit invalid C99 zero-length array `float o_acc[0]`.
    let zero_dv_mlir = concat!(
        "module @zero_dv_attn {\n",
        "  func.func @forward(\n",
        "    %q: tensor<1x1xf32>, %k: tensor<1x1xf32>, %v: tensor<1x0xf32>\n",
        "  ) -> tensor<1x0xf32> {\n",
        "    %o = stablehlo.composite %q, %k, %v\n",
        "      {name = \"castforge.fused_attention\", scale = 1.0 : f32}\n",
        "      : (tensor<1x1xf32>, tensor<1x1xf32>, tensor<1x0xf32>) -> tensor<1x0xf32>\n",
        "    func.return %o : tensor<1x0xf32>\n",
        "  }\n",
        "}\n",
    );
    if let Ok(zero_mod) = parse_mlir(zero_dv_mlir)
        && let Ok(zero_c) = generate_code(&zero_mod, CodegenTarget::C)
    {
        assert!(!zero_c.contains("float o_acc[0]"));
    }
}

#[test]
fn test_gpu_c_stage_pointer_alias_order_across_backends() {
    use castforge::codegen::{
        emit_cuda_from_loop_ir, emit_hip_from_loop_ir, emit_msl_from_loop_ir_with_config,
        emit_opencl_from_loop_ir_with_config, try_lower_to_loop_ir,
    };

    // Multi-stage kernel with multiple arena buffers (%a0, %a1, %a2) and multiple constants
    // (%c0, %c1, %c2). Stage 3 references %a2 before %a0 and %c2 before %c0 to ensure emitted
    // pointer aliases follow canonical declaration order rather than statement/HashSet order.
    let mlir = r#"
module @gpu_c_alias_order {
  func.func @forward(%x: tensor<8xf32>) -> tensor<8xf32> {
    %c0 = stablehlo.constant dense<1.5> : tensor<8xf32>
    %c1 = stablehlo.constant dense<[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]> : tensor<8xf32>
    %c2 = stablehlo.constant dense<-0.25> : tensor<8xf32>
    %a0 = stablehlo.add %x, %c0 : tensor<8xf32>
    %a1 = stablehlo.multiply %a0, %c1 : tensor<8xf32>
    %a2 = stablehlo.tanh %a1 : tensor<8xf32>
    %s0 = stablehlo.add %a2, %a0 : tensor<8xf32>
    %s1 = stablehlo.multiply %s0, %c2 : tensor<8xf32>
    %mix = stablehlo.add %c2, %c0 : tensor<8xf32>
    %out = stablehlo.add %s1, %mix : tensor<8xf32>
    func.return %out : tensor<8xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse gpu_c_alias_order");
    let cfg = TargetConfig::default();
    let loop_mod = try_lower_to_loop_ir(&module, &cfg).expect("lower gpu_c_alias_order");

    let extract_stage_aliases = |src: &str, kernel_prefix: &str, arena_prefix: &str| {
        let mut stages: Vec<(Vec<String>, Vec<String>)> = Vec::new();
        let mut in_stage = false;
        let mut arena_aliases = Vec::new();
        let mut const_aliases = Vec::new();
        for line in src.lines() {
            if line.starts_with(kernel_prefix) && line.contains("forward_") && line.ends_with('{') {
                in_stage = true;
                arena_aliases.clear();
                const_aliases.clear();
                continue;
            }
            if !in_stage {
                continue;
            }
            if line == "}" {
                stages.push((
                    std::mem::take(&mut arena_aliases),
                    std::mem::take(&mut const_aliases),
                ));
                in_stage = false;
                continue;
            }
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix(&format!("{arena_prefix}float* "))
                && let Some((name, rhs)) = rest.split_once(" = ")
                && rhs.starts_with("cf_arena + ")
            {
                arena_aliases.push(name.to_string());
            } else if let Some(rest) = trimmed.strip_prefix("const float* ")
                && let Some((name, rhs)) = rest.split_once(" = ")
                && rhs.contains("cf_consts + ")
            {
                const_aliases.push(name.to_string());
            }
        }
        stages
    };

    let cuda = emit_cuda_from_loop_ir(&loop_mod, &cfg).expect("emit cuda");
    let hip = emit_hip_from_loop_ir(&loop_mod, &cfg).expect("emit hip");
    let msl = emit_msl_from_loop_ir_with_config(&loop_mod, &cfg).expect("emit msl");
    let opencl = emit_opencl_from_loop_ir_with_config(&loop_mod, &cfg).expect("emit opencl");

    let cuda_stages = extract_stage_aliases(&cuda, "extern \"C\" __global__ void", "");
    let hip_stages = extract_stage_aliases(&hip, "extern \"C\" __global__ void", "");
    let msl_stages = extract_stage_aliases(&msl, "kernel void", "device ");
    let opencl_stages = extract_stage_aliases(&opencl, "__kernel void", "__global ");

    // CUDA and HIP hoist constants into cf_consts and must emit identical alias lists per stage.
    assert_eq!(cuda_stages, hip_stages);
    // MSL and OpenCL do not hoist constants; their arena alias lists must match each other.
    assert_eq!(msl_stages, opencl_stages);

    // The stage computing %s0 = add(%a2, %a0) writes %s0 and reads %a2 and %a0.
    // Declaration order of arena buffers puts %a0 before %a2 before %s0.
    let expected_s0_arena = vec!["a0".to_string(), "a2".to_string(), "s0".to_string()];
    assert!(
        cuda_stages
            .iter()
            .any(|(arena, _)| arena == &expected_s0_arena),
        "expected CUDA stage with ordered arena aliases {expected_s0_arena:?}, got {cuda_stages:?}"
    );
    assert!(
        msl_stages
            .iter()
            .any(|(arena, _)| arena == &expected_s0_arena),
        "expected MSL stage with ordered arena aliases {expected_s0_arena:?}, got {msl_stages:?}"
    );

    // Every stage in CUDA/HIP with hoisted constants must emit only its referenced constants
    // in declaration order (%c0, %c1, %c2).
    assert!(
        cuda_stages
            .iter()
            .any(|(_, consts)| consts == &vec!["c0".to_string()]),
        "expected CUDA stage referencing only c0, got {cuda_stages:?}"
    );
    assert!(
        cuda_stages
            .iter()
            .any(|(_, consts)| consts == &vec!["c1".to_string()]),
        "expected CUDA stage referencing only c1, got {cuda_stages:?}"
    );
    assert!(
        cuda_stages
            .iter()
            .any(|(_, consts)| consts == &vec!["c2".to_string()]),
        "expected CUDA stage referencing only c2, got {cuda_stages:?}"
    );
    // The stage computing %mix = add(%c2, %c0) must emit c0 before c2 (declaration order).
    let expected_mix_consts = vec!["c0".to_string(), "c2".to_string()];
    assert!(
        cuda_stages
            .iter()
            .any(|(_, consts)| consts == &expected_mix_consts),
        "expected CUDA stage with ordered const aliases {expected_mix_consts:?}, \
         got {cuda_stages:?}"
    );
    // The stage computing %a2 = tanh(%a1) references no constants at all.
    assert!(
        cuda_stages.iter().any(|(arena, consts)| arena
            == &vec!["a1".to_string(), "a2".to_string()]
            && consts.is_empty()),
        "expected CUDA tanh stage with only [a1, a2] and no const aliases, got {cuda_stages:?}"
    );

    // Edge case: a trailing comment-only stage produces empty index vectors and no aliases.
    let mut comment_loop_mod = loop_mod;
    comment_loop_mod.kernels[0]
        .body
        .push(castforge::codegen::LoopStmt::Comment(
            "trailing comment-only stage".into(),
        ));
    let cuda_c = emit_cuda_from_loop_ir(&comment_loop_mod, &cfg).expect("cuda comment stage");
    let hip_c = emit_hip_from_loop_ir(&comment_loop_mod, &cfg).expect("hip comment stage");
    let msl_c =
        emit_msl_from_loop_ir_with_config(&comment_loop_mod, &cfg).expect("msl comment stage");
    let opencl_c = emit_opencl_from_loop_ir_with_config(&comment_loop_mod, &cfg)
        .expect("opencl comment stage");
    for (label, src, kprefix, aprefix) in [
        ("CUDA", &cuda_c, "extern \"C\" __global__ void", ""),
        ("HIP", &hip_c, "extern \"C\" __global__ void", ""),
        ("MSL", &msl_c, "kernel void", "device "),
        ("OpenCL", &opencl_c, "__kernel void", "__global "),
    ] {
        let stages = extract_stage_aliases(src, kprefix, aprefix);
        let last = stages.last().expect("at least one stage");
        assert!(
            last.0.is_empty() && last.1.is_empty(),
            "{label} trailing comment-only stage should emit no aliases, got {last:?}"
        );
    }
}

#[test]
fn test_tiled_gemm_composes_with_simd_mkn_codegen() {
    use castforge::codegen::{CodegenTarget, SimdIsa, TargetConfig, generate_code_with_config};

    let gemm_src = r#"
module @tiled_simd_gemm {
  func.func @forward(%a: tensor<128x128xf32>, %b: tensor<128x128xf32>) -> tensor<128x128xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
    func.return %c : tensor<128x128xf32>
  }
}
"#;
    let module = parse_mlir(gemm_src).expect("parse tiled_simd_gemm");

    // 1. Avx2 + Tile(32) in C99 and Rust
    let avx2_tiled = TargetConfig::cpu_tiled(32).with_simd_isa(SimdIsa::Avx2);
    let c_avx2 =
        generate_code_with_config(&module, CodegenTarget::C, &avx2_tiled).expect("c avx2 tiled");
    assert!(c_avx2.contains("[simd:isa(avx2, intrinsic=\"_mm256_fmadd_ps\", width=8)]"));
    assert!(c_avx2.contains("for (int m0 = 0; m0 < 128; m0 += 32)"));
    assert!(c_avx2.contains("for (int n0 = 0; n0 < 128; n0 += 32)"));
    assert!(c_avx2.contains("for (int k0 = 0; k0 < 128; k0 += 32)"));
    assert!(c_avx2.contains("castforge_avx2_fmadd_sv8("));
    assert!(c_avx2.contains("#if defined(__AVX2__) && defined(__FMA__)"));
    assert!(c_avx2.contains("#else"));

    let r_avx2 = generate_code_with_config(&module, CodegenTarget::Rust, &avx2_tiled)
        .expect("rust avx2 tiled");
    assert!(r_avx2.contains("[simd:isa(avx2, intrinsic=\"_mm256_fmadd_ps\", width=8)]"));
    assert!(r_avx2.contains("for m0 in (0..128).step_by(32)"));
    assert!(r_avx2.contains("for n0 in (0..128).step_by(32)"));
    assert!(r_avx2.contains("for k0 in (0..128).step_by(32)"));
    assert!(r_avx2.contains("castforge_avx2_fmadd_sv8("));
    assert!(r_avx2.contains("#[cfg(not(all(target_arch = \"x86_64\""));

    // 2. Neon + Tile(16) in C99 and Rust, Avx512 + Tile(32) in C99
    let neon_tiled = TargetConfig::cpu_tiled(16).with_simd_isa(SimdIsa::Neon);
    let c_neon =
        generate_code_with_config(&module, CodegenTarget::C, &neon_tiled).expect("c neon tiled");
    assert!(c_neon.contains("[simd:isa(neon, intrinsic=\"vfmaq_f32\", width=4)]"));
    assert!(c_neon.contains("castforge_neon_fmadd_sv4("));
    assert!(c_neon.contains("#if defined(__ARM_NEON)"));

    let r_neon = generate_code_with_config(&module, CodegenTarget::Rust, &neon_tiled)
        .expect("rust neon tiled");
    assert!(r_neon.contains("[simd:isa(neon, intrinsic=\"vfmaq_f32\", width=4)]"));
    assert!(r_neon.contains("castforge_neon_fmadd_sv4("));
    assert!(r_neon.contains("#[cfg(not(target_arch = \"aarch64\"))]"));

    let avx512_tiled = TargetConfig::cpu_tiled(32).with_simd_isa(SimdIsa::Avx512);
    let c_avx512 = generate_code_with_config(&module, CodegenTarget::C, &avx512_tiled)
        .expect("c avx512 tiled");
    assert!(c_avx512.contains("[simd:isa(avx512,"));
    assert!(c_avx512.contains("castforge_avx512_fmadd_sv16("));
    assert!(c_avx512.contains("#if defined(__AVX512F__)"));

    // 3. Built-in CPU profiles emit active SIMD intrinsics alongside cache tiling & OpenMP
    for (arch, c_helper, r_helper) in [
        (
            "x86_64-avx2",
            "castforge_avx2_fmadd_sv8(",
            Some("castforge_avx2_fmadd_sv8("),
        ),
        (
            "aarch64-neon",
            "castforge_neon_fmadd_sv4(",
            Some("castforge_neon_fmadd_sv4("),
        ),
        ("x86_64-avx512", "castforge_avx512_fmadd_sv16(", None),
    ] {
        let cfg = TargetConfig::try_for_arch(arch).expect(arch);
        let c_code = generate_code_with_config(&module, CodegenTarget::C, &cfg).expect("c arch");
        assert!(c_code.contains(c_helper), "{arch} C missing {c_helper}");
        assert!(
            c_code.contains("#pragma omp parallel for collapse(2) schedule(static)"),
            "{arch} C missing OpenMP collapse(2)"
        );
        let r_code =
            generate_code_with_config(&module, CodegenTarget::Rust, &cfg).expect("rust arch");
        assert!(
            r_code.contains("[simd:isa("),
            "{arch} Rust missing simd:isa"
        );
        if let Some(rh) = r_helper {
            assert!(r_code.contains(rh), "{arch} Rust missing {rh}");
        }
    }
}

#[test]
fn test_tiled_simd_gemm_jit_aligned_unaligned_and_arena() {
    use castforge::codegen::{
        CodegenTarget, SimdIsa, TargetConfig, generate_code_with_config, jit_execute_and_benchmark,
    };

    // 1. Aligned 128x128x128 with Avx2 + Tile(32)
    let aligned_src = r#"
module @tiled_simd_128 {
  func.func @forward(%a: tensor<128x128xf32>, %b: tensor<128x128xf32>) -> tensor<128x128xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
    func.return %c : tensor<128x128xf32>
  }
}
"#;
    let aligned_mod = parse_mlir(aligned_src).expect("parse aligned 128");
    let tiled32_avx2 = TargetConfig::cpu_tiled(32).with_simd_isa(SimdIsa::Avx2);
    for target in [CodegenTarget::C, CodegenTarget::Rust] {
        let res = jit_execute_and_benchmark(&aligned_mod, target, &tiled32_avx2, 2, 5)
            .expect("jit aligned 128");
        assert!(
            res.numerics_verified && res.max_abs_diff < 1e-3,
            "aligned 128 {target:?} diff={}",
            res.max_abs_diff
        );
    }

    // 2. Unaligned 13x17x19 with tile sizes 8 and 16 + Avx2 (direct inputs & arena operands)
    let unaligned_src = r#"
module @tiled_simd_unaligned {
  func.func @forward(
    %a: tensor<13x17xf32>,
    %b: tensor<17x19xf32>,
    %bias: tensor<13x19xf32>
  ) -> tensor<13x19xf32> {
    %a1 = stablehlo.add %a, %a : tensor<13x17xf32>
    %b1 = stablehlo.add %b, %b : tensor<17x19xf32>
    %mm = stablehlo.dot_general %a1, %b1, contracting_dims = [1] x [0]
      : (tensor<13x17xf32>, tensor<17x19xf32>) -> tensor<13x19xf32>
    %out = stablehlo.add %mm, %bias : tensor<13x19xf32>
    func.return %out : tensor<13x19xf32>
  }
}
"#;
    let unaligned_mod = parse_mlir(unaligned_src).expect("parse unaligned");
    for tile in [8usize, 16usize] {
        let cfg = TargetConfig::cpu_tiled(tile).with_simd_isa(SimdIsa::Avx2);
        let r_code =
            generate_code_with_config(&unaligned_mod, CodegenTarget::Rust, &cfg).expect("rust");
        assert!(r_code.contains("castforge_avx2_fmadd_sv8("));
        assert!(r_code.contains("arena.as_mut_ptr()"));
        for target in [CodegenTarget::C, CodegenTarget::Rust] {
            let res = jit_execute_and_benchmark(&unaligned_mod, target, &cfg, 2, 5)
                .expect("jit unaligned");
            assert!(
                res.numerics_verified && res.max_abs_diff < 1e-3,
                "unaligned tile={tile} {target:?} diff={}",
                res.max_abs_diff
            );
        }
    }
}

#[test]
fn test_tiled_simd_c99_openmp_packed_double_buffer_and_tail_tiles() {
    use castforge::codegen::{CodegenTarget, SimdIsa, TargetConfig, jit_execute_and_benchmark};

    let gemm_src = r#"
module @tiled_simd_omp {
  func.func @forward(%a: tensor<70x66xf32>, %b: tensor<66x68xf32>) -> tensor<70x68xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<70x66xf32>, tensor<66x68xf32>) -> tensor<70x68xf32>
    func.return %c : tensor<70x68xf32>
  }
}
"#;
    let gemm_mod = parse_mlir(gemm_src).expect("parse tiled_simd_omp");

    // 1. x86_64-avx2 with OpenMP (intra_op_num_threads = 2 and 1) must compile with collapse(2).
    for threads in [2usize, 1usize] {
        let cfg = TargetConfig::try_for_arch("x86_64-avx2")
            .expect("x86_64-avx2")
            .with_intra_op_num_threads(threads);
        let res = jit_execute_and_benchmark(&gemm_mod, CodegenTarget::C, &cfg, 1, 2)
            .expect("jit avx2 omp");
        assert!(
            res.numerics_verified && res.max_abs_diff < 1e-3,
            "avx2 threads={threads} diff={}",
            res.max_abs_diff
        );
    }

    // 2. double_buffer: true with tiled AVX2.
    let mut db_cfg = TargetConfig::cpu_tiled(16).with_simd_isa(SimdIsa::Avx2);
    db_cfg.double_buffer = true;
    let res_db = jit_execute_and_benchmark(&gemm_mod, CodegenTarget::C, &db_cfg, 1, 2)
        .expect("jit double_buffer");
    assert!(
        res_db.numerics_verified && res_db.max_abs_diff < 1e-3,
        "double_buffer diff={}",
        res_db.max_abs_diff
    );

    // 3. Non-multiple-of-lanes tn (12 and 4 with AVX2, 8 lanes).
    for tn in [12usize, 4usize] {
        let mut cfg = TargetConfig::cpu_tiled(16).with_simd_isa(SimdIsa::Avx2);
        cfg.tile_n = tn;
        let res = jit_execute_and_benchmark(&gemm_mod, CodegenTarget::C, &cfg, 1, 2)
            .expect("jit tail tile");
        assert!(
            res.numerics_verified && res.max_abs_diff < 1e-3,
            "tail tn={tn} diff={}",
            res.max_abs_diff
        );
    }

    // 4. packed == true (contracting_dims = [1] x [1]) under tiled SIMD.
    let packed_src = r#"
module @tiled_simd_packed {
  func.func @forward(%a: tensor<20x18xf32>, %b: tensor<22x18xf32>) -> tensor<20x22xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [1]
      : (tensor<20x18xf32>, tensor<22x18xf32>) -> tensor<20x22xf32>
    func.return %c : tensor<20x22xf32>
  }
}
"#;
    let packed_mod = parse_mlir(packed_src).expect("parse packed");
    let packed_cfg = TargetConfig::cpu_tiled(8).with_simd_isa(SimdIsa::Avx2);
    let res_packed = jit_execute_and_benchmark(&packed_mod, CodegenTarget::C, &packed_cfg, 1, 2)
        .expect("jit packed");
    assert!(
        res_packed.numerics_verified && res_packed.max_abs_diff < 1e-3,
        "packed diff={}",
        res_packed.max_abs_diff
    );
}

#[test]
fn test_simd_register_blocked_microkernel_zero_c_traffic_and_composition() {
    use castforge::codegen::{
        CodegenTarget, SimdIsa, TargetConfig, generate_code_with_config, jit_execute_and_benchmark,
    };

    let gemm128_src = r#"
module @simd_uk_128 {
  func.func @forward(%a: tensor<128x128xf32>, %b: tensor<128x128xf32>) -> tensor<128x128xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
    func.return %c : tensor<128x128xf32>
  }
}
"#;
    let mod128 = parse_mlir(gemm128_src).expect("parse simd_uk_128");

    // 1. C99 & Rust AVX2 + Tile(32) emit 4x16 micro-kernel with zero C load/store in k loop
    let avx2_tiled = TargetConfig::cpu_tiled(32).with_simd_isa(SimdIsa::Avx2);
    let c_code =
        generate_code_with_config(&mod128, CodegenTarget::C, &avx2_tiled).expect("c avx2 uk");
    assert!(c_code.contains("castforge_avx2_uk_4x16("));
    let c_uk_start = c_code
        .find("castforge_avx2_uk_4x16(")
        .expect("c uk_4x16 def");
    let c_k_start = c_code[c_uk_start..]
        .find("for (int k = 0; k < k_len; ++k)")
        .expect("c uk k loop");
    let c_k_body_start = c_uk_start + c_k_start;
    let c_k_body_end = c_k_body_start
        + c_code[c_k_body_start..]
            .find("    }")
            .expect("c uk k loop end");
    let c_k_body = &c_code[c_k_body_start..c_k_body_end];
    assert!(
        !c_k_body.contains("_mm256_loadu_ps(c") && !c_k_body.contains("_mm256_storeu_ps(c"),
        "C99 AVX2 micro-kernel k loop must not load or store C:\n{c_k_body}"
    );
    assert!(c_k_body.contains("_mm256_fmadd_ps("));

    let r_code =
        generate_code_with_config(&mod128, CodegenTarget::Rust, &avx2_tiled).expect("rust avx2 uk");
    assert!(r_code.contains("castforge_avx2_uk_4x16("));
    let r_uk_start = r_code
        .find("fn castforge_avx2_uk_4x16(")
        .expect("rust uk_4x16 def");
    let r_k_start = r_code[r_uk_start..]
        .find("for k in 0..k_len")
        .expect("rust uk k loop");
    let r_k_body_start = r_uk_start + r_k_start;
    let r_k_body_end = r_k_body_start
        + r_code[r_k_body_start..]
            .find("        }")
            .expect("rust uk k loop end");
    let r_k_body = &r_code[r_k_body_start..r_k_body_end];
    assert!(
        !r_k_body.contains("_mm256_loadu_ps(c") && !r_k_body.contains("_mm256_storeu_ps(c"),
        "Rust AVX2 micro-kernel k loop must not load or store C:\n{r_k_body}"
    );
    assert!(r_k_body.contains("_mm256_fmadd_ps("));

    // 2. NEON + Tile(16) emits 4x8 micro-kernel in both C99 and Rust with zero C traffic in k
    let neon_tiled = TargetConfig::cpu_tiled(16).with_simd_isa(SimdIsa::Neon);
    let c_neon =
        generate_code_with_config(&mod128, CodegenTarget::C, &neon_tiled).expect("c neon uk");
    assert!(c_neon.contains("castforge_neon_uk_4x8("));
    assert!(c_neon.contains("#if defined(__ARM_NEON)"));
    assert!(c_neon.contains("#else"));
    let r_neon =
        generate_code_with_config(&mod128, CodegenTarget::Rust, &neon_tiled).expect("rust neon uk");
    assert!(r_neon.contains("castforge_neon_uk_4x8("));
    assert!(r_neon.contains("#[cfg(not(target_arch = \"aarch64\"))]"));

    // 3. is_tiled() and is_register_tiled() compose for AVX2, NEON, and Scalar
    let composed_avx2 = TargetConfig::cpu_tiled(32)
        .with_register_tile(4, 16)
        .with_simd_isa(SimdIsa::Avx2);
    assert!(composed_avx2.is_tiled() && composed_avx2.is_register_tiled());
    let c_comp =
        generate_code_with_config(&mod128, CodegenTarget::C, &composed_avx2).expect("c comp");
    assert!(c_comp.contains("[loop:unroll_and_jam(mr=4, nr=16)]"));
    assert!(c_comp.contains("for (int k0 = 0; k0 < 128; k0 += 32)"));
    assert!(c_comp.contains("castforge_avx2_uk_4x16("));
    let r_comp =
        generate_code_with_config(&mod128, CodegenTarget::Rust, &composed_avx2).expect("r comp");
    assert!(r_comp.contains("[loop:unroll_and_jam(mr=4, nr=16)]"));
    assert!(r_comp.contains("for k0 in (0..128).step_by(32)"));
    assert!(r_comp.contains("castforge_avx2_uk_4x16("));

    // Scalar + tiled + register-tiled composition (JIT verified on non-multiple shape)
    let odd_src = r#"
module @odd_composed {
  func.func @forward(%a: tensor<7x11xf32>, %b: tensor<11x27xf32>) -> tensor<7x27xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<7x11xf32>, tensor<11x27xf32>) -> tensor<7x27xf32>
    func.return %c : tensor<7x27xf32>
  }
}
"#;
    let odd_mod = parse_mlir(odd_src).expect("parse odd_composed");
    let scalar_comp = TargetConfig::cpu_tiled(6).with_register_tile(2, 4);
    for target in [CodegenTarget::C, CodegenTarget::Rust] {
        let res = jit_execute_and_benchmark(&odd_mod, target, &scalar_comp, 1, 2)
            .expect("jit scalar composed");
        assert!(
            res.numerics_verified && res.max_abs_diff < 1e-3,
            "scalar composed {target:?} diff={}",
            res.max_abs_diff
        );
    }

    // 4. Edge shapes (tiny, odd, unaligned, multi-tail) untiled & tiled in C99 and Rust
    let shapes = [
        (1usize, 1usize, 1usize),
        (3, 5, 7),
        (5, 9, 17),
        (7, 11, 27),
        (19, 23, 35),
    ];
    for (m, k, n) in shapes {
        let mlir = format!(
            "module @edge_{m}x{k}x{n} {{\n\
             func.func @forward(%a: tensor<{m}x{k}xf32>, %b: tensor<{k}x{n}xf32>) \
             -> tensor<{m}x{n}xf32> {{\n\
             %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] \
             : (tensor<{m}x{k}xf32>, tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32>\n\
             func.return %c : tensor<{m}x{n}xf32>\n\
             }}\n}}"
        );
        let edge_mod = parse_mlir(&mlir).expect("parse edge shape");
        let untiled = TargetConfig::default().with_simd_isa(SimdIsa::Avx2);
        let mut tiled = TargetConfig::cpu_tiled(16)
            .with_register_tile(4, 16)
            .with_simd_isa(SimdIsa::Avx2);
        tiled.tile_m = 6;
        tiled.tile_n = 20;
        tiled.tile_k = 5;
        for (label, cfg) in [("untiled", &untiled), ("tiled", &tiled)] {
            for target in [CodegenTarget::C, CodegenTarget::Rust] {
                let res = jit_execute_and_benchmark(&edge_mod, target, cfg, 1, 2)
                    .expect("jit edge shape");
                assert!(
                    res.numerics_verified && res.max_abs_diff < 1e-3,
                    "edge {m}x{k}x{n} {label} {target:?} diff={}",
                    res.max_abs_diff
                );
            }
        }
    }
}

#[test]
fn test_simd_microkernel_multi_gemm_untiled_scope_and_no_oob_ptr_inc() {
    use castforge::codegen::{
        CodegenTarget, SimdIsa, TargetConfig, generate_code_with_config, jit_execute_and_benchmark,
    };

    let mlir = r#"
module @two_untiled_gemms {
  func.func @forward(
    %x: tensor<7x8xf32>,
    %w1: tensor<8x20xf32>,
    %w2: tensor<20x20xf32>
  ) -> tensor<7x20xf32> {
    %h = stablehlo.dot_general %x, %w1, contracting_dims = [1] x [0]
      : (tensor<7x8xf32>, tensor<8x20xf32>) -> tensor<7x20xf32>
    %y = stablehlo.dot_general %h, %w2, contracting_dims = [1] x [0]
      : (tensor<7x20xf32>, tensor<20x20xf32>) -> tensor<7x20xf32>
    func.return %y : tensor<7x20xf32>
  }
}
"#;
    let m = parse_mlir(mlir).expect("parse two_untiled_gemms");
    let cfg = TargetConfig::default().with_simd_isa(SimdIsa::Avx2);

    let c_code = generate_code_with_config(&m, CodegenTarget::C, &cfg).expect("emit C99");
    assert!(!c_code.contains("b += ldb;"));
    let r_code = generate_code_with_config(&m, CodegenTarget::Rust, &cfg).expect("emit Rust");
    assert!(!r_code.contains("bp = bp.add(ldb);"));

    for target in [CodegenTarget::C, CodegenTarget::Rust] {
        let res = jit_execute_and_benchmark(&m, target, &cfg, 1, 2)
            .expect("jit two untiled non-aligned gemms");
        assert!(
            res.numerics_verified && res.max_abs_diff < 1e-3,
            "two_untiled_gemms {target:?} diff={}",
            res.max_abs_diff
        );
    }
}

#[test]
fn test_collapsed_conv2d_matmul_register_acc_and_persistent_gpu_handles() {
    use castforge::codegen::{
        emit_c_from_loop_ir, emit_cuda_module_with_config, emit_hip_module_with_config,
        emit_wgsl_module_with_metadata, jit_execute_and_benchmark, try_lower_to_loop_ir,
    };

    let cfg = TargetConfig {
        wgsl_workgroup_size: 16,
        ..TargetConfig::default()
    };

    // 1. Batch-1 conv2d: WGSL workgroup dispatch, CUDA/HIP grid extents, and numeric parity.
    let conv_mlir = r#"
module @conv_b1_collapsed {
  func.func @forward(%x: tensor<1x6x5x3xf32>, %w: tensor<3x3x3x4xf32>) -> tensor<1x4x3x4xf32> {
    %y = stablehlo.convolution %x, %w
      : (tensor<1x6x5x3xf32>, tensor<3x3x3x4xf32>) -> tensor<1x4x3x4xf32>
    func.return %y : tensor<1x4x3x4xf32>
  }
}
"#;
    let conv_mod = parse_mlir(conv_mlir).expect("parse conv_b1_collapsed");
    let conv_wgsl = emit_wgsl_module_with_metadata(&conv_mod, &cfg).expect("emit conv wgsl");
    assert_eq!(conv_wgsl.kernels.len(), 1);
    assert_eq!(conv_wgsl.kernels[0].stages.len(), 1);
    // 48 output elements / workgroup_size 16 => 3 workgroups (would be 1 if uncollapsed)
    assert_eq!(conv_wgsl.kernels[0].stages[0].extent, 48);
    assert_eq!(conv_wgsl.kernels[0].stages[0].workgroups_x, 3);
    let conv_cuda = emit_cuda_module_with_config(&conv_mod, &cfg).expect("emit conv cuda");
    assert!(
        conv_cuda.contains("(48u - 1u) / threads + 1u"),
        "CUDA conv2d must launch 48 threads without u32 overflow:\n{conv_cuda}"
    );
    let conv_loop = try_lower_to_loop_ir(&conv_mod, &cfg).expect("lower conv loop");
    let conv_c = emit_c_from_loop_ir(&conv_loop).expect("emit conv c loop");
    assert!(conv_c.contains("out_idx < 48"), "C loop IR:\n{conv_c}");
    let conv_jit = jit_execute_and_benchmark(&conv_mod, CodegenTarget::C, &cfg, 1, 1)
        .expect("jit conv_b1_collapsed");
    assert!(
        conv_jit.numerics_verified && conv_jit.max_abs_diff < 1e-4,
        "conv2d numeric diff={}",
        conv_jit.max_abs_diff
    );

    // 2. GEMV (m == 1) + fused_matmul_epilogue: scalar register accumulation and single store.
    let gemv_mlir = r#"
module @gemv_epilogue {
  func.func @forward(
    %a: tensor<1x8xf32>,
    %b: tensor<8x32xf32>,
    %bias: tensor<32xf32>
  ) -> tensor<1x32xf32> {
    %y = castforge.fused_matmul_epilogue %a, %b, %bias {epilogue = "bias_silu"}
      : (tensor<1x8xf32>, tensor<8x32xf32>, tensor<32xf32>) -> tensor<1x32xf32>
    func.return %y : tensor<1x32xf32>
  }
}
"#;
    let gemv_mod = parse_mlir(gemv_mlir).expect("parse gemv_epilogue");
    let gemv_wgsl = emit_wgsl_module_with_metadata(&gemv_mod, &cfg).expect("emit gemv wgsl");
    // 32 output elements / workgroup_size 16 => 2 workgroups (would be 1 if m==1 uncollapsed)
    assert_eq!(gemv_wgsl.kernels[0].stages[0].extent, 32);
    assert_eq!(gemv_wgsl.kernels[0].stages[0].workgroups_x, 2);
    assert!(
        gemv_wgsl.shader_source.contains("var gemm_acc_"),
        "WGSL matmul must accumulate in a scalar register:\n{}",
        gemv_wgsl.shader_source
    );
    assert_eq!(
        gemv_wgsl.shader_source.matches("y[").count(),
        1,
        "WGSL matmul must emit exactly one store to output buffer:\n{}",
        gemv_wgsl.shader_source
    );

    for (label, src) in [
        (
            "cuda",
            emit_cuda_module_with_config(&gemv_mod, &cfg).expect("emit gemv cuda"),
        ),
        (
            "hip",
            emit_hip_module_with_config(&gemv_mod, &cfg).expect("emit gemv hip"),
        ),
    ] {
        assert!(
            src.contains("float gemm_acc_"),
            "{label} matmul must accumulate in scalar register:\n{src}"
        );
        assert_eq!(
            src.matches("y[").count(),
            1,
            "{label} matmul must perform exactly one global store per output element:\n{src}"
        );
        assert!(
            src.contains("const unsigned int blocks = 2u;"),
            "{label} tiled GEMV must launch 2 tile workgroups for 1x8x32 with tile_n=16:\n{src}"
        );
        assert!(
            src.contains("__shared__") && src.contains("__syncthreads();"),
            "{label} tiled GEMV must stage tiles in shared memory with barriers:\n{src}"
        );
    }

    // 3. Persistent GPU handles with cf_arena, cf_consts, and split-KV non-arena workspaces.
    let attn_mlir = r#"
module @persistent_handle_attn {
  func.func @forward(
    %q: tensor<1x8xf32>,
    %k: tensor<8x80xf32>,
    %v: tensor<80x8xf32>
  ) -> tensor<1x8xf32> {
    %c = stablehlo.constant dense<0.25> : tensor<1x8xf32>
    %qs = stablehlo.add %q, %c : tensor<1x8xf32>
    %a = castforge.fused_attention %qs, %k, %v {scale = 0.35355339}
      : (tensor<1x8xf32>, tensor<8x80xf32>, tensor<80x8xf32>) -> tensor<1x8xf32>
    func.return %a : tensor<1x8xf32>
  }
}
"#;
    let attn_mod = parse_mlir(attn_mlir).expect("parse persistent_handle_attn");
    for (label, src, err_ty, invalid_val, malloc_fn, memcpy_fn, memset_fn, free_fn) in [
        (
            "cuda",
            emit_cuda_module_with_config(&attn_mod, &cfg).expect("emit attn cuda"),
            "cudaError_t",
            "cudaErrorInvalidValue",
            "cudaMalloc",
            "cudaMemcpy",
            "cudaMemset",
            "cudaFree",
        ),
        (
            "hip",
            emit_hip_module_with_config(&attn_mod, &cfg).expect("emit attn hip"),
            "hipError_t",
            "hipErrorInvalidValue",
            "hipMalloc",
            "hipMemcpy",
            "hipMemset",
            "hipFree",
        ),
    ] {
        let handle_pos = src
            .find(&format!("typedef struct forward_{label}_handle"))
            .expect("handle struct");
        let destroy_pos = src
            .find(&format!("extern \"C\" void forward_{label}_destroy("))
            .expect("destroy fn");
        let create_pos = src
            .find(&format!("forward_{label}_create("))
            .expect("create fn");
        let run_pos = src.find(&format!("forward_{label}_run(")).expect("run fn");
        let launch_pos = src
            .find(&format!("forward_{label}_launch("))
            .expect("launch fn");

        let handle_def = &src[handle_pos..destroy_pos];
        let create_def = &src[create_pos..run_pos];
        let run_def = &src[run_pos..launch_pos];
        let launch_def = &src[launch_pos..];

        assert!(
            handle_def.contains("cf_arena")
                && handle_def.contains("cf_consts")
                && handle_def.contains("attn_pacc_")
                && !handle_def.contains("attn_scores_"),
            "{label} handle must own cf_arena, cf_consts, and split-KV workspaces:\n{handle_def}"
        );
        assert!(
            create_def.contains(malloc_fn) && create_def.contains(memcpy_fn),
            "{label} _create must allocate and upload constants once:\n{create_def}"
        );
        assert!(
            create_def.contains("Not thread-safe on the same handle"),
            "{label} _run must document non-thread-safety on shared handles:\n{create_def}"
        );
        assert!(
            src.contains(&format!(
                "extern \"C\" {err_ty} forward_{label}_run(forward_{label}_handle_t* handle,"
            )) && !src.contains(&format!("const forward_{label}_handle_t* handle")),
            "{label} _run must take a non-const mutable handle pointer:\n{run_def}"
        );
        assert!(
            run_def.contains("if (!cf_arena)")
                && run_def.contains("if (!cf_consts)")
                && run_def.contains("if (!attn_pacc_")
                && run_def.matches(&format!("return {invalid_val};")).count() >= 4,
            "{label} _run must validate handle and every device pointer before launch:\n{run_def}"
        );
        assert!(
            !run_def.contains(malloc_fn)
                && !run_def.contains(memcpy_fn)
                && !run_def.contains(memset_fn)
                && !run_def.contains(free_fn),
            "{label} _run must contain zero malloc/memcpy/memset/free calls:\n{run_def}"
        );
        assert!(
            launch_def.contains(&format!("forward_{label}_create(&cf_handle)"))
                && launch_def.contains(&format!("forward_{label}_run(&cf_handle"))
                && launch_def.contains(&format!("forward_{label}_destroy(&cf_handle)")),
            "{label} _launch must delegate to _create/_run/_destroy:\n{launch_def}"
        );
    }
}

#[test]
fn test_c99_composites_and_conv2d_openmp_tiling_and_blocked_softmax() {
    use castforge::codegen::{
        CodegenTarget, TargetConfig, generate_code_with_config, jit_execute_and_benchmark,
    };

    let mut par_tiled = TargetConfig::default().with_parallel(true);
    par_tiled.tile_m = 4;
    par_tiled.tile_n = 8;
    par_tiled.tile_k = 4;
    let par_untiled = TargetConfig::default().with_parallel(true);
    let seq_cfg = TargetConfig::default();

    // 1. fused_attention (seq_kv = 80 > 64 -> 2 KV tiles, plus mask and k_transposed = true)
    let attn_mlir = r#"
module @attn_blocked {
  func.func @forward(
    %q: tensor<6x8xf32>,
    %k: tensor<80x8xf32>,
    %v: tensor<80x10xf32>,
    %m: tensor<6x80xf32>
  ) -> tensor<6x10xf32> {
    %o = stablehlo.composite %q, %k, %v, %m
      {name = "castforge.fused_attention", scale = 0.25 : f32, k_transposed = true}
      : (tensor<6x8xf32>, tensor<80x8xf32>, tensor<80x10xf32>, tensor<6x80xf32>)
      -> tensor<6x10xf32>
    func.return %o : tensor<6x10xf32>
  }
}
"#;
    let attn_mod = parse_mlir(attn_mlir).expect("parse attn_blocked");
    let attn_seq =
        generate_code_with_config(&attn_mod, CodegenTarget::C, &seq_cfg).expect("emit attn seq");
    let attn_par =
        generate_code_with_config(&attn_mod, CodegenTarget::C, &par_tiled).expect("emit attn par");
    assert!(!attn_seq.contains("#pragma omp parallel for"));
    assert!(attn_par.contains("#pragma omp parallel for schedule(static)"));
    assert!(attn_par.contains("float s_tile[64];"));
    assert!(attn_par.contains("for (int c0 = 0; c0 < 80; c0 += 64)"));
    assert!(attn_par.contains("if (c0 > 0) {"));
    assert!(attn_par.contains("o_acc[d] *= alpha;"));
    for cfg in [&seq_cfg, &par_tiled] {
        let res = jit_execute_and_benchmark(&attn_mod, CodegenTarget::C, cfg, 1, 2)
            .expect("jit attn_blocked");
        assert!(res.numerics_verified && res.max_abs_diff < 1e-3);
    }

    // 2. fused_qmatmul (unpacked m->k->n vs packed_rhs m->n->k, tiled and untiled)
    let qmm_unpacked_mlir = r#"
module @qmm_unpacked {
  func.func @forward(
    %a: tensor<7x9xf32>, %w: tensor<9x11xf32>, %b: tensor<11xf32>
  ) -> tensor<7x11xf32> {
    %o = stablehlo.composite %a, %w, %b
      {name = "castforge.fused_qmatmul", scale = 0.25 : f32,
       zero_point = 1 : i64, epilogue = "bias_gelu"}
      : (tensor<7x9xf32>, tensor<9x11xf32>, tensor<11xf32>) -> tensor<7x11xf32>
    func.return %o : tensor<7x11xf32>
  }
}
"#;
    let qmm_u_mod = parse_mlir(qmm_unpacked_mlir).expect("parse qmm_unpacked");
    let qmm_u_seq =
        generate_code_with_config(&qmm_u_mod, CodegenTarget::C, &seq_cfg).expect("emit qmm_u seq");
    let qmm_u_par = generate_code_with_config(&qmm_u_mod, CodegenTarget::C, &par_tiled)
        .expect("emit qmm_u par");
    assert!(!qmm_u_seq.contains("#pragma omp parallel for"));
    assert!(qmm_u_par.contains("#pragma omp parallel for collapse(2)"));
    assert!(qmm_u_par.contains("for (int m0 = 0; m0 < 7; m0 += 4)"));
    assert!(qmm_u_par.contains("for (int n0 = 0; n0 < 11; n0 += 8)"));
    assert!(qmm_u_par.contains("for (int k0 = 0; k0 < 9; k0 += 4)"));
    // Unpacked inner loop must be k -> n for unit-stride weight access [k * 11 + n].
    let k_pos = qmm_u_par
        .find("for (int k = k0; k < k_end; ++k)")
        .expect("k loop");
    let n_pos = qmm_u_par[k_pos..]
        .find("for (int n = n0; n < n_end; ++n)")
        .expect("inner n loop");
    assert!(n_pos > 0 && qmm_u_par.contains("[k * 11 + n]"));
    for (label, cfg) in [
        ("seq", &seq_cfg),
        ("par_untiled", &par_untiled),
        ("par_tiled", &par_tiled),
    ] {
        let code =
            generate_code_with_config(&qmm_u_mod, CodegenTarget::C, cfg).expect("emit qmm_u");
        let pid = std::process::id();
        let harness = format!(
            "#include <stdio.h>\n{code}\n\
             int main(void) {{\n\
               float a[63], w[99], b[11], o[77];\n\
               for (int i = 0; i < 63; ++i) a[i] = (float)(i % 7 - 3) * 0.25f;\n\
               for (int i = 0; i < 99; ++i) w[i] = (float)(i % 9 - 4);\n\
               for (int i = 0; i < 11; ++i) b[i] = (float)(i - 5) * 0.1f;\n\
               forward(a, w, b, o);\n\
               for (int i = 0; i < 77; ++i) printf(\"%.6f \", o[i]);\n\
               return 0;\n\
             }}\n"
        );
        let c_file = std::env::temp_dir().join(format!("cf_qmm_u_{label}_{pid}.c"));
        let bin_file = std::env::temp_dir().join(format!("cf_qmm_u_{label}_{pid}.out"));
        std::fs::write(&c_file, harness).expect("write qmm_u c");
        let mut cmd = std::process::Command::new("cc");
        cmd.args(["-std=c99", "-O2", "-Wall", "-Werror"]);
        if cfg.uses_openmp_parallel() {
            cmd.arg("-fopenmp");
        }
        let comp = cmd
            .args([
                "-o",
                bin_file.to_str().expect("bin"),
                c_file.to_str().expect("c"),
                "-lm",
            ])
            .output()
            .expect("cc qmm_u");
        let _ = std::fs::remove_file(&c_file);
        assert!(
            comp.status.success(),
            "qmm_u {label} cc failed: {}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = std::process::Command::new(&bin_file)
            .output()
            .expect("run qmm_u");
        let _ = std::fs::remove_file(&bin_file);
        assert!(run.status.success(), "qmm_u {label} run failed");
        let actual: Vec<f32> = String::from_utf8_lossy(&run.stdout)
            .split_whitespace()
            .map(|s| s.parse::<f32>().expect("parse qmm_u float"))
            .collect();
        assert_eq!(actual.len(), 77);
        for m in 0..7 {
            for n in 0..11 {
                let mut acc = 0.0_f32;
                for k in 0..9 {
                    let av = ((m * 9 + k) % 7) as f32 * 0.25 - 0.75;
                    let wv = (((k * 11 + n) % 9) as i32 - 4 - 1) as f32 * 0.25;
                    acc += av * wv;
                }
                let q = acc + (n as f32 - 5.0) * 0.1;
                let exp =
                    0.5 * q * (1.0 + (0.797_884_6_f32 * (q + 0.044715_f32 * q * q * q)).tanh());
                assert!(
                    (actual[m * 11 + n] - exp).abs() < 1e-4,
                    "qmm_u {label} [{m},{n}]: actual={} exp={exp}",
                    actual[m * 11 + n]
                );
            }
        }
    }

    let qmm_packed_mlir = r#"
module @qmm_packed {
  func.func @forward(
    %a: tensor<7x9xf32>, %w: tensor<11x9xf32>, %b: tensor<11xf32>
  ) -> tensor<7x11xf32> {
    %o = stablehlo.composite %a, %w, %b
      {name = "castforge.fused_qmatmul", scale = 0.25 : f32,
       zero_point = 1 : i64, packed_rhs = true, epilogue = "bias_relu"}
      : (tensor<7x9xf32>, tensor<11x9xf32>, tensor<11xf32>) -> tensor<7x11xf32>
    func.return %o : tensor<7x11xf32>
  }
}
"#;
    let qmm_p_mod = parse_mlir(qmm_packed_mlir).expect("parse qmm_packed");
    let qmm_p_par = generate_code_with_config(&qmm_p_mod, CodegenTarget::C, &par_tiled)
        .expect("emit qmm_p par");
    let p_n_pos = qmm_p_par
        .find("for (int n = n0; n < n_end; ++n)")
        .expect("n loop");
    assert!(
        qmm_p_par[p_n_pos..].contains("for (int k = k0; k < k_end; ++k)")
            && qmm_p_par.contains("[n * 9 + k]")
    );
    for (label, cfg) in [
        ("seq", &seq_cfg),
        ("par_untiled", &par_untiled),
        ("par_tiled", &par_tiled),
    ] {
        let code =
            generate_code_with_config(&qmm_p_mod, CodegenTarget::C, cfg).expect("emit qmm_p");
        let pid = std::process::id();
        let harness = format!(
            "#include <stdio.h>\n{code}\n\
             int main(void) {{\n\
               float a[63], w[99], b[11], o[77];\n\
               for (int i = 0; i < 63; ++i) a[i] = (float)(i % 7 - 3) * 0.25f;\n\
               for (int i = 0; i < 99; ++i) w[i] = (float)(i % 9 - 4);\n\
               for (int i = 0; i < 11; ++i) b[i] = (float)(i - 5) * 0.1f;\n\
               forward(a, w, b, o);\n\
               for (int i = 0; i < 77; ++i) printf(\"%.6f \", o[i]);\n\
               return 0;\n\
             }}\n"
        );
        let c_file = std::env::temp_dir().join(format!("cf_qmm_p_{label}_{pid}.c"));
        let bin_file = std::env::temp_dir().join(format!("cf_qmm_p_{label}_{pid}.out"));
        std::fs::write(&c_file, harness).expect("write qmm_p c");
        let mut cmd = std::process::Command::new("cc");
        cmd.args(["-std=c99", "-O2", "-Wall", "-Werror"]);
        if cfg.uses_openmp_parallel() {
            cmd.arg("-fopenmp");
        }
        let comp = cmd
            .args([
                "-o",
                bin_file.to_str().expect("bin"),
                c_file.to_str().expect("c"),
                "-lm",
            ])
            .output()
            .expect("cc qmm_p");
        let _ = std::fs::remove_file(&c_file);
        assert!(
            comp.status.success(),
            "qmm_p {label} cc failed: {}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = std::process::Command::new(&bin_file)
            .output()
            .expect("run qmm_p");
        let _ = std::fs::remove_file(&bin_file);
        assert!(run.status.success(), "qmm_p {label} run failed");
        let actual: Vec<f32> = String::from_utf8_lossy(&run.stdout)
            .split_whitespace()
            .map(|s| s.parse::<f32>().expect("parse qmm_p float"))
            .collect();
        assert_eq!(actual.len(), 77);
        for m in 0..7 {
            for n in 0..11 {
                let mut acc = 0.0_f32;
                for k in 0..9 {
                    let av = ((m * 9 + k) % 7) as f32 * 0.25 - 0.75;
                    let wv = (((n * 9 + k) % 9) as i32 - 4 - 1) as f32 * 0.25;
                    acc += av * wv;
                }
                let exp = (acc + (n as f32 - 5.0) * 0.1).max(0.0);
                assert!(
                    (actual[m * 11 + n] - exp).abs() < 1e-4,
                    "qmm_p {label} [{m},{n}]: actual={} exp={exp}",
                    actual[m * 11 + n]
                );
            }
        }
    }

    // 3. fused_gated_mlp (unpacked m->k->n vs packed_rhs m->n->k, swiglu and geglu)
    let mlp_unpacked_mlir = r#"
module @mlp_unpacked {
  func.func @forward(%x: tensor<7x9xf32>, %w: tensor<9x22xf32>) -> tensor<7x11xf32> {
    %o = stablehlo.composite %x, %w
      {name = "castforge.fused_gated_mlp", activation = "swiglu"}
      : (tensor<7x9xf32>, tensor<9x22xf32>) -> tensor<7x11xf32>
    func.return %o : tensor<7x11xf32>
  }
}
"#;
    let mlp_u_mod = parse_mlir(mlp_unpacked_mlir).expect("parse mlp_unpacked");
    let mlp_u_seq =
        generate_code_with_config(&mlp_u_mod, CodegenTarget::C, &seq_cfg).expect("emit mlp_u seq");
    let mlp_u_par = generate_code_with_config(&mlp_u_mod, CodegenTarget::C, &par_tiled)
        .expect("emit mlp_u par");
    assert!(!mlp_u_seq.contains("#pragma omp parallel for"));
    assert!(mlp_u_par.contains("#pragma omp parallel for collapse(2)"));
    assert!(mlp_u_par.contains("for (int m0 = 0; m0 < 7; m0 += 4)"));
    assert!(mlp_u_par.contains("for (int n0 = 0; n0 < 11; n0 += 8)"));
    let mk_pos = mlp_u_par
        .find("for (int k = k0; k < k_end; ++k)")
        .expect("mlp k loop");
    assert!(
        mlp_u_par[mk_pos..].contains("for (int n = n0; n < n_end; ++n)")
            && mlp_u_par.contains("[k * 22 + n]")
    );
    for cfg in [&seq_cfg, &par_untiled, &par_tiled] {
        let res = jit_execute_and_benchmark(&mlp_u_mod, CodegenTarget::C, cfg, 1, 2)
            .expect("jit mlp_unpacked");
        assert!(res.numerics_verified && res.max_abs_diff < 1e-3);
    }

    let mlp_packed_mlir = r#"
module @mlp_packed {
  func.func @forward(%x: tensor<7x9xf32>, %w: tensor<22x9xf32>) -> tensor<7x11xf32> {
    %o = stablehlo.composite %x, %w
      {name = "castforge.fused_gated_mlp", activation = "geglu", packed_rhs = true}
      : (tensor<7x9xf32>, tensor<22x9xf32>) -> tensor<7x11xf32>
    func.return %o : tensor<7x11xf32>
  }
}
"#;
    let mlp_p_mod = parse_mlir(mlp_packed_mlir).expect("parse mlp_packed");
    let mlp_p_par = generate_code_with_config(&mlp_p_mod, CodegenTarget::C, &par_tiled)
        .expect("emit mlp_p par");
    let mp_n_pos = mlp_p_par
        .find("for (int n = n0; n < n_end; ++n)")
        .expect("mlp n loop");
    assert!(
        mlp_p_par[mp_n_pos..].contains("for (int k = k0; k < k_end; ++k)")
            && mlp_p_par.contains("[n * 9 + k]")
    );
    for cfg in [&seq_cfg, &par_untiled, &par_tiled] {
        let res = jit_execute_and_benchmark(&mlp_p_mod, CodegenTarget::C, cfg, 1, 2)
            .expect("jit mlp_packed");
        assert!(res.numerics_verified && res.max_abs_diff < 1e-3);
    }

    // 4. fused_residual_rmsnorm & fused_layernorm
    let rms_mlir = r#"
module @rms_omp {
  func.func @forward(
    %x: tensor<16x32xf32>, %r: tensor<16x32xf32>, %w: tensor<32xf32>
  ) -> tensor<16x32xf32> {
    %o = stablehlo.composite %x, %r, %w
      {name = "castforge.fused_residual_rmsnorm", epsilon = 1.0e-5 : f32}
      : (tensor<16x32xf32>, tensor<16x32xf32>, tensor<32xf32>) -> tensor<16x32xf32>
    func.return %o : tensor<16x32xf32>
  }
}
"#;
    let rms_mod = parse_mlir(rms_mlir).expect("parse rms_omp");
    let rms_seq =
        generate_code_with_config(&rms_mod, CodegenTarget::C, &seq_cfg).expect("emit rms seq");
    let rms_par =
        generate_code_with_config(&rms_mod, CodegenTarget::C, &par_tiled).expect("emit rms par");
    assert!(!rms_seq.contains("#pragma omp parallel for"));
    assert!(rms_par.contains("#pragma omp parallel for schedule(static)"));
    let res = jit_execute_and_benchmark(&rms_mod, CodegenTarget::C, &par_tiled, 1, 2)
        .expect("jit rms_omp");
    assert!(res.numerics_verified && res.max_abs_diff < 1e-3);

    let ln_mlir = r#"
module @ln_omp {
  func.func @forward(
    %x: tensor<16x32xf32>, %g: tensor<32xf32>, %b: tensor<32xf32>
  ) -> tensor<16x32xf32> {
    %o = stablehlo.composite %x, %g, %b
      {name = "castforge.fused_layernorm", epsilon = 1.0e-5 : f32}
      : (tensor<16x32xf32>, tensor<32xf32>, tensor<32xf32>) -> tensor<16x32xf32>
    func.return %o : tensor<16x32xf32>
  }
}
"#;
    let ln_mod = parse_mlir(ln_mlir).expect("parse ln_omp");
    let ln_seq =
        generate_code_with_config(&ln_mod, CodegenTarget::C, &seq_cfg).expect("emit ln seq");
    let ln_par =
        generate_code_with_config(&ln_mod, CodegenTarget::C, &par_tiled).expect("emit ln par");
    assert!(!ln_seq.contains("#pragma omp parallel for"));
    assert!(ln_par.contains("#pragma omp parallel for schedule(static)"));
    let res =
        jit_execute_and_benchmark(&ln_mod, CodegenTarget::C, &par_tiled, 1, 2).expect("jit ln_omp");
    assert!(res.numerics_verified && res.max_abs_diff < 1e-3);

    // 5. 4D NHWC stablehlo.convolution (standard and grouped)
    let conv_std_mlir = r#"
module @conv_std_omp {
  func.func @forward(
    %x: tensor<2x6x6x5xf32>, %w: tensor<3x3x5x13xf32>
  ) -> tensor<2x4x4x13xf32> {
    %y = "stablehlo.convolution"(%x, %w) {
      window_strides = array<i64: 1, 1>,
      padding = array<i64: 0, 0, 0, 0>
    } : (tensor<2x6x6x5xf32>, tensor<3x3x5x13xf32>) -> tensor<2x4x4x13xf32>
    func.return %y : tensor<2x4x4x13xf32>
  }
}
"#;
    let conv_std_mod = parse_mlir(conv_std_mlir).expect("parse conv_std_omp");
    let conv_seq = generate_code_with_config(&conv_std_mod, CodegenTarget::C, &seq_cfg)
        .expect("emit conv seq");
    let conv_par = generate_code_with_config(&conv_std_mod, CodegenTarget::C, &par_tiled)
        .expect("emit conv par");
    assert!(!conv_seq.contains("#pragma omp parallel for"));
    assert!(conv_par.contains("#pragma omp parallel for collapse(2)"));
    assert!(conv_par.contains("for (int co0 = 0; co0 < 13; co0 += 8)"));
    assert!(conv_par.contains("acc_tile[ct] += in_val * "));
    assert!(conv_par.contains("[w_base + ct];"));
    for cfg in [&seq_cfg, &par_tiled] {
        let res = jit_execute_and_benchmark(&conv_std_mod, CodegenTarget::C, cfg, 1, 2)
            .expect("jit conv_std_omp");
        assert!(res.numerics_verified && res.max_abs_diff < 1e-3);
    }

    let conv_grp_mlir = r#"
module @conv_grp_omp {
  func.func @forward(
    %x: tensor<2x5x5x6xf32>, %w: tensor<3x3x3x10xf32>
  ) -> tensor<2x5x5x10xf32> {
    %y = "stablehlo.convolution"(%x, %w) {
      window_strides = array<i64: 1, 1>,
      padding = array<i64: 1, 1, 1, 1>,
      feature_group_count = 2 : i64
    } : (tensor<2x5x5x6xf32>, tensor<3x3x3x10xf32>) -> tensor<2x5x5x10xf32>
    func.return %y : tensor<2x5x5x10xf32>
  }
}
"#;
    let conv_grp_mod = parse_mlir(conv_grp_mlir).expect("parse conv_grp_omp");
    let res = jit_execute_and_benchmark(&conv_grp_mod, CodegenTarget::C, &par_tiled, 1, 2)
        .expect("jit conv_grp_omp");
    assert!(res.numerics_verified && res.max_abs_diff < 1e-3);
}

#[test]
fn test_c99_fused_attention_openmp_per_thread_heap_o_acc() {
    use castforge::codegen::{CodegenTarget, TargetConfig, generate_code_with_config};
    use std::process::Command;

    let large_mlir = concat!(
        "module @large_attn_omp {\n",
        "  func.func @forward(\n",
        "    %q: tensor<4x2xf32>, %k: tensor<2x4xf32>, %v: tensor<4x70000xf32>\n",
        "  ) -> tensor<4x70000xf32> {\n",
        "    %o = stablehlo.composite %q, %k, %v\n",
        "      {name = \"castforge.fused_attention\", scale = 0.5 : f32}\n",
        "      : (tensor<4x2xf32>, tensor<2x4xf32>, tensor<4x70000xf32>)\n",
        "      -> tensor<4x70000xf32>\n",
        "    func.return %o : tensor<4x70000xf32>\n",
        "  }\n",
        "}\n",
    );
    let large_mod = parse_mlir(large_mlir).expect("parse large_attn_omp");
    let cfg = TargetConfig::default().with_parallel(true);
    let c_code =
        generate_code_with_config(&large_mod, CodegenTarget::C, &cfg).expect("emit large_attn_omp");
    let omp_pos = c_code
        .find("#pragma omp parallel for schedule(static)")
        .expect("omp pragma");
    let loop_pos = c_code[omp_pos..]
        .find("for (int r = 0; r < 4; ++r) {")
        .expect("r loop");
    let after_loop = &c_code[omp_pos + loop_pos..];
    assert!(after_loop.contains("float* o_acc = (float*)calloc(70000, sizeof(float));"));
    assert!(after_loop.contains("if (o_acc) {"));
    assert!(after_loop.contains("free(o_acc);"));
    let loop_end = after_loop.find("free(arena);").unwrap_or(after_loop.len());
    assert!(
        !after_loop[..loop_end].contains("return;"),
        "OpenMP structured block must not contain early return"
    );

    if Command::new("cc").arg("--version").output().is_ok() {
        let q: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) * 0.4).collect();
        let k: Vec<f32> = (0..8).map(|i| (i as f32 - 2.0) * 0.3).collect();
        let mut v = vec![0.0_f32; 4 * 70_000];
        for row in 0..4 {
            for d in 0..70_000 {
                v[row * 70_000 + d] = (row as f32 + 1.0) + (d % 7) as f32 * 0.25;
            }
        }
        let expected = &evaluate_module(&large_mod, &[q, k, v]).expect("eval large_attn_omp")[0];
        let pid = std::process::id();
        let harness = format!(
            "#include <stdio.h>\n{c_code}\n\
             int main(void) {{\n\
               float q[8];\n\
               float k[8];\n\
               for (int i = 0; i < 8; ++i) {{\n\
                 q[i] = ((float)i - 3.5f) * 0.4f;\n\
                 k[i] = ((float)i - 2.0f) * 0.3f;\n\
               }}\n\
               float* v = (float*)calloc(280000, sizeof(float));\n\
               float* out = (float*)calloc(280000, sizeof(float));\n\
               if (!v || !out) return 1;\n\
               for (int r = 0; r < 4; ++r) {{\n\
                 for (int d = 0; d < 70000; ++d) {{\n\
                   v[r * 70000 + d] = (float)(r + 1) + (float)(d % 7) * 0.25f;\n\
                 }}\n\
               }}\n\
               forward(q, k, v, out);\n\
               printf(\"%.5f %.5f %.5f %.5f\\n\",\n\
                      out[0], out[69999], out[140000], out[279999]);\n\
               free(v);\n\
               free(out);\n\
               return 0;\n\
             }}\n"
        );
        let c_file = std::env::temp_dir().join(format!("cf_attn_omp_heap_{pid}.c"));
        let bin_file = std::env::temp_dir().join(format!("cf_attn_omp_heap_{pid}.out"));
        std::fs::write(&c_file, harness).expect("write attn omp c");
        let comp = Command::new("cc")
            .args([
                "-std=c99",
                "-O2",
                "-fopenmp",
                "-Wall",
                "-Werror",
                "-o",
                bin_file.to_str().expect("bin"),
                c_file.to_str().expect("c"),
                "-lm",
            ])
            .output()
            .expect("cc attn omp");
        let _ = std::fs::remove_file(&c_file);
        assert!(
            comp.status.success(),
            "large_attn_omp cc failed: {}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = Command::new(&bin_file).output().expect("run attn omp");
        let _ = std::fs::remove_file(&bin_file);
        assert!(run.status.success(), "large_attn_omp binary failed");
        let nums: Vec<f32> = String::from_utf8_lossy(&run.stdout)
            .split_whitespace()
            .map(|s| s.parse::<f32>().expect("parse float"))
            .collect();
        assert_eq!(nums.len(), 4);
        for (actual, exp) in [
            (nums[0], expected[0]),
            (nums[1], expected[69_999]),
            (nums[2], expected[140_000]),
            (nums[3], expected[279_999]),
        ] {
            assert!(
                (actual - exp).abs() < 1e-3,
                "omp heap mismatch: actual={actual}, expected={exp}"
            );
        }
    }
}

#[test]
fn test_rust_composites_and_conv2d_cache_tiling_and_blocked_softmax() {
    use castforge::codegen::{
        CodegenTarget, TargetConfig, generate_code_with_config, jit_execute_and_benchmark,
    };
    use std::process::Command;

    let tiled_cfg = TargetConfig {
        tile_m: 4,
        tile_n: 8,
        tile_k: 4,
        ..Default::default()
    };
    let untiled_cfg = TargetConfig::default();

    // 1. fused_attention (seq_kv = 80 > 64 -> 2 KV tiles, mask, k_transposed = true)
    let attn_mlir = r#"
module @rust_attn_blocked {
  func.func @forward(
    %q: tensor<6x8xf32>,
    %k: tensor<80x8xf32>,
    %v: tensor<80x10xf32>,
    %m: tensor<6x80xf32>
  ) -> tensor<6x10xf32> {
    %o = stablehlo.composite %q, %k, %v, %m
      {name = "castforge.fused_attention", scale = 0.25 : f32, k_transposed = true}
      : (tensor<6x8xf32>, tensor<80x8xf32>, tensor<80x10xf32>, tensor<6x80xf32>)
      -> tensor<6x10xf32>
    func.return %o : tensor<6x10xf32>
  }
}
"#;
    let attn_mod = parse_mlir(attn_mlir).expect("parse rust_attn_blocked");
    let attn_rs = generate_code_with_config(&attn_mod, CodegenTarget::Rust, &untiled_cfg)
        .expect("emit rust attn");
    assert!(attn_rs.contains("kv_tile=64"));
    assert!(attn_rs.contains("let mut s_tile = [0.0_f32; 64];"));
    assert!(attn_rs.contains("for c0 in (0..80).step_by(64)"));
    assert!(attn_rs.contains("if c0 > 0 {"));
    assert!(attn_rs.contains("o_acc[d] *= alpha;"));
    assert!(!attn_rs.contains("unsafe "));
    assert!(!attn_rs.contains(".unwrap()"));
    let res = jit_execute_and_benchmark(&attn_mod, CodegenTarget::Rust, &untiled_cfg, 1, 2)
        .expect("jit rust attn_blocked");
    assert!(res.numerics_verified && res.max_abs_diff < 1e-3);

    // Large d_v > STACK_ARENA_MAX_ELEMS must not stack-allocate o_acc.
    let large_attn_mlir = r#"
module @rust_large_attn {
  func.func @forward(
    %q: tensor<2x4xf32>, %k: tensor<4x4xf32>, %v: tensor<4x70000xf32>
  ) -> tensor<2x70000xf32> {
    %o = stablehlo.composite %q, %k, %v
      {name = "castforge.fused_attention", scale = 0.5 : f32, k_transposed = true}
      : (tensor<2x4xf32>, tensor<4x4xf32>, tensor<4x70000xf32>) -> tensor<2x70000xf32>
    func.return %o : tensor<2x70000xf32>
  }
}
"#;
    let large_attn_mod = parse_mlir(large_attn_mlir).expect("parse rust_large_attn");
    let large_attn_rs =
        generate_code_with_config(&large_attn_mod, CodegenTarget::Rust, &untiled_cfg)
            .expect("emit rust large attn");
    assert!(!large_attn_rs.contains("let mut o_acc = [0.0_f32; 70000];"));
    assert!(large_attn_rs.contains("let mut s_tile = [0.0_f32; 4];"));
    assert!(!large_attn_rs.contains("unsafe "));
    assert!(!large_attn_rs.contains(".unwrap()"));

    // 2. fused_qmatmul (unpacked m->k->n vs packed_rhs m->n->k, tiled and untiled)
    let qmm_unpacked_mlir = r#"
module @rust_qmm_unpacked {
  func.func @forward(
    %a: tensor<7x9xf32>, %w: tensor<9x11xf32>, %b: tensor<11xf32>
  ) -> tensor<7x11xf32> {
    %o = stablehlo.composite %a, %w, %b
      {name = "castforge.fused_qmatmul", scale = 0.25 : f32,
       zero_point = 1 : i64, epilogue = "bias_gelu"}
      : (tensor<7x9xf32>, tensor<9x11xf32>, tensor<11xf32>) -> tensor<7x11xf32>
    func.return %o : tensor<7x11xf32>
  }
}
"#;
    let qmm_u_mod = parse_mlir(qmm_unpacked_mlir).expect("parse rust_qmm_unpacked");
    let qmm_u_tiled = generate_code_with_config(&qmm_u_mod, CodegenTarget::Rust, &tiled_cfg)
        .expect("emit rust qmm_u tiled");
    assert!(qmm_u_tiled.contains("for m0 in (0..7).step_by(4)"));
    assert!(qmm_u_tiled.contains("for n0 in (0..11).step_by(8)"));
    assert!(qmm_u_tiled.contains("for k0 in (0..9).step_by(4)"));
    let k_pos = qmm_u_tiled.find("for k in k0..k_end").expect("k loop");
    let n_pos = qmm_u_tiled[k_pos..]
        .find("for n in n0..n_end")
        .expect("inner n loop");
    assert!(n_pos > 0 && qmm_u_tiled.contains("[k * 11 + n]"));
    assert!(!qmm_u_tiled.contains("unsafe ") && !qmm_u_tiled.contains(".unwrap()"));

    for (label, cfg) in [("untiled", &untiled_cfg), ("tiled", &tiled_cfg)] {
        let code =
            generate_code_with_config(&qmm_u_mod, CodegenTarget::Rust, cfg).expect("emit qmm_u");
        let pid = std::process::id();
        let harness = format!(
            "{code}\n\
             fn main() {{\n\
               let mut a = [0.0_f32; 63];\n\
               let mut w = [0.0_f32; 99];\n\
               let mut b = [0.0_f32; 11];\n\
               for i in 0..63 {{ a[i] = ((i % 7) as i32 - 3) as f32 * 0.25; }}\n\
               for i in 0..99 {{ w[i] = ((i % 9) as i32 - 4) as f32; }}\n\
               for i in 0..11 {{ b[i] = (i as i32 - 5) as f32 * 0.1; }}\n\
               let o = forward(&a, &w, &b);\n\
               for v in o {{ print!(\"{{v:.6}} \"); }}\n\
             }}\n"
        );
        let rs_file = std::env::temp_dir().join(format!("cf_rust_qmm_u_{label}_{pid}.rs"));
        let bin_file = std::env::temp_dir().join(format!("cf_rust_qmm_u_{label}_{pid}.out"));
        std::fs::write(&rs_file, harness).expect("write qmm_u rs");
        let comp = Command::new("rustc")
            .args([
                "--edition=2024",
                "-C",
                "opt-level=2",
                "-o",
                bin_file.to_str().expect("bin"),
                rs_file.to_str().expect("rs"),
            ])
            .output()
            .expect("rustc qmm_u");
        let _ = std::fs::remove_file(&rs_file);
        assert!(
            comp.status.success(),
            "rust qmm_u {label} rustc failed: {}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = Command::new(&bin_file).output().expect("run qmm_u");
        let _ = std::fs::remove_file(&bin_file);
        assert!(run.status.success(), "rust qmm_u {label} run failed");
        let actual: Vec<f32> = String::from_utf8_lossy(&run.stdout)
            .split_whitespace()
            .map(|s| s.parse::<f32>().expect("parse qmm_u float"))
            .collect();
        assert_eq!(actual.len(), 77);
        for m in 0..7 {
            for n in 0..11 {
                let mut acc = 0.0_f32;
                for k in 0..9 {
                    let av = ((m * 9 + k) % 7) as f32 * 0.25 - 0.75;
                    let wv = (((k * 11 + n) % 9) as i32 - 4 - 1) as f32 * 0.25;
                    acc += av * wv;
                }
                let q = acc + (n as f32 - 5.0) * 0.1;
                let exp =
                    0.5 * q * (1.0 + (0.797_884_6_f32 * (q + 0.044715_f32 * q * q * q)).tanh());
                assert!(
                    (actual[m * 11 + n] - exp).abs() < 1e-4,
                    "rust qmm_u {label} [{m},{n}]: actual={} exp={exp}",
                    actual[m * 11 + n]
                );
            }
        }
    }

    let qmm_packed_mlir = r#"
module @rust_qmm_packed {
  func.func @forward(
    %a: tensor<7x9xf32>, %w: tensor<11x9xf32>, %b: tensor<11xf32>
  ) -> tensor<7x11xf32> {
    %o = stablehlo.composite %a, %w, %b
      {name = "castforge.fused_qmatmul", scale = 0.25 : f32,
       zero_point = 1 : i64, packed_rhs = true, epilogue = "bias_relu"}
      : (tensor<7x9xf32>, tensor<11x9xf32>, tensor<11xf32>) -> tensor<7x11xf32>
    func.return %o : tensor<7x11xf32>
  }
}
"#;
    let qmm_p_mod = parse_mlir(qmm_packed_mlir).expect("parse rust_qmm_packed");
    let qmm_p_tiled = generate_code_with_config(&qmm_p_mod, CodegenTarget::Rust, &tiled_cfg)
        .expect("emit rust qmm_p tiled");
    let p_n_pos = qmm_p_tiled.find("for n in n0..n_end").expect("n loop");
    assert!(
        qmm_p_tiled[p_n_pos..].contains("for k in k0..k_end")
            && qmm_p_tiled.contains("[n * 9 + k]")
    );
    for (label, cfg) in [("untiled", &untiled_cfg), ("tiled", &tiled_cfg)] {
        let code =
            generate_code_with_config(&qmm_p_mod, CodegenTarget::Rust, cfg).expect("emit qmm_p");
        let pid = std::process::id();
        let harness = format!(
            "{code}\n\
             fn main() {{\n\
               let mut a = [0.0_f32; 63];\n\
               let mut w = [0.0_f32; 99];\n\
               let mut b = [0.0_f32; 11];\n\
               for i in 0..63 {{ a[i] = ((i % 7) as i32 - 3) as f32 * 0.25; }}\n\
               for i in 0..99 {{ w[i] = ((i % 9) as i32 - 4) as f32; }}\n\
               for i in 0..11 {{ b[i] = (i as i32 - 5) as f32 * 0.1; }}\n\
               let o = forward(&a, &w, &b);\n\
               for v in o {{ print!(\"{{v:.6}} \"); }}\n\
             }}\n"
        );
        let rs_file = std::env::temp_dir().join(format!("cf_rust_qmm_p_{label}_{pid}.rs"));
        let bin_file = std::env::temp_dir().join(format!("cf_rust_qmm_p_{label}_{pid}.out"));
        std::fs::write(&rs_file, harness).expect("write qmm_p rs");
        let comp = Command::new("rustc")
            .args([
                "--edition=2024",
                "-C",
                "opt-level=2",
                "-o",
                bin_file.to_str().expect("bin"),
                rs_file.to_str().expect("rs"),
            ])
            .output()
            .expect("rustc qmm_p");
        let _ = std::fs::remove_file(&rs_file);
        assert!(
            comp.status.success(),
            "rust qmm_p {label} rustc failed: {}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = Command::new(&bin_file).output().expect("run qmm_p");
        let _ = std::fs::remove_file(&bin_file);
        assert!(run.status.success(), "rust qmm_p {label} run failed");
        let actual: Vec<f32> = String::from_utf8_lossy(&run.stdout)
            .split_whitespace()
            .map(|s| s.parse::<f32>().expect("parse qmm_p float"))
            .collect();
        assert_eq!(actual.len(), 77);
        for m in 0..7 {
            for n in 0..11 {
                let mut acc = 0.0_f32;
                for k in 0..9 {
                    let av = ((m * 9 + k) % 7) as f32 * 0.25 - 0.75;
                    let wv = (((n * 9 + k) % 9) as i32 - 4 - 1) as f32 * 0.25;
                    acc += av * wv;
                }
                let exp = (acc + (n as f32 - 5.0) * 0.1).max(0.0);
                assert!(
                    (actual[m * 11 + n] - exp).abs() < 1e-4,
                    "rust qmm_p {label} [{m},{n}]: actual={} exp={exp}",
                    actual[m * 11 + n]
                );
            }
        }
    }

    // 3. fused_gated_mlp (unpacked m->k->n vs packed_rhs m->n->k, swiglu and geglu)
    let mlp_unpacked_mlir = r#"
module @rust_mlp_unpacked {
  func.func @forward(%x: tensor<7x9xf32>, %w: tensor<9x22xf32>) -> tensor<7x11xf32> {
    %o = stablehlo.composite %x, %w
      {name = "castforge.fused_gated_mlp", activation = "swiglu"}
      : (tensor<7x9xf32>, tensor<9x22xf32>) -> tensor<7x11xf32>
    func.return %o : tensor<7x11xf32>
  }
}
"#;
    let mlp_u_mod = parse_mlir(mlp_unpacked_mlir).expect("parse rust_mlp_unpacked");
    let mlp_u_tiled = generate_code_with_config(&mlp_u_mod, CodegenTarget::Rust, &tiled_cfg)
        .expect("emit rust mlp_u tiled");
    assert!(mlp_u_tiled.contains("for m0 in (0..7).step_by(4)"));
    assert!(mlp_u_tiled.contains("for n0 in (0..11).step_by(8)"));
    assert!(mlp_u_tiled.contains("let mut gate_tile = [0.0_f32; 32];"));
    assert!(mlp_u_tiled.contains("let mut up_tile = [0.0_f32; 32];"));
    let mk_pos = mlp_u_tiled.find("for k in k0..k_end").expect("mlp k loop");
    assert!(
        mlp_u_tiled[mk_pos..].contains("for n in n0..n_end")
            && mlp_u_tiled.contains("[k * 22 + n]")
    );
    assert!(!mlp_u_tiled.contains("unsafe ") && !mlp_u_tiled.contains(".unwrap()"));
    for cfg in [&untiled_cfg, &tiled_cfg] {
        let res = jit_execute_and_benchmark(&mlp_u_mod, CodegenTarget::Rust, cfg, 1, 2)
            .expect("jit rust mlp_unpacked");
        assert!(res.numerics_verified && res.max_abs_diff < 1e-3);
    }

    let mlp_packed_mlir = r#"
module @rust_mlp_packed {
  func.func @forward(%x: tensor<7x9xf32>, %w: tensor<22x9xf32>) -> tensor<7x11xf32> {
    %o = stablehlo.composite %x, %w
      {name = "castforge.fused_gated_mlp", activation = "geglu", packed_rhs = true}
      : (tensor<7x9xf32>, tensor<22x9xf32>) -> tensor<7x11xf32>
    func.return %o : tensor<7x11xf32>
  }
}
"#;
    let mlp_p_mod = parse_mlir(mlp_packed_mlir).expect("parse rust_mlp_packed");
    let mlp_p_tiled = generate_code_with_config(&mlp_p_mod, CodegenTarget::Rust, &tiled_cfg)
        .expect("emit rust mlp_p tiled");
    let mp_n_pos = mlp_p_tiled.find("for n in n0..n_end").expect("mlp n loop");
    assert!(
        mlp_p_tiled[mp_n_pos..].contains("for k in k0..k_end")
            && mlp_p_tiled.contains("[n * 9 + k]")
    );
    for cfg in [&untiled_cfg, &tiled_cfg] {
        let res = jit_execute_and_benchmark(&mlp_p_mod, CodegenTarget::Rust, cfg, 1, 2)
            .expect("jit rust mlp_packed");
        assert!(res.numerics_verified && res.max_abs_diff < 1e-3);
    }

    // 4. 4D NHWC stablehlo.convolution (standard and grouped, unit-stride co innermost)
    let conv_std_mlir = r#"
module @rust_conv_std {
  func.func @forward(
    %x: tensor<2x6x6x5xf32>, %w: tensor<3x3x5x13xf32>
  ) -> tensor<2x4x4x13xf32> {
    %y = "stablehlo.convolution"(%x, %w) {
      window_strides = array<i64: 1, 1>,
      padding = array<i64: 0, 0, 0, 0>
    } : (tensor<2x6x6x5xf32>, tensor<3x3x5x13xf32>) -> tensor<2x4x4x13xf32>
    func.return %y : tensor<2x4x4x13xf32>
  }
}
"#;
    let conv_std_mod = parse_mlir(conv_std_mlir).expect("parse rust_conv_std");
    let conv_std_rs = generate_code_with_config(&conv_std_mod, CodegenTarget::Rust, &untiled_cfg)
        .expect("emit rust conv_std");
    let ci_pos = conv_std_rs.find("for ci in 0..5").expect("conv ci loop");
    assert!(conv_std_rs[ci_pos..].contains("for co in 0..13"));
    assert!(conv_std_rs.contains("[w_base + co]"));
    assert!(conv_std_rs.contains("[out_base + co] += in_val *"));
    assert!(!conv_std_rs.contains("unsafe ") && !conv_std_rs.contains(".unwrap()"));
    let res = jit_execute_and_benchmark(&conv_std_mod, CodegenTarget::Rust, &untiled_cfg, 1, 2)
        .expect("jit rust conv_std");
    assert!(res.numerics_verified && res.max_abs_diff < 1e-3);

    let conv_grp_mlir = r#"
module @rust_conv_grp {
  func.func @forward(
    %x: tensor<2x5x5x6xf32>, %w: tensor<3x3x3x10xf32>
  ) -> tensor<2x5x5x10xf32> {
    %y = "stablehlo.convolution"(%x, %w) {
      window_strides = array<i64: 1, 1>,
      padding = array<i64: 1, 1, 1, 1>,
      feature_group_count = 2 : i64
    } : (tensor<2x5x5x6xf32>, tensor<3x3x3x10xf32>) -> tensor<2x5x5x10xf32>
    func.return %y : tensor<2x5x5x10xf32>
  }
}
"#;
    let conv_grp_mod = parse_mlir(conv_grp_mlir).expect("parse rust_conv_grp");
    let conv_grp_rs = generate_code_with_config(&conv_grp_mod, CodegenTarget::Rust, &untiled_cfg)
        .expect("emit rust conv_grp");
    let g_ci_pos = conv_grp_rs
        .find("for ci in 0..3")
        .expect("grouped conv ci loop");
    assert!(conv_grp_rs.contains("for grp in 0..2"));
    assert!(conv_grp_rs[g_ci_pos..].contains("for co in co_start..co_end"));
    assert!(conv_grp_rs.contains("[w_base + co]"));
    assert!(conv_grp_rs.contains("[out_base + co] += in_val *"));
    let res = jit_execute_and_benchmark(&conv_grp_mod, CodegenTarget::Rust, &untiled_cfg, 1, 2)
        .expect("jit rust conv_grp");
    assert!(res.numerics_verified && res.max_abs_diff < 1e-3);
}
