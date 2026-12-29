use castforge::codegen::{CodegenTarget, generate_code, verify_module_numerics};
use castforge::ir::{parse_mlir, print_mlir};
use castforge::passes::{PassManager, PassRegistry, analyze_roofline};

const SINK_TRANSPOSE_MLIR: &str = r#"
module @sink_transpose_demo {
  func.func @main(%arg0: tensor<2x3xf32>) -> tensor<3x2xf32> {
    %w = stablehlo.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
    %scaled = stablehlo.exponential %w : tensor<2x3xf32>
    %w_t = stablehlo.transpose %scaled, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
    %out = stablehlo.add %arg0, %w : tensor<2x3xf32>
    %out_t = stablehlo.transpose %out, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
    %res = stablehlo.add %w_t, %out_t : tensor<3x2xf32>
    func.return %res : tensor<3x2xf32>
  }
}
"#;

#[test]
fn test_sink_transpose_and_constant_fold() {
    let mut module = parse_mlir(SINK_TRANSPOSE_MLIR).expect("parse sink transpose MLIR");
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(
        &registry,
        "fold-views,simplify-algebraic(mode=constants),dce",
    )
    .expect("valid pipeline");
    let history = pm.run(&mut module).expect("run pipeline");
    assert!(history.iter().any(|r| r.changed));

    let printed = print_mlir(&module);
    // The exponential on constant %w should have had transpose sunk into %w and folded into a
    // 3x2 constant directly without runtime `stablehlo.exponential`.
    assert!(!printed.contains("stablehlo.exponential"));
    assert!(printed.contains("tensor<3x2xf32>"));
}

const FUSE_MATMUL_EPILOGUE_MLIR: &str = r#"
module @fuse_matmul_demo {
  func.func @linear_relu(
    %x: tensor<2x3xf32>,
    %w: tensor<3x4xf32>,
    %bias: tensor<2x4xf32>
  ) -> tensor<2x4xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<2x4xf32>
    %mm = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    %added = stablehlo.add %mm, %bias : tensor<2x4xf32>
    %act = stablehlo.maximum %added, %zero : tensor<2x4xf32>
    func.return %act : tensor<2x4xf32>
  }
}
"#;

#[test]
fn test_fuse_matmul_epilogue_and_codegen() {
    let mut module = parse_mlir(FUSE_MATMUL_EPILOGUE_MLIR).expect("parse matmul epilogue MLIR");
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(&registry, "fuse-gemm(kind=epilogue)")
        .expect("valid pipeline");
    let res = pm.run(&mut module).expect("run fuse-gemm");
    assert!(res[0].changed);
    assert_eq!(res[0].ops_created, 1);
    assert_eq!(res[0].ops_removed, 2);

    let printed = print_mlir(&module);
    assert!(printed.contains("stablehlo.composite"));
    assert!(printed.contains("castforge.fused_matmul_epilogue"));
    assert!(!printed.contains("stablehlo.dot_general"));

    let rust_code = generate_code(&module, CodegenTarget::Rust).expect("rust codegen");
    assert!(rust_code.contains("let val = acc +"));
    assert!(rust_code.contains("val.max("));

    let c_code = generate_code(&module, CodegenTarget::C).expect("c codegen");
    assert!(c_code.contains("fmaxf(val,"));
}

const FOLD_NORM_WEIGHTS_MLIR: &str = r#"
module @fold_norm_demo {
  func.func @norm_linear(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %scale = stablehlo.constant dense<[[2.0, 3.0], [2.0, 3.0]]> : tensor<2x2xf32>
    %w = stablehlo.constant dense<[[1.0, 2.0], [4.0, 5.0]]> : tensor<2x2xf32>
    %normed = stablehlo.multiply %x, %scale : tensor<2x2xf32>
    %out = stablehlo.dot_general %normed, %w, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %out : tensor<2x2xf32>
  }
}
"#;

#[test]
fn test_fold_norm_weights() {
    let mut module = parse_mlir(FOLD_NORM_WEIGHTS_MLIR).expect("parse fold norm MLIR");
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(&registry, "fold-weights").expect("valid pipeline");
    let res = pm.run(&mut module).expect("run fold-weights");
    assert!(res[0].changed);

    let printed = print_mlir(&module);
    // Runtime multiply should be eliminated and absorbed into %w:
    // row 0 scaled by 2.0 -> [2.0, 4.0], row 1 scaled by 3.0 -> [12.0, 15.0]
    assert!(!printed.contains("stablehlo.multiply"));
    assert!(printed.contains("[[2.0, 4.0], [12.0, 15.0]]"));
}

const SOFTMAX_MLIR: &str = r#"
module @softmax_demo {
  func.func @attn_softmax(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %exp = stablehlo.exponential %x : tensor<2x4xf32>
    %sum = stablehlo.reduce %exp, %zero
      {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %denom = stablehlo.broadcast_in_dim %sum, dims = [0]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    %out = stablehlo.divide %exp, %denom : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;

#[test]
fn test_fuse_softmax_and_decompose_composites() {
    let before = parse_mlir(SOFTMAX_MLIR).expect("parse softmax MLIR");
    let mut fused = before.clone();
    let registry = PassRegistry::with_builtin_passes();

    let mut pm = PassManager::from_pipeline_str(&registry, "fuse-norm(kind=softmax)")
        .expect("fuse-norm(kind=softmax) pipeline");
    let res = pm.run(&mut fused).expect("run fuse-norm(kind=softmax)");
    assert!(res[0].changed);

    let printed = print_mlir(&fused);
    assert!(printed.contains("castforge.fused_softmax"));
    assert!(!printed.contains("stablehlo.divide"));

    let rep = verify_module_numerics(&before, &fused, 1e-5).expect("verify softmax numerics");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);

    // Decompose back to primitive StableHLO ops and verify numerical equivalence again
    let mut decomposed = fused.clone();
    let mut dec_pm = PassManager::from_pipeline_str(&registry, "fuse-elementwise(mode=decompose)")
        .expect("decompose pipeline");
    dec_pm.run(&mut decomposed).expect("run decompose");

    let dec_printed = print_mlir(&decomposed);
    assert!(!dec_printed.contains("castforge.fused_softmax"));
    assert!(dec_printed.contains("stablehlo.divide"));

    let rep2 = verify_module_numerics(&before, &decomposed, 1e-5).expect("verify decomposed");
    assert!(rep2.passed);
}

const RMSNORM_MLIR: &str = r#"
module @rmsnorm_demo {
  func.func @rmsnorm(%x: tensor<2x4xf32>, %weight: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %four = stablehlo.constant dense<4.0> : tensor<2xf32>
    %eps = stablehlo.constant dense<0.00001> : tensor<2xf32>
    %sq = stablehlo.multiply %x, %x : tensor<2x4xf32>
    %sum = stablehlo.reduce %sq, %zero
      {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %mean = stablehlo.divide %sum, %four : tensor<2xf32>
    %var_eps = stablehlo.add %mean, %eps : tensor<2xf32>
    %inv_rms = stablehlo.rsqrt %var_eps : tensor<2xf32>
    %inv_bcast = stablehlo.broadcast_in_dim %inv_rms, dims = [0]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    %normed = stablehlo.multiply %x, %inv_bcast : tensor<2x4xf32>
    %scaled = stablehlo.multiply %normed, %weight : tensor<2x4xf32>
    func.return %scaled : tensor<2x4xf32>
  }
}
"#;

#[test]
fn test_fuse_rmsnorm_and_numeric_verification() {
    let before = parse_mlir(RMSNORM_MLIR).expect("parse rmsnorm MLIR");
    let mut fused = before.clone();
    let registry = PassRegistry::with_builtin_passes();

    let mut pm =
        PassManager::from_pipeline_str(&registry, "fuse-norm(kind=rmsnorm)").expect("fuse-norm");
    let res = pm.run(&mut fused).expect("run fuse-norm");
    assert!(res[0].changed);

    let printed = print_mlir(&fused);
    assert!(printed.contains("castforge.fused_rmsnorm"));
    assert!(!printed.contains("stablehlo.rsqrt"));

    let rep = verify_module_numerics(&before, &fused, 1e-5).expect("verify rmsnorm numerics");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);
}

const BAKE_LORA_MLIR: &str = r#"
module @bake_lora_demo {
  func.func @lora_linear(%x: tensor<2x3xf32>) -> tensor<2x2xf32> {
    %w = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]> : tensor<3x2xf32>
    %a = stablehlo.constant dense<[[1.0], [0.5], [2.0]]> : tensor<3x1xf32>
    %b = stablehlo.constant dense<[[2.0, -1.0]]> : tensor<1x2xf32>
    %alpha = stablehlo.constant dense<0.5> : tensor<2x2xf32>
    %base = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
    %xa = stablehlo.dot_general %x, %a, contracting_dims = [1] x [0]
      : (tensor<2x3xf32>, tensor<3x1xf32>) -> tensor<2x1xf32>
    %xab = stablehlo.dot_general %xa, %b, contracting_dims = [1] x [0]
      : (tensor<2x1xf32>, tensor<1x2xf32>) -> tensor<2x2xf32>
    %scaled = stablehlo.multiply %xab, %alpha : tensor<2x2xf32>
    %out = stablehlo.add %base, %scaled : tensor<2x2xf32>
    func.return %out : tensor<2x2xf32>
  }
}
"#;

#[test]
fn test_bake_lora_and_numeric_verification() {
    let before = parse_mlir(BAKE_LORA_MLIR).expect("parse bake lora MLIR");
    let mut baked = before.clone();
    let registry = PassRegistry::with_builtin_passes();

    let mut pm = PassManager::from_pipeline_str(&registry, "merge-weights(method=lora)")
        .expect("merge-weights(method=lora) pipeline");
    let res = pm.run(&mut baked).expect("run bake-lora");
    assert!(res[0].changed);

    let printed = print_mlir(&baked);
    // Only 1 dot_general (`%base`) should remain; `%xa`, `%xab`, `%scaled`, `%out` are eliminated!
    assert_eq!(printed.matches("stablehlo.dot_general").count(), 1);
    assert!(!printed.contains("stablehlo.add"));

    let rep = verify_module_numerics(&before, &baked, 1e-5).expect("verify bake-lora numerics");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);
}

const TASK_ARITHMETIC_MLIR: &str = r#"
module @task_arithmetic_demo {
  func.func @forward(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %w_base = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>
    %w_ft1 = stablehlo.constant dense<[[1.1, 4.0], [5.0, 4.05]]> : tensor<2x2xf32>
    %w_ft2 = stablehlo.constant dense<[[1.05, 3.0], [4.0, 4.02]]> : tensor<2x2xf32>
    %w_task = stablehlo.custom_call %w_base, %w_ft1, %w_ft2
      {call_target_name = "castforge.task_arithmetic"}
      : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %out = stablehlo.dot_general %x, %w_task, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %out : tensor<2x2xf32>
  }
}
"#;

#[test]
fn test_task_arithmetic_and_dare_pruning() {
    let mut module = parse_mlir(TASK_ARITHMETIC_MLIR).expect("parse task arithmetic MLIR");
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(
        &registry,
        "merge-weights(method=dare,lambda=0.5,drop_rate=0.5)",
    )
    .expect("merge-weights(method=dare) pipeline");
    let res = pm.run(&mut module).expect("run task-arithmetic");
    assert!(res[0].changed);

    let printed = print_mlir(&module);
    assert!(!printed.contains("castforge.task_arithmetic"));
    // Smallest 2 deltas ([0,0] and [1,1]) are dropped by DARE (drop_rate=0.5),
    // and surviving deltas ([0,1] and [1,0]) are rescaled by 1/(1-0.5)=2.0 * lambda(0.5) = 1.0:
    // w_task[0,0] = 1.0, w_task[0,1] = 2.0 + (2.0 + 1.0) = 5.0,
    // w_task[1,0] = 3.0 + (2.0 + 1.0) = 6.0, w_task[1,1] = 4.0
    assert!(printed.contains("[[1.0, 5.0], [6.0, 4.0]]"));

    let roof = analyze_roofline(&module, 10.0);
    assert!(roof.total_flops > 0);
    assert!(roof.total_bytes_transferred > 0);
    assert!(roof.arithmetic_intensity > 0.0);
}

const HORIZONTAL_DOT_AND_CANON_MLIR: &str = r#"
module @qkv_horizontal_and_canon {
  func.func @forward(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %wq = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>
    %wk = stablehlo.constant dense<[[0.5, 1.5], [2.5, 3.5]]> : tensor<2x2xf32>
    %c1 = stablehlo.constant dense<2.0> : tensor<2x2xf32>
    %c2 = stablehlo.constant dense<3.0> : tensor<2x2xf32>
    %q = stablehlo.dot_general %x, %wq, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %k = stablehlo.dot_general %x, %wk, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %cat = stablehlo.concatenate %q, %k {dimension = 1}
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
    %slice_q = stablehlo.slice %cat
      {start_indices = [0, 0], limit_indices = [2, 2], strides = [1, 1]}
      : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %bcast = stablehlo.broadcast_in_dim %slice_q, dims = [0, 1]
      : (tensor<2x2xf32>) -> tensor<2x2xf32>
    %add1 = stablehlo.add %c1, %bcast : tensor<2x2xf32>
    %add2 = stablehlo.add %add1, %c2 : tensor<2x2xf32>
    %max_id = stablehlo.maximum %add2, %add2 : tensor<2x2xf32>
    func.return %max_id : tensor<2x2xf32>
  }
}
"#;

#[test]
fn test_horizontal_dot_broadcast_slice_concat_and_reassociation() {
    let before = parse_mlir(HORIZONTAL_DOT_AND_CANON_MLIR).expect("parse horizontal dot MLIR");

    // 1. Test `fuse-gemm(kind=horizontal)` in isolation: merges %q and %k into 1 `dot_general`
    let mut horiz = before.clone();
    let registry = PassRegistry::with_builtin_passes();
    let mut pm_h = PassManager::from_pipeline_str(&registry, "fuse-gemm(kind=horizontal)")
        .expect("fuse-gemm(kind=horizontal) pipeline");
    let res_h = pm_h.run(&mut horiz).expect("run fuse-gemm");
    assert!(res_h[0].changed);
    let printed_h = print_mlir(&horiz);
    assert_eq!(printed_h.matches("stablehlo.dot_general").count(), 1);
    assert!(printed_h.contains("castforge.horizontal_weights_folded = true"));
    let rep_h =
        verify_module_numerics(&before, &horiz, 1e-5).expect("verify horizontal dot numerics");
    assert!(rep_h.passed, "max_abs_diff = {}", rep_h.max_abs_diff);

    // 2. Test `canonicalize` (`fold-slice-concat`, `fold-broadcast`, `simplify-algebraic`, `dce`)
    let mut canon = before.clone();
    let mut pm_c =
        PassManager::from_pipeline_str(&registry, "canonicalize").expect("canonicalize pipeline");
    let res_c = pm_c.run(&mut canon).expect("run canonicalize");
    assert!(res_c[0].changed);
    let printed_c = print_mlir(&canon);
    // `slice_q` folds through `concatenate(%q, %k)` directly to `%q` (killing `%k` and `%cat`),
    // `bcast` is eliminated, `(c1 + q) + c2` reassociates to `q + 5.0`, and `max(x, x)` folds!
    assert!(!printed_c.contains("stablehlo.concatenate"));
    assert!(!printed_c.contains("stablehlo.broadcast_in_dim"));
    assert!(!printed_c.contains("stablehlo.maximum"));
    assert_eq!(printed_c.matches("stablehlo.add").count(), 1);
    assert!(printed_c.contains("dense<5.0>"));

    let rep_c = verify_module_numerics(&before, &canon, 1e-5).expect("verify canonicalize");
    assert!(rep_c.passed, "max_abs_diff = {}", rep_c.max_abs_diff);
}

const CONVERT_AND_HOIST_MLIR: &str = r#"
module @convert_and_hoist {
  func.func @forward(%x: tensor<2x2xf16>) -> tensor<2x2xf16> {
    %widen = stablehlo.convert %x : (tensor<2x2xf16>) -> tensor<2x2xf32>
    %narrow = stablehlo.convert %widen : (tensor<2x2xf32>) -> tensor<2x2xf16>
    %c1 = stablehlo.constant dense<1.0> : tensor<2x2xf16>
    %c2 = stablehlo.constant dense<1.0> : tensor<2x2xf16>
    %sum1 = stablehlo.add %narrow, %c1 : tensor<2x2xf16>
    %sum2 = stablehlo.add %sum1, %c2 : tensor<2x2xf16>
    func.return %sum2 : tensor<2x2xf16>
  }
}
"#;

#[test]
fn test_fold_convert_and_hoist_constants() {
    let mut module = parse_mlir(CONVERT_AND_HOIST_MLIR).expect("parse convert/hoist MLIR");
    let registry = PassRegistry::with_builtin_passes();
    let mut pm =
        PassManager::from_pipeline_str(&registry, "fold-views,cse(hoist_constants=true,licm=true)")
            .expect("fold-views/cse pipeline");
    let res = pm
        .run(&mut module)
        .expect("run fold-views/hoist-constants/licm");
    assert!(res[0].changed);
    assert!(res[1].changed);

    let printed = print_mlir(&module);
    // f16 -> f32 -> f16 round-trip convert is eliminated completely
    assert!(!printed.contains("stablehlo.convert"));
    // Duplicate constant %c2 is deduplicated into %c1
    assert_eq!(printed.matches("stablehlo.constant").count(), 1);
}

const SWIGLU_AND_EPILOGUE_MLIR: &str = r#"
module @swiglu_and_epilogue {
  func.func @forward(%x: tensor<2x2xf32>, %up: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %w = stablehlo.constant dense<[[1.0, 0.5], [-0.5, 2.0]]> : tensor<2x2xf32>
    %b = stablehlo.constant dense<[[0.1, -0.1], [0.2, 0.3]]> : tensor<2x2xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<2x2xf32>
    %one = stablehlo.constant dense<1.0> : tensor<2x2xf32>
    %mm = stablehlo.dot_general %x, %w : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %gate = stablehlo.add %mm, %b : tensor<2x2xf32>
    %neg = stablehlo.subtract %zero, %gate : tensor<2x2xf32>
    %exp = stablehlo.exponential %neg : tensor<2x2xf32>
    %denom = stablehlo.add %exp, %one : tensor<2x2xf32>
    %silu = stablehlo.divide %gate, %denom : tensor<2x2xf32>
    %out = stablehlo.multiply %silu, %up : tensor<2x2xf32>
    func.return %out : tensor<2x2xf32>
  }
}
"#;

#[test]
fn test_fuse_swiglu_and_generalized_matmul_epilogue() {
    let before = parse_mlir(SWIGLU_AND_EPILOGUE_MLIR).expect("parse swiglu MLIR");
    let registry = PassRegistry::with_builtin_passes();

    // 1. Test `fuse-elementwise(mode=swiglu)` + `fuse-gemm(kind=epilogue)` + `decompose-composites`
    let mut swiglu_mod = before.clone();
    let mut pm = PassManager::from_pipeline_str(
        &registry,
        "fuse-elementwise(mode=swiglu),fuse-gemm(kind=epilogue)",
    )
    .expect("swiglu pipeline");
    let res = pm.run(&mut swiglu_mod).expect("run swiglu pipeline");
    assert!(res[0].changed);
    assert!(res[1].changed);

    let printed = print_mlir(&swiglu_mod);
    assert!(printed.contains("castforge.fused_swiglu"));
    assert!(printed.contains("castforge.fused_matmul_epilogue"));

    let rep = verify_module_numerics(&before, &swiglu_mod, 1e-5).expect("verify swiglu numerics");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);

    // Codegen for Rust, C, and WGSL
    for target in [CodegenTarget::Rust, CodegenTarget::C, CodegenTarget::Wgsl] {
        let code = generate_code(&swiglu_mod, target).expect("codegen swiglu");
        assert!(!code.is_empty());
    }

    // Decompose back to primitive ops and verify bit-accuracy
    let mut decomp_mod = swiglu_mod.clone();
    let mut pm_d = PassManager::from_pipeline_str(&registry, "fuse-elementwise(mode=decompose)")
        .expect("decompose pipeline");
    pm_d.run(&mut decomp_mod).expect("run decompose");
    let printed_d = print_mlir(&decomp_mod);
    assert!(!printed_d.contains("stablehlo.composite"));
    let rep_d =
        verify_module_numerics(&before, &decomp_mod, 1e-5).expect("verify decomposed swiglu");
    assert!(rep_d.passed, "max_abs_diff = {}", rep_d.max_abs_diff);

    // 2. Test standalone `fuse-gemm(kind=epilogue)` fusing `dot_general + bias + silu`
    let mut silu_epilogue_mod = before.clone();
    let mut pm_e = PassManager::from_pipeline_str(&registry, "fuse-gemm(kind=epilogue)")
        .expect("fuse-gemm(kind=epilogue) pipeline");
    let res_e = pm_e
        .run(&mut silu_epilogue_mod)
        .expect("run fuse-gemm(kind=epilogue)");
    assert!(res_e[0].changed);
    let printed_e = print_mlir(&silu_epilogue_mod);
    assert!(printed_e.contains("bias_silu"));
    let rep_e =
        verify_module_numerics(&before, &silu_epilogue_mod, 1e-5).expect("verify bias_silu");
    assert!(rep_e.passed, "max_abs_diff = {}", rep_e.max_abs_diff);
}

const SYMBOLIC_DYNAMIC_SHAPES_MLIR: &str = r#"
module @symbolic_dynamic_demo {
  func.func @forward(%x: tensor<Bx6xf32>) -> tensor<?x2xf32> {
    %w = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]> : tensor<3x2xf32>
    %reshaped = stablehlo.reshape %x : (tensor<Bx6xf32>) -> tensor<?x3xf32>
    %out = stablehlo.dot_general %reshaped, %w
      : (tensor<?x3xf32>, tensor<3x2xf32>) -> tensor<?x2xf32>
    func.return %out : tensor<?x2xf32>
  }
}
"#;

#[test]
fn test_specialize_symbolic_and_dynamic_shapes() {
    let mut module = parse_mlir(SYMBOLIC_DYNAMIC_SHAPES_MLIR).expect("parse symbolic/dynamic MLIR");
    let registry = PassRegistry::with_builtin_passes();

    // Bind dim.B=4: `%x` becomes `tensor<4x6xf32>` (24 elements), `%reshaped` (`tensor<?x3xf32>`)
    // infers `? = 24 / 3 = 8` (`tensor<8x3xf32>`), and `%out` becomes `tensor<8x2xf32>`!
    let mut pm = PassManager::from_pipeline_str(&registry, "specialize-shapes(dim.B=4),verify-ir")
        .expect("specialize-shapes pipeline");
    let res = pm.run(&mut module).expect("run specialize-shapes");
    assert!(res[0].changed);

    let printed = print_mlir(&module);
    assert!(!printed.contains('?'));
    assert!(!printed.contains("Bx6"));
    assert!(printed.contains("tensor<4x6xf32>"));
    assert!(printed.contains("tensor<8x3xf32>"));
    assert!(printed.contains("-> tensor<8x2xf32>"));
}

#[test]
fn test_pack_weights_and_unit_stride_codegen() {
    let before = parse_mlir(BAKE_LORA_MLIR).expect("parse mlir for pack-weights");
    let mut packed = before.clone();
    let registry = PassRegistry::with_builtin_passes();

    let mut pm = PassManager::from_pipeline_str(
        &registry,
        "merge-weights(method=lora),fold-weights(mode=pack)",
    )
    .expect("merge-weights(method=lora),fold-weights(mode=pack) pipeline");
    let res = pm.run(&mut packed).expect("run bake-lora,pack-weights");
    assert!(res[0].changed);
    assert!(res[1].changed);

    // Weight shape `[3, 2]` (`tensor<3x2xf32>`) is transposed at compile time to `[2, 3]`
    // (`tensor<2x3xf32>`) and `rhs_contracting_dimensions = array<i64: 1>` (`packed_rhs = true`)
    // is set on `dot_general`!
    let printed = print_mlir(&packed);
    assert!(printed.contains("packed_rhs = true"));
    assert!(printed.contains("rhs_contracting_dimensions = array<i64: 1>"));

    let rep = verify_module_numerics(&before, &packed, 1e-5).expect("verify packed numerics");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);

    // Verify Rust & C99 codegen emit unit-stride `n * 3 + k` instead of column-strided `k * 2 + n`!
    let rust_code = generate_code(&packed, CodegenTarget::Rust).expect("rust codegen packed");
    assert!(rust_code.contains("n * 3 + k"));
    let c_code = generate_code(&packed, CodegenTarget::C).expect("c codegen packed");
    assert!(c_code.contains("n * 3 + k"));
}

const ROPE_AND_GQA_MLIR: &str = r#"
module @rope_gqa_demo {
  func.func @forward(
    %q_in: tensor<2x4xf32>,
    %cos: tensor<2x4xf32>,
    %sin: tensor<2x4xf32>,
    %k_kv: tensor<4x1xf32>,
    %v_kv: tensor<1x4xf32>
  ) -> tensor<2x4xf32> {
    %zero_half = stablehlo.constant dense<0.0> : tensor<2x2xf32>
    %zero_init = stablehlo.constant dense<0.0> : tensor<f32>
    %scale = stablehlo.constant dense<0.5> : tensor<2x2xf32>
    %q_lo = stablehlo.slice %q_in
      {start_indices = [0, 0], limit_indices = [2, 2], strides = [1, 1]}
      : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %q_hi = stablehlo.slice %q_in
      {start_indices = [0, 2], limit_indices = [2, 4], strides = [1, 1]}
      : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %neg_hi = stablehlo.subtract %zero_half, %q_hi : tensor<2x2xf32>
    %q_rot = stablehlo.concatenate %neg_hi, %q_lo {dimension = 1}
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
    %q_cos = stablehlo.multiply %q_in, %cos : tensor<2x4xf32>
    %q_sin = stablehlo.multiply %q_rot, %sin : tensor<2x4xf32>
    %q = stablehlo.add %q_cos, %q_sin : tensor<2x4xf32>

    %k = stablehlo.broadcast_in_dim %k_kv, dims = [0, 1]
      : (tensor<4x1xf32>) -> tensor<4x2xf32>
    %v = stablehlo.broadcast_in_dim %v_kv, dims = [0, 1]
      : (tensor<1x4xf32>) -> tensor<2x4xf32>

    %qk = stablehlo.dot_general %q, %k, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32>
    %scores = stablehlo.multiply %qk, %scale : tensor<2x2xf32>
    %exp = stablehlo.exponential %scores : tensor<2x2xf32>
    %sum = stablehlo.reduce %exp, %zero_init
      {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
    %denom = stablehlo.broadcast_in_dim %sum, dims = [0]
      : (tensor<2xf32>) -> tensor<2x2xf32>
    %probs = stablehlo.divide %exp, %denom : tensor<2x2xf32>
    %out = stablehlo.dot_general %probs, %v, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;

#[test]
fn test_fuse_rope_and_gqa_attention() {
    let before = parse_mlir(ROPE_AND_GQA_MLIR).expect("parse rope+gqa mlir");
    let mut fused = before.clone();
    let registry = PassRegistry::with_builtin_passes();

    let mut pm = PassManager::from_pipeline_str(
        &registry,
        "fuse-attention(kind=rope),fuse-attention(kind=sdpa)",
    )
    .expect("fuse-attention(kind=rope),fuse-attention(kind=sdpa) pipeline");
    let res = pm
        .run(&mut fused)
        .expect("run fuse-attention(kind=rope),fuse-attention(kind=sdpa)");
    assert!(res[0].changed);
    assert!(res[1].changed);

    let printed = print_mlir(&fused);
    assert!(printed.contains("castforge.fused_rope"));
    assert!(printed.contains("castforge.fused_attention"));
    assert!(printed.contains("gqa = true"));

    let rep = verify_module_numerics(&before, &fused, 1e-5).expect("verify rope+gqa numerics");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);

    let rust_code = generate_code(&fused, CodegenTarget::Rust).expect("rust codegen");
    assert!(rust_code.contains("let rot = if c < 2"));
    assert!(rust_code.contains("let mut o_acc = [0.0_f32; 4];"));

    let c_code = generate_code(&fused, CodegenTarget::C).expect("c codegen");
    assert!(c_code.contains("float o_acc[4] = {0};"));

    // Also verify decompose-composites restores primitive RoPE ops
    let mut decomposed = fused.clone();
    let mut dec_pm = PassManager::from_pipeline_str(&registry, "fuse-elementwise(mode=decompose)")
        .expect("decompose pipeline");
    dec_pm.run(&mut decomposed).expect("run decompose");
    let dec_printed = print_mlir(&decomposed);
    assert!(!dec_printed.contains("castforge.fused_rope"));
    assert!(dec_printed.contains("stablehlo.concatenate"));
}

#[test]
fn test_o1_o2_o3_and_llm_opt_presets() {
    let registry = PassRegistry::with_builtin_passes();

    // 1. Test O1 preset on redundant convert/constant/identity graph
    let mut mod_o1 = parse_mlir(CONVERT_AND_HOIST_MLIR).expect("parse o1 mlir");
    let mut pm_o1 = PassManager::from_pipeline_str(&registry, "O1").expect("O1 pipeline");
    let res_o1 = pm_o1.run(&mut mod_o1).expect("run O1");
    assert!(res_o1[0].changed);
    assert!(!print_mlir(&mod_o1).contains("stablehlo.convert"));

    // 2. Test O2 preset on SwiGLU + MatMul epilogue graph
    let before_o2 = parse_mlir(SWIGLU_AND_EPILOGUE_MLIR).expect("parse o2 mlir");
    let mut mod_o2 = before_o2.clone();
    let mut pm_o2 = PassManager::from_pipeline_str(&registry, "O2").expect("O2 pipeline");
    let res_o2 = pm_o2.run(&mut mod_o2).expect("run O2");
    assert!(res_o2[0].changed);
    let printed_o2 = print_mlir(&mod_o2);
    assert!(printed_o2.contains("castforge.fused_swiglu"));
    assert!(printed_o2.contains("castforge.fused_matmul_epilogue"));
    let rep_o2 = verify_module_numerics(&before_o2, &mod_o2, 1e-5).expect("verify O2");
    assert!(rep_o2.passed);

    // 3. Test O3 preset on LoRA + MatMul + weight packing
    let before_o3 = parse_mlir(BAKE_LORA_MLIR).expect("parse o3 mlir");
    let mut mod_o3 = before_o3.clone();
    let mut pm_o3 = PassManager::from_pipeline_str(&registry, "O3").expect("O3 pipeline");
    let res_o3 = pm_o3.run(&mut mod_o3).expect("run O3");
    assert!(res_o3[0].changed);
    let printed_o3 = print_mlir(&mod_o3);
    assert!(printed_o3.contains("packed_rhs = true"));
    let rep_o3 = verify_module_numerics(&before_o3, &mod_o3, 1e-5).expect("verify O3");
    assert!(rep_o3.passed);

    // 4. Test O3(dim.B=4) with symbolic shape specialization
    let mut mod_sym = parse_mlir(SYMBOLIC_DYNAMIC_SHAPES_MLIR).expect("parse sym mlir");
    let mut pm_sym = PassManager::from_pipeline_str(&registry, "O3(dim.B=4)").expect("O3(dim.B=4)");
    let res_sym = pm_sym.run(&mut mod_sym).expect("run O3(dim.B=4)");
    assert!(res_sym[0].changed);
    let printed_sym = print_mlir(&mod_sym);
    assert!(!printed_sym.contains('?'));
    assert!(printed_sym.contains("packed_rhs = true"));
}

const DEQUANT_MATMUL_AND_RESIDUAL_NORM_MLIR: &str = r#"
module @qmatmul_and_res_norm {
  func.func @forward(
    %x: tensor<2x2xf32>,
    %res: tensor<2x2xf32>,
    %rw: tensor<2x2xf32>
  ) -> tensor<2x2xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %two = stablehlo.constant dense<2.0> : tensor<2xf32>
    %eps = stablehlo.constant dense<0.00001> : tensor<2xf32>
    %w = stablehlo.constant dense<[[0.5, -0.25], [0.75, 0.5]]> : tensor<2x2xf32>

    // Residual Add + RMSNorm: h = x + res
    %h = stablehlo.add %x, %res : tensor<2x2xf32>
    %sq = stablehlo.multiply %h, %h : tensor<2x2xf32>
    %sum = stablehlo.reduce %sq, %zero
      {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
    %mean = stablehlo.divide %sum, %two : tensor<2xf32>
    %var = stablehlo.add %mean, %eps : tensor<2xf32>
    %inv = stablehlo.rsqrt %var : tensor<2xf32>
    %inv_b = stablehlo.broadcast_in_dim %inv, dims = [0] : (tensor<2xf32>) -> tensor<2x2xf32>
    %norm0 = stablehlo.multiply %h, %inv_b : tensor<2x2xf32>
    %norm = stablehlo.multiply %norm0, %rw : tensor<2x2xf32>

    %out = stablehlo.dot_general %norm, %w, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %out : tensor<2x2xf32>
  }
}
"#;

const LAYERNORM_GELU_AND_GATED_MLP_MLIR: &str = r#"
module @layernorm_gelu_gated_mlp {
  func.func @forward(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %two = stablehlo.constant dense<2.0> : tensor<2xf32>
    %eps = stablehlo.constant dense<0.00001> : tensor<2xf32>
    %gamma = stablehlo.constant dense<[[1.0, 1.0], [1.0, 1.0]]> : tensor<2x2xf32>
    %beta = stablehlo.constant dense<[[0.1, -0.1], [0.1, -0.1]]> : tensor<2x2xf32>

    // 1. Decomposed LayerNorm(x, gamma, beta)
    %sum_x = stablehlo.reduce %x, %zero
      {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
    %mean_x = stablehlo.divide %sum_x, %two : tensor<2xf32>
    %mean_b = stablehlo.broadcast_in_dim %mean_x, dims = [0] : (tensor<2xf32>) -> tensor<2x2xf32>
    %centered = stablehlo.subtract %x, %mean_b : tensor<2x2xf32>
    %c_sq = stablehlo.multiply %centered, %centered : tensor<2x2xf32>
    %sum_v = stablehlo.reduce %c_sq, %zero
      {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
    %var_x = stablehlo.divide %sum_v, %two : tensor<2xf32>
    %var_eps = stablehlo.add %var_x, %eps : tensor<2xf32>
    %inv_std = stablehlo.rsqrt %var_eps : tensor<2xf32>
    %inv_b = stablehlo.broadcast_in_dim %inv_std, dims = [0] : (tensor<2xf32>) -> tensor<2x2xf32>
    %ln0 = stablehlo.multiply %centered, %inv_b : tensor<2x2xf32>
    %ln1 = stablehlo.multiply %ln0, %gamma : tensor<2x2xf32>
    %ln = stablehlo.add %ln1, %beta : tensor<2x2xf32>

    // 2. Dual Gate/Up projections + GeGLU: gelu(gate) * up
    %wg = stablehlo.constant dense<[[0.5, -0.3], [0.2, 0.4]]> : tensor<2x2xf32>
    %wu = stablehlo.constant dense<[[0.3, 0.6], [-0.4, 0.2]]> : tensor<2x2xf32>
    %gate = stablehlo.dot_general %ln, %wg, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %up = stablehlo.dot_general %ln, %wu, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>

    %half = stablehlo.constant dense<0.5> : tensor<2x2xf32>
    %one = stablehlo.constant dense<1.0> : tensor<2x2xf32>
    %c_k = stablehlo.constant dense<0.79788456> : tensor<2x2xf32>
    %c_a = stablehlo.constant dense<0.044715> : tensor<2x2xf32>
    %g2 = stablehlo.multiply %gate, %gate : tensor<2x2xf32>
    %g3 = stablehlo.multiply %g2, %gate : tensor<2x2xf32>
    %ag3 = stablehlo.multiply %c_a, %g3 : tensor<2x2xf32>
    %poly = stablehlo.add %gate, %ag3 : tensor<2x2xf32>
    %inner = stablehlo.multiply %c_k, %poly : tensor<2x2xf32>
    %th = stablehlo.tanh %inner : tensor<2x2xf32>
    %one_p = stablehlo.add %one, %th : tensor<2x2xf32>
    %half_g = stablehlo.multiply %half, %gate : tensor<2x2xf32>
    %gelu_g = stablehlo.multiply %half_g, %one_p : tensor<2x2xf32>
    %out = stablehlo.multiply %gelu_g, %up : tensor<2x2xf32>
    func.return %out : tensor<2x2xf32>
  }
}
"#;

#[test]
fn test_fuse_dequant_matmul_residual_norm_layernorm_gelu_and_gated_mlp() {
    let registry = PassRegistry::with_builtin_passes();

    // 1. Test `fuse-norm(kind=residual_rmsnorm),quantize(bits=8,min_elements=4),fuse-gemm`
    let mut mod_q = parse_mlir(DEQUANT_MATMUL_AND_RESIDUAL_NORM_MLIR).expect("parse qmatmul mlir");
    let mut pm_q_only =
        PassManager::from_pipeline_str(&registry, "quantize(bits=8,min_elements=4)")
            .expect("quant pipe");
    let mut ref_quantized = mod_q.clone();
    pm_q_only.run(&mut ref_quantized).expect("run quant");

    let mut pm_fuse = PassManager::from_pipeline_str(
        &registry,
        concat!(
            "fuse-norm(kind=residual_rmsnorm),",
            "quantize(bits=8,min_elements=4),",
            "fuse-gemm(kind=dequant)"
        ),
    )
    .expect("fuse-norm,quantize,fuse-gemm");
    let res_fuse = pm_fuse.run(&mut mod_q).expect("run qmatmul+resnorm fusion");
    assert!(res_fuse[0].changed);
    assert!(res_fuse[2].changed);

    let printed_q = print_mlir(&mod_q);
    assert!(printed_q.contains("castforge.fused_residual_rmsnorm"));
    assert!(printed_q.contains("castforge.fused_qmatmul"));
    assert!(!printed_q.contains("stablehlo.uniform_dequantize"));

    let rep_q =
        verify_module_numerics(&ref_quantized, &mod_q, 1e-5).expect("verify qmatmul numerics");
    assert!(rep_q.passed, "max_abs_diff = {}", rep_q.max_abs_diff);

    let rust_q = generate_code(&mod_q, CodegenTarget::Rust).expect("rust qmatmul codegen");
    assert!(rust_q.contains("[qmatmul:on-the-fly dequant"));
    let c_q = generate_code(&mod_q, CodegenTarget::C).expect("c qmatmul codegen");
    assert!(c_q.contains("[qmatmul:on-the-fly dequant"));

    // 2. Test `fuse-norm(kind=layernorm),fuse-elementwise(mode=activations)` (GELU + GeGLU)
    let before_ln = parse_mlir(LAYERNORM_GELU_AND_GATED_MLP_MLIR).expect("parse ln+geglu mlir");
    let mut fused_ln = before_ln.clone();
    let mut pm_ln = PassManager::from_pipeline_str(
        &registry,
        "fuse-norm(kind=layernorm),fuse-elementwise(mode=activations)",
    )
    .expect("fuse-norm,fuse-elementwise(mode=activations)");
    let res_ln = pm_ln.run(&mut fused_ln).expect("run ln+gated_mlp");
    assert!(res_ln[0].changed);
    assert!(res_ln[1].changed);

    let printed_ln = print_mlir(&fused_ln);
    assert!(printed_ln.contains("castforge.fused_layernorm"));
    assert!(printed_ln.contains("castforge.fused_gated_mlp"));
    assert!(printed_ln.contains("activation = \"geglu\""));

    let rep_ln = verify_module_numerics(&before_ln, &fused_ln, 1e-5).expect("verify ln+gated_mlp");
    assert!(rep_ln.passed, "max_abs_diff = {}", rep_ln.max_abs_diff);

    let rust_ln = generate_code(&fused_ln, CodegenTarget::Rust).expect("rust ln+gated_mlp codegen");
    assert!(rust_ln.contains("let mean = sum / 2.0_f32;"));
    assert!(rust_ln.contains("0.79788456_f32"));
    let c_ln = generate_code(&fused_ln, CodegenTarget::C).expect("c ln+gated_mlp codegen");
    assert!(c_ln.contains("float mean = sum / 2.0f;"));
    assert!(c_ln.contains("0.79788456f"));
}

#[test]
fn test_deferred_singleton_horizontal_fusion_and_tensorstore_weight_promotion() {
    // 1. Singleton dot_general with an unparseable DenseElements literal must not be decoded
    //    when no second candidate shares its (lhs, m, k) key.
    let singleton_src = r#"
module @singleton_defer {
  func.func @forward(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %w_bad = stablehlo.constant dense<NOT_PARSED_SINGLETON> : tensor<2x2xf32>
    %y = stablehlo.dot_general %x, %w_bad, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %y : tensor<2x2xf32>
  }
}
"#;
    let mut singleton_mod = parse_mlir(singleton_src).expect("parse singleton");
    // Ensure TensorStore has no entry for %w_bad so any decode attempt would hit the bad literal.
    singleton_mod.tensor_store.remove("%w_bad");
    let registry = PassRegistry::with_builtin_passes();
    let mut pm_horiz =
        PassManager::from_pipeline_str(&registry, "fuse-horizontal-dot").expect("horiz pm");
    let res = pm_horiz
        .run(&mut singleton_mod)
        .expect("run horiz on singleton");
    assert!(!res[0].changed, "singleton dot_general must not fuse");

    // 2. Small inline-origin horizontal fusion + weight packing stays inline (no dangling
    //    dense_resource) and preserves exact f32 numerical outputs in eval and codegen.
    let horiz_src = r#"
module @horiz_pack_inline {
  func.func @forward(%x: tensor<2x3xf32>) -> tensor<2x4xf32> {
    %w1 = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]> : tensor<3x2xf32>
    %w2 = stablehlo.constant dense<[[-1.0, 0.5], [2.0, -0.5], [0.25, 1.5]]> : tensor<3x2xf32>
    %y1 = stablehlo.dot_general %x, %w1, contracting_dims = [1] x [0]
      : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
    %y2 = stablehlo.dot_general %x, %w2, contracting_dims = [1] x [0]
      : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
    %out = stablehlo.concatenate %y1, %y2 {dimension = 1}
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    let before = parse_mlir(horiz_src).expect("parse horiz");
    let mut opt = before.clone();
    let mut pm =
        PassManager::from_pipeline_str(&registry, "fuse-horizontal-dot,fold-weights(mode=pack)")
            .expect("horiz+pack pm");
    let res = pm.run(&mut opt).expect("run horiz+pack");
    assert!(res[0].changed);
    assert!(res[1].changed);

    let printed = print_mlir(&opt);
    assert!(
        !printed.contains("dense_resource<"),
        "small inline-origin constants must stay inline:\n{printed}"
    );
    assert!(printed.contains("packed_rhs = true"));
    let rep = verify_module_numerics(&before, &opt, 1e-6).expect("verify horiz+pack numerics");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);
    let reparsed_inline = parse_mlir(&printed).expect("reparse inline mlir");
    let rep_inline =
        verify_module_numerics(&before, &reparsed_inline, 1e-6).expect("verify reparsed inline");
    assert!(rep_inline.passed);
    for target in [CodegenTarget::Rust, CodegenTarget::C, CodegenTarget::Wgsl] {
        let code = generate_code(&reparsed_inline, target).expect("codegen inline");
        assert!(!code.is_empty());
    }

    // 3. TensorRef-origin horizontal fusion + packing stays in TensorStore and round-trips
    //    through .safetensors binary weights with exact numerical parity.
    let ref_src = r#"
module @horiz_pack_tensorstore {
  func.func @forward(%x: tensor<2x3xf32>) -> tensor<2x4xf32> {
    %w1 = stablehlo.constant dense_resource<w1_res> : tensor<3x2xf32>
    %w2 = stablehlo.constant dense_resource<w2_res> : tensor<3x2xf32>
    %y1 = stablehlo.dot_general %x, %w1, contracting_dims = [1] x [0]
      : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
    %y2 = stablehlo.dot_general %x, %w2, contracting_dims = [1] x [0]
      : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>
    %out = stablehlo.concatenate %y1, %y2 {dimension = 1}
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    let mut ref_before = parse_mlir(ref_src).expect("parse ref horiz");
    let w_ty = castforge::ir::TensorType::new(
        vec![castforge::ir::Dim::Static(3), castforge::ir::Dim::Static(2)],
        castforge::ir::DType::F32,
    );
    ref_before
        .tensor_store
        .insert(castforge::ir::TensorEntry::from_f32(
            "w1_res",
            w_ty.clone(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ));
    ref_before
        .tensor_store
        .insert(castforge::ir::TensorEntry::from_f32(
            "w2_res",
            w_ty,
            vec![-1.0, 0.5, 2.0, -0.5, 0.25, 1.5],
        ));
    let mut ref_opt = ref_before.clone();
    let mut pm_ref =
        PassManager::from_pipeline_str(&registry, "fuse-horizontal-dot,fold-weights(mode=pack)")
            .expect("ref horiz+pack pm");
    let ref_res = pm_ref.run(&mut ref_opt).expect("run ref horiz+pack");
    assert!(ref_res[0].changed);
    assert!(ref_res[1].changed);

    let ref_printed = print_mlir(&ref_opt);
    assert!(
        ref_printed.contains("dense_resource<fused_horiz_w>"),
        "expected dense_resource<fused_horiz_w> in:\n{ref_printed}"
    );
    assert!(ref_printed.contains("packed_rhs = true"));

    let entry = ref_opt
        .tensor_store
        .get("fused_horiz_w")
        .expect("fused_horiz_w in TensorStore");
    let expected_packed: Vec<f32> = vec![
        1.0, 3.0, 5.0, // col 0 of w1
        2.0, 4.0, 6.0, // col 1 of w1
        -1.0, 2.0, 0.25, // col 0 of w2
        0.5, -0.5, 1.5, // col 1 of w2
    ];
    assert_eq!(
        entry.as_f32_slice().expect("f32 slice"),
        expected_packed.as_slice()
    );

    let st_bytes = ref_opt
        .tensor_store
        .to_safetensors_bytes()
        .expect("export safetensors");
    let mut reloaded = parse_mlir(&ref_printed).expect("reparse printed ref mlir");
    reloaded
        .tensor_store
        .load_safetensors_bytes(&st_bytes)
        .expect("reload safetensors");
    let rep_rt = verify_module_numerics(&ref_before, &reloaded, 1e-6).expect("verify reloaded");
    assert!(
        rep_rt.passed,
        "reloaded max_abs_diff = {}",
        rep_rt.max_abs_diff
    );

    for target in [CodegenTarget::Rust, CodegenTarget::C, CodegenTarget::Wgsl] {
        let code = generate_code(&reloaded, target).expect("codegen reloaded");
        assert!(!code.is_empty());
    }
}

#[test]
fn test_o3_promotes_transformed_weights_above_threshold_to_tensor_ref() {
    use castforge::ir::{
        Attribute, DType, Dim, INLINE_WEIGHT_PROMOTION_THRESHOLD, TensorBacking, TensorEntry,
        TensorType, format_dense_f32_literal,
    };

    assert_eq!(INLINE_WEIGHT_PROMOTION_THRESHOLD, 64);

    let make_matrix_lit = |rows: usize, cols: usize, seed: usize| -> String {
        let vals: Vec<f32> = (0..(rows * cols))
            .map(|i| (((i * 7 + seed * 13 + 3) % 19) as f32 - 9.0) * 0.125)
            .collect();
        let shape = vec![Dim::Static(rows as i64), Dim::Static(cols as i64)];
        format_dense_f32_literal(&vals, &shape)
    };

    let registry = PassRegistry::with_builtin_passes();

    // 1. Weights whose transformed size exceeds 64 elements (8x5 + 8x5 -> 8x10 = 80 elems,
    //    plus standalone 10x7 = 70 elems) must be promoted to binary TensorRef entries by O3.
    let w1_large = make_matrix_lit(8, 5, 1);
    let w2_large = make_matrix_lit(8, 5, 2);
    let w3_large = make_matrix_lit(10, 7, 3);
    let large_src = format!(
        r#"
module @o3_promote_large {{
  func.func @forward(%x: tensor<2x8xf32>) -> tensor<2x7xf32> {{
    %w1 = stablehlo.constant dense<{w1_large}> : tensor<8x5xf32>
    %w2 = stablehlo.constant dense<{w2_large}> : tensor<8x5xf32>
    %w3 = stablehlo.constant dense<{w3_large}> : tensor<10x7xf32>
    %y1 = stablehlo.dot_general %x, %w1, contracting_dims = [1] x [0]
      : (tensor<2x8xf32>, tensor<8x5xf32>) -> tensor<2x5xf32>
    %y2 = stablehlo.dot_general %x, %w2, contracting_dims = [1] x [0]
      : (tensor<2x8xf32>, tensor<8x5xf32>) -> tensor<2x5xf32>
    %cat = stablehlo.concatenate %y1, %y2 {{dimension = 1}}
      : (tensor<2x5xf32>, tensor<2x5xf32>) -> tensor<2x10xf32>
    %out = stablehlo.dot_general %cat, %w3, contracting_dims = [1] x [0]
      : (tensor<2x10xf32>, tensor<10x7xf32>) -> tensor<2x7xf32>
    func.return %out : tensor<2x7xf32>
  }}
}}
"#
    );
    let large_before = parse_mlir(&large_src).expect("parse large inline module");
    let mut large_opt = large_before.clone();
    let mut pm_o3 = PassManager::from_pipeline_str(&registry, "O3").expect("O3 pm");
    pm_o3.run(&mut large_opt).expect("run O3 on large module");

    let mut promoted_count = 0usize;
    for op_id in large_opt.live_ops() {
        let op = &large_opt.ops[op_id];
        if !op.is_op("stablehlo", "constant") {
            continue;
        }
        let elems = large_opt.values[op.results[0]]
            .ty
            .as_tensor()
            .and_then(|t| t.num_elements())
            .unwrap_or(0) as usize;
        if elems > INLINE_WEIGHT_PROMOTION_THRESHOLD {
            match op.attributes.get("value") {
                Some(Attribute::TensorRef { key, .. }) => {
                    let entry = large_opt
                        .tensor_store
                        .get(key)
                        .expect("promoted TensorRef key must exist in TensorStore");
                    assert!(
                        matches!(entry.backing, TensorBacking::F32Data(_)),
                        "expected F32Data backing for promoted key `{key}`"
                    );
                    promoted_count += 1;
                }
                other => panic!(
                    "expected Attribute::TensorRef for transformed {elems}-element weight, \
                     got {other:?}"
                ),
            }
        }
    }
    assert!(
        promoted_count >= 2,
        "expected at least 2 promoted weights (> 64 elems), got {promoted_count}"
    );
    let large_printed = print_mlir(&large_opt);
    assert!(
        large_printed.contains("dense_resource<"),
        "O3 must emit dense_resource<...> for > 64-element weights:\n{large_printed}"
    );
    let large_rep =
        verify_module_numerics(&large_before, &large_opt, 1e-5).expect("verify large numerics");
    assert!(
        large_rep.passed,
        "large O3 max_abs_diff = {}",
        large_rep.max_abs_diff
    );
    for target in [CodegenTarget::Rust, CodegenTarget::C, CodegenTarget::Wgsl] {
        let code = generate_code(&large_opt, target).expect("codegen large O3");
        assert!(!code.is_empty());
    }

    // 2. Weights at or below 64 elements (8x4 + 8x4 -> 8x8 = 64 elems) stay inline DenseElements
    //    so printed MLIR remains self-contained without sidecar weights.
    let w1_small = make_matrix_lit(8, 4, 4);
    let w2_small = make_matrix_lit(8, 4, 5);
    let small_src = format!(
        r#"
module @o3_keep_inline_64 {{
  func.func @forward(%x: tensor<2x8xf32>) -> tensor<2x8xf32> {{
    %w1 = stablehlo.constant dense<{w1_small}> : tensor<8x4xf32>
    %w2 = stablehlo.constant dense<{w2_small}> : tensor<8x4xf32>
    %y1 = stablehlo.dot_general %x, %w1, contracting_dims = [1] x [0]
      : (tensor<2x8xf32>, tensor<8x4xf32>) -> tensor<2x4xf32>
    %y2 = stablehlo.dot_general %x, %w2, contracting_dims = [1] x [0]
      : (tensor<2x8xf32>, tensor<8x4xf32>) -> tensor<2x4xf32>
    %out = stablehlo.concatenate %y1, %y2 {{dimension = 1}}
      : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x8xf32>
    func.return %out : tensor<2x8xf32>
  }}
}}
"#
    );
    let small_before = parse_mlir(&small_src).expect("parse 64-elem inline module");
    let mut small_opt = small_before.clone();
    pm_o3.run(&mut small_opt).expect("run O3 on 64-elem module");
    let small_printed = print_mlir(&small_opt);
    assert!(
        !small_printed.contains("dense_resource<"),
        "<= 64-element inline weights must stay inline:\n{small_printed}"
    );
    let small_reparsed = parse_mlir(&small_printed).expect("reparse 64-elem inline MLIR");
    let small_rep = verify_module_numerics(&small_before, &small_reparsed, 1e-5)
        .expect("verify 64-elem inline numerics");
    assert!(
        small_rep.passed,
        "small O3 max_abs_diff = {}",
        small_rep.max_abs_diff
    );

    // 3. Respect TensorStore byte budget cleanly when remaining_bytes() is too small.
    let mut budget_opt = large_before.clone();
    let initial_bytes = budget_opt.tensor_store.materialized_bytes();
    budget_opt.tensor_store.set_max_bytes(initial_bytes + 16);
    pm_o3
        .run(&mut budget_opt)
        .expect("O3 must not fail when TensorStore budget is tight");
    assert!(
        budget_opt.tensor_store.materialized_bytes() <= initial_bytes + 16,
        "TensorStore exceeded max_bytes: {} > {}",
        budget_opt.tensor_store.materialized_bytes(),
        initial_bytes + 16
    );
    budget_opt
        .tensor_store
        .set_max_bytes(large_before.tensor_store.max_bytes());
    let budget_rep = verify_module_numerics(&large_before, &budget_opt, 1e-5)
        .expect("verify budget-limited numerics");
    assert!(
        budget_rep.passed,
        "budget-limited O3 max_abs_diff = {}",
        budget_rep.max_abs_diff
    );

    // 4. Shared TensorRef key across two constants is not overwritten in place while ref_count > 1.
    let shared_src = r#"
module @shared_ref_pack {
  func.func @forward(%x: tensor<2x8xf32>, %z: tensor<2x8xf32>) -> tensor<2x9xf32> {
    %w1 = stablehlo.constant dense_resource<shared_w> : tensor<8x9xf32>
    %w2 = stablehlo.constant dense_resource<shared_w> : tensor<8x9xf32>
    %y1 = stablehlo.dot_general %x, %w1, contracting_dims = [1] x [0]
      : (tensor<2x8xf32>, tensor<8x9xf32>) -> tensor<2x9xf32>
    %y2 = stablehlo.dot_general %z, %w2, contracting_dims = [1] x [0]
      : (tensor<2x8xf32>, tensor<8x9xf32>) -> tensor<2x9xf32>
    %out = stablehlo.add %y1, %y2 : tensor<2x9xf32>
    func.return %out : tensor<2x9xf32>
  }
}
"#;
    let mut shared_before = parse_mlir(shared_src).expect("parse shared ref module");
    let shared_vals: Vec<f32> = (0..72)
        .map(|i| ((i * 5 + 1) % 17) as f32 * 0.1 - 0.8)
        .collect();
    shared_before.tensor_store.insert(TensorEntry::from_f32(
        "shared_w",
        TensorType::new(vec![Dim::Static(8), Dim::Static(9)], DType::F32),
        shared_vals,
    ));
    let mut shared_opt = shared_before.clone();
    let mut pm_pack =
        PassManager::from_pipeline_str(&registry, "fold-weights(mode=pack)").expect("pack pm");
    let pack_res = pm_pack.run(&mut shared_opt).expect("run pack on shared");
    assert!(pack_res[0].changed);
    let shared_rep = verify_module_numerics(&shared_before, &shared_opt, 1e-5)
        .expect("verify shared ref pack numerics");
    assert!(
        shared_rep.passed,
        "shared ref pack max_abs_diff = {}",
        shared_rep.max_abs_diff
    );
}

#[test]
fn test_unified_tensor_store_writeback_and_splat_across_passes() {
    use castforge::ir::{
        Attribute, DType, Dim, TensorBacking, TensorType, format_dense_f32_literal,
    };

    let registry = PassRegistry::with_builtin_passes();

    // 1. QuantizeWeightsPass promotes >64-element inline weights to QuantizedI8 TensorRef.
    let vals_80: Vec<f32> = (0..80).map(|i| ((i % 19) as f32 - 9.0) * 0.125).collect();
    let lit_80 = format_dense_f32_literal(&vals_80, &[Dim::Static(8), Dim::Static(10)]);
    let q_mlir = format!(
        r#"
module @quantize_promote {{
  func.func @forward(%x: tensor<2x8xf32>) -> tensor<2x10xf32> {{
    %w = stablehlo.constant dense<{lit_80}> : tensor<8x10xf32>
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x8xf32>, tensor<8x10xf32>) -> tensor<2x10xf32>
    func.return %y : tensor<2x10xf32>
  }}
}}
"#
    );
    let mut q_mod = parse_mlir(&q_mlir).expect("parse quantize_promote");
    let mut pm_q = PassManager::from_pipeline_str(&registry, "quantize(bits=8)").expect("q pm");
    pm_q.run(&mut q_mod).expect("run quantize(bits=8)");
    let q_const = q_mod
        .ops
        .values()
        .find(|op| op.is_op("stablehlo", "constant"))
        .expect("quantized const");
    match q_const.attributes.get("value") {
        Some(Attribute::TensorRef { key, .. }) => {
            assert!(matches!(
                q_mod.tensor_store.get(key).map(|e| &e.backing),
                Some(TensorBacking::QuantizedI8 { .. })
            ));
        }
        other => panic!("expected QuantizedI8 TensorRef for 80-elem weight, got {other:?}"),
    }

    // 2. RotateHadamardPass emits TensorRef for KxK > 64 rotation matrix and preserves numerics.
    let vals_16x8: Vec<f32> = (0..128).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let lit_16x8 = format_dense_f32_literal(&vals_16x8, &[Dim::Static(16), Dim::Static(8)]);
    let h_mlir = format!(
        r#"
module @hadamard_promote {{
  func.func @forward(%x: tensor<2x16xf32>) -> tensor<2x8xf32> {{
    %w = stablehlo.constant dense<{lit_16x8}> : tensor<16x8xf32>
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x16xf32>, tensor<16x8xf32>) -> tensor<2x8xf32>
    func.return %y : tensor<2x8xf32>
  }}
}}
"#
    );
    let h_before = parse_mlir(&h_mlir).expect("parse hadamard_promote");
    let mut h_after = h_before.clone();
    let mut pm_h =
        PassManager::from_pipeline_str(&registry, "quantize(scheme=hadamard,block_size=4)")
            .expect("hadamard pm");
    pm_h.run(&mut h_after).expect("run hadamard");
    let h_mat_op = h_after
        .ops
        .values()
        .find(|op| {
            op.attributes
                .get("castforge.hadamard_matrix")
                .and_then(|a| a.as_bool())
                == Some(true)
        })
        .expect("hadamard matrix op");
    assert!(
        matches!(
            h_mat_op.attributes.get("value"),
            Some(Attribute::TensorRef { .. })
        ),
        "16x16 Hadamard matrix (256 > 64) must be stored as TensorRef"
    );
    let h_rep = verify_module_numerics(&h_before, &h_after, 1e-4).expect("verify hadamard");
    assert!(
        h_rep.passed,
        "hadamard max_abs_diff = {}",
        h_rep.max_abs_diff
    );

    // 2b. PruneStructuredPass promotes >64-element pruned weights to TensorRef.
    let vals_16x10: Vec<f32> = (0..160).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
    let lit_16x10 = format_dense_f32_literal(&vals_16x10, &[Dim::Static(16), Dim::Static(10)]);
    let p_mlir = format!(
        r#"
module @prune_promote {{
  func.func @forward(%x: tensor<2x16xf32>) -> tensor<2x10xf32> {{
    %w = stablehlo.constant dense<{lit_16x10}> : tensor<16x10xf32>
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x16xf32>, tensor<16x10xf32>) -> tensor<2x10xf32>
    func.return %y : tensor<2x10xf32>
  }}
}}
"#
    );
    let mut p_mod = parse_mlir(&p_mlir).expect("parse prune_promote");
    let mut pm_p =
        PassManager::from_pipeline_str(&registry, "fold-weights(mode=prune,sparsity=0.5)")
            .expect("prune pm");
    pm_p.run(&mut p_mod).expect("run structured prune");
    let p_const = p_mod
        .ops
        .values()
        .find(|op| op.is_op("stablehlo", "constant"))
        .expect("pruned const");
    assert!(
        matches!(
            p_const.attributes.get("value"),
            Some(Attribute::TensorRef { .. })
        ),
        "16x5 pruned weight (80 > 64) must be stored as TensorRef"
    );

    // 3. FoldConstantsPass folds BroadcastInDim scalar splats into O(1) scalar literals.
    let bcast_mlir = r#"
module @bcast_splat {
  func.func @main() -> tensor<128x128xf32> {
    %s = stablehlo.constant dense<1.5> : tensor<f32>
    %b = stablehlo.broadcast_in_dim %s, dims = [] : (tensor<f32>) -> tensor<128x128xf32>
    func.return %b : tensor<128x128xf32>
  }
}
"#;
    let mut bcast_mod = parse_mlir(bcast_mlir).expect("parse bcast_splat");
    let mut pm_cf = PassManager::from_pipeline_str(&registry, "fold-constants").expect("cf pm");
    pm_cf.run(&mut bcast_mod).expect("run fold-constants");
    let folded_bcast = bcast_mod
        .ops
        .values()
        .find(|op| {
            op.is_op("stablehlo", "constant")
                && op.results.first().is_some_and(|&r| {
                    bcast_mod.values[r].ty
                        == castforge::ir::Type::Tensor(TensorType::static_shape(
                            &[128, 128],
                            DType::F32,
                        ))
                })
        })
        .expect("folded broadcast constant");
    match folded_bcast.attributes.get("value") {
        Some(Attribute::DenseElements { raw_literal, .. }) => {
            assert_eq!(raw_literal.as_ref(), "1.5");
        }
        other => panic!("expected compact scalar splat DenseElements, got {other:?}"),
    }

    // 4. AutodiffPass emits compact scalar splat literals without expanding vectors.
    let ad_mlir = r#"
module @ad_splat {
  func.func @loss(%x: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %y = stablehlo.add %x, %x : tensor<64x64xf32>
    func.return %y : tensor<64x64xf32>
  }
}
"#;
    let mut ad_mod = parse_mlir(ad_mlir).expect("parse ad_splat");
    let mut pm_ad = PassManager::from_pipeline_str(&registry, "autodiff").expect("ad pm");
    pm_ad.run(&mut ad_mod).expect("run autodiff");
    let splat_const = ad_mod
        .ops
        .values()
        .find(|op| op.is_op("stablehlo", "constant"))
        .expect("autodiff splat constant");
    match splat_const.attributes.get("value") {
        Some(Attribute::DenseElements { raw_literal, .. }) => {
            assert!(
                !raw_literal.starts_with('['),
                "autodiff splat must be compact scalar literal, got {raw_literal}"
            );
        }
        other => panic!("expected compact scalar splat DenseElements, got {other:?}"),
    }
}

#[test]
fn test_o3_direct_packed_horizontal_fusion_and_o2_layout_parity() {
    use castforge::ir::{Attribute, DType, Dim, TensorEntry, TensorType, ValueDef};
    use castforge::passes::{FoldWeightsPass, FuseActivationsPass, FuseGemmPass, Pass};

    let registry = PassRegistry::with_builtin_passes();

    // Multi-group block: Q/K/V parallel projections (3-way) + SwiGLU gate/up projections (2-way)
    // using TensorRef weights so TensorStore materialization is exercised.
    let src = r#"
module @o3_direct_pack_multi_group {
  func.func @forward(%x: tensor<2x4xf32>, %h: tensor<2x4xf32>) -> tensor<2x8xf32> {
    %wq = stablehlo.constant dense_resource<wq_res> : tensor<4x2xf32>
    %wk = stablehlo.constant dense_resource<wk_res> : tensor<4x2xf32>
    %wv = stablehlo.constant dense_resource<wv_res> : tensor<4x2xf32>
    %q = stablehlo.dot_general %x, %wq, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32>
    %k = stablehlo.dot_general %x, %wk, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32>
    %v = stablehlo.dot_general %x, %wv, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32>
    %qkv = stablehlo.concatenate %q, %k, %v {dimension = 1}
      : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x6xf32>

    %wg = stablehlo.constant dense_resource<wg_res> : tensor<4x2xf32>
    %wu = stablehlo.constant dense_resource<wu_res> : tensor<4x2xf32>
    %gate = stablehlo.dot_general %h, %wg, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32>
    %up = stablehlo.dot_general %h, %wu, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<2x2xf32>
    %one = stablehlo.constant dense<1.0> : tensor<2x2xf32>
    %neg = stablehlo.subtract %zero, %gate : tensor<2x2xf32>
    %exp = stablehlo.exponential %neg : tensor<2x2xf32>
    %den = stablehlo.add %one, %exp : tensor<2x2xf32>
    %silu = stablehlo.divide %gate, %den : tensor<2x2xf32>
    %mlp = stablehlo.multiply %silu, %up : tensor<2x2xf32>

    %out = stablehlo.concatenate %qkv, %mlp {dimension = 1}
      : (tensor<2x6xf32>, tensor<2x2xf32>) -> tensor<2x8xf32>
    func.return %out : tensor<2x8xf32>
  }
}
"#;
    let mut base = parse_mlir(src).expect("parse multi-group");
    let w_ty = TensorType::static_shape(&[4, 2], DType::F32);
    for (idx, key) in ["wq_res", "wk_res", "wv_res", "wg_res", "wu_res"]
        .iter()
        .enumerate()
    {
        let vals: Vec<f32> = (0..8)
            .map(|i| ((idx * 8 + i) as f32 - 15.0) * 0.125)
            .collect();
        base.tensor_store
            .insert(TensorEntry::from_f32(*key, w_ty.clone(), vals));
    }

    // 1. Standalone O2 must preserve [K, total_N] layout and rhs_contracting_dimensions = [0].
    let mut mod_o2 = base.clone();
    PassManager::from_pipeline_str(&registry, "O2")
        .expect("O2 pm")
        .run(&mut mod_o2)
        .expect("run O2");
    assert!(mod_o2.verify_strict().is_ok());
    assert_eq!(mod_o2.audit_orphans(), (0, 0));
    let o2_dot = mod_o2
        .ops
        .values()
        .find(|op| {
            op.is_op("stablehlo", "dot_general")
                && op.attributes.get("castforge.horizontal_weights_folded")
                    == Some(&Attribute::Bool(true))
        })
        .expect("O2 horizontal dot_general");
    let Some(castforge::stablehlo::StableHloOp::DotGeneral {
        dimension_numbers: o2_dims,
        ..
    }) = castforge::stablehlo::StableHloOp::from_op(o2_dot)
    else {
        panic!("expected DotGeneral");
    };
    assert_eq!(o2_dims.rhs_contracting_dimensions, vec![0]);
    assert_ne!(
        o2_dot.attributes.get("packed_rhs"),
        Some(&Attribute::Bool(true))
    );
    let o2_rhs_ty = mod_o2.values[o2_dot.operands[1]]
        .ty
        .as_tensor()
        .expect("O2 rhs tensor");
    assert_eq!(o2_rhs_ty.shape, vec![Dim::Static(4), Dim::Static(6)]);
    let o2_rep = verify_module_numerics(&base, &mod_o2, 1e-5).expect("verify O2 numerics");
    assert!(o2_rep.passed, "O2 max_abs_diff = {}", o2_rep.max_abs_diff);

    // 2. O3 must emit directly packed [total_N, K] horizontal weights with packed_rhs = true.
    let mut mod_o3 = base.clone();
    PassManager::from_pipeline_str(&registry, "O3")
        .expect("O3 pm")
        .run(&mut mod_o3)
        .expect("run O3");
    assert!(mod_o3.verify_strict().is_ok());
    assert_eq!(mod_o3.audit_orphans(), (0, 0));
    let o3_dot = mod_o3
        .ops
        .values()
        .find(|op| {
            op.is_op("stablehlo", "dot_general")
                && op.attributes.get("castforge.horizontal_weights_folded")
                    == Some(&Attribute::Bool(true))
        })
        .expect("O3 horizontal dot_general");
    assert_eq!(
        o3_dot.attributes.get("lhs_contracting_dimensions"),
        Some(&Attribute::DenseIntArray(vec![1]))
    );
    assert_eq!(
        o3_dot.attributes.get("rhs_contracting_dimensions"),
        Some(&Attribute::DenseIntArray(vec![1]))
    );
    assert_eq!(
        o3_dot.attributes.get("packed_rhs"),
        Some(&Attribute::Bool(true))
    );
    let o3_rhs_ty = mod_o3.values[o3_dot.operands[1]]
        .ty
        .as_tensor()
        .expect("O3 rhs tensor");
    assert_eq!(o3_rhs_ty.shape, vec![Dim::Static(6), Dim::Static(4)]);
    let o3_mlp = mod_o3
        .ops
        .values()
        .find(|op| {
            op.is_op("stablehlo", "composite")
                && op.attributes.get("name").and_then(|a| a.as_str())
                    == Some("castforge.fused_gated_mlp")
        })
        .expect("O3 fused_gated_mlp");
    assert_eq!(
        o3_mlp.attributes.get("packed_rhs"),
        Some(&Attribute::Bool(true))
    );
    let o3_mlp_w_ty = mod_o3.values[o3_mlp.operands[1]]
        .ty
        .as_tensor()
        .expect("O3 mlp weight tensor");
    assert_eq!(o3_mlp_w_ty.shape, vec![Dim::Static(4), Dim::Static(4)]);
    let o3_rep = verify_module_numerics(&base, &mod_o3, 1e-5).expect("verify O3 numerics");
    assert!(o3_rep.passed, "O3 max_abs_diff = {}", o3_rep.max_abs_diff);

    // 3. Direct packed FuseActivationsPass + FuseGemmPass must cause fold-weights(mode=pack)
    //    to skip already-packed horizontal weights (0 ops modified).
    let mut mod_direct = base.clone();
    let act_res = FuseActivationsPass {
        kind: "gated_mlp".to_string(),
        pack_horizontal_weights: true,
        ..Default::default()
    }
    .run(&mut mod_direct)
    .expect("run packed fuse-activations");
    assert!(act_res.changed);
    assert!(mod_direct.verify_strict().is_ok());
    let pack_after_act = FoldWeightsPass {
        mode: "pack".to_string(),
        ..Default::default()
    }
    .run(&mut mod_direct)
    .expect("run fold-weights pack after packed fuse-activations");
    assert!(!pack_after_act.changed);
    assert_eq!(pack_after_act.ops_modified, 0);

    // Also verify FuseGemmPass(kind=horizontal, pack_horizontal_weights=true) directly.
    let mut mod_gemm = base.clone();
    let gemm_res = FuseGemmPass {
        kind: "horizontal".to_string(),
        pack_horizontal_weights: true,
    }
    .run(&mut mod_gemm)
    .expect("run packed fuse-gemm horizontal");
    assert!(gemm_res.changed);
    assert!(mod_gemm.verify_strict().is_ok());
    let pack_after_gemm = FoldWeightsPass {
        mode: "pack".to_string(),
        ..Default::default()
    }
    .run(&mut mod_gemm)
    .expect("run fold-weights pack after packed fuse-gemm");
    assert!(!pack_after_gemm.changed);
    assert_eq!(pack_after_gemm.ops_modified, 0);
    let gemm_rep = verify_module_numerics(&base, &mod_gemm, 1e-5).expect("verify gemm numerics");
    assert!(
        gemm_rep.passed,
        "gemm max_abs_diff = {}",
        gemm_rep.max_abs_diff
    );

    // 4. Exercise cache-blocked transpose with non-tile-multiple dimensions (K=37, N=35+33=68,
    //    plus an unpacked standalone dot_general of 37x39 packed by fold-weights).
    let tiled_src = r#"
module @tiled_transpose_check {
  func.func @forward(%x: tensor<2x37xf32>) -> tensor<2x107xf32> {
    %w1 = stablehlo.constant dense_resource<tw1> : tensor<37x35xf32>
    %w2 = stablehlo.constant dense_resource<tw2> : tensor<37x33xf32>
    %w3 = stablehlo.constant dense_resource<tw3> : tensor<37x39xf32>
    %y1 = stablehlo.dot_general %x, %w1, contracting_dims = [1] x [0]
      : (tensor<2x37xf32>, tensor<37x35xf32>) -> tensor<2x35xf32>
    %y2 = stablehlo.dot_general %x, %w2, contracting_dims = [1] x [0]
      : (tensor<2x37xf32>, tensor<37x33xf32>) -> tensor<2x33xf32>
    %h = stablehlo.concatenate %y1, %y2 {dimension = 1}
      : (tensor<2x35xf32>, tensor<2x33xf32>) -> tensor<2x68xf32>
    %s = stablehlo.add %x, %x : tensor<2x37xf32>
    %y3 = stablehlo.dot_general %s, %w3, contracting_dims = [1] x [0]
      : (tensor<2x37xf32>, tensor<37x39xf32>) -> tensor<2x39xf32>
    %out = stablehlo.concatenate %h, %y3 {dimension = 1}
      : (tensor<2x68xf32>, tensor<2x39xf32>) -> tensor<2x107xf32>
    func.return %out : tensor<2x107xf32>
  }
}
"#;
    let mut tiled_base = parse_mlir(tiled_src).expect("parse tiled");
    for (key, cols, seed) in [("tw1", 35usize, 1usize), ("tw2", 33, 2), ("tw3", 39, 3)] {
        let vals: Vec<f32> = (0..37 * cols)
            .map(|i| (((i * 17 + seed * 31) % 97) as f32 - 48.0) * 0.02)
            .collect();
        tiled_base.tensor_store.insert(TensorEntry::from_f32(
            key,
            TensorType::static_shape(&[37, cols as i64], DType::F32),
            vals,
        ));
    }
    let mut tiled_o3 = tiled_base.clone();
    PassManager::from_pipeline_str(&registry, "O3")
        .expect("O3 pm")
        .run(&mut tiled_o3)
        .expect("run O3 on tiled");
    assert!(tiled_o3.verify_strict().is_ok());
    let tiled_rep =
        verify_module_numerics(&tiled_base, &tiled_o3, 1e-4).expect("verify tiled numerics");
    assert!(
        tiled_rep.passed,
        "tiled max_abs_diff = {}",
        tiled_rep.max_abs_diff
    );
    // Confirm the standalone dot_general weight was packed via fold-weights too.
    let packed_dots: Vec<_> = tiled_o3
        .ops
        .values()
        .filter(|op| {
            op.is_op("stablehlo", "dot_general")
                && op.attributes.get("packed_rhs") == Some(&Attribute::Bool(true))
        })
        .collect();
    assert_eq!(packed_dots.len(), 2);
    for dot in packed_dots {
        let ValueDef::OpResult { op: w_op, .. } = tiled_o3.values[dot.operands[1]].def else {
            panic!("expected constant weight op");
        };
        assert!(tiled_o3.ops[w_op].is_op("stablehlo", "constant"));
    }
}
