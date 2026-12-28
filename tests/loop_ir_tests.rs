use castforge::codegen::{
    CodegenTarget, GemmLoopOrder, TargetConfig, generate_code, generate_code_with_config,
    verify_module_numerics,
};
use castforge::ir::{parse_mlir, print_mlir};
use castforge::passes::{PassManager, PassRegistry};

#[test]
fn test_loop_interchange_unroll_vectorize_and_fuse_loops() {
    let mlir = r#"
module @loop_transforms_demo {
  func.func @forward(
    %x: tensor<4x5xf32>,
    %w: tensor<5x4xf32>,
    %bias: tensor<4x4xf32>
  ) -> tensor<4x4xf32> {
    %c = stablehlo.constant dense<0.5> : tensor<4x4xf32>
    %mm = stablehlo.dot_general %x, %w : (tensor<4x5xf32>, tensor<5x4xf32>) -> tensor<4x4xf32>
    %s0 = stablehlo.add %mm, %bias : tensor<4x4xf32>
    %s1 = stablehlo.multiply %s0, %c : tensor<4x4xf32>
    %s2 = stablehlo.tanh %s1 : tensor<4x4xf32>
    %s3 = stablehlo.subtract %s2, %c : tensor<4x4xf32>
    func.return %s3 : tensor<4x4xf32>
  }
}
"#;
    let before = parse_mlir(mlir).expect("parse loop mlir");
    let mut fused = before.clone();
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(&registry, "fuse-elementwise(mode=loops)")
        .expect("fuse-elementwise(mode=loops)");
    let res = pm.run(&mut fused).expect("run fuse-loops");
    assert!(res[0].changed);

    let rep = verify_module_numerics(&before, &fused, 1e-5).expect("verify fuse-loops numerics");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);

    // 1. Test MKN (Broadcast-A) loop interchange + SIMD vectorization
    let mkn_cfg = TargetConfig::default()
        .with_loop_order(GemmLoopOrder::Mkn)
        .with_vectorize(true);
    let rust_mkn =
        generate_code_with_config(&fused, CodegenTarget::Rust, &mkn_cfg).expect("rust mkn");
    assert!(rust_mkn.contains("[loop:interchange(MKN)]"));
    assert!(rust_mkn.contains("[simd:vectorize(width=8)]"));
    assert!(rust_mkn.contains("let s0 ="));
    assert!(rust_mkn.contains("let s3 ="));

    let c_mkn = generate_code_with_config(&fused, CodegenTarget::C, &mkn_cfg).expect("c mkn");
    assert!(c_mkn.contains("[loop:interchange(MKN)]"));
    assert!(c_mkn.contains("#pragma omp simd"));
    assert!(c_mkn.contains("float s0 ="));
    assert!(c_mkn.contains("float s3 ="));

    // 2. Test inner-loop unrolling (factor=2) with tail-loop peeling (K=5 -> main 0..4, tail 4..5)
    let unroll_cfg = TargetConfig::default().with_unroll(2);
    let rust_unroll =
        generate_code_with_config(&fused, CodegenTarget::Rust, &unroll_cfg).expect("rust unroll");
    assert!(rust_unroll.contains("[loop:unroll(factor=2)]"));
    assert!(rust_unroll.contains("for k_base in (0..4).step_by(2)"));
    assert!(rust_unroll.contains("for k in 4..5"));

    let c_unroll =
        generate_code_with_config(&fused, CodegenTarget::C, &unroll_cfg).expect("c unroll");
    assert!(c_unroll.contains("[loop:unroll(factor=2)]"));
    assert!(c_unroll.contains("for (int k_base = 0; k_base < 4; k_base += 2)"));
    assert!(c_unroll.contains("for (int k = 4; k < 5; ++k)"));
}

#[test]
fn test_unroll_and_jam_register_microkernel_collapse_parallel_and_fission() {
    let mlir = r#"
module @advanced_loops_demo {
  func.func @forward(
    %x: tensor<4x4xf32>,
    %cos: tensor<4x4xf32>,
    %sin: tensor<4x4xf32>,
    %w: tensor<4x4xf32>,
    %bias: tensor<4x4xf32>
  ) -> tensor<4x4xf32> {
    %zero_half = stablehlo.constant dense<0.0> : tensor<4x2xf32>
    %c = stablehlo.constant dense<0.5> : tensor<4x4xf32>
    %x_lo = stablehlo.slice %x
      {start_indices = [0, 0], limit_indices = [4, 2], strides = [1, 1]}
      : (tensor<4x4xf32>) -> tensor<4x2xf32>
    %x_hi = stablehlo.slice %x
      {start_indices = [0, 2], limit_indices = [4, 4], strides = [1, 1]}
      : (tensor<4x4xf32>) -> tensor<4x2xf32>
    %neg_hi = stablehlo.subtract %zero_half, %x_hi : tensor<4x2xf32>
    %x_rot = stablehlo.concatenate %neg_hi, %x_lo {dimension = 1}
      : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x4xf32>
    %x_cos = stablehlo.multiply %x, %cos : tensor<4x4xf32>
    %x_sin = stablehlo.multiply %x_rot, %sin : tensor<4x4xf32>
    %rope = stablehlo.add %x_cos, %x_sin : tensor<4x4xf32>

    %mm = stablehlo.dot_general %rope, %w : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %s0 = stablehlo.add %mm, %bias : tensor<4x4xf32>
    %s1 = stablehlo.multiply %s0, %c : tensor<4x4xf32>
    %s2 = stablehlo.tanh %s1 : tensor<4x4xf32>
    %s3 = stablehlo.subtract %s2, %c : tensor<4x4xf32>
    func.return %s3 : tensor<4x4xf32>
  }
}
"#;
    let before = parse_mlir(mlir).expect("parse advanced loops mlir");
    let mut transformed = before.clone();
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(
        &registry,
        concat!(
            "fuse-attention(kind=rope),",
            "fuse-elementwise(mode=loops),",
            "fuse-elementwise(mode=loops,max_steps=2)"
        ),
    )
    .expect("fission pipeline");
    let res = pm.run(&mut transformed).expect("run pipeline");
    assert!(res[0].changed);
    assert!(res[1].changed);
    assert!(res[2].changed);

    let rep = verify_module_numerics(&before, &transformed, 1e-5).expect("verify fission");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);

    let cfg = TargetConfig::default()
        .with_register_tile(2, 2)
        .with_collapse_loops(true)
        .with_parallel(true);

    let rust_code =
        generate_code_with_config(&transformed, CodegenTarget::Rust, &cfg).expect("rust code");
    assert!(rust_code.contains("[loop:parallel(collapse=2, schedule=static)]"));
    assert!(rust_code.contains("[loop:unroll_and_jam(mr=2, nr=2)]"));
    assert!(rust_code.contains("let mut acc = [[0.0_f32; 2]; 2];"));
    assert!(rust_code.contains("[loop:coalesce(2D->1D, len=16)]"));

    let c_code = generate_code_with_config(&transformed, CodegenTarget::C, &cfg).expect("c code");
    assert!(c_code.contains("#pragma omp parallel for collapse(2) schedule(static)"));
    assert!(c_code.contains("[loop:unroll_and_jam(mr=2, nr=2)]"));
    assert!(c_code.contains("float acc[2][2] = {0};"));
    assert!(c_code.contains("[loop:coalesce(2D->1D, len=16)]"));
}

#[test]
fn test_masked_attention_map_reduce_log_softmax_and_polyhedral_loops() {
    let mlir = r#"
module @complete_fusion_and_polyhedral {
  func.func @forward(
    %q: tensor<2x4xf32>,
    %k: tensor<2x4xf32>,
    %v: tensor<2x4xf32>,
    %mask: tensor<2x2xf32>,
    %w: tensor<4x4xf32>
  ) -> tensor<2xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %scale = stablehlo.constant dense<0.5> : tensor<2x2xf32>

    // 1. Masked Attention: softmax((Q @ K^T) * scale + mask) @ V
    %kt = stablehlo.transpose %k, dims = [1, 0] : (tensor<2x4xf32>) -> tensor<4x2xf32>
    %qk = stablehlo.dot_general %q, %kt, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32>
    %scaled = stablehlo.multiply %qk, %scale : tensor<2x2xf32>
    %masked = stablehlo.add %scaled, %mask : tensor<2x2xf32>
    %exp = stablehlo.exponential %masked : tensor<2x2xf32>
    %sum = stablehlo.reduce %exp, %zero
      {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
    %denom = stablehlo.broadcast_in_dim %sum, dims = [0]
      : (tensor<2xf32>) -> tensor<2x2xf32>
    %probs = stablehlo.divide %exp, %denom : tensor<2x2xf32>
    %attn = stablehlo.dot_general %probs, %v, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>

    // 2. GEMM + LogSoftmax + Map-Reduce (reduce_sum(square(log_softmax(mm))))
    %mm = stablehlo.dot_general %attn, %w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %e2 = stablehlo.exponential %mm : tensor<2x4xf32>
    %s2 = stablehlo.reduce %e2, %zero
      {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %d2 = stablehlo.broadcast_in_dim %s2, dims = [0]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    %sm2 = stablehlo.divide %e2, %d2 : tensor<2x4xf32>
    %lsm = stablehlo.log %sm2 : tensor<2x4xf32>
    %sq = stablehlo.multiply %lsm, %lsm : tensor<2x4xf32>
    %out = stablehlo.reduce %sq, %zero
      {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    func.return %out : tensor<2xf32>
  }
}
"#;
    let before = parse_mlir(mlir).expect("parse complete mlir");
    let mut fused = before.clone();
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(
        &registry,
        "fuse-norm(kind=softmax),fuse-attention,fuse-elementwise(mode=map_reduce)",
    )
    .expect("complete fusion pipeline");
    let res = pm.run(&mut fused).expect("run complete fusion");
    assert!(res[0].changed);
    assert!(res[1].changed);
    assert!(res[2].changed);

    let printed = print_mlir(&fused);
    assert!(printed.contains("castforge.fused_attention"));
    assert!(printed.contains("masked = true"));
    assert!(printed.contains("castforge.fused_log_softmax"));
    assert!(printed.contains("castforge.fused_map_reduce"));

    let rep = verify_module_numerics(&before, &fused, 1e-5).expect("verify complete fusion");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);

    // Verify decompose-composites round-trip on map_reduce + log_softmax
    let mut decomposed = fused.clone();
    let mut dec_pm = PassManager::from_pipeline_str(&registry, "fuse-elementwise(mode=decompose)")
        .expect("decompose");
    dec_pm.run(&mut decomposed).expect("run decompose");
    let dec_rep = verify_module_numerics(&before, &decomposed, 1e-5).expect("verify decomposed");
    assert!(dec_rep.passed, "max_abs_diff = {}", dec_rep.max_abs_diff);

    // Verify Split-K, L2 tiling, and Software Pipelining codegen
    let cfg_sk = TargetConfig::cpu_tiled(2)
        .with_l2_tile_size(4)
        .with_prefetch(4)
        .with_split_k(2);
    let rust_sk =
        generate_code_with_config(&fused, CodegenTarget::Rust, &cfg_sk).expect("rust split-k");
    assert!(rust_sk.contains("[loop:l2_tile(L2=4, L1=2)]"));
    assert!(rust_sk.contains("[loop:software_pipeline(prefetch_dist=4)]"));
    assert!(rust_sk.contains("[loop:split_k(splits=2, chunk=2)]"));
    assert!(rust_sk.contains("let lse = sum.ln();"));

    let c_sk = generate_code_with_config(&fused, CodegenTarget::C, &cfg_sk).expect("c split-k");
    assert!(c_sk.contains("[loop:l2_tile(L2=4, L1=2)]"));
    assert!(c_sk.contains("__builtin_prefetch"));
    assert!(c_sk.contains("float acc_parts[2] = {0};"));
    assert!(c_sk.contains("float lse = logf(sum);"));

    // Verify Polyhedral Wavefront Loop Skewing codegen
    let cfg_skew = TargetConfig::default().with_loop_skew(true);
    let rust_skew =
        generate_code_with_config(&fused, CodegenTarget::Rust, &cfg_skew).expect("rust skew");
    assert!(rust_skew.contains("[loop:skew(wavefront=\"w = m + n\")]"));
    let c_skew = generate_code_with_config(&fused, CodegenTarget::C, &cfg_skew).expect("c skew");
    assert!(c_skew.contains("[loop:skew(wavefront=\"w = m + n\")]"));
}

#[test]
fn test_autotune_lower_conv_to_gemm_and_llama_block() {
    let conv_mlir = r#"
module @conv_model {
  func.func @main(
    %x: tensor<1x4x4x2xf32>,
    %w: tensor<3x3x2x4xf32>,
    %b: tensor<4x4xf32>
  ) -> tensor<1x2x2x4xf32> {
    %conv = stablehlo.convolution %x, %w {window_strides = [1, 1], padding = [0, 0]}
      : (tensor<1x4x4x2xf32>, tensor<3x3x2x4xf32>) -> tensor<1x2x2x4xf32>
    %flat = stablehlo.reshape %conv : (tensor<1x2x2x4xf32>) -> tensor<4x4xf32>
    %biased = stablehlo.add %flat, %b : tensor<4x4xf32>
    %out = stablehlo.reshape %biased : (tensor<4x4xf32>) -> tensor<1x2x2x4xf32>
    func.return %out : tensor<1x2x2x4xf32>
  }
}
"#;
    let before = parse_mlir(conv_mlir).expect("parse conv_mlir");
    let mut lowered = before.clone();
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(
        &registry,
        "schedule-loops(lower_conv=true),fold-views,fuse-gemm(kind=epilogue),dce",
    )
    .expect("conv pipeline");
    pm.run(&mut lowered).expect("run conv pipeline");

    let printed = print_mlir(&lowered);
    assert!(printed.contains("castforge.im2col"));
    assert!(printed.contains("castforge.fused_matmul_epilogue"));

    let rep = verify_module_numerics(&before, &lowered, 1e-5).expect("verify conv numerics");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);

    // Verify Roofline schedule auto-tuner
    let roofline = castforge::codegen::HardwareRoofline::new(1000.0, 100.0);
    let tune = castforge::codegen::autotune_module(&lowered, &roofline);
    assert!(!tune.candidates.is_empty());
    assert!(tune.best.speedup_over_baseline >= 1.0);
    let table = tune.summary_table(3);
    assert!(table.contains("Recommended Schedule:"));
    assert!(table.contains("--loop-order"));

    // Verify codegen on lowered conv + autotuned schedule
    let rust_conv =
        generate_code_with_config(&lowered, CodegenTarget::Rust, &tune.best.config).expect("rust");
    assert!(rust_conv.contains("let ih = (y * 1 + r) as isize - 0;"));
    let c_conv =
        generate_code_with_config(&lowered, CodegenTarget::C, &tune.best.config).expect("c");
    assert!(c_conv.contains("int ih = y * 1 + r - 0;"));

    // Verify end-to-end LLaMA Block showcase (examples/llama_block.mlir)
    let llama_src = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/llama_block.mlir"
    ))
    .expect("read examples/llama_block.mlir");
    let llama_before = parse_mlir(&llama_src).expect("parse llama_block");
    let mut llama_opt = llama_before.clone();
    let mut llama_pm = PassManager::from_pipeline_str(&registry, "O2").expect("O2");
    llama_pm.run(&mut llama_opt).expect("run optimize on llama");

    let llama_ir = print_mlir(&llama_opt);
    assert!(llama_ir.contains("castforge.fused_residual_rmsnorm"));
    assert!(llama_ir.contains("castforge.fused_rope"));
    assert!(llama_ir.contains("castforge.fused_attention"));
    assert!(llama_ir.contains("castforge.fused_gated_mlp"));

    let llama_rep =
        verify_module_numerics(&llama_before, &llama_opt, 1e-4).expect("verify llama numerics");
    assert!(
        llama_rep.passed,
        "max_abs_diff = {}",
        llama_rep.max_abs_diff
    );
}

#[test]
fn test_rematerialize_shard_spmd_inject_kv_cache_and_egraph_simplify() {
    let mlir = r#"
module @advanced_compiler_frontiers {
  func.func @forward(
    %q: tensor<2x4xf32>,
    %k: tensor<2x4xf32>,
    %v: tensor<2x4xf32>,
    %w1: tensor<4x4xf32>,
    %w2: tensor<4x4xf32>
  ) -> tensor<2x4xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %scale = stablehlo.constant dense<0.5> : tensor<2x2xf32>

    // Cheap activation %cheap used both early and late across heavy ops
    %cheap = stablehlo.tanh %q : tensor<2x4xf32>

    // SDPA Attention -> fused + KV-cache injected
    %kt = stablehlo.transpose %k, dims = [1, 0] : (tensor<2x4xf32>) -> tensor<4x2xf32>
    %qk = stablehlo.dot_general %cheap, %kt, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32>
    %scores = stablehlo.multiply %qk, %scale : tensor<2x2xf32>
    %ex = stablehlo.exponential %scores : tensor<2x2xf32>
    %sum = stablehlo.reduce %ex, %zero
      {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
    %denom = stablehlo.broadcast_in_dim %sum, dims = [0]
      : (tensor<2xf32>) -> tensor<2x2xf32>
    %probs = stablehlo.divide %ex, %denom : tensor<2x2xf32>
    %attn = stablehlo.dot_general %probs, %v, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>

    // Column-Parallel + Row-Parallel GEMMs -> sharded via shard-spmd(devices=4)
    %h1 = stablehlo.dot_general %attn, %w1, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %h2 = stablehlo.dot_general %h1, %w2, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>

    // Distributive factoring + FMA: (attn * h1 + attn * h2) + cheap -> fma(attn, h1 + h2, cheap)
    %p1 = stablehlo.multiply %attn, %h1 : tensor<2x4xf32>
    %p2 = stablehlo.multiply %attn, %h2 : tensor<2x4xf32>
    %dist = stablehlo.add %p1, %p2 : tensor<2x4xf32>
    %out = stablehlo.add %dist, %cheap : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    let before = parse_mlir(mlir).expect("parse frontiers mlir");
    let mut after = before.clone();
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(
        &registry,
        concat!(
            "fuse-attention(mode=kv_cache,max_seq_len=4096),",
            "shard-distributed(mode=tp,devices=4,coalesce=false),",
            "simplify-algebraic(egraph=true),",
            "optimize-memory(mode=remat)"
        ),
    )
    .expect("frontiers pipeline");
    let res = pm.run(&mut after).expect("run frontiers pipeline");
    assert!(res[0].changed);
    assert!(res[1].changed);
    assert!(res[2].changed);
    assert!(res[3].changed);

    let ir = print_mlir(&after);
    assert!(ir.contains("castforge.kv_cache_update"));
    assert!(ir.contains("max_seq_len = 4096"));
    assert!(ir.contains("spmd_sharding = \"column_parallel\""));
    assert!(ir.contains("spmd_sharding = \"row_parallel\""));
    assert!(ir.contains("castforge.all_reduce"));
    assert!(ir.contains("castforge.fma"));
    assert!(ir.contains("rematerialized = true"));

    let rep = verify_module_numerics(&before, &after, 1e-5).expect("verify frontiers numerics");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);

    // Verify Rust and C99 codegen emit hardware FMA (mul_add / fmaf)
    let rust_code = generate_code(&after, CodegenTarget::Rust).expect("rust fma");
    assert!(rust_code.contains(".mul_add("));
    let c_code = generate_code(&after, CodegenTarget::C).expect("c fma");
    assert!(c_code.contains("fmaf("));

    // Verify decompose-composites lowers castforge.fma back to multiply + add
    let mut decomposed = after.clone();
    let mut dec_pm = PassManager::from_pipeline_str(&registry, "fuse-elementwise(mode=decompose)")
        .expect("decompose");
    dec_pm.run(&mut decomposed).expect("run decompose");
    let dec_rep = verify_module_numerics(&before, &decomposed, 1e-5).expect("verify decomposed");
    assert!(dec_rep.passed);
}

#[test]
fn test_mixed_precision_fuse_moe_flash_attention_and_double_buffer() {
    let moe_mlir = r#"
module @moe_block {
  func.func @main(
    %x: tensor<2x4xf32>,
    %w0: tensor<4x4xf32>,
    %w1: tensor<4x4xf32>,
    %g0: tensor<2x4xf32>,
    %g1: tensor<2x4xf32>,
    %k: tensor<2x4xf32>,
    %v: tensor<2x4xf32>
  ) -> tensor<2x4xf32> {
    %e0 = stablehlo.dot_general %x, %w0, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %e1 = stablehlo.dot_general %x, %w1, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %m0 = stablehlo.multiply %e0, %g0 : tensor<2x4xf32>
    %m1 = stablehlo.multiply %e1, %g1 : tensor<2x4xf32>
    %moe = stablehlo.add %m0, %m1 : tensor<2x4xf32>

    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %scale = stablehlo.constant dense<0.5> : tensor<2x2xf32>
    %kt = stablehlo.transpose %k, dims = [1, 0] : (tensor<2x4xf32>) -> tensor<4x2xf32>
    %qk = stablehlo.dot_general %moe, %kt, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x2xf32>) -> tensor<2x2xf32>
    %scores = stablehlo.multiply %qk, %scale : tensor<2x2xf32>
    %ex = stablehlo.exponential %scores : tensor<2x2xf32>
    %sum = stablehlo.reduce %ex, %zero
      {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
    %denom = stablehlo.broadcast_in_dim %sum, dims = [0]
      : (tensor<2xf32>) -> tensor<2x2xf32>
    %probs = stablehlo.divide %ex, %denom : tensor<2x2xf32>
    %out = stablehlo.dot_general %probs, %v, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    let before = parse_mlir(moe_mlir).expect("parse moe_block");
    let mut fused = before.clone();
    let registry = PassRegistry::with_builtin_passes();
    let mut pm =
        PassManager::from_pipeline_str(&registry, "fuse-elementwise(mode=moe),fuse-attention")
            .expect("moe+attn pipeline");
    let res = pm.run(&mut fused).expect("run moe+attn");
    assert!(res[0].changed);
    assert!(res[1].changed);

    let ir = print_mlir(&fused);
    assert!(ir.contains("castforge.fused_moe"));
    assert!(ir.contains("castforge.fused_attention"));

    let rep = verify_module_numerics(&before, &fused, 1e-5).expect("verify moe+attn");
    assert!(rep.passed, "max_abs_diff = {}", rep.max_abs_diff);

    // Verify FlashAttention-2 online softmax and fused MoE in Rust & C99 codegen
    let rust_code = generate_code(&fused, CodegenTarget::Rust).expect("rust moe+flash");
    assert!(rust_code.contains("[moe:fused_routed_experts(num_experts=2)]"));
    assert!(rust_code.contains("[attention:flash_online_softmax(O(1)_workspace"));
    assert!(rust_code.contains("m_prev.max(s)"));
    let c_code = generate_code(&fused, CodegenTarget::C).expect("c moe+flash");
    assert!(c_code.contains("[moe:fused_routed_experts(num_experts=2)]"));
    assert!(c_code.contains("[attention:flash_online_softmax(O(1)_workspace"));

    // Verify decompose-composites lowers castforge.fused_moe back to dot_general + multiply + add
    let mut decomposed = fused.clone();
    let mut dec_pm = PassManager::from_pipeline_str(&registry, "fuse-elementwise(mode=decompose)")
        .expect("decompose");
    dec_pm.run(&mut decomposed).expect("run decompose");
    let dec_rep = verify_module_numerics(&before, &decomposed, 1e-5).expect("verify decomposed");
    assert!(dec_rep.passed);

    // Verify mixed-precision via quantize(dtype=bf16) and ping-pong double buffering
    let mut mp_mod = before.clone();
    let mut mp_pm = PassManager::from_pipeline_str(&registry, "quantize(dtype=bf16)").expect("mp");
    let mp_res = mp_pm.run(&mut mp_mod).expect("run mp");
    assert!(mp_res[0].changed);
    let mp_ir = print_mlir(&mp_mod);
    assert!(mp_ir.contains("stablehlo.convert"));
    assert!(mp_ir.contains("tensor<2x4xbf16>"));
    assert!(mp_ir.contains("tensor<4x4xbf16>"));
    let mp_rep = verify_module_numerics(&before, &mp_mod, 5e-2).expect("verify mp");
    assert!(mp_rep.passed, "bf16 max_abs_diff = {}", mp_rep.max_abs_diff);

    let cfg_db = TargetConfig::cpu_tiled(2).with_double_buffer(true);
    let rust_db = generate_code_with_config(&before, CodegenTarget::Rust, &cfg_db).expect("r db");
    assert!(rust_db.contains("[loop:double_buffer(stages=2, ping_pong"));
    let c_db = generate_code_with_config(&before, CodegenTarget::C, &cfg_db).expect("c db");
    assert!(c_db.contains("[loop:double_buffer(stages=2, ping_pong"));
}

#[test]
fn test_modular_a_to_b_translator_chain_and_loop_ir_passes() {
    use castforge::codegen::CodegenTranslator;
    use castforge::ir::{MlirParseTranslator, Payload, TranslatorChain};
    use castforge::passes::{
        PassTranslator, PermuteLoopsPass, TileLoopsPass, UnrollLoopsPass, VectorizeLoopsPass,
    };

    let mlir = r#"
module @chain_demo {
  func.func @main(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    func.return %y : tensor<4x4xf32>
  }
}
"#;
    // 1. Test pipe-separated IR pass pipeline (A -> B -> C -> D) stamping loop attributes on IR
    let before = parse_mlir(mlir).expect("parse chain_demo");
    let mut scheduled = before;
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(
        &registry,
        "schedule-loops(size=2,double_buffer=true,isa=avx2)",
    )
    .expect("pipe-separated loop passes");
    let res = pm.run(&mut scheduled).expect("run loop schedule passes");
    assert!(res.iter().all(|r| r.changed));

    // Codegen with default TargetConfig reads the schedule attributes directly from the IR
    let rust_scheduled = generate_code(&scheduled, CodegenTarget::Rust).expect("rust from ir");
    assert!(rust_scheduled.contains("for m0 in (0..4).step_by(2)"));
    assert!(rust_scheduled.contains("[loop:double_buffer(stages=2, ping_pong"));
    assert!(rust_scheduled.contains("_mm256_fmadd_ps"));

    let c_scheduled = generate_code(&scheduled, CodegenTarget::C).expect("c from ir");
    assert!(c_scheduled.contains("for (int m0 = 0; m0 < 4; m0 += 2)"));
    assert!(c_scheduled.contains("[loop:double_buffer(stages=2, ping_pong"));
    assert!(c_scheduled.contains("#include <immintrin.h>"));

    // 2. Test unified TranslatorChain concatenating Text -> IR -> Loop Passes -> Rust Codegen
    let mut chain = TranslatorChain::new()
        .then(MlirParseTranslator)
        .then(PassTranslator(PermuteLoopsPass {
            order: "mkn".to_string(),
            collapse: false,
            skew: false,
        }))
        .then(PassTranslator(TileLoopsPass {
            tile_m: 0,
            tile_n: 0,
            tile_k: 0,
            l2_tile: 0,
            reg_m: 0,
            reg_n: 0,
        }))
        .then(PassTranslator(UnrollLoopsPass {
            factor: 1,
            prefetch: 2,
            split_k: 1,
            double_buffer: false,
        }))
        .then(PassTranslator(VectorizeLoopsPass {
            width: 8,
            isa: "avx2".to_string(),
            parallel: true,
        }))
        .then(CodegenTranslator::new(CodegenTarget::Rust));

    assert_eq!(chain.len(), 6);
    let out_payload = chain
        .execute(Payload::Text(mlir.to_string()))
        .expect("execute concatenated translator chain");
    let rust_out = out_payload.into_text().expect("text output");
    assert!(rust_out.contains("[loop:interchange(MKN)]"));
    assert!(rust_out.contains("[loop:software_pipeline(prefetch_dist=2)]"));
    assert!(rust_out.contains("[loop:parallel(collapse=2, schedule=static)]"));
    assert!(rust_out.contains("_mm256_fmadd_ps"));
}

#[test]
fn test_pad_for_tiling_split_gemm_unroll_calls_hoist_all_reduce_instrument_and_strip() {
    let registry = PassRegistry::with_builtin_passes();
    assert_eq!(registry.list().count(), 120);
    for (name, _) in registry.list() {
        let pass = registry
            .create_pass(name, &Default::default())
            .expect("instantiate registered pass");
        assert_eq!(
            pass.name(),
            name,
            "Registered pass '{name}' returned mismatched Pass::name() '{}'",
            pass.name()
        );
        for &child in pass.child_passes() {
            assert!(
                registry.list().any(|(registered, _)| registered == child),
                "Composite pass '{name}' references unregistered child pass '{child}'"
            );
        }
    }

    let mlir = r#"
module @final_ninety_suite {
  func.func @main(%x: tensor<3x4xf32>, %w: tensor<4x4xf32>) -> tensor<3x4xf32> {
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<3x4xf32>, tensor<4x4xf32>) -> tensor<3x4xf32>
    func.return %y : tensor<3x4xf32>
  }
}
"#;
    let base = parse_mlir(mlir).expect("parse final_ninety_suite");

    // 1. Tile-alignment padding (`schedule-loops(align=8)`) + metadata stripping (`normalize-ir`)
    let mut padded = base.clone();
    let mut pad_pm = PassManager::from_pipeline_str(&registry, "schedule-loops(align=8)")
        .expect("schedule-loops(align=8)");
    let pad_res = pad_pm
        .run(&mut padded)
        .expect("run schedule-loops(align=8)");
    assert!(pad_res[0].changed);
    let pad_ir = print_mlir(&padded);
    assert!(pad_ir.contains("pad_align = 8"));
    assert!(pad_ir.contains("padded_mnk = array<i64: 8, 8, 8>"));

    let mut stripped = padded.clone();
    let mut strip_pm =
        PassManager::from_pipeline_str(&registry, "normalize-ir(attributes=true,ssa=false)")
            .expect("normalize-ir(attributes=true)");
    let strip_res = strip_pm.run(&mut stripped).expect("run normalize-ir");
    assert!(strip_res[0].changed);
    let strip_ir = print_mlir(&stripped);
    assert!(!strip_ir.contains("pad_align"));
    assert!(!strip_ir.contains("padded_mnk"));

    // 2. Large GEMM Column-Splitting (`schedule-loops(max_n=2)`) + exact numerical verification
    let mut split_gemm = base.clone();
    let mut split_pm = PassManager::from_pipeline_str(&registry, "schedule-loops(max_n=2)")
        .expect("schedule-loops(max_n=2)");
    let split_res = split_pm
        .run(&mut split_gemm)
        .expect("run schedule-loops(max_n=2)");
    assert!(split_res[0].changed);
    assert_eq!(split_res[0].ops_created, 5);
    let split_ir = print_mlir(&split_gemm);
    assert!(split_ir.contains("stablehlo.slice"));
    assert!(split_ir.contains("stablehlo.concatenate"));
    let split_rep = verify_module_numerics(&base, &split_gemm, 1e-5).expect("verify split_gemm");
    assert!(split_rep.passed);

    // 3. Outlining + Bounded Call Unroller (`outline-subgraphs | unroll-calls(repeat=3)`)
    let sq_mlir = r#"
module @square_block {
  func.func @main(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    func.return %y : tensor<4x4xf32>
  }
}
"#;
    let mut unrolled = parse_mlir(sq_mlir).expect("parse square_block");
    let mut unroll_pm = PassManager::from_pipeline_str(
        &registry,
        "normalize-ir(mode=gemm,dedup=false) | normalize-ir(mode=unroll,repeat=3)",
    )
    .expect("outline + unroll-calls");
    let unroll_res = unroll_pm.run(&mut unrolled).expect("run unroll-calls");
    assert!(unroll_res[1].changed);
    assert_eq!(unroll_res[1].ops_created, 2);
    let unroll_ir = print_mlir(&unrolled);
    assert!(unroll_ir.contains("%call_u1 = func.call @outlined_kernel_0("));
    assert!(unroll_ir.contains("%call_u2 = func.call @outlined_kernel_0("));

    // 4. Collective Communication Coalescer (`shard-distributed(mode=tp,devices=4,coalesce=true)`)
    let mut spmd_mod = base.clone();
    let mut spmd_pm = PassManager::from_pipeline_str(
        &registry,
        "shard-distributed(mode=tp,devices=4,coalesce=true)",
    )
    .expect("shard-distributed");
    let spmd_res = spmd_pm.run(&mut spmd_mod).expect("run shard-distributed");
    assert!(spmd_res[0].changed);
    let spmd_ir = print_mlir(&spmd_mod);
    assert!(spmd_ir.contains("async_overlap = true"));

    // 5. Per-Op Profiling Region Injector (`verify-ir(instrument=true)`) + Rust/C99 codegen
    let mut prof_mod = base.clone();
    let mut prof_pm = PassManager::from_pipeline_str(
        &registry,
        "verify-ir(instrument=true,filter=gemm,equiv=false,hash=false)",
    )
    .expect("verify-ir(instrument=true)");
    let prof_res = prof_pm.run(&mut prof_mod).expect("run profile-ir");
    assert!(prof_res[0].changed);
    let prof_ir = print_mlir(&prof_mod);
    assert!(prof_ir.contains("castforge.profile_region"));
    let prof_rust = generate_code(&prof_mod, CodegenTarget::Rust).expect("emit rust prof");
    assert!(prof_rust.contains("[profile:region(id=0, label=\"stablehlo.dot_general\")]"));
    let prof_c = generate_code(&prof_mod, CodegenTarget::C).expect("emit c prof");
    assert!(prof_c.contains("[profile:region(id=0, label=\"stablehlo.dot_general\")]"));
    let prof_rep = verify_module_numerics(&base, &prof_mod, 1e-5).expect("verify prof_mod");
    assert!(prof_rep.passed);
}

#[test]
fn test_streaming_literal_writers_match_formatters() {
    use castforge::codegen::{
        format_c_f32, format_rust_f32, format_wgsl_f32, write_c_f32, write_rust_f32, write_wgsl_f32,
    };

    let cases = [
        0.0_f32,
        -0.0_f32,
        1.0_f32,
        -1.0_f32,
        1.5_f32,
        -1e-7_f32,
        42.0_f32,
        1e20_f32,
        std::f32::consts::PI,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for v in cases {
        let mut c_buf = String::new();
        write_c_f32(&mut c_buf, v).expect("write_c_f32");
        assert_eq!(c_buf, format_c_f32(v));

        let mut r_buf = String::new();
        write_rust_f32(&mut r_buf, v).expect("write_rust_f32");
        assert_eq!(r_buf, format_rust_f32(v));

        let mut w_buf = String::new();
        write_wgsl_f32(&mut w_buf, v).expect("write_wgsl_f32");
        assert_eq!(w_buf, format_wgsl_f32(v));

        if v.is_finite() {
            let c_num = c_buf
                .strip_prefix('(')
                .and_then(|s| s.strip_suffix(')'))
                .unwrap_or(&c_buf)
                .strip_suffix('f')
                .expect("C f32 literal must end with 'f'");
            assert!(
                c_num.contains(['.', 'e', 'E']),
                "C literal missing decimal/exponent for {v}: {c_buf}"
            );
            assert_eq!(
                c_num.parse::<f32>().expect("parse C f32").to_bits(),
                v.to_bits(),
                "C f32 round-trip mismatch for {v}: {c_buf}"
            );

            let r_num = r_buf
                .strip_suffix("_f32")
                .expect("Rust f32 literal must end with '_f32'");
            assert!(
                r_num.contains(['.', 'e', 'E']),
                "Rust literal missing decimal/exponent for {v}: {r_buf}"
            );
            assert_eq!(
                r_num.parse::<f32>().expect("parse Rust f32").to_bits(),
                v.to_bits(),
                "Rust f32 round-trip mismatch for {v}: {r_buf}"
            );

            assert!(
                w_buf.contains(['.', 'e', 'E']),
                "WGSL literal missing decimal/exponent for {v}: {w_buf}"
            );
            assert_eq!(
                w_buf.parse::<f32>().expect("parse WGSL f32").to_bits(),
                v.to_bits(),
                "WGSL f32 round-trip mismatch for {v}: {w_buf}"
            );
        }
    }

    assert_eq!(format_c_f32(0.0), "0.0f");
    assert_eq!(format_c_f32(-0.0), "(-0.0f)");
    assert_eq!(format_c_f32(f32::NAN), "NAN");
    assert_eq!(format_c_f32(f32::INFINITY), "INFINITY");
    assert_eq!(format_c_f32(f32::NEG_INFINITY), "(-INFINITY)");

    assert_eq!(format_rust_f32(0.0), "0.0_f32");
    assert_eq!(format_rust_f32(-0.0), "-0.0_f32");
    assert_eq!(format_rust_f32(f32::NAN), "f32::NAN");
    assert_eq!(format_rust_f32(f32::INFINITY), "f32::INFINITY");
    assert_eq!(format_rust_f32(f32::NEG_INFINITY), "f32::NEG_INFINITY");

    assert_eq!(format_wgsl_f32(0.0), "0.0");
    assert_eq!(format_wgsl_f32(-0.0), "-0.0");
    assert_eq!(format_wgsl_f32(f32::NAN), "0.0");
    assert_eq!(format_wgsl_f32(f32::INFINITY), "3.4028235e38");
    assert_eq!(format_wgsl_f32(f32::NEG_INFINITY), "-3.4028235e38");
}

#[test]
fn test_compact_const_array_initializers_across_targets() {
    use castforge::codegen::{
        LoopPass, OptimizeLoopIrPass, emit_c_from_loop_ir, emit_rust_from_loop_ir, lower_to_loop_ir,
    };

    let mlir = r#"
module @dense_const_compact {
  func.func @forward(%x: tensor<8xf32>) -> tensor<8xf32> {
    %c = stablehlo.constant dense<[1.25, -2.5, 0.0, 3.75, -0.5, 4.0, 1.0, -1.0]> : tensor<8xf32>
    %y = stablehlo.add %x, %c : tensor<8xf32>
    func.return %y : tensor<8xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse dense_const_compact");

    // CUDA and HIP: hoisted host static const array + cudaMemcpy/hipMemcpy, zero in-kernel copies
    for (target, memcpy_fn) in [
        (CodegenTarget::Cuda, "cudaMemcpy("),
        (CodegenTarget::Hip, "hipMemcpy("),
    ] {
        let code = generate_code(&module, target).expect("emit gpu target");
        assert!(
            code.contains("static const float _cf_const_forward_0[8] = { 1.25f, -2.5f"),
            "missing host static const array in {target:?}:\n{code}"
        );
        assert!(
            code.contains(memcpy_fn),
            "missing {memcpy_fn} in {target:?}:\n{code}"
        );
        assert!(
            !code.contains("const float _cf_data[")
                && !code.contains("for (int _ci = 0; _ci < 8; ++_ci)"),
            "found redundant in-kernel const copy in {target:?}:\n{code}"
        );
        assert!(
            !code.contains("[0] = 1.25f;") && !code.contains("[1] = -2.5f;"),
            "found unrolled scalar assignment in {target:?}:\n{code}"
        );
    }

    // MSL: compact const array + gid-guarded write, no unguarded per-thread loop
    let msl = generate_code(&module, CodegenTarget::Msl).expect("emit msl");
    assert!(
        msl.contains("const float _cf_data[8] = { 1.25f, -2.5f"),
        "missing compact array in MSL:\n{msl}"
    );
    assert!(
        msl.contains("if (gid < 8u) { v_c[gid] = _cf_data[gid]; }"),
        "missing gid-guarded write in MSL:\n{msl}"
    );
    assert!(
        !msl.contains("for (int _ci = 0; _ci < 8; ++_ci)"),
        "found unguarded copy loop in MSL:\n{msl}"
    );

    // OpenCL: compact const array + gid-strided loop, no unguarded per-thread loop
    let ocl = generate_code(&module, CodegenTarget::OpenCl).expect("emit opencl");
    assert!(
        ocl.contains("const float _cf_data[8] = { 1.25f, -2.5f"),
        "missing compact array in OpenCL:\n{ocl}"
    );
    assert!(
        ocl.contains("for (int _ci = gid; _ci < 8; _ci += (int)get_global_size(0))"),
        "missing gid-strided copy loop in OpenCL:\n{ocl}"
    );
    assert!(
        !ocl.contains("for (int _ci = 0; _ci < 8; ++_ci)"),
        "found unguarded copy loop in OpenCL:\n{ocl}"
    );

    // WGSL: compact array constructor + u32 copy loop, no unrolled scalar assignments
    let wgsl = generate_code(&module, CodegenTarget::Wgsl).expect("emit wgsl");
    assert!(
        wgsl.contains("var _cf_data: array<f32, 8> = array<f32, 8>(1.25, -2.5"),
        "missing compact WGSL array:\n{wgsl}"
    );
    assert!(
        wgsl.contains("for (var _ci: u32 = 0u; _ci < 8u; _ci = _ci + 1u)"),
        "missing compact WGSL copy loop:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("[0u] = 1.25;") && !wgsl.contains("[1u] = -2.5;"),
        "found unrolled WGSL scalar assignment:\n{wgsl}"
    );

    // Loop-IR C99: static const array + memcpy + #include <string.h>
    let cfg = TargetConfig::default();
    let lm = lower_to_loop_ir(&module, &cfg);
    let c_loop = emit_c_from_loop_ir(&lm).expect("emit c loop ir");
    assert!(c_loop.contains("#include <string.h>"));
    assert!(c_loop.contains("static const float _cf_data[8] = { 1.25f, -2.5f"));
    assert!(c_loop.contains("memcpy("));
    assert!(!c_loop.contains("[0] = 1.25f;"));

    // Loop-IR Rust (non-arena and arena-optimized): static array + copy_from_slice
    let rust_loop = emit_rust_from_loop_ir(&lm).expect("emit rust loop ir");
    assert!(rust_loop.contains("static _CF_DATA: [f32; 8] = [1.25_f32, -2.5_f32"));
    assert!(rust_loop.contains(".copy_from_slice(&_CF_DATA);"));
    assert!(!rust_loop.contains("[0] = 1.25_f32;"));

    let mut lm_opt = lm;
    OptimizeLoopIrPass::default().run(&mut lm_opt);
    let rust_arena = emit_rust_from_loop_ir(&lm_opt).expect("emit rust arena loop ir");
    assert!(rust_arena.contains("static _CF_DATA: [f32; 8] = [1.25_f32, -2.5_f32"));
    assert!(rust_arena.contains(".copy_from_slice(&_CF_DATA);"));
    assert!(!rust_arena.contains("cf_arena[0] = 1.25_f32;"));
}

#[test]
fn test_f64_const_literal_emission_across_targets() {
    let mlir = r#"
module @dense_const_f64 {
  func.func @forward(%x: tensor<6xf64>) -> tensor<6xf64> {
    %c = stablehlo.constant dense<[0.0, -0.0, 42.0, -1.25, 1.0e-12, 1.0e20]> : tensor<6xf64>
    %y = stablehlo.add %x, %c : tensor<6xf64>
    func.return %y : tensor<6xf64>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse dense_const_f64");
    let rust_code = generate_code(&module, CodegenTarget::Rust).expect("emit rust f64");
    assert!(
        rust_code.contains("0.0_f64")
            && rust_code.contains("-0.0_f64")
            && rust_code.contains("42.0_f64")
            && rust_code.contains("-1.25_f64"),
        "unexpected Rust f64 literals:\n{rust_code}"
    );
    let c_code = generate_code(&module, CodegenTarget::C).expect("emit c f64");
    assert!(
        c_code.contains("0.0")
            && c_code.contains("-0.0")
            && c_code.contains("42.0")
            && c_code.contains("-1.25"),
        "unexpected C f64 literals:\n{c_code}"
    );
}

fn parse_c99_hex_f32(tok: &str) -> f32 {
    let s = tok.trim();
    if s == "NAN" {
        return f32::NAN;
    }
    if s == "INFINITY" {
        return f32::INFINITY;
    }
    if s == "(-INFINITY)" {
        return f32::NEG_INFINITY;
    }
    if s == "0.0f" || s == "0.0" {
        return 0.0_f32;
    }
    if s == "(-0.0f)" || s == "-0.0" {
        return -0.0_f32;
    }
    let (neg, rest) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let rest = rest
        .strip_prefix("0x")
        .expect("hex float must start with 0x");
    let rest = rest.strip_suffix('f').unwrap_or(rest);
    let (mant_str, exp_str) = rest.split_once('p').expect("hex float must contain p");
    let exp: i32 = exp_str.parse().expect("hex float exponent");
    let (int_str, frac_str) = match mant_str.split_once('.') {
        Some((i, f)) => (i, f),
        None => (mant_str, ""),
    };
    let int_val = u32::from_str_radix(int_str, 16).expect("int hex digit");
    let mut frac_bits = 0u32;
    for (idx, b) in frac_str.bytes().enumerate() {
        let nib = (b as char).to_digit(16).expect("hex frac digit");
        frac_bits |= nib << (20 - idx * 4);
    }
    let sign_bit = if neg { 1u32 << 31 } else { 0 };
    if int_val == 0 {
        assert_eq!(exp, -126, "subnormal exponent must be -126: {tok}");
        let mant = frac_bits >> 1;
        f32::from_bits(sign_bit | mant)
    } else {
        assert_eq!(int_val, 1, "normalized leading digit must be 1: {tok}");
        let exp_bits = ((exp + 127) as u32) << 23;
        let mant = frac_bits >> 1;
        f32::from_bits(sign_bit | exp_bits | mant)
    }
}

#[test]
fn test_fast_dense_f32_bit_exact_roundtrip_and_threshold() {
    use castforge::codegen::{
        BackendRegistry, generate_code_multi_with_config, generate_code_with_config,
        write_c_f32_hex_array, write_rust_f32_bits_array, write_wgsl_f32_hex_array,
    };
    use castforge::ir::{DType, Dim, TensorEntry, TensorType};

    let mut vals: Vec<f32> = vec![
        0.0_f32,
        -0.0_f32,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x0040_0000),
        f32::from_bits(0x007f_ffff),
        f32::from_bits(0x807f_ffff),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0_f32,
        -1.0_f32,
        0.5_f32,
        -0.25_f32,
        1.5_f32,
        std::f32::consts::PI,
        -std::f32::consts::E,
        0.1_f32,
        -123.456_79_f32,
        1e-30_f32,
        1e30_f32,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    while vals.len() < 72 {
        let i = vals.len() as f32;
        vals.push((i * 0.137_f32).sin() * 10.0_f32);
    }

    // 1. Direct C99 hex array round-trip for every special/subnormal/normal value.
    let mut c_hex = String::new();
    write_c_f32_hex_array(&mut c_hex, &vals);
    let c_tokens: Vec<&str> = c_hex.split(',').collect();
    assert_eq!(c_tokens.len(), vals.len());
    for (&expected, tok) in vals.iter().zip(c_tokens.iter()) {
        let parsed = parse_c99_hex_f32(tok);
        if expected.is_nan() {
            assert!(parsed.is_nan(), "expected NaN, got {tok}");
        } else {
            assert_eq!(
                parsed.to_bits(),
                expected.to_bits(),
                "C99 hex round-trip mismatch for {expected:?} ({tok})"
            );
        }
    }

    // 2. Direct WGSL hex array round-trip matching write_wgsl_f32 special-value semantics.
    let mut wgsl_hex = String::new();
    write_wgsl_f32_hex_array(&mut wgsl_hex, &vals);
    let wgsl_tokens: Vec<&str> = wgsl_hex.split(',').collect();
    assert_eq!(wgsl_tokens.len(), vals.len());
    for (&expected, &tok) in vals.iter().zip(wgsl_tokens.iter()) {
        if expected.is_nan() {
            assert_eq!(tok, "0.0");
        } else if expected.is_infinite() {
            let want = if expected.is_sign_negative() {
                "-3.4028235e38"
            } else {
                "3.4028235e38"
            };
            assert_eq!(tok, want);
        } else {
            let parsed = parse_c99_hex_f32(tok);
            assert_eq!(
                parsed.to_bits(),
                expected.to_bits(),
                "WGSL hex round-trip mismatch for {expected:?} ({tok})"
            );
        }
    }

    // 3. Direct Rust u32 bits array round-trip (exact bit pattern including NaN payload).
    let mut rust_bits = String::new();
    write_rust_f32_bits_array(&mut rust_bits, &vals);
    let rust_tokens: Vec<&str> = rust_bits.split(',').collect();
    assert_eq!(rust_tokens.len(), vals.len());
    for (&expected, tok) in vals.iter().zip(rust_tokens.iter()) {
        let hex = tok.strip_prefix("0x").expect("rust u32 hex prefix");
        let bits = u32::from_str_radix(hex, 16).expect("parse rust u32 hex");
        assert_eq!(bits, expected.to_bits());
    }

    // 4. End-to-end compile & execute verification for C99 and Rust on all finite + special vals.
    let n = vals.len();
    let mlir = format!(
        r#"
module @dense_hex_roundtrip {{
  func.func @forward(%x: tensor<{n}xf32>) -> tensor<{n}xf32> {{
    %w = stablehlo.constant dense_resource<w_test> : tensor<{n}xf32>
    %y = stablehlo.add %x, %w : tensor<{n}xf32>
    func.return %y : tensor<{n}xf32>
  }}
}}
"#
    );
    let mut module = parse_mlir(&mlir).expect("parse dense_hex_roundtrip");
    module.tensor_store.insert(TensorEntry::from_f32(
        "w_test",
        TensorType::new(vec![Dim::Static(n as i64)], DType::F32),
        vals.clone(),
    ));

    let fast_cfg = TargetConfig::default();
    let decimal_cfg = TargetConfig::default().with_dense_const_fast_threshold(usize::MAX);

    let all_targets = [
        CodegenTarget::Rust,
        CodegenTarget::C,
        CodegenTarget::Cuda,
        CodegenTarget::Hip,
        CodegenTarget::Msl,
        CodegenTarget::OpenCl,
        CodegenTarget::Wgsl,
    ];
    let emitted = generate_code_multi_with_config(&module, &all_targets, &fast_cfg)
        .expect("multi-target emit");
    assert_eq!(emitted.len(), all_targets.len());

    for (target, code) in &emitted {
        let single =
            generate_code_with_config(&module, *target, &fast_cfg).expect("single-target emit");
        assert_eq!(code, &single, "multi vs single mismatch for {target:?}");
        if *target == CodegenTarget::Rust {
            assert!(
                code.contains("f32::from_bits") && !code.contains("unsafe"),
                "Rust fast dense emission must use safe f32::from_bits"
            );
        } else {
            assert!(
                code.contains("0x1.") && code.contains("0x0."),
                "{target:?} fast dense emission must contain hex float literals"
            );
        }
    }

    // Threshold above array length falls back to readable decimal literals.
    let dec_c =
        generate_code_with_config(&module, CodegenTarget::C, &decimal_cfg).expect("decimal C emit");
    assert!(!dec_c.contains("0x1."));
    let dec_rs = generate_code_with_config(&module, CodegenTarget::Rust, &decimal_cfg)
        .expect("decimal Rust emit");
    assert!(!dec_rs.contains("_CF_BITS"));

    // Unknown target error is surfaced cleanly by BackendRegistry::generate_multi.
    let reg = BackendRegistry::with_builtin_backends();
    assert!(
        reg.generate_multi(&["rust", "nonexistent_target"], &module, &fast_cfg)
            .is_err()
    );
}

#[test]
fn test_wgsl_multi_func_and_workgroup_attr_parity_and_threshold() {
    use castforge::codegen::{generate_code_multi_with_config, generate_code_with_config};
    use castforge::ir::{DType, Dim, TensorEntry, TensorType};

    let mlir = r#"
module @wgsl_multifunc {
  func.func private @helper(%a: tensor<72xf32>) -> tensor<72xf32> {
    %k = stablehlo.constant dense_resource<wk> : tensor<72xf32>
    %s = stablehlo.add %a, %k : tensor<72xf32>
    func.return %s : tensor<72xf32>
  }
  func.func @main(%x: tensor<72xf32>) -> tensor<72xf32> {
    %y = func.call @helper(%x) : (tensor<72xf32>) -> tensor<72xf32>
    func.return %y : tensor<72xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).expect("parse wgsl_multifunc");
    let ty = TensorType::new(vec![Dim::Static(72)], DType::F32);
    let vals: Vec<f32> = (0..72).map(|i| (i as f32) * 0.125 + 0.5).collect();
    module
        .tensor_store
        .insert(TensorEntry::from_f32("wk", ty, vals));

    let fast_cfg = TargetConfig::default();
    let dec_cfg = TargetConfig::default().with_dense_const_fast_threshold(usize::MAX);

    let wgsl_fast =
        generate_code_with_config(&module, CodegenTarget::Wgsl, &fast_cfg).expect("wgsl fast");
    let wgsl_fast_multi =
        generate_code_multi_with_config(&module, &[CodegenTarget::Wgsl], &fast_cfg)
            .expect("wgsl fast multi");
    assert_eq!(wgsl_fast, wgsl_fast_multi[0].1);
    assert!(
        wgsl_fast.contains("0x1."),
        "expected hex float literals with default threshold=64"
    );

    let wgsl_dec =
        generate_code_with_config(&module, CodegenTarget::Wgsl, &dec_cfg).expect("wgsl dec");
    let wgsl_dec_multi = generate_code_multi_with_config(&module, &[CodegenTarget::Wgsl], &dec_cfg)
        .expect("wgsl dec multi");
    assert_eq!(wgsl_dec, wgsl_dec_multi[0].1);
    assert!(
        !wgsl_dec.contains("0x1."),
        "expected decimal literals with threshold=usize::MAX"
    );

    // Explicit workgroup size and IR schedule attrs must match between single and multi-target.
    let attr_mlir = r#"
module @wgsl_sched_attr {
  func.func @main(%x: tensor<16x16xf32>, %w: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      {loop_tile_m = 8 : i64, loop_tile_n = 8 : i64, loop_tile_k = 8 : i64}
      : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
    func.return %y : tensor<16x16xf32>
  }
}
"#;
    let attr_mod = parse_mlir(attr_mlir).expect("parse wgsl_sched_attr");
    let wg_cfg = TargetConfig {
        wgsl_workgroup_size: 128,
        ..TargetConfig::default()
    };
    let single_attr =
        generate_code_with_config(&attr_mod, CodegenTarget::Wgsl, &wg_cfg).expect("single attr");
    let multi_attr = generate_code_multi_with_config(&attr_mod, &[CodegenTarget::Wgsl], &wg_cfg)
        .expect("multi attr");
    assert_eq!(single_attr, multi_attr[0].1);
    assert!(single_attr.contains("@workgroup_size(128)"));
}

#[test]
fn test_fast_dense_f32_jit_parity_c99_and_rust() {
    use castforge::codegen::jit_execute_and_benchmark;
    use castforge::ir::{DType, Dim, TensorEntry, TensorType};

    let mlir = r#"
module @fast_const_jit {
  func.func @forward(%x: tensor<72xf32>) -> tensor<72xf32> {
    %k = stablehlo.constant dense_resource<wk> : tensor<72xf32>
    %y = stablehlo.add %x, %k : tensor<72xf32>
    func.return %y : tensor<72xf32>
  }
}
"#;
    let mut vals: Vec<f32> = vec![
        0.0_f32,
        -0.0_f32,
        1.0_f32,
        -1.0_f32,
        0.5_f32,
        -0.25_f32,
        1e-20_f32,
        -1e-20_f32,
        std::f32::consts::PI,
        -std::f32::consts::E,
    ];
    while vals.len() < 72 {
        let i = vals.len() as f32;
        vals.push((i * 0.271_f32).cos() * 3.5_f32);
    }
    let mut module = parse_mlir(mlir).expect("parse fast_const_jit");
    let ty = TensorType::new(vec![Dim::Static(72)], DType::F32);
    module
        .tensor_store
        .insert(TensorEntry::from_f32("wk", ty, vals));

    let cfg = TargetConfig::default();
    for target in [CodegenTarget::C, CodegenTarget::Rust] {
        let res = jit_execute_and_benchmark(&module, target, &cfg, 1, 2).expect("jit fast const");
        assert!(
            res.numerics_verified && res.max_abs_diff == 0.0,
            "{target:?} fast dense const JIT mismatch: diff={}",
            res.max_abs_diff
        );
    }
}
