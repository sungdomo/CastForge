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
    assert!(rust_code.contains("m_tile.max(s)"));
    assert!(rust_code.contains("m_prev.max(m_tile)"));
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

    // WGSL: hoisted read-only cf_consts storage buffer, zero in-shader array copies
    let wgsl = generate_code(&module, CodegenTarget::Wgsl).expect("emit wgsl");
    assert!(
        wgsl.contains("var<storage, read> cf_consts: array<u32>;"),
        "missing hoisted cf_consts storage binding in WGSL:\n{wgsl}"
    );
    assert!(
        wgsl.contains("bitcast<f32>(cf_consts[idx])"),
        "missing hoisted cf_consts load in WGSL:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("var _cf_data:") && !wgsl.contains("for (var _ci"),
        "found redundant in-shader WGSL const copy:\n{wgsl}"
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
        } else if *target == CodegenTarget::Wgsl {
            assert!(
                code.contains("var<storage, read> cf_consts: array<u32>;")
                    && !code.contains("var _cf_data"),
                "WGSL must hoist internal dense constants to cf_consts storage buffer"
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

#[test]
fn test_loop_ir_c99_target_config_pragmas_and_restrict_across_dtypes() {
    use castforge::codegen::{
        C99Backend, CodegenBackend, TargetConfig, emit_c_module_with_config, try_lower_to_loop_ir,
    };
    use std::process::Command;

    let dtypes: &[(&str, &str)] = &[
        ("f16", "uint16_t"),
        ("bf16", "uint16_t"),
        ("i32", "int32_t"),
        ("f64", "double"),
    ];

    let par_cfg = TargetConfig {
        vectorize: true,
        unroll_factor: 4,
        ..TargetConfig::default().with_intra_op_num_threads(4)
    };
    let single_cfg = TargetConfig {
        vectorize: true,
        unroll_factor: 4,
        ..TargetConfig::default().with_intra_op_num_threads(1)
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "castforge_loop_ir_c99_pragmas_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp_dir).expect("create tmp dir");

    for &(mlir_ty, c_ty) in dtypes {
        let mlir = format!(
            "module @m_{mlir_ty} {{\n\
               func.func @forward(%a: tensor<8x8x{mlir_ty}>, %b: tensor<8x8x{mlir_ty}>) \
                 -> tensor<8x8x{mlir_ty}> {{\n\
                 %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] \
                   : (tensor<8x8x{mlir_ty}>, tensor<8x8x{mlir_ty}>) -> tensor<8x8x{mlir_ty}>\n\
                 func.return %c : tensor<8x8x{mlir_ty}>\n\
               }}\n\
             }}\n"
        );
        let module = parse_mlir(&mlir).expect("parse dtype matmul");

        // Multi-threaded config
        let c_par = emit_c_module_with_config(&module, &par_cfg).expect("emit c par");
        assert!(
            c_par.contains(&format!("const {c_ty}* restrict ")),
            "missing const restrict param for {mlir_ty}:\n{c_par}"
        );
        assert!(
            c_par.contains(&format!("{c_ty}* restrict ")),
            "missing output restrict param for {mlir_ty}:\n{c_par}"
        );
        assert!(
            c_par.contains("static inline int cf_resolve_num_threads(int32_t requested)"),
            "missing cf_resolve_num_threads for {mlir_ty}"
        );
        assert!(
            c_par.contains("static int32_t forward__cf_impl(")
                && c_par.contains(
                    "int32_t cf_requested_threads, float* cf_ext_arena, size_t cf_ext_arena_elems)"
                ),
            "missing __cf_impl split for {mlir_ty}"
        );
        assert!(
            c_par.contains("void forward(") && c_par.contains("forward__cf_impl("),
            "missing public wrapper forwarding to __cf_impl for {mlir_ty}"
        );
        assert!(
            c_par.contains(
                "int32_t forward__cf_session_entry(\
                 const void* const* inputs, void* const* outputs, \
                 int32_t intra_op_num_threads, float* arena, size_t arena_elems)"
            ),
            "missing 5-arg __cf_session_entry for {mlir_ty}"
        );
        assert!(
            c_par.contains(", intra_op_num_threads, arena, arena_elems);"),
            "missing intra_op_num_threads/arena forwarding for {mlir_ty}"
        );
        assert!(
            c_par.contains(
                "#pragma omp parallel for schedule(static) \
                 if(cf_num_threads != 1) num_threads(cf_num_threads)"
            ),
            "missing OpenMP parallel for pragma for {mlir_ty}:\n{c_par}"
        );
        // Collapsed dot_general reduction loops are not marked vectorized, so verify
        // `#pragma omp simd` emission on a reduction kernel (`vec_for` inner loop) for each dtype.
        let init_lit = if mlir_ty == "i32" { "0" } else { "0.0" };
        let red_mlir = format!(
            "module @m_red_{mlir_ty} {{\n\
               func.func @forward(%a: tensor<8x8x{mlir_ty}>) -> tensor<8x{mlir_ty}> {{\n\
                 %init = stablehlo.constant dense<{init_lit}> : tensor<{mlir_ty}>\n\
                 %r = \"stablehlo.reduce\"(%a, %init) <{{dimensions = array<i64: 1>}}> ({{\n\
                 ^bb0(%acc: tensor<{mlir_ty}>, %val: tensor<{mlir_ty}>):\n\
                   %s = stablehlo.add %acc, %val : tensor<{mlir_ty}>\n\
                   stablehlo.return %s : tensor<{mlir_ty}>\n\
                 }}) : (tensor<8x8x{mlir_ty}>, tensor<{mlir_ty}>) -> tensor<8x{mlir_ty}>\n\
                 func.return %r : tensor<8x{mlir_ty}>\n\
               }}\n\
             }}\n"
        );
        let red_module = parse_mlir(&red_mlir).expect("parse dtype reduce");
        let red_c_par = emit_c_module_with_config(&red_module, &par_cfg).expect("emit red par");
        assert!(
            red_c_par.contains("#pragma omp simd"),
            "missing OpenMP simd pragma for {mlir_ty} reduce:\n{red_c_par}"
        );
        let red_c_single =
            emit_c_module_with_config(&red_module, &single_cfg).expect("emit red single");
        assert!(
            !red_c_single.contains("#pragma omp simd"),
            "single-thread config must omit #pragma omp simd for {mlir_ty}"
        );
        assert!(
            c_par.contains("#pragma clang loop unroll_count(4)")
                && c_par.contains("#pragma GCC unroll 4"),
            "missing compiler-guarded unroll hints for {mlir_ty}:\n{c_par}"
        );

        // Verify C99Backend::emit_from_loop_ir propagates TargetConfig identically.
        let loop_mod = try_lower_to_loop_ir(&module, &par_cfg).expect("lower loop ir");
        let c_backend = C99Backend
            .emit_from_loop_ir(&loop_mod, &par_cfg)
            .expect("C99Backend emit_from_loop_ir");
        assert_eq!(c_par, c_backend);

        // Single-threaded config (`intra_op_num_threads = Some(1)`)
        let c_single = emit_c_module_with_config(&module, &single_cfg).expect("emit c single");
        assert!(
            c_single.contains(&format!("const {c_ty}* restrict "))
                && c_single.contains(&format!("{c_ty}* restrict ")),
            "single-thread config must keep restrict qualifiers for {mlir_ty}"
        );
        assert!(
            !c_single.contains("#pragma omp parallel for"),
            "single-thread config must omit #pragma omp parallel for for {mlir_ty}"
        );
        assert!(
            !c_single.contains("#pragma omp simd"),
            "single-thread config must omit #pragma omp simd for {mlir_ty}"
        );
        assert!(
            c_single.contains("#pragma clang loop unroll_count(4)")
                && c_single.contains("#pragma GCC unroll 4"),
            "single-thread config must keep unroll hints for {mlir_ty}"
        );

        // Compile single-threaded C99 without -fopenmp under strict warnings.
        let single_c = tmp_dir.join(format!("single_{mlir_ty}.c"));
        let single_o = tmp_dir.join(format!("single_{mlir_ty}.o"));
        std::fs::write(&single_c, &c_single).expect("write single c");
        let status = Command::new("cc")
            .args(["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-c"])
            .arg(&single_c)
            .arg("-o")
            .arg(&single_o)
            .output()
            .expect("invoke cc single");
        assert!(
            status.status.success(),
            "single-thread C99 compile failed for {mlir_ty}: {}",
            String::from_utf8_lossy(&status.stderr)
        );

        // Compile multi-threaded C99 with -fopenmp under strict warnings.
        let par_c = tmp_dir.join(format!("par_{mlir_ty}.c"));
        let par_o = tmp_dir.join(format!("par_{mlir_ty}.o"));
        std::fs::write(&par_c, &c_par).expect("write par c");
        let status = Command::new("cc")
            .args([
                "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-fopenmp", "-c",
            ])
            .arg(&par_c)
            .arg("-o")
            .arg(&par_o)
            .output()
            .expect("invoke cc par");
        assert!(
            status.status.success(),
            "parallel C99 compile failed for {mlir_ty}: {}",
            String::from_utf8_lossy(&status.stderr)
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_loop_ir_c99_unroll1_omp_pragmas_compile_without_fopenmp() {
    use castforge::codegen::{TargetConfig, emit_c_module_with_config};
    use std::process::Command;

    let mlir = r#"
module @m_unroll1_omp_guard {
  func.func @forward(%a: tensor<8x8xf64>, %b: tensor<8x8xf64>) -> tensor<8x8xf64> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<8x8xf64>, tensor<8x8xf64>) -> tensor<8x8xf64>
    func.return %c : tensor<8x8xf64>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse f64 matmul");
    let cfg = TargetConfig {
        vectorize: true,
        unroll_factor: 1,
        ..TargetConfig::default().with_intra_op_num_threads(4)
    };
    let c_src = emit_c_module_with_config(&module, &cfg).expect("emit c unroll=1 par");

    // Both OpenMP pragmas must be emitted and guarded by `#ifdef _OPENMP ... #endif`,
    // with no unroll pragmas since `unroll_factor == 1`.
    assert!(
        c_src.contains(
            "#ifdef _OPENMP\n    #pragma omp parallel for schedule(static) \
             if(cf_num_threads != 1) num_threads(cf_num_threads)\n#endif"
        ),
        "expected #ifdef _OPENMP guard around #pragma omp parallel for:\n{c_src}"
    );
    let red_mlir = r#"
module @m_unroll1_omp_simd_guard {
  func.func @forward(%a: tensor<8x8xf64>) -> tensor<8xf64> {
    %init = stablehlo.constant dense<0.0> : tensor<f64>
    %r = "stablehlo.reduce"(%a, %init) <{dimensions = array<i64: 1>}> ({
    ^bb0(%acc: tensor<f64>, %val: tensor<f64>):
      %s = stablehlo.add %acc, %val : tensor<f64>
      stablehlo.return %s : tensor<f64>
    }) : (tensor<8x8xf64>, tensor<f64>) -> tensor<8xf64>
    func.return %r : tensor<8xf64>
  }
}
"#;
    let red_module = parse_mlir(red_mlir).expect("parse f64 reduce");
    let red_c_src = emit_c_module_with_config(&red_module, &cfg).expect("emit red unroll=1 par");
    assert!(
        red_c_src.contains("#ifdef _OPENMP\n        #pragma omp simd\n#endif")
            || red_c_src.contains("#ifdef _OPENMP\n    #pragma omp simd\n#endif"),
        "expected #ifdef _OPENMP guard around #pragma omp simd:\n{red_c_src}"
    );
    assert!(
        !red_c_src.contains("#pragma clang loop unroll_count")
            && !red_c_src.contains("#pragma GCC unroll"),
        "unexpected unroll pragma for reduce unroll_factor=1:\n{red_c_src}"
    );
    assert!(
        !c_src.contains("#pragma clang loop unroll_count") && !c_src.contains("#pragma GCC unroll"),
        "unexpected unroll pragma for unroll_factor=1:\n{c_src}"
    );

    let tmp_dir = std::env::temp_dir().join(format!(
        "castforge_loop_ir_c99_unroll1_guard_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp_dir).expect("create tmp dir");
    let c_path = tmp_dir.join("unroll1_omp.c");
    let obj_no_omp = tmp_dir.join("unroll1_no_omp.o");
    let obj_omp = tmp_dir.join("unroll1_omp.o");
    std::fs::write(&c_path, &c_src).expect("write unroll1 c");

    // Must compile cleanly WITHOUT `-fopenmp` under `-Wall -Wextra -Werror`
    // (no `-Wunknown-pragmas`).
    let no_omp = Command::new("cc")
        .args(["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-c"])
        .arg(&c_path)
        .arg("-o")
        .arg(&obj_no_omp)
        .output()
        .expect("invoke cc without -fopenmp");
    assert!(
        no_omp.status.success(),
        "non-fopenmp C99 compile failed under -Wall -Wextra -Werror:\n{}",
        String::from_utf8_lossy(&no_omp.stderr)
    );

    // Must also compile cleanly WITH `-fopenmp` under `-Wall -Wextra -Werror`.
    let with_omp = Command::new("cc")
        .args([
            "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-fopenmp", "-c",
        ])
        .arg(&c_path)
        .arg("-o")
        .arg(&obj_omp)
        .output()
        .expect("invoke cc with -fopenmp");
    assert!(
        with_omp.status.success(),
        "-fopenmp C99 compile failed under -Wall -Wextra -Werror:\n{}",
        String::from_utf8_lossy(&with_omp.stderr)
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_loop_ir_c99_pragma_safety_guards_and_no_nested_parallel() {
    use castforge::codegen::{TargetConfig, emit_c_from_loop_ir_with_config};
    use castforge::ir::{IndexExpr, LoopDType, LoopExpr, LoopKernel, LoopModule, LoopStmt};
    use indexmap::IndexMap;

    let par_cfg = TargetConfig {
        vectorize: true,
        unroll_factor: 1,
        ..TargetConfig::default().with_intra_op_num_threads(4)
    };

    let make_module = |body: Vec<LoopStmt>| {
        let mut buffer_dtypes = IndexMap::new();
        buffer_dtypes.insert("x".to_string(), LoopDType::F64);
        buffer_dtypes.insert("out".to_string(), LoopDType::F64);
        buffer_dtypes.insert("acc".to_string(), LoopDType::F64);
        buffer_dtypes.insert("tmp_heap".to_string(), LoopDType::F64);
        LoopModule {
            name: "safety_mod".to_string(),
            kernels: vec![LoopKernel {
                name: "k".to_string(),
                params: vec![("x".to_string(), 16)],
                outputs: vec![("out".to_string(), 16)],
                body,
                arena_len: 0,
                arena_offsets: IndexMap::new(),
                is_private: false,
                buffer_dtypes,
            }],
        }
    };

    // 1. LoopStmt::Call inside loop body must skip OpenMP & SIMD pragmas.
    let call_mod = make_module(vec![LoopStmt::For {
        var: "i".to_string(),
        lower: 0,
        upper: 16,
        step: 1,
        parallel: true,
        vectorized: true,
        unroll: 1,
        body: vec![LoopStmt::Call {
            callee: "helper".to_string(),
            args: vec!["x".to_string()],
            dst: "out".to_string(),
            dst_len: 16,
        }],
    }]);
    let call_c = emit_c_from_loop_ir_with_config(&call_mod, &par_cfg).expect("emit call");
    assert!(!call_c.contains("#pragma omp parallel for"));
    assert!(!call_c.contains("#pragma omp simd"));

    // 2. Heap allocation inside loop body must skip OpenMP & SIMD pragmas.
    let heap_mod = make_module(vec![LoopStmt::For {
        var: "i".to_string(),
        lower: 0,
        upper: 16,
        step: 1,
        parallel: true,
        vectorized: true,
        unroll: 1,
        body: vec![LoopStmt::Alloc {
            name: "tmp_heap".to_string(),
            len: 70_000,
        }],
    }]);
    let heap_c = emit_c_from_loop_ir_with_config(&heap_mod, &par_cfg).expect("emit heap");
    assert!(!heap_c.contains("#pragma omp parallel for"));
    assert!(!heap_c.contains("#pragma omp simd"));

    // 3. Outer-scope scalar mutation inside loop body must skip OpenMP & SIMD pragmas.
    let outer_mut_mod = make_module(vec![
        LoopStmt::LetScalar {
            name: "acc".to_string(),
            init: LoopExpr::f32(0.0),
        },
        LoopStmt::For {
            var: "i".to_string(),
            lower: 0,
            upper: 16,
            step: 1,
            parallel: true,
            vectorized: true,
            unroll: 1,
            body: vec![LoopStmt::SetScalar {
                name: "acc".to_string(),
                expr: LoopExpr::load("x", IndexExpr::var("i")),
            }],
        },
    ]);
    let outer_mut_c =
        emit_c_from_loop_ir_with_config(&outer_mut_mod, &par_cfg).expect("emit outer mut");
    assert!(!outer_mut_c.contains("#pragma omp parallel for"));
    assert!(!outer_mut_c.contains("#pragma omp simd"));

    // 4. Inner-scope scalar declaration + mutation is thread-private and safe for OpenMP.
    let local_mut_mod = make_module(vec![LoopStmt::For {
        var: "i".to_string(),
        lower: 0,
        upper: 16,
        step: 1,
        parallel: true,
        vectorized: false,
        unroll: 1,
        body: vec![
            LoopStmt::LetScalar {
                name: "acc".to_string(),
                init: LoopExpr::f32(0.0),
            },
            LoopStmt::SetScalar {
                name: "acc".to_string(),
                expr: LoopExpr::load("x", IndexExpr::var("i")),
            },
            LoopStmt::Assign {
                dst: "out".to_string(),
                index: IndexExpr::var("i"),
                expr: LoopExpr::var("acc"),
            },
        ],
    }]);
    let local_mut_c =
        emit_c_from_loop_ir_with_config(&local_mut_mod, &par_cfg).expect("emit local mut");
    assert_eq!(local_mut_c.matches("#pragma omp parallel for").count(), 1);

    // 5. Nested parallel loops must emit #pragma omp parallel for only on the outer loop,
    //    and #pragma omp simd on the safe innermost vectorized loop.
    let nested_mod = make_module(vec![LoopStmt::For {
        var: "i".to_string(),
        lower: 0,
        upper: 4,
        step: 1,
        parallel: true,
        vectorized: false,
        unroll: 1,
        body: vec![LoopStmt::For {
            var: "j".to_string(),
            lower: 0,
            upper: 4,
            step: 1,
            parallel: true,
            vectorized: true,
            unroll: 1,
            body: vec![LoopStmt::Assign {
                dst: "out".to_string(),
                index: IndexExpr::var("j"),
                expr: LoopExpr::load("x", IndexExpr::var("j")),
            }],
        }],
    }]);
    let nested_c = emit_c_from_loop_ir_with_config(&nested_mod, &par_cfg).expect("emit nested");
    assert_eq!(nested_c.matches("#pragma omp parallel for").count(), 1);
    assert_eq!(nested_c.matches("#pragma omp simd").count(), 1);
}

#[test]
fn test_compiled_native_session_non_f32_single_and_multi_thread_parity() {
    use castforge::ffi::{
        CastForgeSession, castforge_free_string, castforge_session_create,
        castforge_session_destroy,
    };
    use castforge::ir::{f32_to_bf16_bits, f32_to_f16_bits};
    use std::ffi::{CStr, CString, c_char};

    let run_with_cfg = |mlir: &str, cfg_json: &str, inputs: &[Vec<u8>]| -> Vec<Vec<u8>> {
        let mlir_c = CString::new(mlir).expect("mlir cstr");
        let cfg_c = CString::new(cfg_json).expect("cfg cstr");
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg_c.as_ptr(),
                &raw mut sess,
                &raw mut err,
            )
        };
        if rc != 0 {
            let msg = if err.is_null() {
                "unknown error".to_string()
            } else {
                let s = unsafe { CStr::from_ptr(err) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { castforge_free_string(err) };
                s
            };
            panic!("castforge_session_create failed ({cfg_json}): {msg}");
        }
        assert!(!sess.is_null());
        let out = unsafe { &*sess }
            .run_typed_bytes(inputs)
            .expect("run_typed_bytes");
        unsafe { castforge_session_destroy(sess) };
        out
    };

    let n = 16usize;
    let a_f16_vals: Vec<f32> = (0..n).map(|i| (i as f32 - 7.0) * 0.25).collect();
    let b_f16_vals: Vec<f32> = (0..n).map(|i| ((i * 3) % 7) as f32 * 0.5 - 1.0).collect();
    let a_f16: Vec<u8> = a_f16_vals
        .iter()
        .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
        .collect();
    let b_f16: Vec<u8> = b_f16_vals
        .iter()
        .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
        .collect();
    let ref_f16: Vec<u8> = (0..4)
        .flat_map(|r| {
            let a = &a_f16_vals;
            let b = &b_f16_vals;
            (0..4).flat_map(move |c| {
                let sum: f32 = (0..4).map(|k| a[r * 4 + k] * b[k * 4 + c]).sum();
                f32_to_f16_bits(sum).to_le_bytes()
            })
        })
        .collect();

    let a_bf16_vals: Vec<f32> = (0..n).map(|i| (i as f32 - 5.0) * 0.5).collect();
    let b_bf16_vals: Vec<f32> = (0..n).map(|i| ((i * 5) % 9) as f32 * 0.25 - 0.5).collect();
    let a_bf16: Vec<u8> = a_bf16_vals
        .iter()
        .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
        .collect();
    let b_bf16: Vec<u8> = b_bf16_vals
        .iter()
        .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
        .collect();
    let ref_bf16: Vec<u8> = (0..4)
        .flat_map(|r| {
            let a = &a_bf16_vals;
            let b = &b_bf16_vals;
            (0..4).flat_map(move |c| {
                let sum: f32 = (0..4).map(|k| a[r * 4 + k] * b[k * 4 + c]).sum();
                f32_to_bf16_bits(sum).to_le_bytes()
            })
        })
        .collect();

    let a_i32_vals: Vec<i32> = (0..n as i32).map(|i| i * 11 - 37).collect();
    let b_i32_vals: Vec<i32> = (0..n as i32).map(|i| i * 7 - 19).collect();
    let a_i32: Vec<u8> = a_i32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_i32: Vec<u8> = b_i32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ref_i32: Vec<u8> = (0..4)
        .flat_map(|r| {
            let a = &a_i32_vals;
            let b = &b_i32_vals;
            (0..4).flat_map(move |c| {
                let sum: i32 = (0..4)
                    .map(|k| a[r * 4 + k].wrapping_mul(b[k * 4 + c]))
                    .fold(0i32, i32::wrapping_add);
                sum.to_le_bytes()
            })
        })
        .collect();

    let a_f64_vals: Vec<f64> = (0..n).map(|i| (i as f64) * 0.375 - 2.125).collect();
    let b_f64_vals: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 - 1.5).collect();
    let a_f64: Vec<u8> = a_f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_f64: Vec<u8> = b_f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ref_f64: Vec<u8> = (0..4)
        .flat_map(|r| {
            let a = &a_f64_vals;
            let b = &b_f64_vals;
            (0..4).flat_map(move |c| {
                let sum: f64 = (0..4).map(|k| a[r * 4 + k] * b[k * 4 + c]).sum();
                sum.to_le_bytes()
            })
        })
        .collect();

    let cases = [
        ("f16", vec![a_f16, b_f16], vec![ref_f16]),
        ("bf16", vec![a_bf16, b_bf16], vec![ref_bf16]),
        ("i32", vec![a_i32, b_i32], vec![ref_i32]),
        ("f64", vec![a_f64, b_f64], vec![ref_f64]),
    ];

    for (mlir_ty, inputs, ref_out) in &cases {
        let mlir = format!(
            "module @sess_{mlir_ty} {{\n\
               func.func @forward(%a: tensor<4x4x{mlir_ty}>, %b: tensor<4x4x{mlir_ty}>) \
                 -> tensor<4x4x{mlir_ty}> {{\n\
                 %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] \
                   : (tensor<4x4x{mlir_ty}>, tensor<4x4x{mlir_ty}>) -> tensor<4x4x{mlir_ty}>\n\
                 func.return %c : tensor<4x4x{mlir_ty}>\n\
               }}\n\
             }}\n"
        );
        let t1_out = run_with_cfg(
            &mlir,
            r#"{"execution_mode": "compiled", "intra_op_num_threads": 1}"#,
            inputs,
        );
        let t4_out = run_with_cfg(
            &mlir,
            r#"{"execution_mode": "compiled", "intra_op_num_threads": 4}"#,
            inputs,
        );
        assert_eq!(
            &t1_out, ref_out,
            "{mlir_ty} single-threaded compiled session mismatch vs reference"
        );
        assert_eq!(
            &t4_out, ref_out,
            "{mlir_ty} multi-threaded compiled session mismatch vs reference"
        );
    }
}

#[test]
fn test_loop_ir_tiled_attention_structure_and_split_kv_decode() {
    use castforge::codegen::{
        CodegenTarget, TargetConfig, emit_wgsl_module_with_metadata, generate_code_with_config,
        try_lower_to_loop_ir,
    };
    use castforge::ir::{BinaryLoopOp, LoopExpr, LoopStmt};

    fn collect_allocs(stmts: &[LoopStmt], out: &mut Vec<(String, usize)>) {
        for s in stmts {
            match s {
                LoopStmt::Alloc { name, len } => out.push((name.clone(), *len)),
                LoopStmt::For { body, .. } => collect_allocs(body, out),
                LoopStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    collect_allocs(then_body, out);
                    collect_allocs(else_body, out);
                }
                _ => {}
            }
        }
    }

    fn expr_has_div(e: &LoopExpr) -> bool {
        match e {
            LoopExpr::Binary {
                op: BinaryLoopOp::Div,
                ..
            } => true,
            LoopExpr::Binary { lhs, rhs, .. } | LoopExpr::Compare { lhs, rhs, .. } => {
                expr_has_div(lhs) || expr_has_div(rhs)
            }
            LoopExpr::Unary { arg, .. }
            | LoopExpr::IsNan(arg)
            | LoopExpr::DequantI8 { val: arg, .. } => expr_has_div(arg),
            LoopExpr::Select {
                cond,
                on_true,
                on_false,
            } => expr_has_div(cond) || expr_has_div(on_true) || expr_has_div(on_false),
            _ => false,
        }
    }

    fn has_div_inside_key_loop(stmts: &[LoopStmt], in_key_loop: bool) -> bool {
        for s in stmts {
            match s {
                LoopStmt::LetScalar { init: e, .. }
                | LoopStmt::SetScalar { expr: e, .. }
                | LoopStmt::Assign { expr: e, .. } => {
                    if in_key_loop && expr_has_div(e) {
                        return true;
                    }
                }
                LoopStmt::For { var, body, .. } => {
                    let next = in_key_loop || var == "kj" || var == "ti";
                    if has_div_inside_key_loop(body, next) {
                        return true;
                    }
                }
                LoopStmt::If {
                    then_body,
                    else_body,
                    ..
                } if has_div_inside_key_loop(then_body, in_key_loop)
                    || has_div_inside_key_loop(else_body, in_key_loop) =>
                {
                    return true;
                }
                _ => {}
            }
        }
        false
    }

    fn expr_loads_buf(e: &LoopExpr, buf_name: &str) -> bool {
        e.references_buffer(buf_name)
    }

    fn v_reads_only_with_inner_dv(stmts: &[LoopStmt], stack: &mut Vec<String>) -> bool {
        for s in stmts {
            match s {
                LoopStmt::LetScalar { init: e, .. }
                | LoopStmt::SetScalar { expr: e, .. }
                | LoopStmt::Assign { expr: e, .. } => {
                    if expr_loads_buf(e, "v") {
                        let inner_is_dv = stack.last().is_some_and(|v| v == "dv");
                        let outer_has_key = stack.iter().any(|v| v == "kj" || v == "ti");
                        if !inner_is_dv || !outer_has_key {
                            return false;
                        }
                    }
                }
                LoopStmt::For { var, body, .. } => {
                    stack.push(var.clone());
                    let ok = v_reads_only_with_inner_dv(body, stack);
                    stack.pop();
                    if !ok {
                        return false;
                    }
                }
                LoopStmt::If {
                    then_body,
                    else_body,
                    ..
                } if !v_reads_only_with_inner_dv(then_body, stack)
                    || !v_reads_only_with_inner_dv(else_body, stack) =>
                {
                    return false;
                }
                _ => {}
            }
        }
        true
    }

    let par_cfg = TargetConfig::default().with_parallel(true);

    // 1. Prefill (seq_q = 128, seq_kv = 256, d_head = 16, d_v = 16): tiled online softmax
    let prefill_mlir = r#"
module @attn_prefill {
  func.func @forward(
    %q: tensor<128x16xf32>,
    %k: tensor<256x16xf32>,
    %v: tensor<256x16xf32>
  ) -> tensor<128x16xf32> {
    %o = stablehlo.composite %q, %k, %v
      {name = "castforge.fused_attention", scale = 0.25 : f32, k_transposed = true}
      : (tensor<128x16xf32>, tensor<256x16xf32>, tensor<256x16xf32>) -> tensor<128x16xf32>
    func.return %o : tensor<128x16xf32>
  }
}
"#;
    let prefill_mod = parse_mlir(prefill_mlir).expect("parse prefill");
    let prefill_loop = try_lower_to_loop_ir(&prefill_mod, &par_cfg).expect("lower prefill");
    let prefill_k = &prefill_loop.kernels[0];
    let mut allocs = Vec::new();
    collect_allocs(&prefill_k.body, &mut allocs);
    for (name, len) in &allocs {
        if !prefill_k.is_output_buffer(name) {
            assert!(
                *len <= 64,
                "prefill workspace alloc {name} has len {len} > 64 (quadratic alloc forbidden)"
            );
        }
    }
    assert!(
        !has_div_inside_key_loop(&prefill_k.body, false),
        "prefill Loop-IR must not divide inside key loop"
    );
    assert!(
        v_reads_only_with_inner_dv(&prefill_k.body, &mut Vec::new()),
        "prefill Loop-IR must read V with dv as inner loop variable"
    );

    // 2. Decode (seq_q = 1, seq_kv = 256, d_head = 16, d_v = 16): two-stage split-KV
    let decode_mlir = r#"
module @attn_decode {
  func.func @forward(
    %q: tensor<1x16xf32>,
    %k: tensor<256x16xf32>,
    %v: tensor<256x16xf32>
  ) -> tensor<1x16xf32> {
    %o = stablehlo.composite %q, %k, %v
      {name = "castforge.fused_attention", scale = 0.25 : f32, k_transposed = true}
      : (tensor<1x16xf32>, tensor<256x16xf32>, tensor<256x16xf32>) -> tensor<1x16xf32>
    func.return %o : tensor<1x16xf32>
  }
}
"#;
    let decode_mod = parse_mlir(decode_mlir).expect("parse decode");
    let decode_loop = try_lower_to_loop_ir(&decode_mod, &par_cfg).expect("lower decode");
    let decode_k = &decode_loop.kernels[0];
    let top_par_fors: Vec<(&str, usize, bool)> = decode_k
        .body
        .iter()
        .filter_map(|s| match s {
            LoopStmt::For {
                var,
                upper,
                parallel,
                ..
            } => Some((var.as_str(), *upper, *parallel)),
            _ => None,
        })
        .collect();
    assert_eq!(
        top_par_fors,
        vec![("sp", 4, true), ("dv", 16, true)],
        "decode must emit two parallel stages over num_splits=4 and d_v=16"
    );
    assert!(
        !has_div_inside_key_loop(&decode_k.body, false),
        "decode Loop-IR must not divide inside key loop"
    );
    assert!(
        v_reads_only_with_inner_dv(&decode_k.body, &mut Vec::new()),
        "decode Loop-IR must read V with dv as inner loop variable"
    );

    // WGSL metadata confirms multi-stage GPU dispatch with stage 0 extent > 1
    let wgsl_meta =
        emit_wgsl_module_with_metadata(&decode_mod, &par_cfg).expect("wgsl decode meta");
    assert_eq!(wgsl_meta.kernels[0].stages.len(), 2);
    assert_eq!(wgsl_meta.kernels[0].stages[0].extent, 4);
    assert_eq!(wgsl_meta.kernels[0].stages[1].extent, 16);

    // 3. Long-context decode (seq_q = 1, seq_kv = 8192, d_v = 16): splits capped at 64
    let long_decode_mlir = r#"
module @attn_long_decode {
  func.func @forward(
    %q: tensor<1x16xf32>,
    %k: tensor<8192x16xf32>,
    %v: tensor<8192x16xf32>
  ) -> tensor<1x16xf32> {
    %o = stablehlo.composite %q, %k, %v
      {name = "castforge.fused_attention", scale = 0.25 : f32, k_transposed = true}
      : (tensor<1x16xf32>, tensor<8192x16xf32>, tensor<8192x16xf32>) -> tensor<1x16xf32>
    func.return %o : tensor<1x16xf32>
  }
}
"#;
    let long_mod = parse_mlir(long_decode_mlir).expect("parse long decode");
    let long_loop = try_lower_to_loop_ir(&long_mod, &par_cfg).expect("lower long decode");
    let mut long_allocs = Vec::new();
    collect_allocs(&long_loop.kernels[0].body, &mut long_allocs);
    for (name, len) in &long_allocs {
        if !long_loop.kernels[0].is_output_buffer(name) {
            assert!(
                *len <= 64 * 16,
                "long decode workspace {name} len {len} must be bounded by 64 * d_v"
            );
        }
    }

    // 4. All GPU + CPU Loop-IR backends emit cleanly for both prefill and split-KV decode
    for target in [
        CodegenTarget::Cuda,
        CodegenTarget::Hip,
        CodegenTarget::Msl,
        CodegenTarget::OpenCl,
        CodegenTarget::Wgsl,
    ] {
        let p_src = generate_code_with_config(&prefill_mod, target, &par_cfg)
            .unwrap_or_else(|e| panic!("prefill {target:?} failed: {e}"));
        let d_src = generate_code_with_config(&decode_mod, target, &par_cfg)
            .unwrap_or_else(|e| panic!("decode {target:?} failed: {e}"));
        assert!(!p_src.contains("attn_scores_"));
        assert!(!d_src.contains("attn_scores_"));
        assert!(d_src.contains("attn_pacc_"));
    }
}

#[test]
fn test_loop_ir_tiled_attention_numerical_parity_and_neg_inf_masks() {
    use castforge::codegen::{
        TargetConfig, emit_c_from_loop_ir, emit_c_from_loop_ir_with_config, evaluate_module,
        generate_synthetic_inputs, try_lower_to_loop_ir,
    };
    use std::fmt::Write;
    use std::process::Command;

    let seq_cfg = TargetConfig::default();
    let par_cfg = TargetConfig::default().with_parallel(true);

    // 1. C99 Loop-IR numerical parity against eval_module for prefill, split-KV decode,
    //    multi-tile-per-split decode, small-batch decode, masked/unmasked, k_transposed,
    //    and non-f32 (f64) dtypes.
    let cases = [
        (
            "prefill_masked_kt_f64",
            true,
            r#"
module @prefill_masked_kt_f64 {
  func.func @forward(
    %q: tensor<8x8xf64>,
    %k: tensor<80x8xf64>,
    %v: tensor<80x10xf64>,
    %m: tensor<8x80xf64>
  ) -> tensor<8x10xf64> {
    %o = stablehlo.composite %q, %k, %v, %m
      {name = "castforge.fused_attention", scale = 0.25 : f32, k_transposed = true}
      : (tensor<8x8xf64>, tensor<80x8xf64>, tensor<80x10xf64>, tensor<8x80xf64>)
      -> tensor<8x10xf64>
    func.return %o : tensor<8x10xf64>
  }
}
"#,
        ),
        (
            "decode_split_kv_masked_kt_f64",
            true,
            r#"
module @decode_split_kv_masked_kt_f64 {
  func.func @forward(
    %q: tensor<1x8xf64>,
    %k: tensor<130x8xf64>,
    %v: tensor<130x10xf64>,
    %m: tensor<1x130xf64>
  ) -> tensor<1x10xf64> {
    %o = stablehlo.composite %q, %k, %v, %m
      {name = "castforge.fused_attention", scale = 0.35355339 : f32, k_transposed = true}
      : (tensor<1x8xf64>, tensor<130x8xf64>, tensor<130x10xf64>, tensor<1x130xf64>)
      -> tensor<1x10xf64>
    func.return %o : tensor<1x10xf64>
  }
}
"#,
        ),
        (
            "decode_split_kv_unmasked_knt_f32",
            false,
            r#"
module @decode_split_kv_unmasked_knt_f32 {
  func.func @forward(
    %q: tensor<1x8xf32>,
    %k: tensor<8x130xf32>,
    %v: tensor<130x10xf32>
  ) -> tensor<1x10xf32> {
    %o = stablehlo.composite %q, %k, %v
      {name = "castforge.fused_attention", scale = 0.25 : f32, k_transposed = false}
      : (tensor<1x8xf32>, tensor<8x130xf32>, tensor<130x10xf32>) -> tensor<1x10xf32>
    func.return %o : tensor<1x10xf32>
  }
}
"#,
        ),
        (
            "small_batch_split_kv_f32",
            false,
            r#"
module @small_batch_split_kv_f32 {
  func.func @forward(
    %q: tensor<2x8xf32>,
    %k: tensor<130x8xf32>,
    %v: tensor<130x10xf32>,
    %m: tensor<2x130xf32>
  ) -> tensor<2x10xf32> {
    %o = stablehlo.composite %q, %k, %v, %m
      {name = "castforge.fused_attention", scale = 0.5 : f32, k_transposed = true}
      : (tensor<2x8xf32>, tensor<130x8xf32>, tensor<130x10xf32>, tensor<2x130xf32>)
      -> tensor<2x10xf32>
    func.return %o : tensor<2x10xf32>
  }
}
"#,
        ),
    ];

    let tmp_dir = std::env::temp_dir().join(format!("cf_attn_parity_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");

    for (label, is_f64, mlir) in cases {
        let module = parse_mlir(mlir).unwrap_or_else(|e| panic!("parse {label}: {e}"));
        let inputs = generate_synthetic_inputs(&module, None).expect("synth inputs");
        let expected = &evaluate_module(&module, &inputs).expect("eval ref")[0];
        let c_ty = if is_f64 { "double" } else { "float" };

        for (tag, cfg) in [("seq", &seq_cfg), ("par", &par_cfg)] {
            let loop_mod = try_lower_to_loop_ir(&module, cfg).expect("lower loop ir");
            let c_src =
                emit_c_from_loop_ir_with_config(&loop_mod, cfg).expect("emit c from loop ir");
            let mut main_src = String::new();
            let _ = writeln!(main_src, "{c_src}");
            let _ = writeln!(main_src, "#include <stdio.h>");
            let _ = writeln!(main_src, "int main(void) {{");
            let mut arg_names = Vec::new();
            for (idx, inp) in inputs.iter().enumerate() {
                let name = format!("in_{idx}");
                let _ = write!(main_src, "  {c_ty} {name}[{}] = {{", inp.len());
                for (j, v) in inp.iter().enumerate() {
                    if j > 0 {
                        main_src.push_str(", ");
                    }
                    let _ = write!(main_src, "{v:.9e}");
                }
                let _ = writeln!(main_src, "}};");
                arg_names.push(name);
            }
            let _ = writeln!(main_src, "  {c_ty} out[{}] = {{0}};", expected.len());
            let _ = writeln!(main_src, "  forward({}, out);", arg_names.join(", "));
            let _ = writeln!(
                main_src,
                "  for (int i = 0; i < {}; ++i) printf(\"%.7e\\n\", (double)out[i]);",
                expected.len()
            );
            let _ = writeln!(main_src, "  return 0;\n}}");

            let src_path = tmp_dir.join(format!("{label}_{tag}.c"));
            let bin_path = tmp_dir.join(format!("{label}_{tag}"));
            std::fs::write(&src_path, main_src).expect("write c");
            let cc_out = Command::new("cc")
                .args(["-O2", "-std=c99"])
                .arg(&src_path)
                .arg("-lm")
                .arg("-o")
                .arg(&bin_path)
                .output()
                .expect("cc");
            assert!(
                cc_out.status.success(),
                "cc failed for {label}_{tag}: {}",
                String::from_utf8_lossy(&cc_out.stderr)
            );
            let run_out = Command::new(&bin_path).output().expect("run");
            assert!(
                run_out.status.success(),
                "run failed for {label}_{tag}: {}",
                String::from_utf8_lossy(&run_out.stderr)
            );
            let actual: Vec<f32> = String::from_utf8_lossy(&run_out.stdout)
                .split_whitespace()
                .map(|s| s.parse::<f64>().expect("parse float") as f32)
                .collect();
            assert_eq!(actual.len(), expected.len(), "{label}_{tag} len mismatch");
            let max_diff = actual
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "{label}_{tag} max_abs_diff = {max_diff} >= 1e-4"
            );
        }
    }

    // 2. Explicit -inf tile & all-masked row test (prefill + split-KV decode) via C99 Loop-IR
    let neg_inf_prefill = parse_mlir(
        r#"
module @neg_inf_prefill {
  func.func @forward_prefill(
    %q: tensor<6x4xf32>,
    %k: tensor<130x4xf32>,
    %v: tensor<130x4xf32>,
    %m: tensor<6x130xf32>
  ) -> tensor<6x4xf32> {
    %o = stablehlo.composite %q, %k, %v, %m
      {name = "castforge.fused_attention", scale = 0.5 : f32, k_transposed = true}
      : (tensor<6x4xf32>, tensor<130x4xf32>, tensor<130x4xf32>, tensor<6x130xf32>)
      -> tensor<6x4xf32>
    func.return %o : tensor<6x4xf32>
  }
}
"#,
    )
    .expect("parse neg_inf_prefill");
    let neg_inf_decode = parse_mlir(
        r#"
module @neg_inf_decode {
  func.func @forward_decode(
    %q: tensor<1x4xf32>,
    %k: tensor<130x4xf32>,
    %v: tensor<130x4xf32>,
    %m: tensor<1x130xf32>
  ) -> tensor<1x4xf32> {
    %o = stablehlo.composite %q, %k, %v, %m
      {name = "castforge.fused_attention", scale = 0.5 : f32, k_transposed = true}
      : (tensor<1x4xf32>, tensor<130x4xf32>, tensor<130x4xf32>, tensor<1x130xf32>)
      -> tensor<1x4xf32>
    func.return %o : tensor<1x4xf32>
  }
}
"#,
    )
    .expect("parse neg_inf_decode");

    let prefill_c = emit_c_from_loop_ir(
        &try_lower_to_loop_ir(&neg_inf_prefill, &par_cfg).expect("lower neg_inf_prefill"),
    )
    .expect("emit prefill c");
    let decode_c = emit_c_from_loop_ir(
        &try_lower_to_loop_ir(&neg_inf_decode, &par_cfg).expect("lower neg_inf_decode"),
    )
    .expect("emit decode c");

    let driver = r#"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int check_prefill(void) {
    float q[6 * 4], k[130 * 4], v[130 * 4], m[6 * 130], out[6 * 4];
    for (int i = 0; i < 6 * 4; ++i) q[i] = 0.25f;
    for (int j = 0; j < 130; ++j) {
        for (int d = 0; d < 4; ++d) {
            k[j * 4 + d] = 0.1f * (float)((j + d) % 5);
            v[j * 4 + d] = (float)(j + 1) + 0.1f * (float)d;
        }
    }
    for (int r = 0; r < 6; ++r) {
        for (int j = 0; j < 130; ++j) {
            if (r == 0) {
                /* Entire row masked with -inf -> must produce 0.0, no NaN */
                m[r * 130 + j] = -INFINITY;
            } else if (r == 1) {
                /* Tile 0 (0..64) all -inf, Tile 1 (64..128) finite, Tile 2 all -inf */
                m[r * 130 + j] = (j >= 64 && j < 128) ? 0.0f : -INFINITY;
            } else {
                /* Only key 129 unmasked in tail tile */
                m[r * 130 + j] = (j == 129) ? 0.0f : -INFINITY;
            }
        }
    }
    forward_prefill(q, k, v, m, out);
    for (int i = 0; i < 24; ++i) {
        if (!isfinite(out[i])) return 1;
    }
    /* Row 0: all masked -> 0.0 */
    for (int d = 0; d < 4; ++d) {
        if (fabsf(out[d]) > 1e-6f) return 2;
    }
    /* Row 2: only key 129 unmasked -> must equal v[129, d] */
    for (int d = 0; d < 4; ++d) {
        float expected = v[129 * 4 + d];
        if (fabsf(out[2 * 4 + d] - expected) > 1e-4f) return 3;
    }
    return 0;
}

static int check_decode(void) {
    float q[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    float k[130 * 4], v[130 * 4], m[130], out[4];
    for (int j = 0; j < 130; ++j) {
        for (int d = 0; d < 4; ++d) {
            k[j * 4 + d] = 0.1f * (float)((j + d) % 5);
            v[j * 4 + d] = (float)(j + 1) + 0.1f * (float)d;
        }
    }
    /* Case A: all -inf -> must produce 0.0 */
    for (int j = 0; j < 130; ++j) m[j] = -INFINITY;
    forward_decode(q, k, v, m, out);
    for (int d = 0; d < 4; ++d) {
        if (!isfinite(out[d]) || fabsf(out[d]) > 1e-6f) return 4;
    }
    /* Case B: split 0 and split 1 all -inf, only key 129 in split 2 unmasked */
    m[129] = 0.0f;
    forward_decode(q, k, v, m, out);
    for (int d = 0; d < 4; ++d) {
        float expected = v[129 * 4 + d];
        if (!isfinite(out[d]) || fabsf(out[d] - expected) > 1e-4f) return 5;
    }
    return 0;
}

int main(void) {
    int rc = check_prefill();
    if (rc != 0) { fprintf(stderr, "prefill failed: %d\n", rc); return rc; }
    rc = check_decode();
    if (rc != 0) { fprintf(stderr, "decode failed: %d\n", rc); return rc; }
    return 0;
}
"#;

    let c_path = tmp_dir.join("test_neginf.c");
    let bin_path = tmp_dir.join("test_neginf");
    let prefill_path = tmp_dir.join("prefill.c");
    let decode_path = tmp_dir.join("decode.c");
    std::fs::write(&prefill_path, prefill_c).expect("write prefill.c");
    std::fs::write(&decode_path, decode_c).expect("write decode.c");
    let main_src = format!(
        "void forward_prefill(const float*, const float*, const float*, const float*, float*);\n\
         void forward_decode(const float*, const float*, const float*, const float*, float*);\n\
         {driver}"
    );
    std::fs::write(&c_path, main_src).expect("write main.c");

    let cc_out = Command::new("cc")
        .args(["-O2", "-std=c99"])
        .arg(&prefill_path)
        .arg(&decode_path)
        .arg(&c_path)
        .arg("-lm")
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("invoke cc");
    assert!(
        cc_out.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let run_out = Command::new(&bin_path).output().expect("run test_neginf");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    assert!(
        run_out.status.success(),
        "test_neginf failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
}
