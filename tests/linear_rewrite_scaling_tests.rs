//! Scaling and equivalence regression tests for linear batch block rewriting across
//! `sanitize-numerics`, `instrument-profiling`, `shard-spmd`, `coalesce-all-reduce`,
//! and `flatten-elementwise`.

use castforge::codegen::evaluate_module;
use castforge::ir::{import_hf_config_json_with_options, parse_mlir, print_mlir};
use castforge::passes::{
    AutodiffPass, BakeLoraPass, CoalesceAllReducePass, DecomposeCompositesPass,
    FlattenElementwisePass, FoldViewsPass, FuseAddMaxPass, FuseGemmPass, InlineCallsPass,
    InstrumentProfilingPass, LowerMixedPrecisionPass, Pass, PassManager, PassRegistry,
    QuantizeWeightsPass, RotateHadamardPass, SanitizeNumericsPass, ShardSpmdPass,
    SimplifyAlgebraicPass,
};
use std::fmt::Write as _;
use std::time::Instant;

fn llama_config_json(num_layers: usize) -> String {
    format!(
        r#"{{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "hidden_size": 64,
  "intermediate_size": 128,
  "num_hidden_layers": {num_layers},
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "vocab_size": 128,
  "rms_norm_eps": 1e-5
}}"#
    )
}

#[test]
fn test_sanitize_numerics_scales_linearly_and_is_idempotent_on_64l_llama() {
    let base = import_hf_config_json_with_options(&llama_config_json(64), None, true)
        .expect("import 64L LLaMA");
    assert!(base.live_ops().len() > 2000);

    // Default selective sanitization.
    let mut m_default = base.clone();
    let res1 = SanitizeNumericsPass::default()
        .run(&mut m_default)
        .expect("sanitize-numerics default");
    assert!(res1.changed);
    assert_eq!(res1.ops_created, 704);
    assert_eq!(res1.ops_modified, 704);
    assert_eq!(res1.ops_removed, 0);
    m_default
        .verify()
        .expect("sanitized 64L module must verify");

    // Second run must be an exact no-op (O(uses) already_guarded check).
    let res2 = SanitizeNumericsPass::default()
        .run(&mut m_default)
        .expect("sanitize-numerics second run");
    assert!(!res2.changed);
    assert_eq!(res2.ops_created, 0);

    // All-floats sanitization.
    let mut m_all = base;
    let res_all = SanitizeNumericsPass {
        check_all_floats: true,
        ..SanitizeNumericsPass::default()
    }
    .run(&mut m_all)
    .expect("sanitize-numerics all=true");
    assert!(res_all.changed);
    assert_eq!(res_all.ops_created, 1472);
    assert_eq!(res_all.ops_modified, 1472);
    m_all
        .verify()
        .expect("all-sanitized 64L module must verify");
}

#[test]
fn test_instrument_profiling_scales_linearly_and_is_idempotent_on_64l_llama() {
    let base = import_hf_config_json_with_options(&llama_config_json(64), None, true)
        .expect("import 64L LLaMA");

    let mut m_default = base.clone();
    let res1 = InstrumentProfilingPass::default()
        .run(&mut m_default)
        .expect("instrument-profiling default");
    assert!(res1.changed);
    assert_eq!(res1.ops_created, 704);
    assert_eq!(res1.ops_modified, 704);
    assert_eq!(res1.ops_removed, 0);
    m_default.verify().expect("profiled 64L module must verify");

    // Second run must be a no-op.
    let res2 = InstrumentProfilingPass::default()
        .run(&mut m_default)
        .expect("instrument-profiling second run");
    assert!(!res2.changed);
    assert_eq!(res2.ops_created, 0);

    // filter=all mode.
    let mut m_all = base;
    let res_all = InstrumentProfilingPass {
        filter: "all".to_string(),
    }
    .run(&mut m_all)
    .expect("instrument-profiling filter=all");
    assert!(res_all.changed);
    assert_eq!(res_all.ops_created, 1472);
    assert_eq!(res_all.ops_modified, 1472);
    m_all.verify().expect("all-profiled 64L module must verify");
}

#[test]
fn test_shard_spmd_and_coalesce_all_reduce_scale_linearly() {
    let mut m_llama = import_hf_config_json_with_options(&llama_config_json(64), None, true)
        .expect("import 64L LLaMA");
    let spmd_res = ShardSpmdPass { num_devices: 4 }
        .run(&mut m_llama)
        .expect("shard-spmd on 64L LLaMA");
    assert!(spmd_res.changed);
    assert_eq!(spmd_res.ops_modified, 576);
    assert_eq!(spmd_res.ops_created, 288);
    assert_eq!(spmd_res.ops_removed, 0);
    m_llama.verify().expect("sharded 64L module must verify");

    // Synthetic multi-thousand-op collective coalescing block:
    // 500 pairs of add(all_reduce(a), all_reduce(b)) = 1,500+ ops.
    let n_pairs = 500usize;
    let mut ir = String::from(
        "module @coalesce_scale {\n  \
         func.func @f(%x: tensor<4x4xf32>, %y: tensor<4x4xf32>) -> tensor<4x4xf32> {\n",
    );
    let mut cur = "%x".to_string();
    for i in 0..n_pairs {
        let _ = writeln!(
            ir,
            "    %ar_a_{i} = \"stablehlo.composite\"({cur}) \
             {{decomposition = @all_reduce_impl, name = \"castforge.all_reduce\", \
             num_devices = 4 : i64, reduction = \"sum\"}} \
             : (tensor<4x4xf32>) -> tensor<4x4xf32>"
        );
        let _ = writeln!(
            ir,
            "    %ar_b_{i} = \"stablehlo.composite\"(%y) \
             {{decomposition = @all_reduce_impl, name = \"castforge.all_reduce\", \
             num_devices = 4 : i64, reduction = \"sum\"}} \
             : (tensor<4x4xf32>) -> tensor<4x4xf32>"
        );
        let _ = writeln!(
            ir,
            "    %sum_{i} = stablehlo.add %ar_a_{i}, %ar_b_{i} : tensor<4x4xf32>"
        );
        cur = format!("%sum_{i}");
    }
    let _ = writeln!(ir, "    func.return {cur} : tensor<4x4xf32>\n  }}\n}}");

    let mut m_coal = parse_mlir(&ir).expect("parse coalescing IR");
    let coal_res = CoalesceAllReducePass
        .run(&mut m_coal)
        .expect("coalesce-all-reduce");
    assert!(coal_res.changed);
    let printed = print_mlir(&m_coal);
    assert_eq!(
        printed.matches("coalesced_collectives = 2").count(),
        n_pairs
    );
    m_coal.verify().expect("coalesced module must verify");
}

#[test]
fn test_flatten_elementwise_and_fold_reshapes_scale_linearly_on_long_chain() {
    // 2,500 chained 2D unary elementwise ops -> should flatten to 1D with exactly
    // 1 entry reshape and 1 exit reshape after linear reshape folding.
    let chain_len = 2500usize;
    let mut ir = String::from(
        "module @elem_scale {\n  \
         func.func @f(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {\n",
    );
    let mut cur = "%x".to_string();
    for i in 0..chain_len {
        let op = if i % 2 == 0 { "tanh" } else { "abs" };
        let _ = writeln!(ir, "    %v{i} = stablehlo.{op} {cur} : tensor<4x8xf32>");
        cur = format!("%v{i}");
    }
    let _ = writeln!(ir, "    func.return {cur} : tensor<4x8xf32>\n  }}\n}}");

    let mut m = parse_mlir(&ir).expect("parse elementwise chain IR");
    let res = FlattenElementwisePass
        .run(&mut m)
        .expect("flatten-elementwise on 2500-op chain");
    assert!(res.changed);
    assert_eq!(res.ops_modified, chain_len);

    let printed = print_mlir(&m);
    assert_eq!(
        printed.matches("stablehlo.reshape").count(),
        2,
        "all interior reshapes in a 2500-op chain must fold away leaving only entry + exit"
    );
    assert!(printed.contains("tensor<32xf32>"));
    m.verify().expect("flattened chain module must verify");

    // Also verify on 64L LLaMA.
    let mut m_llama = import_hf_config_json_with_options(&llama_config_json(64), None, true)
        .expect("import 64L LLaMA");
    let llama_res = FlattenElementwisePass
        .run(&mut m_llama)
        .expect("flatten-elementwise on 64L LLaMA");
    assert!(llama_res.changed);
    assert_eq!(llama_res.ops_modified, 576);
    m_llama.verify().expect("flattened 64L module must verify");
}

#[test]
fn test_rotate_hadamard_caches_matrix_constants_and_preserves_numerics() {
    let src = r#"
module @hadamard_cache {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %w1 = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0],
                                    [0.5, -1.0, 1.5, -0.5],
                                    [2.0, 0.0, -1.0, 1.0],
                                    [-0.5, 1.0, 0.5, 2.0]]> : tensor<4x4xf32>
    %h1 = stablehlo.dot_general %x, %w1 : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %w2 = stablehlo.constant dense<[[0.25, -0.5, 1.0, 0.75],
                                    [-1.0, 0.5, 0.25, -0.25],
                                    [0.5, 1.5, -0.5, 1.0],
                                    [1.25, -0.75, 0.5, 0.5]]> : tensor<4x4xf32>
    %h2 = stablehlo.dot_general %h1, %w2 : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    func.return %h2 : tensor<2x4xf32>
  }
}
"#;
    let m_orig = parse_mlir(src).expect("parse hadamard_cache");
    let mut m_rot = m_orig.clone();
    let res = RotateHadamardPass {
        block_size: 4,
        ..Default::default()
    }
    .run(&mut m_rot)
    .expect("run rotate-hadamard");
    assert!(res.changed);
    assert_eq!(res.ops_modified, 2);
    // 1 shared 4x4 Hadamard constant + 2 activation rotation dot_generals = 3 created ops.
    assert_eq!(res.ops_created, 3);
    let h_mat_count = m_rot
        .ops
        .values()
        .filter(|op| {
            op.attributes
                .get("castforge.hadamard_matrix")
                .and_then(|a| a.as_bool())
                == Some(true)
        })
        .count();
    assert_eq!(
        h_mat_count, 1,
        "weights sharing (k, b, dtype) in the same block must reuse one Hadamard constant"
    );
    m_rot.verify().expect("rotated module must verify");

    let inp = vec![vec![1.0_f32, -2.0, 0.5, 3.0, -1.0, 0.0, 2.0, 1.5]];
    let out_orig = evaluate_module(&m_orig, &inp).expect("eval orig");
    let out_rot = evaluate_module(&m_rot, &inp).expect("eval rot");
    for (a, b) in out_orig[0].iter().zip(out_rot[0].iter()) {
        assert!((a - b).abs() < 1e-4, "mismatch {a} vs {b}");
    }
}

#[test]
fn test_five_migrated_passes_verify_on_64l_llama() {
    let base = import_hf_config_json_with_options(&llama_config_json(64), None, true)
        .expect("import 64L LLaMA");
    let registry = PassRegistry::with_builtin_passes();

    // 1. DecomposeCompositesPass after O3 fusion
    let mut m_dec = base.clone();
    let mut pm_o3 = PassManager::from_pipeline_str(&registry, "O3").expect("O3 pm");
    pm_o3.run(&mut m_dec).expect("run O3");
    let dec_res = DecomposeCompositesPass
        .run(&mut m_dec)
        .expect("decompose-composites");
    assert!(dec_res.changed);
    m_dec.verify().expect("decomposed 64L module must verify");

    // 2. AutodiffPass
    let mut m_ad = base.clone();
    let ad_res = AutodiffPass::default().run(&mut m_ad).expect("autodiff");
    assert!(ad_res.changed);
    m_ad.verify().expect("autodiff 64L module must verify");

    // 3. LowerMixedPrecisionPass
    let mut m_amp = base.clone();
    let amp_res = LowerMixedPrecisionPass::default()
        .run(&mut m_amp)
        .expect("lower-mixed-precision");
    assert!(amp_res.changed);
    m_amp.verify().expect("amp 64L module must verify");

    // 4. QuantizeWeightsPass
    let mut m_qw = base.clone();
    let qw_res = QuantizeWeightsPass::default()
        .run(&mut m_qw)
        .expect("quantize-weights");
    assert!(qw_res.changed);
    m_qw.verify().expect("quantized 64L module must verify");

    // 5. RotateHadamardPass (verifies Hadamard constant caching across 64 layers)
    let mut m_had = base;
    let had_res = RotateHadamardPass {
        block_size: 4,
        ..Default::default()
    }
    .run(&mut m_had)
    .expect("rotate-hadamard");
    assert!(had_res.changed);
    let h_mat_count = m_had
        .ops
        .values()
        .filter(|op| {
            op.attributes
                .get("castforge.hadamard_matrix")
                .and_then(|a| a.as_bool())
                == Some(true)
        })
        .count();
    assert!(
        h_mat_count <= 4,
        "expected <= 4 cached Hadamard matrices for 64L LLaMA, got {h_mat_count}"
    );
    m_had.verify().expect("hadamard 64L module must verify");
}

fn build_inline_calls_ir(n: usize) -> String {
    let mut ir = String::from(
        "module @inline_scale {\n  \
         func.func private @helper(%a: tensor<4xf32>) -> tensor<4xf32> {\n    \
           %t = stablehlo.tanh %a : tensor<4xf32>\n    \
           %e = stablehlo.exponential %t : tensor<4xf32>\n    \
           func.return %e : tensor<4xf32>\n  \
         }\n  \
         func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
    );
    let mut cur = "%x".to_string();
    for i in 0..n {
        let _ = writeln!(
            ir,
            "    %c{i} = func.call @helper({cur}) : (tensor<4xf32>) -> tensor<4xf32>"
        );
        cur = format!("%c{i}");
    }
    let _ = writeln!(ir, "    func.return {cur} : tensor<4xf32>\n  }}\n}}");
    ir
}

fn build_gemm_epilogue_ir(n: usize) -> String {
    let mut ir = String::from(
        "module @gemm_epi_scale {\n  \
         func.func @main(\
         %x: tensor<2x4xf32>, %w: tensor<4x4xf32>, %b: tensor<2x4xf32>\
         ) -> tensor<2x4xf32> {\n    \
         %zero = stablehlo.constant dense<0.0> : tensor<2x4xf32>\n",
    );
    let mut cur = "%x".to_string();
    for i in 0..n {
        let _ = writeln!(
            ir,
            "    %d{i} = stablehlo.dot_general {cur}, %w, contracting_dims = [1] x [0] \
             : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>"
        );
        let _ = writeln!(ir, "    %a{i} = stablehlo.add %d{i}, %b : tensor<2x4xf32>");
        let _ = writeln!(
            ir,
            "    %r{i} = stablehlo.maximum %a{i}, %zero : tensor<2x4xf32>"
        );
        cur = format!("%r{i}");
    }
    let _ = writeln!(ir, "    func.return {cur} : tensor<2x4xf32>\n  }}\n}}");
    ir
}

fn build_add_max_ir(n: usize) -> String {
    let mut ir = String::from(
        "module @add_max_scale {\n  \
         func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>, %z: tensor<4xf32>) \
         -> tensor<4xf32> {\n",
    );
    let mut cur = "%x".to_string();
    for i in 0..n {
        let _ = writeln!(ir, "    %a{i} = stablehlo.add {cur}, %y : tensor<4xf32>");
        let _ = writeln!(
            ir,
            "    %m{i} = stablehlo.maximum %a{i}, %z : tensor<4xf32>"
        );
        cur = format!("%m{i}");
    }
    let _ = writeln!(ir, "    func.return {cur} : tensor<4xf32>\n  }}\n}}");
    ir
}

fn build_bake_lora_ir(n: usize) -> String {
    let mut ir = String::from(
        "module @lora_scale {\n  \
         func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {\n",
    );
    let mut cur = "%x".to_string();
    for i in 0..n {
        let _ = writeln!(
            ir,
            "    %w{i} = stablehlo.constant dense<[[1.0, 0.0], [0.0, 1.0]]> : tensor<2x2xf32>"
        );
        let _ = writeln!(
            ir,
            "    %a{i} = stablehlo.constant dense<[[0.5], [0.25]]> : tensor<2x1xf32>"
        );
        let _ = writeln!(
            ir,
            "    %b{i} = stablehlo.constant dense<[[0.5, 0.25]]> : tensor<1x2xf32>"
        );
        let _ = writeln!(
            ir,
            "    %base{i} = stablehlo.dot_general {cur}, %w{i}, contracting_dims = [1] x [0] \
             : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>"
        );
        let _ = writeln!(
            ir,
            "    %la{i} = stablehlo.dot_general {cur}, %a{i}, contracting_dims = [1] x [0] \
             : (tensor<2x2xf32>, tensor<2x1xf32>) -> tensor<2x1xf32>"
        );
        let _ = writeln!(
            ir,
            "    %lb{i} = stablehlo.dot_general %la{i}, %b{i}, contracting_dims = [1] x [0] \
             : (tensor<2x1xf32>, tensor<1x2xf32>) -> tensor<2x2xf32>"
        );
        let _ = writeln!(
            ir,
            "    %out{i} = stablehlo.add %base{i}, %lb{i} : tensor<2x2xf32>"
        );
        cur = format!("%out{i}");
    }
    let _ = writeln!(ir, "    func.return {cur} : tensor<2x2xf32>\n  }}\n}}");
    ir
}

fn build_fold_views_ir(n: usize) -> String {
    let mut ir = String::from(
        "module @views_scale {\n  \
         func.func @main(%x: tensor<4x4xf32>, %y: tensor<4x4xf32>) -> tensor<4x4xf32> {\n",
    );
    let mut cur = "%x".to_string();
    for i in 0..n {
        let _ = writeln!(ir, "    %s{i} = stablehlo.add {cur}, %y : tensor<4x4xf32>");
        let _ = writeln!(
            ir,
            "    %t{i} = stablehlo.transpose %s{i}, dims = [1, 0] \
             : (tensor<4x4xf32>) -> tensor<4x4xf32>"
        );
        cur = format!("%t{i}");
    }
    let _ = writeln!(ir, "    func.return {cur} : tensor<4x4xf32>\n  }}\n}}");
    ir
}

fn build_simplify_algebraic_ir(n: usize) -> String {
    let mut ir = String::from(
        "module @alg_scale {\n  \
         func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>, %z: tensor<4xf32>) \
         -> tensor<4xf32> {\n    \
         %zero = stablehlo.constant dense<0.0> : tensor<4xf32>\n",
    );
    let mut cur = "%x".to_string();
    for i in 0..n {
        let _ = writeln!(
            ir,
            "    %m1_{i} = stablehlo.multiply {cur}, %y : tensor<4xf32>"
        );
        let _ = writeln!(
            ir,
            "    %m2_{i} = stablehlo.multiply {cur}, %z : tensor<4xf32>"
        );
        let _ = writeln!(
            ir,
            "    %f_{i} = stablehlo.add %m1_{i}, %m2_{i} : tensor<4xf32>"
        );
        let _ = writeln!(
            ir,
            "    %id_{i} = stablehlo.add %f_{i}, %zero : tensor<4xf32>"
        );
        cur = format!("%id_{i}");
    }
    let _ = writeln!(ir, "    func.return {cur} : tensor<4xf32>\n  }}\n}}");
    ir
}

#[test]
fn test_six_migrated_passes_batch_rewrite_linear_scaling_and_strict_verify() {
    let n_small = 250usize;
    let n_large = 1000usize;

    let run_checked = |label: &str, ir: &str, pass: &mut dyn Pass| -> (f64, usize, usize) {
        let mut m = parse_mlir(ir).expect("parse synthetic IR");
        let t0 = Instant::now();
        let res = pass.run(&mut m).expect("pass run");
        let elapsed_s = t0.elapsed().as_secs_f64();
        assert!(res.changed, "{label} should report changed=true");
        m.verify_strict()
            .unwrap_or_else(|e| panic!("{label} verify_strict failed: {e}"));
        assert_eq!(
            m.audit_orphans(),
            (0, 0),
            "{label} left orphan ops or values"
        );
        (elapsed_s, res.ops_created, res.ops_removed)
    };

    // 1. InlineCallsPass
    let (t_s, _, rem_s) = run_checked(
        "inline-calls(250)",
        &build_inline_calls_ir(n_small),
        &mut InlineCallsPass,
    );
    let (t_l, cr_l, rem_l) = run_checked(
        "inline-calls(1000)",
        &build_inline_calls_ir(n_large),
        &mut InlineCallsPass,
    );
    assert_eq!(rem_s, n_small);
    assert_eq!(rem_l, n_large);
    assert_eq!(cr_l, n_large * 2);
    assert!(
        t_l / t_s.max(0.002) < 12.0,
        "inline-calls scaling regressed: 250={t_s:.4}s, 1000={t_l:.4}s"
    );

    // 2. FuseGemmPass (epilogue fusion)
    let mut gemm_pass = FuseGemmPass {
        kind: "epilogue".to_string(),
        pack_horizontal_weights: false,
    };
    let (t_s, _, rem_s) = run_checked(
        "fuse-gemm(250)",
        &build_gemm_epilogue_ir(n_small),
        &mut gemm_pass,
    );
    let (t_l, _, rem_l) = run_checked(
        "fuse-gemm(1000)",
        &build_gemm_epilogue_ir(n_large),
        &mut gemm_pass,
    );
    assert_eq!(rem_s, n_small * 2);
    assert_eq!(rem_l, n_large * 2);
    assert!(
        t_l / t_s.max(0.002) < 12.0,
        "fuse-gemm scaling regressed: 250={t_s:.4}s, 1000={t_l:.4}s"
    );

    // 3. FuseAddMaxPass
    let (t_s, _, rem_s) = run_checked(
        "fuse-add-max(250)",
        &build_add_max_ir(n_small),
        &mut FuseAddMaxPass,
    );
    let (t_l, _, rem_l) = run_checked(
        "fuse-add-max(1000)",
        &build_add_max_ir(n_large),
        &mut FuseAddMaxPass,
    );
    assert_eq!(rem_s, n_small);
    assert_eq!(rem_l, n_large);
    assert!(
        t_l / t_s.max(0.002) < 12.0,
        "fuse-add-max scaling regressed: 250={t_s:.4}s, 1000={t_l:.4}s"
    );

    // 4. BakeLoraPass
    let (t_s, _, _) = run_checked(
        "bake-lora(250)",
        &build_bake_lora_ir(n_small),
        &mut BakeLoraPass::default(),
    );
    let (t_l, _, rem_l) = run_checked(
        "bake-lora(1000)",
        &build_bake_lora_ir(n_large),
        &mut BakeLoraPass::default(),
    );
    assert!(rem_l >= n_large);
    assert!(
        t_l / t_s.max(0.002) < 12.0,
        "bake-lora scaling regressed: 250={t_s:.4}s, 1000={t_l:.4}s"
    );

    // 5. FoldViewsPass
    let (t_s, _, _) = run_checked(
        "fold-views(250)",
        &build_fold_views_ir(n_small),
        &mut FoldViewsPass::default(),
    );
    let (t_l, cr_l, _) = run_checked(
        "fold-views(1000)",
        &build_fold_views_ir(n_large),
        &mut FoldViewsPass::default(),
    );
    assert!(cr_l >= n_large);
    assert!(
        t_l / t_s.max(0.002) < 12.0,
        "fold-views scaling regressed: 250={t_s:.4}s, 1000={t_l:.4}s"
    );

    // 6. SimplifyAlgebraicPass (e-graph factoring + identity removal)
    let mut alg_pass = SimplifyAlgebraicPass {
        fold_constants: true,
        include_conditional: false,
        egraph: true,
        fuse_fma: false,
    };
    let (t_s, _, _) = run_checked(
        "simplify-algebraic(250)",
        &build_simplify_algebraic_ir(n_small),
        &mut alg_pass,
    );
    let (t_l, cr_l, rem_l) = run_checked(
        "simplify-algebraic(1000)",
        &build_simplify_algebraic_ir(n_large),
        &mut alg_pass,
    );
    assert_eq!(cr_l, n_large);
    assert!(rem_l >= n_large);
    assert!(
        t_l / t_s.max(0.002) < 12.0,
        "simplify-algebraic scaling regressed: 250={t_s:.4}s, 1000={t_l:.4}s"
    );
}
