//! Scaling and equivalence regression tests for linear batch block rewriting across
//! `sanitize-numerics`, `instrument-profiling`, `shard-spmd`, `coalesce-all-reduce`,
//! and `flatten-elementwise`.

use castforge::ir::{import_hf_config_json_with_options, parse_mlir, print_mlir};
use castforge::passes::{
    CoalesceAllReducePass, FlattenElementwisePass, InstrumentProfilingPass, Pass,
    SanitizeNumericsPass, ShardSpmdPass,
};
use std::fmt::Write as _;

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
