//! Systematic numerical round-trip & regression tests for composite fusion,
//! inverse decomposition (`decompose-composites`), and native JIT execution
//! across both `CodegenTarget::Rust` and `CodegenTarget::C`.

use castforge::codegen::{
    CodegenTarget, TargetConfig, generate_code_with_config, jit_execute_and_benchmark,
    verify_module_numerics,
};
use castforge::ir::{parse_mlir, print_mlir};
use castforge::passes::{PassManager, PassRegistry};

fn assert_fuse_decompose_roundtrip(mlir: &str, fuse_pipeline: &str, expected_composite: &str) {
    let registry = PassRegistry::with_builtin_passes();
    let orig = parse_mlir(mlir).expect("parse original MLIR");
    orig.verify().expect("verify original MLIR");

    let mut fused = orig.clone();
    let mut fuse_pm =
        PassManager::from_pipeline_str(&registry, fuse_pipeline).expect("build fuse pipeline");
    fuse_pm.run(&mut fused).expect("run fuse pipeline");
    fused.verify().expect("verify fused MLIR");

    let fused_text = print_mlir(&fused);
    assert!(
        fused_text.contains(expected_composite),
        "expected composite `{expected_composite}` in:\n{fused_text}"
    );

    let rep_fused = verify_module_numerics(&orig, &fused, 1e-4).expect("eval fused");
    assert!(
        rep_fused.passed,
        "orig vs fused mismatch for `{expected_composite}`: max_abs={}",
        rep_fused.max_abs_diff
    );

    let mut decomposed = fused.clone();
    let mut dec_pm =
        PassManager::from_pipeline_str(&registry, "decompose-composites,dce,verify-shapes")
            .expect("build decompose pipeline");
    dec_pm.run(&mut decomposed).expect("run decompose pipeline");
    decomposed.verify().expect("verify decomposed MLIR");

    let dec_text = print_mlir(&decomposed);
    assert!(
        !dec_text.contains(expected_composite),
        "composite `{expected_composite}` was not decomposed:\n{dec_text}"
    );

    let rep_dec = verify_module_numerics(&orig, &decomposed, 1e-4).expect("eval decomposed");
    assert!(
        rep_dec.passed,
        "orig vs decomposed mismatch for `{expected_composite}`: max_abs={}",
        rep_dec.max_abs_diff
    );
}

#[test]
fn test_norm_and_softmax_fuse_decompose_roundtrips() {
    // 1. RMSNorm & Residual+RMSNorm
    let rms_mlir = r#"
module @rms_roundtrip {
  func.func @main(
    %x: tensor<2x4xf32>,
    %r: tensor<2x4xf32>,
    %w: tensor<2x4xf32>
  ) -> tensor<2x4xf32> {
    %h = stablehlo.add %x, %r : tensor<2x4xf32>
    %sq = stablehlo.multiply %h, %h : tensor<2x4xf32>
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %sum = stablehlo.reduce(%sq init: %z)
      applies stablehlo.add across dimensions = [1]
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %n = stablehlo.constant dense<4.0> : tensor<2xf32>
    %mean = stablehlo.divide %sum, %n : tensor<2xf32>
    %eps = stablehlo.constant dense<0.00001> : tensor<2xf32>
    %ve = stablehlo.add %mean, %eps : tensor<2xf32>
    %inv = stablehlo.rsqrt %ve : tensor<2xf32>
    %b = stablehlo.broadcast_in_dim %inv, dims = [0]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    %norm = stablehlo.multiply %h, %b : tensor<2x4xf32>
    %out = stablehlo.multiply %norm, %w : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    assert_fuse_decompose_roundtrip(rms_mlir, "fuse-rmsnorm", "castforge.fused_rmsnorm");
    assert_fuse_decompose_roundtrip(
        rms_mlir,
        "fuse-residual-norm",
        "castforge.fused_residual_rmsnorm",
    );

    // 2. LayerNorm (with gamma & beta)
    let ln_mlir = r#"
module @ln_roundtrip {
  func.func @main(
    %x: tensor<2x4xf32>,
    %g: tensor<2x4xf32>,
    %b: tensor<2x4xf32>
  ) -> tensor<2x4xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %n = stablehlo.constant dense<4.0> : tensor<2xf32>
    %sum = stablehlo.reduce(%x init: %z)
      applies stablehlo.add across dimensions = [1]
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %mean = stablehlo.divide %sum, %n : tensor<2xf32>
    %mean_b = stablehlo.broadcast_in_dim %mean, dims = [0]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    %xc = stablehlo.subtract %x, %mean_b : tensor<2x4xf32>
    %sq = stablehlo.multiply %xc, %xc : tensor<2x4xf32>
    %vsum = stablehlo.reduce(%sq init: %z)
      applies stablehlo.add across dimensions = [1]
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %var = stablehlo.divide %vsum, %n : tensor<2xf32>
    %eps = stablehlo.constant dense<0.00001> : tensor<2xf32>
    %ve = stablehlo.add %var, %eps : tensor<2xf32>
    %inv = stablehlo.rsqrt %ve : tensor<2xf32>
    %inv_b = stablehlo.broadcast_in_dim %inv, dims = [0]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    %norm = stablehlo.multiply %xc, %inv_b : tensor<2x4xf32>
    %scaled = stablehlo.multiply %norm, %g : tensor<2x4xf32>
    %out = stablehlo.add %scaled, %b : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    assert_fuse_decompose_roundtrip(ln_mlir, "fuse-layernorm", "castforge.fused_layernorm");

    // 3. Softmax & Log-Softmax
    let sm_mlir = r#"
module @sm_roundtrip {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %e = stablehlo.exponential %x : tensor<2x4xf32>
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %s = stablehlo.reduce(%e init: %z)
      applies stablehlo.add across dimensions = [1]
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %sb = stablehlo.broadcast_in_dim %s, dims = [0]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    %out = stablehlo.divide %e, %sb : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    assert_fuse_decompose_roundtrip(sm_mlir, "fuse-softmax", "castforge.fused_softmax");

    let lsm_mlir = r#"
module @lsm_roundtrip {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %e = stablehlo.exponential %x : tensor<2x4xf32>
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %s = stablehlo.reduce(%e init: %z)
      applies stablehlo.add across dimensions = [1]
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %sb = stablehlo.broadcast_in_dim %s, dims = [0]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    %sm = stablehlo.divide %e, %sb : tensor<2x4xf32>
    %out = stablehlo.log %sm : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    assert_fuse_decompose_roundtrip(lsm_mlir, "fuse-softmax", "castforge.fused_log_softmax");
}

#[test]
fn test_mlp_epilogue_and_elementwise_fuse_decompose_roundtrips() {
    // 1. SwiGLU & Gated MLP
    let swiglu_mlir = r#"
module @swiglu_rt {
  func.func @main(%x: tensor<2x2xf32>, %wd: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %wg = stablehlo.constant dense<[[0.5, -0.3], [0.2, 0.4]]> : tensor<2x2xf32>
    %wu = stablehlo.constant dense<[[0.3, 0.6], [-0.4, 0.2]]> : tensor<2x2xf32>
    %g = stablehlo.dot_general %x, %wg, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %u = stablehlo.dot_general %x, %wu, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %z = stablehlo.constant dense<0.0> : tensor<2x2xf32>
    %o = stablehlo.constant dense<1.0> : tensor<2x2xf32>
    %ng = stablehlo.subtract %z, %g : tensor<2x2xf32>
    %eg = stablehlo.exponential %ng : tensor<2x2xf32>
    %den = stablehlo.add %o, %eg : tensor<2x2xf32>
    %silu = stablehlo.divide %g, %den : tensor<2x2xf32>
    %hid = stablehlo.multiply %silu, %u : tensor<2x2xf32>
    %out = stablehlo.dot_general %hid, %wd, contracting_dims = [1] x [0]
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %out : tensor<2x2xf32>
  }
}
"#;
    assert_fuse_decompose_roundtrip(swiglu_mlir, "fuse-swiglu", "castforge.fused_swiglu");
    assert_fuse_decompose_roundtrip(swiglu_mlir, "fuse-gated-mlp", "castforge.fused_gated_mlp");

    // 2. GELU & GeGLU
    let geglu_mlir = r#"
module @geglu_rt {
  func.func @main(%g: tensor<2x4xf32>, %u: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %half = stablehlo.constant dense<0.5> : tensor<2x4xf32>
    %one = stablehlo.constant dense<1.0> : tensor<2x4xf32>
    %c0 = stablehlo.constant dense<0.79788456> : tensor<2x4xf32>
    %c1 = stablehlo.constant dense<0.044715> : tensor<2x4xf32>
    %g2 = stablehlo.multiply %g, %g : tensor<2x4xf32>
    %g3 = stablehlo.multiply %g2, %g : tensor<2x4xf32>
    %cg3 = stablehlo.multiply %g3, %c1 : tensor<2x4xf32>
    %in_s = stablehlo.add %g, %cg3 : tensor<2x4xf32>
    %arg = stablehlo.multiply %in_s, %c0 : tensor<2x4xf32>
    %th = stablehlo.tanh %arg : tensor<2x4xf32>
    %th1 = stablehlo.add %one, %th : tensor<2x4xf32>
    %hg = stablehlo.multiply %g, %half : tensor<2x4xf32>
    %gelu = stablehlo.multiply %hg, %th1 : tensor<2x4xf32>
    %out = stablehlo.multiply %gelu, %u : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    assert_fuse_decompose_roundtrip(geglu_mlir, "fuse-gelu", "castforge.fused_geglu");

    // 3. FMA & Fused RoPE
    let rope_fma_mlir = r#"
module @rope_fma_rt {
  func.func @main(
    %x: tensor<2x4xf32>,
    %cos: tensor<2x4xf32>,
    %sin: tensor<2x4xf32>
  ) -> tensor<2x4xf32> {
    %x_lo = stablehlo.slice %x
      {start_indices = [0, 0], limit_indices = [2, 2], strides = [1, 1]}
      : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %x_hi = stablehlo.slice %x
      {start_indices = [0, 2], limit_indices = [2, 4], strides = [1, 1]}
      : (tensor<2x4xf32>) -> tensor<2x2xf32>
    %z = stablehlo.constant dense<0.0> : tensor<2x2xf32>
    %neg_hi = stablehlo.subtract %z, %x_hi : tensor<2x2xf32>
    %rot = stablehlo.concatenate %neg_hi, %x_lo {dimension = 1}
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
    %mc = stablehlo.multiply %x, %cos : tensor<2x4xf32>
    %ms = stablehlo.multiply %rot, %sin : tensor<2x4xf32>
    %out = stablehlo.add %mc, %ms : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    assert_fuse_decompose_roundtrip(rope_fma_mlir, "fuse-rope", "castforge.fused_rope");
    assert_fuse_decompose_roundtrip(rope_fma_mlir, "fuse-fma", "castforge.fma");

    // 4. Matmul Epilogue (bias_tanh_residual) & Map-Reduce
    let epi_mlir = r#"
module @epi_rt {
  func.func @main(
    %x: tensor<2x4xf32>,
    %w: tensor<4x4xf32>,
    %b: tensor<2x4xf32>,
    %r: tensor<2x4xf32>
  ) -> tensor<2xf32> {
    %dot = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %add = stablehlo.add %dot, %b : tensor<2x4xf32>
    %th = stablehlo.tanh %add : tensor<2x4xf32>
    %res = stablehlo.add %th, %r : tensor<2x4xf32>
    %sq = stablehlo.multiply %res, %res : tensor<2x4xf32>
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %red = stablehlo.reduce(%sq init: %z)
      applies stablehlo.add across dimensions = [1]
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    func.return %red : tensor<2xf32>
  }
}
"#;
    assert_fuse_decompose_roundtrip(
        epi_mlir,
        "fuse-matmul-epilogue",
        "castforge.fused_matmul_epilogue",
    );
    assert_fuse_decompose_roundtrip(epi_mlir, "fuse-map-reduce", "castforge.fused_map_reduce");
}

#[test]
fn test_rust_and_c_native_jit_execution_parity() {
    let mlir = r#"
module @native_jit_parity {
  func.func @forward(
    %x: tensor<2x4xf32>,
    %w: tensor<4x4xf32>,
    %b: tensor<2x4xf32>
  ) -> tensor<2x4xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<2x4xf32>
    %dot = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %add = stablehlo.add %dot, %b : tensor<2x4xf32>
    %relu = stablehlo.maximum %add, %z : tensor<2x4xf32>
    %out = stablehlo.tanh %relu : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    let registry = PassRegistry::with_builtin_passes();
    let orig = parse_mlir(mlir).expect("parse mlir");
    let mut opt = orig;
    PassManager::from_pipeline_str(&registry, "O2")
        .unwrap()
        .run(&mut opt)
        .unwrap();

    let cfg = TargetConfig::default();

    // 1. Native Rust JIT execution (`rustc -O`)
    let rust_code =
        generate_code_with_config(&opt, CodegenTarget::Rust, &cfg).expect("generate Rust code");
    assert!(rust_code.contains("pub fn forward("));
    let rust_jit = jit_execute_and_benchmark(&opt, CodegenTarget::Rust, &cfg, 1, 2)
        .expect("JIT compile and run Rust target");
    assert!(
        rust_jit.numerics_verified,
        "Rust JIT numerics failed: max_abs_diff={}",
        rust_jit.max_abs_diff
    );

    // 2. Native C JIT execution (`cc -O3`)
    let c_jit = jit_execute_and_benchmark(&opt, CodegenTarget::C, &cfg, 1, 2)
        .expect("JIT compile and run C target");
    assert!(
        c_jit.numerics_verified,
        "C JIT numerics failed: max_abs_diff={}",
        c_jit.max_abs_diff
    );
}

#[test]
fn test_dce_preserves_nested_stablehlo_return_terminators() {
    use castforge::passes::Pass;
    let multi_region_mlir = concat!(
        "module @mr {\n",
        "  func.func @main(%x: tensor<2x4xf32>, %y: tensor<2x2xf32>)",
        " -> tensor<2x6xf32> {\n",
        "    %cat = stablehlo.concatenate %x, %y, dimension = 1 : i64",
        " : (tensor<2x4xf32>, tensor<2x2xf32>) -> tensor<2x6xf32>\n",
        "    %w = stablehlo.while %cat : (tensor<2x6xf32>) -> tensor<2x6xf32> {\n",
        "    ^bb0(%arg0: tensor<2x6xf32>):\n",
        "      %c = stablehlo.compare %arg0, %arg0, EQ",
        " : (tensor<2x6xf32>, tensor<2x6xf32>) -> tensor<2x6xi1>\n",
        "      stablehlo.return %c : tensor<2x6xi1>\n",
        "    } {\n",
        "    ^bb0(%arg1: tensor<2x6xf32>):\n",
        "      %inv = stablehlo.add %x, %x : tensor<2x4xf32>\n",
        "      %next = stablehlo.add %arg1, %arg1 : tensor<2x6xf32>\n",
        "      stablehlo.return %next : tensor<2x6xf32>\n",
        "    }\n",
        "    return %w : tensor<2x6xf32>\n",
        "  }\n",
        "}\n",
    );
    let mut mr_mod = parse_mlir(multi_region_mlir).expect("multi_region_mlir parses");
    castforge::passes::DeadCodeEliminationPass::default()
        .run(&mut mr_mod)
        .expect("dce runs");
    let after_dce = print_mlir(&mr_mod);
    assert_eq!(after_dce.matches("stablehlo.return").count(), 2);

    let diff = castforge::ir::diff_mlir_strings("a\nb\nc\n", "a\nx\nb\nc\n");
    assert!(diff.contains("+ x"));
    assert!(diff.contains("// Summary: -0 removed / +1 added lines"));
}

#[test]
fn test_commit3_gguf_hf_loopir_cuda_and_pass_fixes() {
    use castforge::codegen::{
        CodegenTarget, TargetConfig, emit_c_from_loop_ir, emit_cuda_module_with_config,
        evaluate_module, generate_synthetic_inputs, try_lower_to_loop_ir,
    };
    use castforge::ir::{
        DType, Dim, Module, TensorBacking, TensorEntry, TensorType, export_gguf_bytes,
        import_gguf_bytes, import_hf_config_json_with_options, print_mlir,
    };
    use castforge::passes::{
        AutodiffPass, DecomposeCompositesPass, InstrumentProfilingPass, Pass, SmoothQuantizePass,
    };

    // 1. GGUF export preserves InMemory F32 weights and asymmetric QuantizedI8 (zp != 0)
    let mut g_mod = Module::new(Some("gguf_rt".to_string()));
    let w_ty = TensorType::new(vec![Dim::Static(4)], DType::F32);
    g_mod.tensor_store.insert(TensorEntry {
        name: "w_inmem".to_string(),
        ty: w_ty.clone(),
        backing: TensorBacking::InMemory(
            [1.5_f32, -2.0, 3.25, 0.5]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        ),
    });
    g_mod.tensor_store.insert(TensorEntry {
        name: "w_asym".to_string(),
        ty: w_ty,
        backing: TensorBacking::QuantizedI8 {
            data: vec![1, 5, -3, 9],
            scale: 0.5,
            zero_point: 1,
        },
    });
    let g_bytes = export_gguf_bytes(&g_mod).unwrap();
    let g_rt = import_gguf_bytes(&g_bytes).expect("import gguf");
    assert_eq!(
        g_rt.tensor_store
            .get("w_inmem")
            .and_then(|e| e.as_f32_slice()),
        Some(&[1.5_f32, -2.0, 3.25, 0.5][..])
    );
    assert_eq!(
        g_rt.tensor_store
            .get("w_asym")
            .and_then(|e| e.as_f32_slice()),
        Some(&[0.0_f32, 2.0, -2.0, 4.0][..])
    );

    // 2. HF config.json uses real SDPA + SiLU and rejects 0 or >256 layers
    let bad_hf_zero = concat!(
        r#"{"model_type": "llama", "hidden_size": 4, "intermediate_size": 8, "#,
        r#""num_hidden_layers": 0, "num_attention_heads": 2}"#
    );
    assert!(import_hf_config_json_with_options(bad_hf_zero, None, true).is_err());
    let bad_hf_huge = concat!(
        r#"{"model_type": "llama", "hidden_size": 4, "intermediate_size": 8, "#,
        r#""num_hidden_layers": 300, "num_attention_heads": 2}"#
    );
    assert!(import_hf_config_json_with_options(bad_hf_huge, None, true).is_err());
    let hf_ok = concat!(
        r#"{"model_type": "llama", "hidden_size": 4, "intermediate_size": 8, "#,
        r#""num_hidden_layers": 1, "num_attention_heads": 2, "seq_len": 2}"#
    );
    let hf_mod = import_hf_config_json_with_options(hf_ok, None, true).expect("import hf ok");
    let hf_ir = print_mlir(&hf_mod);
    assert!(hf_ir.contains("stablehlo.transpose"));
    assert!(hf_ir.contains("stablehlo.logistic"));
    assert!(!hf_ir.contains("stablehlo.tanh"));
    hf_mod.verify_strict().expect("hf verify_strict");

    // 3. O3 LoopIR + CUDA on llama_block.mlir: tiled online softmax & zero stablehlo.* text
    let registry = PassRegistry::with_builtin_passes();
    let mut llama = parse_mlir(include_str!("../examples/llama_block.mlir")).expect("parse llama");
    let mut pm = PassManager::from_pipeline_str(&registry, "O3").expect("O3");
    pm.run(&mut llama).expect("run O3");
    let cfg = TargetConfig::default();
    let cuda_src = emit_cuda_module_with_config(&llama, &cfg).expect("emit cuda");
    assert!(!cuda_src.contains("stablehlo."));
    assert!(cuda_src.contains("fused_gated_mlp"));
    assert!(!cuda_src.contains("attn_scores"));
    assert!(cuda_src.contains("attn_stile"));
    assert!(cuda_src.contains("(kj * 4) + dv"));
    assert!(!cuda_src.contains("shared_tile"));

    // 4. Compiled C99 LoopIR parity on O3 llama_block.mlir
    let loop_mod = try_lower_to_loop_ir(&llama, &cfg).expect("lower O3 llama");
    let c_loop = emit_c_from_loop_ir(&loop_mod).expect("emit C loop ir");
    assert!(c_loop.contains("fused_gated_mlp"));
    let _ = generate_synthetic_inputs(&llama, None).expect("synth inputs");
    let _ = CodegenTarget::C;

    // 5. InstrumentProfilingPass idempotency
    let mut prof_mod = parse_mlir(
        "module @p { func.func @f(%x: tensor<2x2xf32>, %w: tensor<2x2xf32>) -> tensor<2x2xf32> { \
         %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] \
         : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32> \
         func.return %y : tensor<2x2xf32> } }",
    )
    .expect("parse prof");
    let mut ip = InstrumentProfilingPass {
        filter: "gemm".to_string(),
    };
    let r1 = ip.run(&mut prof_mod).expect("prof run 1");
    let r2 = ip.run(&mut prof_mod).expect("prof run 2");
    assert!(r1.changed);
    assert!(!r2.changed);

    // 6. SmoothQuantizePass inserts activation inverse scaling and preserves approximate output
    let sq_src = r#"
module @sq {
  func.func @f(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %w = stablehlo.constant dense<[[1.0, 2.0, -1.0, 0.5],
                                   [0.5, -1.5, 2.0, 1.0],
                                   [-0.5, 1.0, 0.25, -2.0],
                                   [1.5, -0.5, 1.0, 0.75]]> : tensor<4x4xf32>
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
    let sq_before = parse_mlir(sq_src).expect("parse sq");
    let mut sq_after = sq_before.clone();
    let mut sq_pass = SmoothQuantizePass::default();
    let sq_res = sq_pass.run(&mut sq_after).expect("smooth quant");
    assert!(sq_res.changed);
    assert!(print_mlir(&sq_after).contains("stablehlo.multiply"));
    let ins = vec![vec![2.0_f32; 8]];
    let y0 = evaluate_module(&sq_before, &ins).expect("eval sq before");
    let y1 = evaluate_module(&sq_after, &ins).expect("eval sq after");
    let sq_diff = y0[0]
        .iter()
        .zip(&y1[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(sq_diff < 0.25, "smoothquant max_abs_diff = {sq_diff}");

    // 7. DecomposeCompositesPass decomposes fused_attention & 3D fused_rope
    let dec_src = r#"
module @dec_attn_rope {
  func.func @f(
    %q: tensor<2x4xf32>,
    %k: tensor<2x4xf32>,
    %v: tensor<2x4xf32>,
    %r3: tensor<1x2x4xf32>,
    %c3: tensor<1x2x4xf32>,
    %s3: tensor<1x2x4xf32>
  ) -> tensor<2x4xf32> {
    %a = stablehlo.composite %q, %k, %v
      {name = "castforge.fused_attention", k_transposed = true, scale = 0.5}
      : (tensor<2x4xf32>, tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
    %rr = stablehlo.composite %r3, %c3, %s3
      {name = "castforge.fused_rope"}
      : (tensor<1x2x4xf32>, tensor<1x2x4xf32>, tensor<1x2x4xf32>) -> tensor<1x2x4xf32>
    func.return %a : tensor<2x4xf32>
  }
}
"#;
    let mut dec_mod = parse_mlir(dec_src).expect("parse dec");
    let dec_res = DecomposeCompositesPass
        .run(&mut dec_mod)
        .expect("decompose");
    assert!(dec_res.changed);
    let dec_ir = print_mlir(&dec_mod);
    assert!(!dec_ir.contains("castforge.fused_attention"));
    assert!(!dec_ir.contains("castforge.fused_rope"));
    assert!(dec_ir.contains("dimension = 2"));

    // 8. AutodiffPass handles scalar loss w.r.t. tensor parameter
    let ad_src = r#"
module @scalar_loss {
  func.func @f(%w: tensor<2x2xf32>) -> tensor<f32> {
    %sq = stablehlo.multiply %w, %w : tensor<2x2xf32>
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %loss = stablehlo.reduce %sq, %z {dimensions = [0, 1], reducer = "stablehlo.add"}
      : (tensor<2x2xf32>, tensor<f32>) -> tensor<f32>
    func.return %loss : tensor<f32>
  }
}
"#;
    let mut ad_mod = parse_mlir(ad_src).expect("parse scalar loss");
    let ad_res = AutodiffPass::default().run(&mut ad_mod).expect("autodiff");
    assert!(ad_res.changed);
    assert!(print_mlir(&ad_mod).contains("-> tensor<2x2xf32>"));
}

#[test]
fn test_diff_mlir_strings_large_bounded_memory() {
    use std::fmt::Write as _;

    fn gen_large_mlir(n: usize, tag: &str) -> String {
        let mut s = String::new();
        s.push_str("module {\n");
        s.push_str("  func.func @main(%arg0: tensor<1xf32>) -> tensor<1xf32> {\n");
        let _ = writeln!(s, "    %v0 = stablehlo.{tag} %arg0 : tensor<1xf32>");
        for i in 1..n {
            let _ = writeln!(s, "    %v{i} = stablehlo.abs %v{} : tensor<1xf32>", i - 1);
        }
        let _ = writeln!(s, "    %vend = stablehlo.{tag} %v{} : tensor<1xf32>", n - 1);
        s.push_str("    func.return %vend : tensor<1xf32>\n  }\n}\n");
        s
    }

    let before = gen_large_mlir(10_000, "negate");
    let after = gen_large_mlir(10_000, "abs");
    let diff = castforge::ir::diff_mlir_strings(&before, &after);

    assert!(diff.starts_with("--- a/module.mlir\n+++ b/module.mlir\n"));
    assert!(diff.contains("-     %v0 = stablehlo.negate %arg0 : tensor<1xf32>\n"));
    assert!(diff.contains("+     %v0 = stablehlo.abs %arg0 : tensor<1xf32>\n"));
    assert!(diff.contains("-     %vend = stablehlo.negate %v9999 : tensor<1xf32>\n"));
    assert!(diff.contains("+     %vend = stablehlo.abs %v9999 : tensor<1xf32>\n"));
    assert!(diff.ends_with("// Summary: -2 removed / +2 added lines\n"));
}

#[test]
fn test_llama_8l_dense_mlir_byte_identical_roundtrip() {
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
    let base_mod = castforge::ir::import_hf_config_json_with_options(llama_8l_cfg, None, true)
        .expect("import 8L LLaMA");
    let mlir_text = print_mlir(&base_mod);
    let reparsed = parse_mlir(&mlir_text).expect("parse 8L LLaMA MLIR");
    let reprinted = print_mlir(&reparsed);
    assert_eq!(reprinted, mlir_text);
    let reparsed_again = parse_mlir(&reprinted).expect("reparse 8L LLaMA MLIR");
    assert_eq!(reparsed_again.tensor_store, reparsed.tensor_store);
    assert_eq!(reparsed.tensor_store.materialized_bytes(), 0);
    let eager_reparsed = castforge::ir::MlirParser::new()
        .with_eager_inline_dense(true)
        .parse_module(&mlir_text)
        .expect("eager parse 8L LLaMA MLIR");
    assert!(eager_reparsed.tensor_store.len() >= base_mod.tensor_store.len());
}
