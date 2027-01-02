//! Integration tests for shared `QuantizeFilter` across all quantization passes.

use castforge::ir::{Attribute, DType, Dim, Location, TensorEntry, TensorType, parse_mlir};
use castforge::passes::{
    CalibrateQuantizePass, InsertQatStePass, LowerMixedPrecisionPass, Pass, PassManager,
    PassRegistry, QuantizeConfig, QuantizeFilter, QuantizeFp4Pass, QuantizeFp8Pass,
    QuantizeGroupwisePass, QuantizePass, QuantizeWeightsPass, RotateHadamardPass,
    SmoothQuantizePass,
};

const TWO_MATMUL_MLIR: &str = r#"
module @selective_quant {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %decoder_0_w = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0],
                                             [0.5, 1.5, 2.5, 3.5],
                                             [1.0, 0.5, 1.0, 0.5],
                                             [2.0, 1.0, 0.5, 1.5]]> : tensor<4x4xf32>
    %lm_head = stablehlo.constant dense<[[0.25, 0.5, 0.75, 1.0],
                                         [1.0, 0.75, 0.5, 0.25],
                                         [0.5, 1.0, 0.25, 0.75],
                                         [0.75, 0.25, 1.0, 0.5]]> : tensor<4x4xf32>
    %h = stablehlo.dot_general %x, %decoder_0_w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %y = stablehlo.dot_general %h, %lm_head, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;

const DOT_AND_CONV_MLIR: &str = r#"
module @dot_and_conv {
  func.func @main(
      %x: tensor<2x4xf32>,
      %img: tensor<1x2x2x2xf32>) -> (tensor<2x4xf32>, tensor<1x2x2x2xf32>) {
    %w_dot = stablehlo.constant dense<1.0> : tensor<4x4xf32>
    %w_conv = stablehlo.constant dense<0.5> : tensor<2x2x1x1xf32>
    %dot_out = stablehlo.dot_general %x, %w_dot, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %conv_out = stablehlo.convolution %img, %w_conv
      {window_strides = [1, 1], padding = [[0, 0], [0, 0]]}
      : (tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>) -> tensor<1x2x2x2xf32>
    func.return %dot_out, %conv_out : tensor<2x4xf32>, tensor<1x2x2x2xf32>
  }
}
"#;

#[test]
fn test_weight_passes_exclude_and_include_all_schemes() {
    let filter = QuantizeFilter {
        exclude_nodes: vec!["lm_head".to_string()],
        include_nodes: Vec::new(),
        op_types: Vec::new(),
    };
    let cfg = QuantizeConfig::new(filter.clone(), true);
    assert!(cfg.quiet);

    // 1. QuantizeWeightsPass leaves lm_head in f32 and quantizes decoder_0_w.
    {
        let mut m = parse_mlir(TWO_MATMUL_MLIR).expect("parse");
        let res = QuantizeWeightsPass {
            filter: filter.clone(),
            quiet: true,
            ..Default::default()
        }
        .run(&mut m)
        .expect("quantize-weights");
        assert_eq!(res.ops_modified, 1);
        for op in m.ops.values() {
            if op.is_op("stablehlo", "constant") {
                let val = &m.values[op.results[0]];
                let ssa = val.ssa_name.as_deref().unwrap_or("");
                let dtype = &val.ty.as_tensor().expect("tensor").dtype;
                if ssa == "lm_head" {
                    assert_eq!(*dtype, DType::F32, "lm_head must remain F32");
                } else if ssa == "decoder_0_w" {
                    assert!(
                        matches!(dtype, DType::QuantUniform { .. }),
                        "decoder_0_w must be quantized"
                    );
                }
            }
        }
    }

    // 2. QuantizeGroupwisePass
    {
        let mut m = parse_mlir(TWO_MATMUL_MLIR).expect("parse");
        let res = QuantizeGroupwisePass {
            filter: filter.clone(),
            quiet: true,
            ..Default::default()
        }
        .run(&mut m)
        .expect("quantize-groupwise");
        assert_eq!(res.ops_modified, 1);
    }

    // 3. QuantizeFp8Pass
    {
        let mut m = parse_mlir(TWO_MATMUL_MLIR).expect("parse");
        let res = QuantizeFp8Pass {
            filter: filter.clone(),
            quiet: true,
            ..Default::default()
        }
        .run(&mut m)
        .expect("quantize-fp8");
        assert_eq!(res.ops_modified, 1);
    }

    // 4. QuantizeFp4Pass
    {
        let mut m = parse_mlir(TWO_MATMUL_MLIR).expect("parse");
        let res = QuantizeFp4Pass {
            filter: filter.clone(),
            quiet: true,
            ..Default::default()
        }
        .run(&mut m)
        .expect("quantize-fp4");
        assert_eq!(res.ops_modified, 1);
    }

    // 5. SmoothQuantizePass
    {
        let mut m = parse_mlir(TWO_MATMUL_MLIR).expect("parse");
        let res = SmoothQuantizePass {
            filter: filter.clone(),
            quiet: true,
            ..Default::default()
        }
        .run(&mut m)
        .expect("smooth-quantize");
        assert_eq!(res.ops_modified, 1);
    }

    // 6. InsertQatStePass
    {
        let mut m = parse_mlir(TWO_MATMUL_MLIR).expect("parse");
        let res = InsertQatStePass {
            filter: filter.clone(),
            quiet: true,
            ..Default::default()
        }
        .run(&mut m)
        .expect("insert-qat-ste");
        assert_eq!(res.ops_modified, 1);
    }

    // 7. RotateHadamardPass
    {
        let mut m = parse_mlir(TWO_MATMUL_MLIR).expect("parse");
        let res = RotateHadamardPass {
            block_size: 4,
            filter: filter.clone(),
            quiet: true,
        }
        .run(&mut m)
        .expect("rotate-hadamard");
        assert_eq!(res.ops_modified, 1);
    }

    // 8. Unified QuantizePass delegates filter to child scheme.
    {
        let mut m = parse_mlir(TWO_MATMUL_MLIR).expect("parse");
        let res = QuantizePass {
            scheme: "fp4".to_string(),
            filter,
            quiet: true,
            ..Default::default()
        }
        .run(&mut m)
        .expect("quantize scheme=fp4");
        assert_eq!(res.ops_modified, 1);
    }
}

#[test]
fn test_matches_tensor_ref_keys_named_locations_and_consumer_ops() {
    let mut m = parse_mlir(TWO_MATMUL_MLIR).expect("parse");
    let t_ty = TensorType::new(vec![Dim::Static(4), Dim::Static(4)], DType::F32);
    let data = vec![1.0_f32; 16];
    m.tensor_store.insert(TensorEntry::from_f32(
        "model.embed_tokens.weight",
        t_ty.clone(),
        data.clone(),
    ));
    m.tensor_store.insert(TensorEntry::from_f32(
        "model.layers.0.proj.weight",
        t_ty.clone(),
        data,
    ));

    for op in m.ops.values_mut() {
        if op.is_op("stablehlo", "constant") {
            let ssa = m.values[op.results[0]].ssa_name.as_deref().unwrap_or("");
            if ssa == "lm_head" {
                op.attributes.insert(
                    "value".to_string(),
                    Attribute::TensorRef {
                        key: "model.embed_tokens.weight".to_string(),
                        ty: t_ty.clone(),
                    },
                );
            } else if ssa == "decoder_0_w" {
                op.attributes.insert(
                    "value".to_string(),
                    Attribute::TensorRef {
                        key: "model.layers.0.proj.weight".to_string(),
                        ty: t_ty.clone(),
                    },
                );
            }
        } else if op.is_op("stablehlo", "dot_general") {
            let res_ssa = m.values[op.results[0]].ssa_name.as_deref().unwrap_or("");
            if res_ssa == "h" {
                op.location = Location::Named("decoder.block0.linear".to_string());
            } else if res_ssa == "y" {
                op.location = Location::Named("head.output_proj".to_string());
            }
        }
    }

    // Match TensorRef key with glob wildcard to exclude embed_tokens.
    let mut m1 = m.clone();
    let res1 = QuantizeWeightsPass {
        filter: QuantizeFilter {
            exclude_nodes: vec!["*embed_tokens*".to_string()],
            ..Default::default()
        },
        quiet: true,
        ..Default::default()
    }
    .run(&mut m1)
    .expect("tensor ref filter");
    assert_eq!(res1.ops_modified, 1);

    // Match consumer Location::Named via module.users_of to include only decoder.block0.*.
    let mut m2 = m;
    let res2 = QuantizeFp8Pass {
        filter: QuantizeFilter {
            include_nodes: vec!["decoder.block?.linear".to_string()],
            ..Default::default()
        },
        quiet: true,
        ..Default::default()
    }
    .run(&mut m2)
    .expect("consumer location filter");
    assert_eq!(res2.ops_modified, 1);
}

#[test]
fn test_compute_passes_op_types_skips_convolution_and_preserves_default() {
    // 1. Default CalibrateQuantizePass quantizes both dot_general and convolution.
    let mut m_def = parse_mlir(DOT_AND_CONV_MLIR).expect("parse");
    let res_def = CalibrateQuantizePass {
        quiet: true,
        ..Default::default()
    }
    .run(&mut m_def)
    .expect("default calibrate-quantize");
    assert_eq!(res_def.ops_modified, 2);

    // 2. CalibrateQuantizePass with op_types=stablehlo.dot_general skips convolution.
    let mut m_dot = parse_mlir(DOT_AND_CONV_MLIR).expect("parse");
    let res_dot = CalibrateQuantizePass {
        filter: QuantizeFilter {
            op_types: vec!["stablehlo.dot_general".to_string()],
            ..Default::default()
        },
        quiet: true,
        ..Default::default()
    }
    .run(&mut m_dot)
    .expect("filtered calibrate-quantize");
    assert_eq!(res_dot.ops_modified, 1);
    for op in m_dot.ops.values() {
        if op.is_op("stablehlo", "dot_general") {
            assert!(op.attributes.contains_key("quant_mode"));
        } else if op.is_op("stablehlo", "convolution") {
            assert!(!op.attributes.contains_key("quant_mode"));
        }
    }

    // 3. LowerMixedPrecisionPass with unqualified op_types=dot_general skips convolution.
    let mut m_amp = parse_mlir(DOT_AND_CONV_MLIR).expect("parse");
    let res_amp = LowerMixedPrecisionPass {
        filter: QuantizeFilter {
            op_types: vec!["dot_general".to_string()],
            ..Default::default()
        },
        quiet: true,
        ..Default::default()
    }
    .run(&mut m_amp)
    .expect("filtered lower-mixed-precision");
    assert_eq!(res_amp.ops_modified, 1);
    for op in m_amp.ops.values() {
        if op.is_op("stablehlo", "dot_general") {
            assert!(op.attributes.contains_key("compute_precision"));
        } else if op.is_op("stablehlo", "convolution") {
            assert!(!op.attributes.contains_key("compute_precision"));
        }
    }
}

#[test]
fn test_pipeline_parsing_and_pass_local_overrides_cli_defaults() {
    let reg = PassRegistry::with_builtin_passes();

    // Pass-local exclude_nodes overrides CLI default exclude_nodes.
    let mut pm =
        PassManager::from_pipeline_str(&reg, "quantize(scheme=fp8,exclude_nodes=decoder_0_w)")
            .expect("parse pipeline");
    pm.set_quiet(true);
    pm.set_quantize_filter(&QuantizeFilter {
        exclude_nodes: vec!["lm_head".to_string()],
        include_nodes: Vec::new(),
        op_types: Vec::new(),
    });

    let mut m = parse_mlir(TWO_MATMUL_MLIR).expect("parse");
    pm.run(&mut m).expect("run pipeline");

    for op in m.ops.values() {
        if op.is_op("stablehlo", "constant") {
            let ssa = m.values[op.results[0]].ssa_name.as_deref().unwrap_or("");
            let has_fp8 = op.attributes.contains_key("castforge.fp8_format");
            if ssa == "decoder_0_w" {
                assert!(!has_fp8, "pass-local exclude_nodes must skip decoder_0_w");
            } else if ssa == "lm_head" {
                assert!(
                    has_fp8,
                    "pass-local exclude_nodes must override CLI lm_head"
                );
            }
        }
    }
}

#[test]
fn test_op_types_wildcard_respects_per_pass_semantic_eligibility() {
    let mlir = r#"
module @semantic_eligibility {
  func.func @main(
      %x: tensor<2x4xf32>,
      %img: tensor<1x2x2x2xf32>) -> (tensor<2x4xf32>, tensor<1x2x2x2xf32>) {
    %w_dot = stablehlo.constant dense<1.0> : tensor<4x4xf32>
    %bias = stablehlo.constant dense<0.5> : tensor<2x4xf32>
    %w_conv = stablehlo.constant dense<0.5> : tensor<2x2x1x1xf32>
    %dot_out = stablehlo.dot_general %x, %w_dot, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %sum_out = stablehlo.add %dot_out, %bias : tensor<2x4xf32>
    %conv_out = stablehlo.convolution %img, %w_conv
      {window_strides = [1, 1], padding = [[0, 0], [0, 0]]}
      : (tensor<1x2x2x2xf32>, tensor<2x2x1x1xf32>) -> tensor<1x2x2x2xf32>
    func.return %sum_out, %conv_out : tensor<2x4xf32>, tensor<1x2x2x2xf32>
  }
}
"#;
    let wildcard = QuantizeFilter {
        op_types: vec!["*".to_string()],
        ..Default::default()
    };

    // 1. CalibrateQuantizePass with op_types="*" only quantizes dot_general and convolution,
    // never stablehlo.add or the 2-operand func.return terminator.
    let mut m_cal = parse_mlir(mlir).expect("parse");
    let res_cal = CalibrateQuantizePass {
        filter: wildcard.clone(),
        quiet: true,
        ..Default::default()
    }
    .run(&mut m_cal)
    .expect("calibrate-quantize wildcard");
    assert_eq!(res_cal.ops_modified, 2);
    for op in m_cal.ops.values() {
        if op.is_op("stablehlo", "dot_general") || op.is_op("stablehlo", "convolution") {
            assert!(op.attributes.contains_key("quant_mode"));
        } else if op.is_op("stablehlo", "add") || op.is_op("func", "return") {
            assert!(
                !op.attributes.contains_key("quant_mode"),
                "unsupported op {} must not be quantized",
                op.name.full_name()
            );
        }
    }

    // 2. LowerMixedPrecisionPass with op_types="*" only lowers dot_general and convolution,
    // never stablehlo.add or func.return.
    let mut m_amp = parse_mlir(mlir).expect("parse");
    let res_amp = LowerMixedPrecisionPass {
        filter: wildcard.clone(),
        quiet: true,
        ..Default::default()
    }
    .run(&mut m_amp)
    .expect("lower-mixed-precision wildcard");
    assert_eq!(res_amp.ops_modified, 2);
    for op in m_amp.ops.values() {
        if op.is_op("stablehlo", "dot_general") || op.is_op("stablehlo", "convolution") {
            assert!(op.attributes.contains_key("compute_precision"));
        } else if op.is_op("stablehlo", "add") || op.is_op("func", "return") {
            assert!(
                !op.attributes.contains_key("compute_precision"),
                "unsupported op {} must not be lowered",
                op.name.full_name()
            );
        }
    }

    // 3. SmoothQuantizePass with op_types="*" only scales activations for dot_general,
    // never inserting a scaling multiply on stablehlo.add.
    let mut m_sq = parse_mlir(mlir).expect("parse");
    SmoothQuantizePass {
        filter: wildcard,
        quiet: true,
        ..Default::default()
    }
    .run(&mut m_sq)
    .expect("smooth-quantize wildcard");
    let mul_count = m_sq
        .ops
        .values()
        .filter(|op| op.is_op("stablehlo", "multiply"))
        .count();
    assert_eq!(
        mul_count, 1,
        "SmoothQuantizePass must only insert activation scaling multiply for dot_general"
    );
    for op in m_sq.ops.values() {
        if op.is_op("stablehlo", "add") {
            let lhs_def = m_sq.values[op.operands[0]].def;
            if let castforge::ir::ValueDef::OpResult { op: def_op_id, .. } = lhs_def {
                assert!(
                    m_sq.ops[def_op_id].is_op("stablehlo", "dot_general"),
                    "stablehlo.add LHS must remain dot_general, not a SmoothQuant multiply"
                );
            }
        }
    }
}

#[test]
fn test_pass_manager_set_quantize_filter_consumption_counts() {
    let reg = PassRegistry::with_builtin_passes();
    let non_empty = QuantizeFilter {
        exclude_nodes: vec!["lm_head".to_string()],
        include_nodes: Vec::new(),
        op_types: Vec::new(),
    };
    let empty = QuantizeFilter::default();

    // Empty filter returns 0 even on a quantization pass and does not mutate pass-local options.
    let mut pm_empty =
        PassManager::from_pipeline_str(&reg, "quantize-weights(exclude_nodes=decoder_0_w)")
            .expect("parse quantize-weights");
    assert_eq!(pm_empty.set_quantize_filter(&empty), 0);
    let mut m = parse_mlir(TWO_MATMUL_MLIR).expect("parse");
    pm_empty.set_quiet(true);
    pm_empty.run(&mut m).expect("run empty filter");
    for op in m.ops.values() {
        if op.is_op("stablehlo", "constant") {
            let val = &m.values[op.results[0]];
            let ssa = val.ssa_name.as_deref().unwrap_or("");
            let dtype = &val.ty.as_tensor().expect("tensor").dtype;
            if ssa == "decoder_0_w" {
                assert_eq!(*dtype, DType::F32);
            }
        }
    }

    // Non-quantizing pipelines consume 0.
    for spec in ["canonicalize", "O2", "dce,cse"] {
        let mut pm = PassManager::from_pipeline_str(&reg, spec).expect("parse non-quant pipeline");
        assert_eq!(
            pm.set_quantize_filter(&non_empty),
            0,
            "pipeline `{spec}` must consume 0 quantize filters"
        );
    }

    // All 10 quantization passes consume 1 when filter is non-empty.
    for spec in [
        "quantize",
        "quantize-weights",
        "quantize-groupwise",
        "quantize-fp8",
        "quantize-fp4",
        "calibrate-quantize",
        "smooth-quantize",
        "rotate-hadamard",
        "lower-mixed-precision",
        "insert-qat-ste",
        "quantize(scheme=fp8,exclude_nodes=decoder_0_w)",
    ] {
        let mut pm = PassManager::from_pipeline_str(&reg, spec).expect("parse quant pass");
        assert_eq!(
            pm.set_quantize_filter(&non_empty),
            1,
            "pass `{spec}` must consume 1 quantize filter"
        );
    }

    // Multi-pass pipeline counts only scheduled quantization passes.
    let mut pm_multi =
        PassManager::from_pipeline_str(&reg, "canonicalize,rotate-hadamard,quantize-weights")
            .expect("parse multi pipeline");
    assert_eq!(pm_multi.set_quantize_filter(&non_empty), 2);
}
