//! Isolated unit tests and negative tests for MLIR parser/lexer error paths,
//! SSA & StableHLO shape verification (`verify-shapes`, `verify-equiv`),
//! pass registry/pipeline error handling, and single-rule canonicalization.

use castforge::codegen::verify_module_numerics;
use castforge::ir::{parse_mlir, parse_type, print_mlir};
use castforge::passes::{PassManager, PassRegistry};

#[test]
fn test_parser_and_type_negative_cases() {
    let invalid_inputs = [
        // Missing closing brace on module
        "module @unclosed {\n  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {\n    \
         func.return %x : tensor<2xf32>\n  }",
        // Undefined SSA value reference `%missing`
        "module @undef_val {\n  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {\n    \
         %y = stablehlo.add %x, %missing : tensor<2xf32>\n    \
         func.return %y : tensor<2xf32>\n  }\n}",
        // Invalid tensor element type
        "module @bad_dtype {\n  func.func @main(%x: tensor<2xbadtype>) -> tensor<2xf32> {\n    \
         func.return %x : tensor<2xf32>\n  }\n}",
        // Unterminated string literal
        "module @unterminated_str {\n  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {\n    \
         %y = \"stablehlo.add(%x, %x) : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>\n    \
         func.return %y : tensor<2xf32>\n  }\n}",
        // Malformed function header missing `@name`
        "module @no_fn_name {\n  func.func (%x: tensor<2xf32>) -> tensor<2xf32> {\n    \
         func.return %x : tensor<2xf32>\n  }\n}",
    ];

    for (idx, bad_mlir) in invalid_inputs.iter().enumerate() {
        let res = parse_mlir(bad_mlir);
        assert!(
            res.is_err(),
            "expected parse_mlir to reject invalid input #{idx}:\n{bad_mlir}"
        );
    }

    assert!(parse_type("tensor<4x8xunknown_dtype>", 1).is_err());
    assert!(parse_type("tensor<4x8xf32", 1).is_err());
}

#[test]
fn test_verify_shapes_negative_cases() {
    let registry = PassRegistry::with_builtin_passes();
    let bad_shape_modules = [
        // 1. Elementwise `stablehlo.add` incompatible static dimensions (4 vs 8)
        r#"
module @bad_add {
  func.func @main(%a: tensor<2x4xf32>, %b: tensor<2x8xf32>) -> tensor<2x4xf32> {
    %0 = "stablehlo.add"(%a, %b) : (tensor<2x4xf32>, tensor<2x8xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}
"#,
        // 2. `stablehlo.dot_general` contracting dimension mismatch (lhs[1]=4 vs rhs[0]=8)
        r#"
module @bad_dot {
  func.func @main(%a: tensor<2x4xf32>, %b: tensor<8x3xf32>) -> tensor<2x3xf32> {
    %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<8x3xf32>) -> tensor<2x3xf32>
    func.return %0 : tensor<2x3xf32>
  }
}
"#,
        // 3. `stablehlo.transpose` permutation out of bounds / dimension mismatch
        r#"
module @bad_transpose {
  func.func @main(%a: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.transpose %a, dims = [1, 0] : (tensor<2x4xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}
"#,
        // 4. `stablehlo.reshape` element count mismatch (8 vs 12)
        r#"
module @bad_reshape {
  func.func @main(%a: tensor<2x4xf32>) -> tensor<3x4xf32> {
    %0 = stablehlo.reshape %a : (tensor<2x4xf32>) -> tensor<3x4xf32>
    func.return %0 : tensor<3x4xf32>
  }
}
"#,
        // 5. `stablehlo.slice` output dimension mismatch (limit - start = 2 vs output 3)
        r#"
module @bad_slice {
  func.func @main(%a: tensor<4x4xf32>) -> tensor<3x4xf32> {
    %0 = stablehlo.slice %a
      {start_indices = [0, 0], limit_indices = [2, 4], strides = [1, 1]}
      : (tensor<4x4xf32>) -> tensor<3x4xf32>
    func.return %0 : tensor<3x4xf32>
  }
}
"#,
        // 6. `stablehlo.concatenate` axis sum mismatch (2 + 2 = 4 vs output 5)
        r#"
module @bad_concat {
  func.func @main(%a: tensor<2x4xf32>, %b: tensor<2x4xf32>) -> tensor<5x4xf32> {
    %0 = stablehlo.concatenate %a, %b {dimension = 0}
      : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<5x4xf32>
    func.return %0 : tensor<5x4xf32>
  }
}
"#,
        // 7. `stablehlo.reduce` axis out of bounds (axis 3 on rank-2 tensor)
        r#"
module @bad_reduce {
  func.func @main(%a: tensor<2x4xf32>) -> tensor<2xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %0 = stablehlo.reduce(%a init: %z)
      applies stablehlo.add across dimensions = [3]
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    func.return %0 : tensor<2xf32>
  }
}
"#,
        // 8. `stablehlo.broadcast_in_dim` out-of-bounds broadcast axis
        r#"
module @bad_bcast {
  func.func @main(%a: tensor<2xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.broadcast_in_dim %a, dims = [5]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}
"#,
        // 9. `stablehlo.select` mismatched predicate rank (rank 1 vs output rank 2)
        r#"
module @bad_select {
  func.func @main(%p: tensor<2xi1>, %a: tensor<2x4xf32>, %b: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.select %p, %a, %b
      : (tensor<2xi1>, tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}
"#,
        // 10. Unary op (`stablehlo.exponential`) input/output shape mismatch
        r#"
module @bad_unary {
  func.func @main(%a: tensor<2x4xf32>) -> tensor<2x8xf32> {
    %0 = "stablehlo.exponential"(%a) : (tensor<2x4xf32>) -> tensor<2x8xf32>
    func.return %0 : tensor<2x8xf32>
  }
}
"#,
    ];

    for (idx, mlir) in bad_shape_modules.iter().enumerate() {
        let mut module = parse_mlir(mlir).expect("parse structurally valid MLIR");
        let mut pm = PassManager::from_pipeline_str(&registry, "verify-shapes").unwrap();
        let res = pm.run(&mut module);
        assert!(
            res.is_err(),
            "expected verify-shapes to reject bad shape module #{idx}:\n{mlir}"
        );
    }
}

#[test]
fn test_pass_registry_and_numerical_equivalence_negative_cases() {
    let registry = PassRegistry::with_builtin_passes();

    // Unknown pass name must return Err
    assert!(PassManager::from_pipeline_str(&registry, "nonexistent-pass-xyz").is_err());
    assert!(PassManager::from_pipeline_str(&registry, "dce,invalid-pass-name").is_err());

    // Numerical equivalence verifier must detect divergent outputs
    let m1 = parse_mlir(
        "module @m1 {\n  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {\n    \
         %y = stablehlo.add %x, %x : tensor<2xf32>\n    func.return %y : tensor<2xf32>\n  }\n}\n",
    )
    .unwrap();
    let m2 = parse_mlir(
        "module @m2 {\n  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {\n    \
         %y = stablehlo.multiply %x, %x : tensor<2xf32>\n    \
         func.return %y : tensor<2xf32>\n  }\n}\n",
    )
    .unwrap();
    let rep = verify_module_numerics(&m1, &m2, 1e-4).unwrap();
    assert!(
        !rep.passed,
        "x + x and x * x should not be numerically equivalent"
    );
    assert!(rep.max_abs_diff > 1e-2);
}

#[test]
fn test_isolated_canonicalization_unit_rules() {
    let registry = PassRegistry::with_builtin_passes();

    // 1. Isolated Algebraic Simplification (`simplify-algebraic(mode=algebraic)`):
    //    x + 0 -> x, x - x -> 0, x * 1 -> x, x / 1 -> x
    let alg_mlir = r#"
module @alg_unit {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<4xf32>
    %o = stablehlo.constant dense<1.0> : tensor<4xf32>
    %a = stablehlo.add %x, %z : tensor<4xf32>
    %b = stablehlo.multiply %a, %o : tensor<4xf32>
    %c = stablehlo.divide %b, %o : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;
    let orig_alg = parse_mlir(alg_mlir).unwrap();
    let mut opt_alg = orig_alg.clone();
    PassManager::from_pipeline_str(&registry, "simplify-algebraic(mode=algebraic),dce")
        .unwrap()
        .run(&mut opt_alg)
        .unwrap();
    let alg_text = print_mlir(&opt_alg);
    assert!(!alg_text.contains("stablehlo.add"));
    assert!(!alg_text.contains("stablehlo.multiply"));
    assert!(!alg_text.contains("stablehlo.divide"));
    assert!(
        verify_module_numerics(&orig_alg, &opt_alg, 1e-6)
            .unwrap()
            .passed
    );

    // 2. Isolated View Folding (`fold-views`):
    //    transpose(transpose(x, [1,0]), [1,0]) -> x
    //    reshape(reshape(x, [8]), [2,4]) -> x
    let view_mlir = r#"
module @view_unit {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %t1 = stablehlo.transpose %x, dims = [1, 0] : (tensor<2x4xf32>) -> tensor<4x2xf32>
    %t2 = stablehlo.transpose %t1, dims = [1, 0] : (tensor<4x2xf32>) -> tensor<2x4xf32>
    %r1 = stablehlo.reshape %t2 : (tensor<2x4xf32>) -> tensor<8xf32>
    %r2 = stablehlo.reshape %r1 : (tensor<8xf32>) -> tensor<2x4xf32>
    func.return %r2 : tensor<2x4xf32>
  }
}
"#;
    let orig_view = parse_mlir(view_mlir).unwrap();
    let mut opt_view = orig_view.clone();
    PassManager::from_pipeline_str(&registry, "fold-views,dce")
        .unwrap()
        .run(&mut opt_view)
        .unwrap();
    let view_text = print_mlir(&opt_view);
    assert!(!view_text.contains("stablehlo.transpose"));
    assert!(!view_text.contains("stablehlo.reshape"));
    assert!(
        verify_module_numerics(&orig_view, &opt_view, 1e-6)
            .unwrap()
            .passed
    );
}

#[test]
fn test_phase0_security_dos_and_escaping_hardening() {
    use castforge::codegen::{
        TargetConfig, build_memory_plan, emit_rust_module, emit_wgsl_module, lower_to_loop_ir,
    };
    use castforge::ir::{
        Attribute, MAX_INLINE_DENSE_ELEMENTS, TensorStore, TimelineFrame, build_graph_json,
        import_gguf_bytes, import_hf_config_json, import_onnx_json, parse_dense_f32_literal,
        render_dot, render_mermaid, render_timeline_html,
    };

    // 1. Codegen comment newline injection sanitization
    let mut inj_mod = parse_mlir(
        "module @m {\n  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n    \
         %y = stablehlo.negate %x : tensor<4xf32>\n    \
         func.return %y : tensor<4xf32>\n  }\n}\n",
    )
    .unwrap();
    inj_mod.name = Some("evil\npub fn pwn() {}".to_string());
    let fn_id = inj_mod.functions()[0];
    let reg_id = inj_mod.ops[fn_id].regions[0];
    let blk_id = inj_mod.regions[reg_id].blocks[0];
    let neg_id = inj_mod.blocks[blk_id].ops[0];
    inj_mod.ops[neg_id].attributes.insert(
        "castforge.provenance".to_string(),
        Attribute::String("ok\nint hacked = 1;".to_string()),
    );
    let rust_src = emit_rust_module(&inj_mod).unwrap();
    assert!(!rust_src.contains("\npub fn pwn()"));
    let loop_ir = lower_to_loop_ir(&inj_mod, &TargetConfig::default());
    let loop_txt = loop_ir.to_string();
    assert!(!loop_txt.contains("\nint hacked = 1;"));
    let _ = emit_wgsl_module(&inj_mod).unwrap();

    // 2. ONNX castforge.* op_type injection rejection & Tile repeat limit
    let bad_onnx_op = r#"{
        "name": "bad",
        "inputs": [{"name": "x", "shape": [2, 2]}],
        "nodes": [{"op_type": "castforge.evil\"(x)\n", "inputs": ["x"],
                   "outputs": ["y"], "output_shape": [2, 2]}],
        "outputs": [{"name": "y", "shape": [2, 2]}]
    }"#;
    assert!(import_onnx_json(bad_onnx_op).is_err());

    let bad_onnx_tile = r#"{
        "name": "tile_dos",
        "inputs": [{"name": "x", "shape": [1, 1]}],
        "nodes": [{"op_type": "Tile", "inputs": ["x"],
                   "outputs": ["y"], "output_shape": [1, 5000]}],
        "outputs": [{"name": "y", "shape": [1, 5000]}]
    }"#;
    assert!(import_onnx_json(bad_onnx_tile).is_err());

    // 3. Visualizer backslash infinite-loop regression, empty frames, & DOT/Mermaid escaping
    let slash_frame = TimelineFrame {
        step_index: 0,
        pass_name: "\\".repeat(32),
        preset: None,
        changed: false,
        ops_removed: 0,
        ops_modified: 0,
        ops_created: 0,
        mlir_text: "module {}".to_string(),
        graph: build_graph_json(&inj_mod),
        memory_plan: build_memory_plan(&inj_mod),
    };
    let html = render_timeline_html(&[slash_frame]);
    assert!(html.contains("const TIMELINE_DATA = {"));
    assert!(html.contains(&"\\\\".repeat(32)));
    assert_eq!(html.matches("</script>").count(), 1);
    assert!(!html.contains("JSON.parse("));
    let empty_html = render_timeline_html(&[]);
    assert!(empty_html.contains("FRAMES.length > 0"));

    inj_mod.name = Some("a\"]; evil [label=\"x".to_string());
    let dot = render_dot(&inj_mod);
    assert!(dot.contains("\\\""));
    let mmd = render_mermaid(&inj_mod);
    assert!(!mmd.contains("evil\npub"));

    // 4. MLIR parser depth, !quant.uniform bounds, & large splat non-OOM
    let mut nested_ty = "tensor<2xf32>".to_string();
    for _ in 0..80 {
        nested_ty = format!("tuple<{nested_ty}>");
    }
    assert!(parse_type(&nested_ty, 1).is_err());
    assert!(parse_type("tensor<-4x4x!quant.uniform<i8:f32, 0.1:0>>", 1).is_err());
    assert!(
        parse_type(
            "tensor<1000000000x1000000000x!quant.uniform<i8:f32, 0.1:0>>",
            1
        )
        .is_err()
    );
    assert!(parse_dense_f32_literal("0.0", MAX_INLINE_DENSE_ELEMENTS + 1).is_none());

    let big_splat_mlir = concat!(
        "module @big_splat {\n",
        "  func.func @main(%x: tensor<1000x1000x1000xf32>) -> tensor<1000x1000x1000xf32> {\n",
        "    %c = stablehlo.constant dense<0.0> : tensor<1000x1000x1000xf32>\n",
        "    func.return %c : tensor<1000x1000x1000xf32>\n",
        "  }\n",
        "}\n",
    );
    let parsed_splat = parse_mlir(big_splat_mlir).unwrap();
    assert_eq!(parsed_splat.tensor_store.len(), 0);

    // 5. GGUF alignment overflow & nested array depth limit
    let mut gguf_align = Vec::new();
    gguf_align.extend_from_slice(b"GGUF");
    gguf_align.extend_from_slice(&3u32.to_le_bytes());
    gguf_align.extend_from_slice(&0u64.to_le_bytes());
    gguf_align.extend_from_slice(&1u64.to_le_bytes());
    let key = b"general.alignment";
    gguf_align.extend_from_slice(&(key.len() as u64).to_le_bytes());
    gguf_align.extend_from_slice(key);
    gguf_align.extend_from_slice(&8u32.to_le_bytes());
    let val = format!("{}", 1usize << 30);
    gguf_align.extend_from_slice(&(val.len() as u64).to_le_bytes());
    gguf_align.extend_from_slice(val.as_bytes());
    assert!(import_gguf_bytes(&gguf_align).is_err());

    let mut gguf_deep = Vec::new();
    gguf_deep.extend_from_slice(b"GGUF");
    gguf_deep.extend_from_slice(&3u32.to_le_bytes());
    gguf_deep.extend_from_slice(&0u64.to_le_bytes());
    gguf_deep.extend_from_slice(&1u64.to_le_bytes());
    let k2 = b"deep";
    gguf_deep.extend_from_slice(&(k2.len() as u64).to_le_bytes());
    gguf_deep.extend_from_slice(k2);
    for _ in 0..40 {
        gguf_deep.extend_from_slice(&9u32.to_le_bytes());
        gguf_deep.extend_from_slice(&9u32.to_le_bytes());
        gguf_deep.extend_from_slice(&1u64.to_le_bytes());
    }
    gguf_deep.extend_from_slice(&4u32.to_le_bytes());
    gguf_deep.extend_from_slice(&0u32.to_le_bytes());
    assert!(import_gguf_bytes(&gguf_deep).is_err());

    // 6. HF config oversized dimension rejection
    let bad_hf = r#"{"model_type":"llama","hidden_size":100000,"intermediate_size":200000}"#;
    assert!(import_hf_config_json(bad_hf, None).is_err());

    // 7. SafeTensors shape vs byte-length mismatch rejection
    let st_hdr = r#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,8]}}"#;
    let mut st_bad = Vec::new();
    st_bad.extend_from_slice(&(st_hdr.len() as u64).to_le_bytes());
    st_bad.extend_from_slice(st_hdr.as_bytes());
    st_bad.resize(8 + st_hdr.len() + 8, 0u8);
    assert!(TensorStore::from_safetensors_bytes(&st_bad).is_err());
}

#[test]
fn test_phase1_nan_comparison_and_verification_rejections() {
    use castforge::codegen::compare_output_tensors;

    let nan_vs_finite = compare_output_tensors(&[vec![1.0, 2.0]], &[vec![1.0, f32::NAN]], 1e-4)
        .expect("compare nan vs finite");
    assert!(!nan_vs_finite.passed);
    assert!(nan_vs_finite.max_abs_diff.is_infinite());

    let nan_vs_nan = compare_output_tensors(&[vec![f32::NAN]], &[vec![f32::NAN]], 1e-4)
        .expect("compare nan vs nan");
    assert!(!nan_vs_nan.passed);
    assert!(nan_vs_nan.max_abs_diff.is_infinite());

    let inf_match = compare_output_tensors(&[vec![f32::INFINITY]], &[vec![f32::INFINITY]], 1e-4)
        .expect("compare inf");
    assert!(inf_match.passed);
    assert_eq!(inf_match.max_abs_diff, 0.0);
}

#[test]
fn test_phase1_dce_purity_multiblock_cse_and_views_correctness() {
    // 1. DCE preserves side-effecting `stablehlo.while` and `castforge.profile_region`
    let impure_mlir = r#"
module @impure_dce {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    %dead_prof = stablehlo.composite %x
      {name = "castforge.profile_region", region = "r0"} : (tensor<2xf32>) -> tensor<2xf32>
    %dead_while = stablehlo.while %x : (tensor<2xf32>) -> tensor<2xf32> {
      ^bb0(%w: tensor<2xf32>):
        %s = stablehlo.send %w : tensor<2xf32>
        stablehlo.return %s : tensor<2xf32>
    }
    func.return %x : tensor<2xf32>
  }
}
"#;
    let mut m_impure = parse_mlir(impure_mlir).expect("parse impure mlir");
    let reg = PassRegistry::with_builtin_passes();
    let mut dce_pm = PassManager::from_pipeline_str(&reg, "dce").expect("dce pm");
    dce_pm.run(&mut m_impure).expect("run dce");
    let printed = print_mlir(&m_impure);
    assert!(printed.contains("castforge.profile_region"));
    assert!(printed.contains("stablehlo.while"));

    // 2. Multi-block parse/print roundtrip and GVN isolation across sibling blocks
    let multi_blk = r#"
module @multi_blk {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    "cf.br"(%x) : (tensor<2xf32>) -> ()
  ^bb1(%a: tensor<2xf32>):
    %sum1 = stablehlo.add %x, %x : tensor<2xf32>
    "cf.br"(%sum1) : (tensor<2xf32>) -> ()
  ^bb2(%b: tensor<2xf32>):
    %sum2 = stablehlo.add %x, %x : tensor<2xf32>
    func.return %sum2 : tensor<2xf32>
  }
}
"#;
    let mut m_blk = parse_mlir(multi_blk).expect("parse multi_blk");
    let roundtrip = print_mlir(&m_blk);
    assert!(roundtrip.contains("^bb1("));
    assert!(roundtrip.contains("^bb2("));
    let mut cse_pm = PassManager::from_pipeline_str(&reg, "cse(gvn=true)").expect("cse pm");
    cse_pm.run(&mut m_blk).expect("run cse gvn");
    let m_blk_2 = parse_mlir(&print_mlir(&m_blk)).expect("reparse cse output");
    assert_eq!(
        m_blk_2.blocks[m_blk_2.regions[m_blk_2.ops[m_blk_2.functions()[0]].regions[0]].blocks[2]]
            .ops
            .len(),
        2
    );

    // 3. `F16 -> BF16 -> F16` is NOT folded, and `transpose(convert(x))` keeps input dtype
    let cast_views = r#"
module @cast_views {
  func.func @main(%x: tensor<2x2xf16>) -> tensor<2x2xf32> {
    %bf = stablehlo.convert %x : (tensor<2x2xf16>) -> tensor<2x2xbf16>
    %f16_2 = stablehlo.convert %bf : (tensor<2x2xbf16>) -> tensor<2x2xf16>
    %f32 = stablehlo.convert %f16_2 : (tensor<2x2xf16>) -> tensor<2x2xf32>
    %t = stablehlo.transpose %f32 {permutation = [1, 0]}
      : (tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %t : tensor<2x2xf32>
  }
}
"#;
    let mut m_views = parse_mlir(cast_views).expect("parse cast_views");
    let mut view_pm = PassManager::from_pipeline_str(&reg, "fold-views").expect("views pm");
    view_pm.run(&mut m_views).expect("run simplify-views");
    let views_out = print_mlir(&m_views);
    assert!(views_out.contains("bf16"));
    let fn_id = m_views.functions()[0];
    let blk_id = m_views.regions[m_views.ops[fn_id].regions[0]].blocks[0];
    let has_f16_transpose = m_views.blocks[blk_id].ops.iter().any(|&oid| {
        let op = &m_views.ops[oid];
        op.is_op("stablehlo", "transpose")
            && op
                .results
                .first()
                .and_then(|&v| m_views.values[v].ty.as_tensor())
                .is_some_and(|t| matches!(t.dtype, castforge::ir::DType::F16))
    });
    assert!(
        has_f16_transpose,
        "expected sunken transpose in F16:\n{views_out}"
    );
}

#[test]
fn test_phase1_pass_convergence_hadamard_and_symbol_cache() {
    use castforge::codegen::{BackendRegistry, CompilationCache, TargetConfig, evaluate_module};

    let reg = PassRegistry::with_builtin_passes();
    let base_mlir = r#"
module @conv_mod {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %a = stablehlo.add %x, %x : tensor<2x4xf32>
    %w = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0],
                                   [0.5, -1.0, 1.5, -0.5],
                                   [2.0, 0.0, -1.0, 1.0],
                                   [-0.5, 1.0, 0.5, 2.0]]> : tensor<4x4xf32>
    %mm = stablehlo.dot_general %a, %w : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    func.return %mm : tensor<2x4xf32>
  }
}
"#;

    // 1. Repeat-run convergence on fixed-point passes
    for pass in [
        "hash-ir",
        "verify-equiv",
        "sanitize-numerics",
        "compose-functions",
        "quantize(scheme=smoothquant)",
        "coalesce-all-reduce",
    ] {
        let mut m = parse_mlir(base_mlir).expect("parse base");
        let mut pm = PassManager::from_pipeline_str(&reg, pass).expect("build pass");
        let _ = pm.run(&mut m).expect("first pass run");
        let second = pm.run(&mut m).expect("second pass run");
        assert!(
            !second[0].changed,
            "pass `{pass}` did not converge on second run"
        );
    }

    // 2. RotateHadamardPass preserves mathematical equivalence (`x @ H @ (W @ H)^T = x @ W`)
    let hadamard_src = r#"
module @had_mod {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %w = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0],
                                   [0.5, -1.0, 1.5, -0.5],
                                   [2.0, 0.0, -1.0, 1.0],
                                   [-0.5, 1.0, 0.5, 2.0]]> : tensor<4x4xf32>
    %mm = stablehlo.dot_general %x, %w : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    func.return %mm : tensor<2x4xf32>
  }
}
"#;
    let m_orig = parse_mlir(hadamard_src).expect("parse had_mod");
    let mut m_had = m_orig.clone();
    let mut h_pm = PassManager::from_pipeline_str(&reg, "quantize(scheme=hadamard,block_size=4)")
        .expect("hadamard pm");
    let h_res = h_pm.run(&mut m_had).expect("run hadamard");
    assert!(h_res[0].changed);
    let inp = vec![vec![1.0_f32, -2.0, 0.5, 3.0, -1.0, 0.0, 2.0, 1.5]];
    let out_orig = evaluate_module(&m_orig, &inp).expect("eval orig");
    let out_had = evaluate_module(&m_had, &inp).expect("eval had");
    for (a, b) in out_orig[0].iter().zip(out_had[0].iter()) {
        assert!((a - b).abs() < 1e-4, "mismatch {a} vs {b}");
    }

    // 3. CompilationCache::with_symbol_keying distinguishes sym_names
    let mod_a = parse_mlir(
        "module @m_a {\n  func.func @fn_alpha(%x: tensor<2xf32>) -> tensor<2xf32> {\n    \
         %y = stablehlo.add %x, %x : tensor<2xf32>\n    func.return %y : tensor<2xf32>\n  }\n}\n",
    )
    .expect("parse mod_a");
    let mod_b = parse_mlir(
        "module @m_b {\n  func.func @fn_beta(%x: tensor<2xf32>) -> tensor<2xf32> {\n    \
         %y = stablehlo.add %x, %x : tensor<2xf32>\n    func.return %y : tensor<2xf32>\n  }\n}\n",
    )
    .expect("parse mod_b");
    let backend_reg = BackendRegistry::with_builtin_backends();
    let cfg = TargetConfig::default();
    let mut sym_cache = CompilationCache::with_symbol_keying();
    let (code_a, hit_a) = backend_reg
        .generate_cached("c", &mod_a, &cfg, &mut sym_cache)
        .expect("compile mod_a");
    let (code_b, hit_b) = backend_reg
        .generate_cached("c", &mod_b, &cfg, &mut sym_cache)
        .expect("compile mod_b");
    assert!(!hit_a);
    assert!(!hit_b);
    assert!(code_a.contains("fn_alpha"));
    assert!(code_b.contains("fn_beta"));
}

#[test]
fn test_phase1_masked_attention_codegen_and_4d_conv_batch() {
    use castforge::codegen::{CodegenTarget, evaluate_module, generate_code};

    // 1. Masked `castforge.fused_attention` includes mask in C & Rust codegen
    let masked_attn = r#"
module @masked_attn {
  func.func @main(
    %q: tensor<2x2xf32>,
    %k: tensor<2x2xf32>,
    %v: tensor<2x2xf32>,
    %mask: tensor<2x2xf32>
  ) -> tensor<2x2xf32> {
    %o = stablehlo.composite %q, %k, %v, %mask
      {name = "castforge.fused_attention", scale = 0.5 : f32, k_transposed = true}
      : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %o : tensor<2x2xf32>
  }
}
"#;
    let m_attn = parse_mlir(masked_attn).expect("parse masked_attn");
    let c_code = generate_code(&m_attn, CodegenTarget::C).expect("c masked attn");
    let r_code = generate_code(&m_attn, CodegenTarget::Rust).expect("rust masked attn");
    assert!(
        c_code.contains("mask[r * 2 + c]"),
        "C missing mask:\n{c_code}"
    );
    assert!(
        r_code.contains("mask[r * 2 + c]"),
        "Rust missing mask:\n{r_code}"
    );

    // 2. `eval_conv_2d` computes all batches (`b = 0..n_batch`)
    let conv_mlir = r#"
module @conv_4d {
  func.func @main(%lhs: tensor<2x2x2x1xf32>, %rhs: tensor<1x1x1x1xf32>)
      -> tensor<2x2x2x1xf32> {
    %out = stablehlo.convolution %lhs, %rhs
      {window_strides = [1, 1], padding = [[0, 0], [0, 0]]}
      : (tensor<2x2x2x1xf32>, tensor<1x1x1x1xf32>) -> tensor<2x2x2x1xf32>
    func.return %out : tensor<2x2x2x1xf32>
  }
}
"#;
    let m_conv = parse_mlir(conv_mlir).expect("parse conv_4d");
    let lhs = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let rhs = vec![2.0_f32];
    let conv_out = evaluate_module(&m_conv, &[lhs, rhs]).expect("eval conv_4d");
    assert_eq!(
        conv_out[0],
        vec![2.0_f32, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
    );
}

#[test]
fn test_phase2_ir_use_map_batch_replace_orphans_and_verify_duplicate_op() {
    let mlir = r#"
module @use_map_test {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    %a = stablehlo.add %x, %x : tensor<2xf32>
    %b = stablehlo.add %x, %x : tensor<2xf32>
    %c = stablehlo.multiply %a, %b : tensor<2xf32>
    func.return %c : tensor<2xf32>
  }
}
"#;
    let mut m = parse_mlir(mlir).expect("parse use_map_test");
    let use_map = m.build_use_map();
    let fn_id = m.functions()[0];
    let blk_id = m.regions[m.ops[fn_id].regions[0]].blocks[0];
    let x_val = m.blocks[blk_id].arguments[0];
    assert_eq!(use_map.get(&x_val).map(|v| v.len()), Some(2));
    assert_eq!(m.audit_orphans(), (0, 0));

    let reg = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(&reg, "cse(gvn=true),dce").expect("cse+dce");
    pm.run(&mut m).expect("run cse+dce");
    assert_eq!(m.audit_orphans(), (0, 0));

    // Direct batch_replace_uses test
    let mul_op = m.blocks[blk_id].ops[1];
    let x2_val = m.blocks[blk_id].arguments[0];
    let a_rep = m.ops[mul_op].operands[0];
    let mut rewrites = std::collections::HashMap::new();
    rewrites.insert(a_rep, x2_val);
    let replaced = m.batch_replace_uses(&rewrites);
    assert!(replaced >= 1);

    // Verify catches duplicate OpId inserted into a second block
    let dup_op_id = m.blocks[blk_id].ops[0];
    let extra_blk = m.create_block(Some("dup_blk".to_string()));
    m.regions[m.ops[fn_id].regions[0]].blocks.push(extra_blk);
    m.blocks[extra_blk].ops.push(dup_op_id);
    assert!(m.verify().is_err());
}

#[test]
fn test_phase2_tensor_store_dtypes_viz_xss_target_parse_and_pass_context() {
    use castforge::codegen::CodegenTarget;
    use castforge::ir::viz::{TimelineFrame, render_timeline_html};
    use castforge::ir::{
        Attribute, DType, Dim, TensorBacking, TensorEntry, TensorStore, TensorType,
    };
    use castforge::passes::Pass;

    // 1. `resolve_f32_attr` decodes I32 integers numerically (not as f32 bit patterns)
    let mut store = TensorStore::new();
    let ty = TensorType::new(vec![Dim::Static(2)], DType::I32);
    let mut raw = Vec::new();
    raw.extend_from_slice(&42i32.to_le_bytes());
    raw.extend_from_slice(&(-7i32).to_le_bytes());
    store.insert(TensorEntry {
        name: "idx_i32".to_string(),
        ty: ty.clone(),
        backing: TensorBacking::InMemory(raw),
    });
    let attr = Attribute::TensorRef {
        key: "idx_i32".to_string(),
        ty,
    };
    let decoded = store.resolve_f32_attr(&attr, 2).expect("decode I32");
    assert_eq!(decoded, vec![42.0_f32, -7.0_f32]);

    // 2. `load_safetensors_lazy_file` rejects unsupported dtype strings
    let bad_hdr = r#"{"w":{"dtype":"F99","shape":[2],"data_offsets":[0,8]}}"#;
    let mut bad_st = Vec::new();
    bad_st.extend_from_slice(&(bad_hdr.len() as u64).to_le_bytes());
    bad_st.extend_from_slice(bad_hdr.as_bytes());
    bad_st.extend_from_slice(&[0u8; 8]);
    let tmp_st = std::env::temp_dir().join(format!(
        "castforge_bad_dtype_{}.safetensors",
        std::process::id()
    ));
    std::fs::write(&tmp_st, &bad_st).expect("write tmp safetensors");
    let mut lazy = TensorStore::new();
    let lazy_res = lazy.load_safetensors_lazy_file(&tmp_st);
    let _ = std::fs::remove_file(&tmp_st);
    assert!(lazy_res.is_err());

    // 3. `render_timeline_html` prevents `</script>` breakout in embedded JSON
    let payload_mlir = r#"
module @xss {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    %y = stablehlo.add %x, %x {note = "</script><script>alert(1)</script>"} : tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
}
"#;
    let m_xss = parse_mlir(payload_mlir).expect("parse xss");
    let frame = TimelineFrame {
        step_index: 0,
        pass_name: "</script><b>pwn</b>".to_string(),
        preset: None,
        changed: true,
        ops_removed: 0,
        ops_modified: 0,
        ops_created: 0,
        graph: castforge::ir::viz::build_graph_json(&m_xss),
        memory_plan: castforge::codegen::build_memory_plan(&m_xss),
        mlir_text: print_mlir(&m_xss),
    };
    let html = render_timeline_html(&[frame]);
    assert_eq!(html.matches("</script>").count(), 1);

    // 4. `CodegenTarget::try_parse` rejects invalid/unsupported names
    assert_eq!(CodegenTarget::try_parse("c99").ok(), Some(CodegenTarget::C));
    assert!(CodegenTarget::try_parse("ptx").is_err());
    assert!(CodegenTarget::try_parse("unknown").is_err());

    // 5. `PassManager::run` error includes failing pass name
    struct FailingPass;
    impl Pass for FailingPass {
        fn name(&self) -> &'static str {
            "deliberate-fail-pass"
        }
        fn description(&self) -> &'static str {
            "test pass failure context"
        }
        fn run(
            &mut self,
            _module: &mut castforge::ir::Module,
        ) -> anyhow::Result<castforge::passes::PassResult> {
            anyhow::bail!("synthetic failure");
        }
    }
    let mut pm = PassManager::new().add_pass(FailingPass);
    let mut m_ok = parse_mlir(
        "module @ok {\n  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {\n    \
         func.return %x : tensor<2xf32>\n  }\n}\n",
    )
    .expect("parse ok");
    let err_msg = pm.run(&mut m_ok).unwrap_err().to_string();
    assert!(err_msg.contains("deliberate-fail-pass"), "got: {err_msg}");
}

#[test]
fn test_phase3_catalog_registry_and_docs_parity() {
    use castforge::passes::{PassOptions, pass_catalog};
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::Path;

    let reg = PassRegistry::with_builtin_passes();
    let reg_names: BTreeSet<String> = reg.list().map(|(n, _)| n.to_string()).collect();
    let cat_names: BTreeSet<String> = pass_catalog().pass.iter().map(|e| e.name.clone()).collect();
    assert_eq!(cat_names.len(), 120);
    assert_eq!(reg_names, cat_names);

    let passes_md = include_str!("../docs/PASSES.md");
    let design_md = include_str!("../docs/DESIGN.md");

    // 1. Bidirectional pass parity between PassRegistry and docs/PASSES.md sections.
    let mut doc_passes = BTreeSet::new();
    let mut doc_options: Vec<(String, String, String)> = Vec::new();
    let lines: Vec<&str> = passes_md.lines().collect();
    let mut i = 0;
    let mut current_passes: Vec<String> = Vec::new();
    let mut in_pass_sections = false;
    let mut in_leaf_section = false;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if line.starts_with("## 1.") {
            in_pass_sections = true;
        }
        if !in_pass_sections {
            i += 1;
            continue;
        }
        if trimmed == "### Leaf Passes" {
            in_leaf_section = true;
            current_passes.clear();
            i += 1;
            continue;
        }
        if in_leaf_section {
            if trimmed.is_empty() || trimmed == "---" || trimmed.starts_with('#') {
                in_leaf_section = false;
            } else {
                for tok in extract_backtick_tokens(trimmed) {
                    doc_passes.insert(tok);
                }
            }
            i += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("- **")
            && let Some(bold_end) = rest.find("**")
        {
            let bold = &rest[..bold_end];
            let head = bold.split('(').next().unwrap_or(bold);
            let names = extract_backtick_tokens(head);
            if !names.is_empty() {
                for n in &names {
                    doc_passes.insert(n.clone());
                }
                current_passes = names;
            }
        } else if let Some(opts_start) = line.strip_prefix("  - *Options*:") {
            let mut full = opts_start.trim().to_string();
            while i + 1 < lines.len()
                && lines[i + 1].starts_with("    ")
                && !lines[i + 1].trim_start().starts_with("- *")
            {
                i += 1;
                full.push(' ');
                full.push_str(lines[i].trim());
            }
            let (target_pass, opts_body) = if let Some((before, after)) = full.split_once("(for ") {
                let target = extract_backtick_tokens(after)
                    .into_iter()
                    .next()
                    .unwrap_or_default();
                (target, before)
            } else {
                (
                    current_passes.first().cloned().unwrap_or_default(),
                    full.as_str(),
                )
            };
            if !target_pass.is_empty() && target_pass != "optimize-loop-ir" {
                for span in extract_backtick_tokens(opts_body) {
                    for part in span.split(',') {
                        if let Some((k, raw_v)) = part.split_once('=') {
                            let sample = sample_option_value(raw_v);
                            doc_options.push((target_pass.clone(), k.trim().to_string(), sample));
                        }
                    }
                }
            }
        }
        i += 1;
    }

    // `optimize-loop-ir` is the standalone Loop IR optimizer, not a graph pass in PassRegistry.
    doc_passes.remove("optimize-loop-ir");
    assert_eq!(
        doc_passes, reg_names,
        "docs/PASSES.md pass listings drifted from PassRegistry"
    );

    // 2. Validate every documented pass option through PassRegistry::create_pass.
    assert!(
        doc_options.len() >= 60,
        "expected >= 60 documented pass options, parsed {}",
        doc_options.len()
    );
    for (pass_name, key, val) in &doc_options {
        let mut opts = PassOptions::new();
        opts.insert(key.clone(), val.clone());
        assert!(
            reg.create_pass(pass_name, &opts).is_ok(),
            "PassRegistry::create_pass rejected documented option `{pass_name}({key}={val})`"
        );
    }
    let newly_cataloged = [
        ("quantize", "hadamard", "true"),
        ("schedule-loops", "collapse", "true"),
        ("schedule-loops", "skew", "true"),
        ("schedule-loops", "factor", "4"),
        ("schedule-loops", "prefetch", "2"),
        ("schedule-loops", "split_k", "2"),
        ("verify-ir", "tol", "1e-4"),
        ("normalize-ir", "annotate_op", "add:k=v"),
    ];
    for (pass_name, key, val) in newly_cataloged {
        let mut opts = PassOptions::new();
        opts.insert(key.to_string(), val.to_string());
        assert!(
            reg.create_pass(pass_name, &opts).is_ok(),
            "expected `{pass_name}({key}={val})` to be accepted"
        );
    }

    // 3. Verify Domain Overview leaf pass counts match registered leaf passes.
    let mut expected_by_pkg: BTreeMap<&str, usize> = BTreeMap::new();
    let mut registered_leaf_total = 0usize;
    for entry in &pass_catalog().pass {
        if entry.tier == "preset" {
            continue;
        }
        let pass = reg
            .create_pass(&entry.name, &PassOptions::new())
            .expect("create builtin pass");
        if !pass.is_composite() {
            registered_leaf_total += 1;
            let pkg = match entry.family.as_str() {
                "canonicalize" | "cse" | "dce" | "fold_views" | "simplify_algebraic" => {
                    "canonicalize/"
                }
                "specialize_shapes" => "shapes/",
                "fold_weights" | "merge_weights" => "weights/",
                "quantize" => "quantize/",
                "fuse" | "fuse_attention" | "fuse_elementwise" | "fuse_gemm" | "fuse_norm" => {
                    "fuse/"
                }
                "optimize_memory" => "memory/",
                "shard_distributed" => "distributed/",
                "schedule_loops" => "loops/",
                "normalize_ir" | "verify_ir" => "normalize/",
                other => panic!("unexpected leaf pass family `{other}` for `{}`", entry.name),
            };
            *expected_by_pkg.entry(pkg).or_default() += 1;
        }
    }

    let mut table_leaf_total = 0usize;
    let mut table_rows = 0usize;
    let mut in_overview = false;
    for line in passes_md.lines() {
        let t = line.trim();
        if t == "## Domain Overview" {
            in_overview = true;
            continue;
        }
        if in_overview && t == "---" {
            break;
        }
        if in_overview && t.starts_with('|') {
            let cols: Vec<&str> = t.split('|').map(str::trim).collect();
            if cols.len() >= 5 && cols[1].parse::<usize>().is_ok() {
                table_rows += 1;
                let pkg = extract_backtick_tokens(cols[2])
                    .into_iter()
                    .next()
                    .unwrap_or_default();
                let count = if cols[4] == "—" || cols[4] == "-" {
                    0
                } else {
                    cols[4]
                        .parse::<usize>()
                        .unwrap_or_else(|e| panic!("invalid leaf count `{}`: {e}", cols[4]))
                };
                let expected = expected_by_pkg.get(pkg.as_str()).copied().unwrap_or(0);
                assert_eq!(
                    count, expected,
                    "Domain Overview leaf count mismatch for `{pkg}`"
                );
                table_leaf_total += count;
            }
        }
    }
    assert_eq!(table_rows, 11, "expected 11 rows in Domain Overview table");
    assert_eq!(table_leaf_total, registered_leaf_total);

    // 4. Verify every relative link in docs/PASSES.md and docs/DESIGN.md resolves.
    let docs_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs");
    for (doc_name, content, min_links) in [
        ("docs/PASSES.md", passes_md, 2usize),
        ("docs/DESIGN.md", design_md, 6usize),
    ] {
        let links = extract_relative_md_links(content);
        assert!(
            links.len() >= min_links,
            "expected >= {min_links} relative links in {doc_name}, found {}",
            links.len()
        );
        for rel in links {
            let resolved = docs_dir.join(&rel);
            assert!(
                resolved.exists(),
                "broken relative link `{rel}` in {doc_name} (resolved: {})",
                resolved.display()
            );
        }
    }
}

fn extract_backtick_tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(start) = rest.find('`') {
        rest = &rest[start + 1..];
        if let Some(end) = rest.find('`') {
            out.push(rest[..end].to_string());
            rest = &rest[end + 1..];
        } else {
            break;
        }
    }
    out
}

fn sample_option_value(raw: &str) -> String {
    let first = raw.split('|').next().unwrap_or(raw).trim();
    match first {
        "val" | "N" => "1".to_string(),
        "..." => "add".to_string(),
        other => other.to_string(),
    }
}

fn extract_relative_md_links(md: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = md;
    while let Some(idx) = rest.find("](") {
        rest = &rest[idx + 2..];
        if let Some(end) = rest.find(')') {
            let target = rest[..end].trim();
            let path_part = target.split('#').next().unwrap_or("").trim();
            if !path_part.is_empty()
                && !path_part.starts_with("http://")
                && !path_part.starts_with("https://")
                && !path_part.starts_with("mailto:")
            {
                out.push(path_part.to_string());
            }
            rest = &rest[end + 1..];
        } else {
            break;
        }
    }
    out
}

#[test]
fn test_phase3_generated_c_and_rust_compile_and_match_eval() {
    use castforge::codegen::{CodegenTarget, evaluate_module, generate_code};
    use std::process::Command;

    let mlir = r#"
module @masked_attn_exec {
  func.func @forward(
    %q: tensor<2x2xf32>,
    %k: tensor<2x2xf32>,
    %v: tensor<2x2xf32>,
    %mask: tensor<2x2xf32>
  ) -> tensor<2x2xf32> {
    %o = stablehlo.composite %q, %k, %v, %mask
      {name = "castforge.fused_attention", scale = 0.5 : f32, k_transposed = true}
      : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %o : tensor<2x2xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse masked_attn_exec");
    let q = vec![1.0_f32, 0.5, -0.5, 1.5];
    let k = vec![0.5_f32, -1.0, 1.0, 0.5];
    let v = vec![2.0_f32, -1.0, 0.5, 3.0];
    let mask = vec![0.0_f32, -1e9, 0.0, 0.0];
    let expected = evaluate_module(&module, &[q, k, v, mask]).expect("eval masked attn");

    let c_src = generate_code(&module, CodegenTarget::C).expect("emit c");
    let rust_src = generate_code(&module, CodegenTarget::Rust).expect("emit rust");

    if Command::new("cc").arg("--version").output().is_ok() {
        let pid = std::process::id();
        let c_file = std::env::temp_dir().join(format!("cf_p3_{pid}.c"));
        let bin_file = std::env::temp_dir().join(format!("cf_p3_{pid}.out"));
        let full_c = format!(
            "#include <stdio.h>\n{c_src}\n\
             int main(void) {{\n\
               float q[4] = {{1.0f, 0.5f, -0.5f, 1.5f}};\n\
               float k[4] = {{0.5f, -1.0f, 1.0f, 0.5f}};\n\
               float v[4] = {{2.0f, -1.0f, 0.5f, 3.0f}};\n\
               float mask[4] = {{0.0f, -1e9f, 0.0f, 0.0f}};\n\
               float out[4] = {{0}};\n\
               forward(q, k, v, mask, out);\n\
               printf(\"%.6f %.6f %.6f %.6f\\n\", out[0], out[1], out[2], out[3]);\n\
               return 0;\n\
             }}\n"
        );
        std::fs::write(&c_file, full_c).expect("write c harness");
        let comp = Command::new("cc")
            .args([
                "-std=c99",
                "-O2",
                "-Wall",
                "-Werror",
                "-o",
                bin_file.to_str().expect("bin utf8"),
                c_file.to_str().expect("c utf8"),
                "-lm",
            ])
            .output()
            .expect("invoke cc");
        let _ = std::fs::remove_file(&c_file);
        assert!(
            comp.status.success(),
            "cc failed: {}",
            String::from_utf8_lossy(&comp.stderr)
        );
        let run = Command::new(&bin_file).output().expect("run c binary");
        let _ = std::fs::remove_file(&bin_file);
        assert!(run.status.success());
        let parsed: Vec<f32> = String::from_utf8_lossy(&run.stdout)
            .split_whitespace()
            .map(|s| s.parse::<f32>().expect("parse c float"))
            .collect();
        assert_eq!(parsed.len(), 4);
        for (a, b) in parsed.iter().zip(expected[0].iter()) {
            assert!((a - b).abs() < 1e-5, "C vs eval mismatch: {a} vs {b}");
        }
    }

    if Command::new("rustc").arg("--version").output().is_ok() {
        let pid = std::process::id();
        let rs_file = std::env::temp_dir().join(format!("cf_p3_{pid}.rs"));
        let rlib_file = std::env::temp_dir().join(format!("libcf_p3_{pid}.rlib"));
        std::fs::write(&rs_file, &rust_src).expect("write rs source");
        let comp = Command::new("rustc")
            .args([
                "--crate-type",
                "lib",
                "--edition",
                "2024",
                "-D",
                "warnings",
                "-o",
                rlib_file.to_str().expect("rlib utf8"),
                rs_file.to_str().expect("rs utf8"),
            ])
            .output()
            .expect("invoke rustc");
        let _ = std::fs::remove_file(&rs_file);
        let _ = std::fs::remove_file(&rlib_file);
        assert!(
            comp.status.success(),
            "rustc failed: {}",
            String::from_utf8_lossy(&comp.stderr)
        );
    }
}

#[test]
fn test_phase5_parser_strict_verifier_element_limit_and_pass_options() {
    use castforge::ir::{Location, OpName, TensorType};

    // 1. Compact single-line MLIR, `#loc` alias, arg attrs, and string escape idempotency
    let compact_src = concat!(
        "#loc1 = loc(\"foo.py\":7:2)\n",
        "module @compact { func.func @f(%x: tensor<2xf32> {jax.arg_info = \"x\"}) ",
        "-> tensor<2xf32> { ",
        "%y = stablehlo.add %x, %x {note = \"a\\\"b\\\\c\"} : tensor<2xf32> loc(#loc1)\n",
        "func.return %y : tensor<2xf32> } }\n",
    );
    let m = parse_mlir(compact_src).expect("parse compact mlir with aliases & arg attrs");
    let fn_id = m.functions()[0];
    let blk_id = m.regions[m.ops[fn_id].regions[0]].blocks[0];
    let add_op = &m.ops[m.blocks[blk_id].ops[0]];
    assert_eq!(
        add_op.location,
        Location::FileLineCol {
            file: "foo.py".to_string(),
            line: 7,
            col: 2,
        }
    );
    let printed_1 = print_mlir(&m);
    let reparsed = parse_mlir(&printed_1).expect("reparse printed_1");
    let printed_2 = print_mlir(&reparsed);
    assert_eq!(printed_1, printed_2);
    m.verify_strict()
        .expect("strict verification passes on valid module");

    // 2. `verify_strict()` rejects terminator-not-last and unresolved callee
    let mut bad_term = m.clone();
    let fn_id2 = bad_term.functions()[0];
    let blk_id2 = bad_term.regions[bad_term.ops[fn_id2].regions[0]].blocks[0];
    let last_op = bad_term.blocks[blk_id2].ops.pop().expect("ret op");
    bad_term.blocks[blk_id2].ops.insert(0, last_op);
    assert!(bad_term.verify_strict().is_err());

    let mut bad_call = m.clone();
    let fn_id3 = bad_call.functions()[0];
    let blk_id3 = bad_call.regions[bad_call.ops[fn_id3].regions[0]].blocks[0];
    let x_arg = bad_call.blocks[blk_id3].arguments[0];
    let x_ty = bad_call.values[x_arg].ty.clone();
    let mut call_attrs = indexmap::IndexMap::new();
    call_attrs.insert(
        "callee".to_string(),
        castforge::ir::Attribute::SymbolRef("missing_fn".to_string()),
    );
    let call_id = bad_call.add_operation(
        blk_id3,
        castforge::ir::OpDesc {
            operands: smallvec::smallvec![x_arg],
            result_types: vec![(None, x_ty)],
            attributes: call_attrs,
            ..castforge::ir::OpDesc::new(OpName::new("func", "call"))
        },
    );
    // Place call before return so only callee check fails
    let len_ops = bad_call.blocks[blk_id3].ops.len();
    bad_call.blocks[blk_id3].ops.swap(len_ops - 2, len_ops - 1);
    let _ = call_id;
    assert!(bad_call.verify_strict().is_err());

    // 3. Configurable MAX_TENSOR_ELEMENTS (keep >= 100_000 so parallel tests parsing
    //    `tensor<100000xf32>` do not race on the process-global limit)
    struct MaxElementsGuard(i64);
    impl Drop for MaxElementsGuard {
        fn drop(&mut self) {
            TensorType::set_max_tensor_elements(self.0);
        }
    }
    let guard = MaxElementsGuard(TensorType::max_tensor_elements());
    TensorType::set_max_tensor_elements(1_000_000);
    assert!(parse_type("tensor<2000x1000xf32>", 1).is_err());
    drop(guard);
    assert!(parse_type("tensor<2000x1000xf32>", 1).is_ok());

    // 4. Per-pass option validation rejects cross-pass options
    let reg = PassRegistry::with_builtin_passes();
    assert!(PassManager::from_pipeline_str(&reg, "cse(bits=4)").is_err());
    assert!(PassManager::from_pipeline_str(&reg, "quantize(tile_m=16)").is_err());
}

#[test]
fn test_phase8_giant_splat_const_unresolved_resource_eval_guards_and_strict_arity() {
    use castforge::codegen::{CodegenTarget, evaluate_module, generate_code};
    use castforge::ir::{
        Attribute, Block, DType, Dim, OpName, Region, TensorType, Type, Value, ValueDef,
        VerifyError,
    };
    use std::process::Command;

    // 1. Giant splat constant (> 65_536 elements) emits compact codegen and compiles cleanly
    let splat_mlir = concat!(
        "module @giant_splat {\n",
        "  func.func @forward(%x: tensor<1xf32>) -> tensor<1xf32> {\n",
        "    %c = stablehlo.constant dense<0.5> : tensor<100000xf32>\n",
        "    %z = stablehlo.constant dense<0.0> : tensor<f32>\n",
        "    %r = stablehlo.reduce %c, %z {dimensions = [0], reducer = \"stablehlo.add\"} ",
        ": (tensor<100000xf32>, tensor<f32>) -> tensor<1xf32>\n",
        "    %out = stablehlo.add %r, %x : tensor<1xf32>\n",
        "    func.return %out : tensor<1xf32>\n",
        "  }\n",
        "}\n",
    );
    let splat_mod = parse_mlir(splat_mlir).expect("parse giant splat");
    let c_splat = generate_code(&splat_mod, CodegenTarget::C).expect("c splat");
    let rs_splat = generate_code(&splat_mod, CodegenTarget::Rust).expect("rs splat");
    assert!(c_splat.len() < 4096, "C source bloated: {}", c_splat.len());
    assert!(
        rs_splat.len() < 4096,
        "Rust source bloated: {}",
        rs_splat.len()
    );
    assert_eq!(
        c_splat.matches("calloc(").count(),
        1,
        "large splat constant should fold into the single fallback activation arena"
    );
    assert!(c_splat.contains("calloc(10000"));
    assert!(c_splat.contains("free("));
    assert!(rs_splat.contains("vec![0.5_f32; 100000]"));
    let eval_splat = evaluate_module(&splat_mod, &[vec![2.0]]).expect("eval giant splat");
    assert!((eval_splat[0][0] - 50_002.0).abs() < 1e-2);

    let pid = std::process::id();
    if Command::new("cc").arg("--version").output().is_ok() {
        let c_file = std::env::temp_dir().join(format!("cf_p8_splat_{pid}.c"));
        let obj_file = std::env::temp_dir().join(format!("cf_p8_splat_{pid}.o"));
        std::fs::write(&c_file, &c_splat).expect("write c splat");
        let comp = Command::new("cc")
            .args([
                "-std=c99",
                "-O2",
                "-Wall",
                "-Werror",
                "-c",
                "-o",
                obj_file.to_str().expect("obj"),
                c_file.to_str().expect("c"),
            ])
            .output()
            .expect("compile c splat");
        let _ = std::fs::remove_file(&c_file);
        let _ = std::fs::remove_file(&obj_file);
        assert!(
            comp.status.success(),
            "cc failed: {}",
            String::from_utf8_lossy(&comp.stderr)
        );
    }
    if Command::new("rustc").arg("--version").output().is_ok() {
        let rs_file = std::env::temp_dir().join(format!("cf_p8_splat_{pid}.rs"));
        let rlib_file = std::env::temp_dir().join(format!("libcf_p8_splat_{pid}.rlib"));
        std::fs::write(&rs_file, &rs_splat).expect("write rs splat");
        let comp = Command::new("rustc")
            .args([
                "--crate-type",
                "lib",
                "--edition",
                "2024",
                "-D",
                "warnings",
                "-o",
                rlib_file.to_str().expect("rlib"),
                rs_file.to_str().expect("rs"),
            ])
            .output()
            .expect("compile rs splat");
        let _ = std::fs::remove_file(&rs_file);
        let _ = std::fs::remove_file(&rlib_file);
        assert!(
            comp.status.success(),
            "rustc failed: {}",
            String::from_utf8_lossy(&comp.stderr)
        );
    }

    // 2. Unresolved dense_resource fails explicitly in C, Rust, and evaluator
    let missing_res_mlir = concat!(
        "module @missing_weight {\n",
        "  func.func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
        "    %w = stablehlo.constant dense_resource<missing_w> : tensor<4xf32>\n",
        "    %y = stablehlo.add %x, %w : tensor<4xf32>\n",
        "    func.return %y : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let missing_mod = parse_mlir(missing_res_mlir).expect("parse missing_weight");
    assert!(generate_code(&missing_mod, CodegenTarget::C).is_err());
    assert!(generate_code(&missing_mod, CodegenTarget::Rust).is_err());
    assert!(evaluate_module(&missing_mod, &[vec![1.0; 4]]).is_err());

    // 3. Evaluator recursive call depth limit
    let rec_mlir = concat!(
        "module @recurse {\n",
        "  func.func @f(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    %y = func.call @f(%x) : (tensor<2xf32>) -> tensor<2xf32>\n",
        "    func.return %y : tensor<2xf32>\n",
        "  }\n",
        "}\n",
    );
    let rec_mod = parse_mlir(rec_mlir).expect("parse recurse");
    let rec_err = evaluate_module(&rec_mod, &[vec![1.0, 2.0]]).expect_err("recursion fails");
    assert!(rec_err.to_string().contains("maximum call depth"));

    // 4. Evaluator while-loop iteration limit rejects non-terminating loop
    let base_while_mlir = concat!(
        "module @inf_while {\n",
        "  func.func @f(%x: tensor<1xf32>) -> tensor<1xf32> {\n",
        "    func.return %x : tensor<1xf32>\n",
        "  }\n",
        "}\n",
    );
    let mut while_mod = parse_mlir(base_while_mlir).expect("parse base while");
    let fn_id = while_mod.functions()[0];
    let fn_blk = while_mod.regions[while_mod.ops[fn_id].regions[0]].blocks[0];
    let x_arg = while_mod.blocks[fn_blk].arguments[0];
    let ty_1 = while_mod.values[x_arg].ty.clone();
    let ty_cond = Type::Tensor(TensorType::new(vec![Dim::Static(1)], DType::I1));

    let base_reg = while_mod.ops[fn_id].regions[0];
    let cond_reg = while_mod.regions.insert(Region {
        id: base_reg,
        blocks: Vec::new(),
    });
    let cond_blk = while_mod.blocks.insert(Block {
        id: fn_blk,
        label: None,
        arguments: Vec::new(),
        ops: Vec::new(),
    });
    while_mod.blocks[cond_blk].id = cond_blk;
    while_mod.regions[cond_reg].id = cond_reg;
    while_mod.regions[cond_reg].blocks.push(cond_blk);
    let c_arg = while_mod.values.insert(Value {
        id: x_arg,
        ty: ty_1.clone(),
        def: ValueDef::BlockArgument {
            block: cond_blk,
            index: 0,
        },
        ssa_name: None,
    });
    while_mod.values[c_arg].id = c_arg;
    while_mod.blocks[cond_blk].arguments.push(c_arg);
    let mut true_attrs = indexmap::IndexMap::new();
    true_attrs.insert(
        "value".to_string(),
        Attribute::DenseElements {
            ty: TensorType::new(vec![Dim::Static(1)], DType::F32),
            raw_literal: std::sync::Arc::from("1.0"),
        },
    );
    let c_true = while_mod.add_operation(
        cond_blk,
        castforge::ir::OpDesc {
            result_types: vec![(None, ty_cond)],
            attributes: true_attrs,
            ..castforge::ir::OpDesc::new(OpName::new("stablehlo", "constant"))
        },
    );
    let true_val = while_mod.ops[c_true].results[0];
    while_mod.add_operation(
        cond_blk,
        castforge::ir::OpDesc {
            operands: smallvec::smallvec![true_val],
            ..castforge::ir::OpDesc::new(OpName::new("stablehlo", "return"))
        },
    );

    let body_reg = while_mod.regions.insert(Region {
        id: base_reg,
        blocks: Vec::new(),
    });
    let body_blk = while_mod.blocks.insert(Block {
        id: fn_blk,
        label: None,
        arguments: Vec::new(),
        ops: Vec::new(),
    });
    while_mod.blocks[body_blk].id = body_blk;
    while_mod.regions[body_reg].id = body_reg;
    while_mod.regions[body_reg].blocks.push(body_blk);
    let b_arg = while_mod.values.insert(Value {
        id: x_arg,
        ty: ty_1.clone(),
        def: ValueDef::BlockArgument {
            block: body_blk,
            index: 0,
        },
        ssa_name: None,
    });
    while_mod.values[b_arg].id = b_arg;
    while_mod.blocks[body_blk].arguments.push(b_arg);
    while_mod.add_operation(
        body_blk,
        castforge::ir::OpDesc {
            operands: smallvec::smallvec![b_arg],
            ..castforge::ir::OpDesc::new(OpName::new("stablehlo", "return"))
        },
    );

    let w_op = while_mod.add_operation(
        fn_blk,
        castforge::ir::OpDesc {
            operands: smallvec::smallvec![x_arg],
            result_types: vec![(None, ty_1)],
            regions: vec![cond_reg, body_reg],
            ..castforge::ir::OpDesc::new(OpName::new("stablehlo", "while"))
        },
    );
    let w_res = while_mod.ops[w_op].results[0];
    while_mod.blocks[fn_blk].ops.swap(0, 1);
    let ret_op = while_mod.blocks[fn_blk].ops[1];
    while_mod.ops[ret_op].operands = smallvec::smallvec![w_res];
    let while_err = evaluate_module(&while_mod, &[vec![1.0]]).expect_err("infinite while fails");
    assert!(while_err.to_string().contains("maximum iteration limit"));

    // 5. verify_strict checks CallArityMismatch and OpArityMismatch
    let mut arity_mod = rec_mod;
    let a_fn = arity_mod.functions()[0];
    let a_blk = arity_mod.regions[arity_mod.ops[a_fn].regions[0]].blocks[0];
    let a_call = arity_mod.blocks[a_blk].ops[0];
    let a_x = arity_mod.blocks[a_blk].arguments[0];
    arity_mod.push_operand(a_call, a_x);
    assert!(matches!(
        arity_mod.verify_strict(),
        Err(VerifyError::CallArityMismatch {
            expected: 1,
            got: 2,
            ..
        })
    ));

    let op_arity_mlir = concat!(
        "module @bad_op_arity {\n",
        "  func.func @f(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    %y = stablehlo.add %x, %x : tensor<2xf32>\n",
        "    func.return %y : tensor<2xf32>\n",
        "  }\n",
        "}\n",
    );
    let mut bad_op_mod = parse_mlir(op_arity_mlir).expect("parse op arity");
    let o_fn = bad_op_mod.functions()[0];
    let o_blk = bad_op_mod.regions[bad_op_mod.ops[o_fn].regions[0]].blocks[0];
    let add_op = bad_op_mod.blocks[o_blk].ops[0];
    let mut add_ops = bad_op_mod.ops[add_op].operands.clone();
    add_ops.pop();
    bad_op_mod.set_operands(add_op, add_ops);
    assert!(matches!(
        bad_op_mod.verify_strict(),
        Err(VerifyError::OpArityMismatch {
            expected: 2,
            got: 1,
            ..
        })
    ));
}

#[test]
fn test_phase9_parent_block_erase_op_cfg_dominance_and_no_implicit_broadcast() {
    use castforge::ir::VerifyError;

    // 1. Entry block value dominates later sibling blocks; sibling-to-sibling does not dominate
    let dom_ok_mlir = concat!(
        "module @dom_ok {\n",
        "  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    %e = stablehlo.tanh %x : tensor<2xf32>\n",
        "    \"cf.br\"(%e) : (tensor<2xf32>) -> ()\n",
        "  ^bb1(%a: tensor<2xf32>):\n",
        "    \"cf.br\"(%a) : (tensor<2xf32>) -> ()\n",
        "  ^bb2(%b: tensor<2xf32>):\n",
        "    %out = stablehlo.add %e, %b : tensor<2xf32>\n",
        "    func.return %out : tensor<2xf32>\n",
        "  }\n",
        "}\n",
    );
    let m_ok = parse_mlir(dom_ok_mlir).expect("parse dom_ok");
    assert!(m_ok.verify_strict().is_ok());

    let bad_dom_mlir = concat!(
        "module @bad_dom {\n",
        "  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        "    \"cf.br\"(%x) : (tensor<2xf32>) -> ()\n",
        "  ^bb1(%a: tensor<2xf32>):\n",
        "    %sib = stablehlo.tanh %a : tensor<2xf32>\n",
        "    \"cf.br\"(%sib) : (tensor<2xf32>) -> ()\n",
        "  ^bb2(%b: tensor<2xf32>):\n",
        "    %out = stablehlo.add %sib, %b : tensor<2xf32>\n",
        "    func.return %out : tensor<2xf32>\n",
        "  }\n",
        "}\n",
    );
    let m_bad_dom = parse_mlir(bad_dom_mlir).expect("parse bad_dom");
    assert!(matches!(
        m_bad_dom.verify_strict(),
        Err(VerifyError::NonDominatingUse { .. })
    ));

    // 2. StableHLO strict verification forbids implicit broadcast on binary elementwise ops
    let implicit_bcast_mlir = concat!(
        "module @imp_bcast {\n",
        "  func.func @main(%a: tensor<2x4xf32>, %b: tensor<4xf32>) -> tensor<2x4xf32> {\n",
        "    %y = stablehlo.add %a, %b : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>\n",
        "    func.return %y : tensor<2x4xf32>\n",
        "  }\n",
        "}\n",
    );
    let m_bcast = parse_mlir(implicit_bcast_mlir).expect("parse imp_bcast");
    assert!(matches!(
        m_bcast.verify_strict(),
        Err(VerifyError::ImplicitBroadcast { .. })
    ));

    // 3. `parent_block`, `erase_op`, and wrong-block `remove_op` leave zero dangling ops
    let mut m_rm = m_ok;
    let fn_id = m_rm.functions()[0];
    let fn_reg = m_rm.ops[fn_id].regions[0];
    let bb0 = m_rm.regions[fn_reg].blocks[0];
    let bb1 = m_rm.regions[fn_reg].blocks[1];
    let e_op = m_rm.blocks[bb0].ops[0];
    assert_eq!(m_rm.parent_block(e_op), Some(bb0));
    // Intentionally pass wrong block `bb1` for `e_op` which lives in `bb0`
    m_rm.remove_op(bb1, e_op);
    assert!(!m_rm.blocks[bb0].ops.contains(&e_op));
    assert!(m_rm.parent_block(e_op).is_none());
    assert_eq!(m_rm.audit_orphans(), (0, 0));

    let bb2 = m_rm.regions[fn_reg].blocks[2];
    let add_op = m_rm.blocks[bb2].ops[0];
    assert!(m_rm.erase_op(add_op));
    assert!(!m_rm.erase_op(add_op));
    assert!(!m_rm.blocks[bb2].ops.contains(&add_op));
    assert_eq!(m_rm.audit_orphans(), (0, 0));
}

#[test]
fn test_unknown_composite_rejected_and_o3_verify_strict() {
    use castforge::codegen::{emit_c_module, emit_rust_module, emit_wgsl_module, evaluate_module};

    let bad_comp = r#"
module @bad_comp {
  func.func @f(%x: tensor<4xf32>) -> tensor<4xf32> {
    %y = stablehlo.composite %x {name = "castforge.nonexistent"}
      : (tensor<4xf32>) -> tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
    let m_bad = parse_mlir(bad_comp).expect("parse bad composite");
    assert!(evaluate_module(&m_bad, &[vec![1.0, 2.0, 3.0, 4.0]]).is_err());
    assert!(emit_c_module(&m_bad).is_err());
    assert!(emit_rust_module(&m_bad).is_err());
    assert!(emit_wgsl_module(&m_bad).is_err());

    let reg = PassRegistry::with_builtin_passes();
    for src in [
        include_str!("../examples/llama_block.mlir"),
        include_str!("../examples/transformer_rmsnorm.mlir"),
    ] {
        let mut m = parse_mlir(src).expect("parse example");
        let mut pm = PassManager::from_pipeline_str(&reg, "O3").expect("O3");
        pm.run(&mut m).expect("run O3 with verify_strict");
        m.verify_strict().expect("verify_strict after O3");
    }
}

#[test]
fn test_html_debugger_graph_grouping_ui_and_xss_invariants() {
    use castforge::codegen::build_memory_plan;
    use castforge::ir::viz::{
        GraphJson, TimelineFrame, build_graph_json, render_json, render_timeline_html,
    };
    use std::collections::{BTreeSet, HashMap};

    // 1. Multi-function module records function_name per node and emits zero cross-function edges
    let multi_src = include_str!("../examples/call_and_sccp.mlir");
    let multi_mod = parse_mlir(multi_src).expect("parse call_and_sccp");
    let graph = build_graph_json(&multi_mod);
    let fn_names: BTreeSet<&str> = graph
        .nodes
        .iter()
        .map(|n| n.function_name.as_str())
        .collect();
    assert_eq!(
        fn_names,
        BTreeSet::from(["dead_helper", "main", "scale_and_bias"])
    );
    let node_fn: HashMap<&str, &str> = graph
        .nodes
        .iter()
        .map(|n| (n.id.as_str(), n.function_name.as_str()))
        .collect();
    for edge in &graph.edges {
        assert_eq!(
            node_fn.get(edge.from.as_str()),
            node_fn.get(edge.to.as_str()),
            "edge {edge:?} crossed function boundary"
        );
    }

    // `render_json` preserves all existing fields plus `function_name`
    let json_txt = render_json(&multi_mod);
    for key in [
        "\"id\"",
        "\"label\"",
        "\"op_name\"",
        "\"category\"",
        "\"result_type\"",
        "\"attributes\"",
        "\"function_name\"",
    ] {
        assert!(json_txt.contains(key), "render_json missing {key}");
    }

    // 2. Multi-step timeline with XSS payload in diff & pass name keeps single </script> tag
    let xss_before = r#"
module @xss_diff {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    %y = stablehlo.add %x, %x {note = "</script><img src=x>"} : tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
}
"#;
    let xss_after = r#"
module @xss_diff {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    %y = stablehlo.multiply %x, %x {note = "</script><svg onload=alert(1)>"} : tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
}
"#;
    let m0 = parse_mlir(xss_before).expect("parse xss_before");
    let m1 = parse_mlir(xss_after).expect("parse xss_after");
    let frames = vec![
        TimelineFrame {
            step_index: 0,
            pass_name: "Initial IR".to_string(),
            preset: None,
            changed: false,
            ops_removed: 0,
            ops_modified: 0,
            ops_created: 0,
            mlir_text: print_mlir(&m0),
            graph: build_graph_json(&m0),
            memory_plan: build_memory_plan(&m0),
        },
        TimelineFrame {
            step_index: 1,
            pass_name: "</script><b>rewrite</b>".to_string(),
            preset: None,
            changed: true,
            ops_removed: 1,
            ops_modified: 0,
            ops_created: 1,
            mlir_text: print_mlir(&m1),
            graph: build_graph_json(&m1),
            memory_plan: build_memory_plan(&m1),
        },
        TimelineFrame {
            step_index: 2,
            pass_name: "empty-step".to_string(),
            preset: None,
            changed: true,
            ops_removed: 2,
            ops_modified: 0,
            ops_created: 0,
            mlir_text: "module @empty {}".to_string(),
            graph: GraphJson {
                module_name: Some("empty".to_string()),
                nodes: Vec::new(),
                edges: Vec::new(),
            },
            memory_plan: Default::default(),
        },
    ];

    let html = render_timeline_html(&frames);
    let html_repeat = render_timeline_html(&frames);
    assert_eq!(
        html, html_repeat,
        "render_timeline_html must be deterministic"
    );
    assert_eq!(html.matches("</script>").count(), 1);

    // 3. Key HTML, CSS, and JS invariants
    for needle in [
        "legend-swatch",
        "cat-arg",
        "cat-constant",
        "cat-shape",
        "cat-quant",
        "cat-composite",
        "cat-return",
        "cat-compute",
        "fn-section",
        "empty-state",
        "diffToggleBtn",
        "mlir_diff",
        "resetInspector()",
        "height: var(--inspector-height, clamp(180px, 28vh, 260px))",
        "@media (max-width: 1024px)",
        "<nav ",
        "<main ",
        "<section class=\"canvas-pane\"",
        "<section class=\"code-pane\"",
        "<div class=\"pane-header arena-header\" id=\"arenaHeader\">",
        "<div class=\"pane-header\">",
        "<h2 id=\"mlirHeaderTitle\" class=\"pane-header-title\">MLIR IR Snapshot</h2>",
        "id=\"sidebarList\"",
        "id=\"canvasContent\"",
        "document.createElement('button')",
        "document.createElement('h3')",
        "legend.setAttribute('role', 'group')",
        "section.setAttribute('aria-labelledby', headingId)",
        "diffBtn.textContent = 'Show Diff'",
        "diffBtn.setAttribute('aria-pressed', 'false')",
        "btn.type = 'button'",
        "card.type = 'button'",
        "hadSidebarFocus && activeBtn",
        "role=\"status\" aria-live=\"polite\" aria-atomic=\"true\"",
        "id=\"inspector\" aria-live=\"polite\"",
        "--border-interactive: #64748b",
        "overflow-wrap: anywhere",
        concat!(
            "<pre id=\"mlirCode\" tabindex=\"0\" ",
            "role=\"region\" aria-labelledby=\"mlirHeaderTitle\"></pre>"
        ),
        "active.id === 'mlirCode'",
        "aria-pressed",
        ".node-cat {",
        "CATEGORY_LABELS",
        "formatCategoryLabel",
        "<span class=\"node-cat\">${esc(formatCategoryLabel(n.category))}</span>",
        "function isFocusableElement(el)",
        "function withFocusHandoff(target, mutate, fallbacks)",
        "document.activeElement === prevBtn",
        "document.activeElement === nextBtn",
        "prevBtn.disabled",
        "nextBtn.disabled",
        "'#sidebarList .step-item.active'",
        "[nextC, '#diffToggleBtn', '#mlirCode']",
        "[prevC, '#diffToggleBtn', '#mlirCode']",
        "[nextFold, '#mlirCode']",
        "['#graphSearchInput', '#changedOnlyBtn']",
        "if (incoming.length > 0)",
        "diffSummaryBar",
        "Prev Change",
        "Next Change",
        "No MLIR changes in this pass step.",
        "BASELINE",
        "changedOnlyBtn",
        "Changed only",
        "single-frame",
        "graphSearchInput",
        "graphMatchCount",
        "legend-chip",
        "is-producer",
        "is-consumer",
        "inspector-notice",
    ] {
        assert!(html.contains(needle), "rendered HTML missing `{needle}`");
    }
    assert!(
        html.contains("diffBtn.setAttribute('aria-pressed', 'true')")
            && !html.contains("Show Snapshot"),
        "diff toggle button must keep constant 'Show Diff' label and toggle aria-pressed"
    );
    assert!(
        html.contains(r"const fnDeclRe = /\bfunc\.func\s+(?:private\s+|public\s+|nested\s+)?@"),
        "highlightMlirForNode must support func.func visibility qualifiers"
    );
    assert!(
        html.contains("btn.dataset.cat = cls;")
            && html.contains("#legendHost .legend-chip[data-cat="),
        "legend chip clicks must restore keyboard focus after re-render"
    );
    assert!(
        !html.contains("Diff (Step 0)"),
        "diff toggle button must keep a stable label on Step 0"
    );
    let css_rule = |selector: &str| -> &str {
        let start = html
            .find(selector)
            .unwrap_or_else(|| panic!("rendered HTML missing CSS rule `{selector}`"));
        let rest = &html[start..];
        let end = rest
            .find('}')
            .unwrap_or_else(|| panic!("unterminated CSS rule `{selector}`"));
        &rest[..=end]
    };
    assert!(
        css_rule(".graph-search-row {").contains("border: 1px solid var(--border-interactive);"),
        ".graph-search-row must use var(--border-interactive) for WCAG 2.2 SC 1.4.11 contrast"
    );
    assert!(
        css_rule(".legend-chip {").contains("border: 1px solid var(--border-interactive);"),
        ".legend-chip must use var(--border-interactive) for WCAG 2.2 SC 1.4.11 contrast"
    );
    assert!(
        css_rule(".diff-fold-btn {").contains("border: 1px dashed var(--border-interactive);"),
        ".diff-fold-btn must use var(--border-interactive) for WCAG 2.2 SC 1.4.11 contrast"
    );
    let dimmed_rule = css_rule(".legend-chip.dimmed {");
    assert!(
        !dimmed_rule.contains("opacity: 0.45")
            && dimmed_rule.contains("background: transparent;")
            && dimmed_rule.contains("border-style: dashed;")
            && dimmed_rule.contains("color: var(--muted);"),
        ".legend-chip.dimmed must avoid opacity dimming and preserve high-contrast text/border"
    );
    assert!(
        css_rule(".legend-chip.dimmed:hover {").contains("color: var(--text);"),
        ".legend-chip.dimmed:hover must restore var(--text) color on hover"
    );
    assert!(
        !html.contains("top: -10px"),
        ".rel-tag must render in normal flow instead of clipping above .node-card"
    );
    assert!(
        html.contains("const tagHost = el.querySelector('.node-head') || el;")
            && html.contains("tagHost.appendChild(tag);"),
        "selectNode must append .rel-tag badges inside .node-head"
    );

    // 4. Zero-frame timeline stays valid and safe
    let empty_html = render_timeline_html(&[]);
    assert_eq!(empty_html.matches("</script>").count(), 1);
    assert!(empty_html.contains("FRAMES.length > 0"));
    assert!(empty_html.contains("No timeline frames."));

    // 5. Identical consecutive frames are deduplicated and adversarial payloads parse safely
    let adversarial_pass = format!("</script><!--\u{2028}\u{2029}{}", "\\".repeat(32));
    let adversarial_mlir = format!(
        "module @adv {{ // </script><!--\u{2028}\u{2029}{} }}",
        "\\".repeat(32)
    );
    let dedup_frames = vec![
        TimelineFrame {
            step_index: 0,
            pass_name: "Initial IR".to_string(),
            preset: None,
            changed: false,
            ops_removed: 0,
            ops_modified: 0,
            ops_created: 0,
            mlir_text: print_mlir(&m0),
            graph: build_graph_json(&m0),
            memory_plan: build_memory_plan(&m0),
        },
        TimelineFrame {
            step_index: 1,
            pass_name: "noop-pass".to_string(),
            preset: None,
            changed: false,
            ops_removed: 0,
            ops_modified: 0,
            ops_created: 0,
            mlir_text: print_mlir(&m0),
            graph: build_graph_json(&m0),
            memory_plan: build_memory_plan(&m0),
        },
        TimelineFrame {
            step_index: 2,
            pass_name: adversarial_pass.clone(),
            preset: None,
            changed: true,
            ops_removed: 1,
            ops_modified: 0,
            ops_created: 1,
            mlir_text: adversarial_mlir.clone(),
            graph: build_graph_json(&m1),
            memory_plan: build_memory_plan(&m1),
        },
        TimelineFrame {
            step_index: 3,
            pass_name: "noop-after-change".to_string(),
            preset: None,
            changed: false,
            ops_removed: 0,
            ops_modified: 0,
            ops_created: 0,
            mlir_text: adversarial_mlir.clone(),
            graph: build_graph_json(&m1),
            memory_plan: build_memory_plan(&m1),
        },
    ];
    let dedup_html = render_timeline_html(&dedup_frames);
    assert_eq!(dedup_html.matches("</script>").count(), 1);

    let marker = "const TIMELINE_DATA = ";
    let start = dedup_html
        .find(marker)
        .expect("missing TIMELINE_DATA literal")
        + marker.len();
    let tail = &dedup_html[start..];
    let end = tail.find(";\n").expect("missing TIMELINE_DATA terminator");
    let embedded_json = &tail[..end];
    assert!(!embedded_json.contains("</script>"));
    assert!(!embedded_json.contains("<!--"));
    assert!(!embedded_json.contains('\u{2028}'));
    assert!(!embedded_json.contains('\u{2029}'));

    let parsed: serde_json::Value =
        serde_json::from_str(embedded_json).expect("embedded TIMELINE_DATA must be valid JSON");
    let snaps = parsed["snapshots"]
        .as_array()
        .expect("snapshots must be an array");
    let frms = parsed["frames"]
        .as_array()
        .expect("frames must be an array");
    assert_eq!(
        snaps.len(),
        2,
        "4 frames with 2 unique IRs must deduplicate to 2 snapshots"
    );
    assert_eq!(frms.len(), 4);
    assert_eq!(frms[0]["snapshot_index"], 0);
    assert_eq!(frms[1]["snapshot_index"], 0);
    assert!(frms[1]["mlir_diff"].is_null());
    assert_eq!(frms[2]["snapshot_index"], 1);
    assert!(frms[2]["mlir_diff"].is_string());
    assert_eq!(frms[3]["snapshot_index"], 1);
    assert!(frms[3]["mlir_diff"].is_null());
    assert_eq!(frms[2]["pass_name"], adversarial_pass);
    assert_eq!(snaps[1]["mlir_text"], adversarial_mlir);
}

#[test]
fn test_strict_pass_option_parsing_and_dim_bindings() {
    let reg = PassRegistry::with_builtin_passes();

    // Invalid numeric values in family, leaf, and lowering passes
    for (spec, expected_pass, expected_key) in [
        ("quantize(bits=four)", "quantize", "bits"),
        (
            "quantize(salient_ratio=not_a_float)",
            "quantize",
            "salient_ratio",
        ),
        ("quantize-weights(bits=999)", "quantize-weights", "bits"),
        ("tile-loops(tile_m=abc)", "tile-loops", "tile_m"),
        (
            "schedule-loops(mma_tile=16xabcx16)",
            "schedule-loops",
            "mma_tile",
        ),
        (
            "lower-tensor-cores(mma_tile=16x16)",
            "lower-tensor-cores",
            "mma_tile",
        ),
        ("specialize-shapes(batch=abc)", "specialize-shapes", "batch"),
        (
            "specialize-shapes(dim.B=four)",
            "specialize-shapes",
            "dim.B",
        ),
        ("O3(default=abc)", "O3", "default"),
        ("O3(dim.B=four)", "O3", "dim.B"),
    ] {
        let err = PassManager::from_pipeline_str(&reg, spec)
            .err()
            .unwrap_or_else(|| panic!("expected error for `{spec}`"))
            .to_string();
        assert!(
            err.contains(expected_pass) && err.contains(expected_key),
            "unexpected error for `{spec}`: {err}"
        );
    }

    // Invalid boolean values must not fall back to defaults
    for (spec, expected_pass, expected_key) in [
        ("quantize(awq_salient=flase)", "quantize", "awq_salient"),
        ("dce(symbols=maybe)", "dce", "symbols"),
        ("cse(gvn=nope)", "cse", "gvn"),
        (
            "canonicalize(min_memory=flase)",
            "canonicalize",
            "min_memory",
        ),
        ("sanitize-numerics(all=invalid)", "sanitize-numerics", "all"),
        ("permute-loops(collapse=tru)", "permute-loops", "collapse"),
    ] {
        let err = PassManager::from_pipeline_str(&reg, spec)
            .err()
            .unwrap_or_else(|| panic!("expected bool error for `{spec}`"))
            .to_string();
        assert!(
            err.contains(expected_pass) && err.contains(expected_key),
            "unexpected bool error for `{spec}`: {err}"
        );
    }

    // Invalid enum value for lower-mixed-precision
    let bad_mp = PassManager::from_pipeline_str(&reg, "lower-mixed-precision(dtype=fp8)")
        .err()
        .expect("invalid mixed precision dtype")
        .to_string();
    assert!(bad_mp.contains("lower-mixed-precision") && bad_mp.contains("dtype"));

    // Arbitrary integer keys on O3 and specialize-shapes must fail without dim. prefix
    for spec in [
        "O3(bits=8)",
        "O3(B=4)",
        "specialize-shapes(bits=8)",
        "O3(dim.=4)",
    ] {
        let err = PassManager::from_pipeline_str(&reg, spec)
            .err()
            .unwrap_or_else(|| panic!("expected unrecognized option for `{spec}`"))
            .to_string();
        assert!(
            err.contains("unrecognized option"),
            "unexpected error for `{spec}`: {err}"
        );
    }

    // Valid booleans (true/false/1/0/yes/no, case-insensitive) and dim.<name>=<int> succeed
    for spec in [
        "quantize(bits=4,awq_salient=YES,mxfp8=NO)",
        "dce(symbols=0)",
        "cse(gvn=false,licm=true,hoist=1)",
        "O3(default=2,dim.B=4,dim.T=16)",
        "specialize-shapes(default=1,dim.B=8)",
        "lower-mixed-precision(dtype=BF16)",
        "schedule-loops(tile=16x16x16)",
        "schedule-loops(tile=32)",
    ] {
        PassManager::from_pipeline_str(&reg, spec)
            .unwrap_or_else(|e| panic!("expected `{spec}` to succeed, got: {e}"));
    }

    // Co-supplied aliases report a conflict error instead of unrecognized option
    let alias_err = PassManager::from_pipeline_str(&reg, "cse(hoist_constants=true,hoist=true)")
        .err()
        .expect("co-supplied aliases must fail");
    let alias_msg = format!("{alias_err:#}");
    assert!(
        alias_msg.contains("conflicting option aliases"),
        "expected alias conflict message, got: {alias_msg}"
    );

    // Non-positive symbolic dim bindings must fail
    let dim_err = PassManager::from_pipeline_str(&reg, "specialize-shapes(dim.B=0)")
        .err()
        .expect("dim.B=0 must fail");
    assert!(
        format!("{dim_err:#}").contains("must be positive"),
        "expected positive dim error, got: {dim_err:#}"
    );
}

#[test]
fn test_c99_codegen_and_verify_strict_reject_oob_shapes_and_attrs() {
    use castforge::codegen::{TargetConfig, emit_c_module, emit_c_module_with_config};

    let ir_bad_cases: &[(&str, &str)] = &[
        (
            "im2col_oob",
            r#"
module @im2col_oob {
  func.func @forward(%x: tensor<1x1x1x1xf32>) -> tensor<1xf32> {
    %y = castforge.im2col %x {oh = 16, ow = 1, kh = 1, kw = 1}
      : (tensor<1x1x1x1xf32>) -> tensor<1xf32>
    func.return %y : tensor<1xf32>
  }
}
"#,
        ),
        (
            "im2col_overflow",
            r#"
module @im2col_overflow {
  func.func @forward(%x: tensor<1x1x1x1xf32>) -> tensor<1xf32> {
    %y = stablehlo.composite %x
      {name = "castforge.im2col", oh = 4294967296, ow = 4294967296, kh = 2, kw = 2}
      : (tensor<1x1x1x1xf32>) -> tensor<1xf32>
    func.return %y : tensor<1xf32>
  }
}
"#,
        ),
        (
            "im2col_neg_pad",
            r#"
module @im2col_neg_pad {
  func.func @forward(%x: tensor<1x1x1x1xf32>) -> tensor<1xf32> {
    %y = castforge.im2col %x {oh = 1, ow = 1, kh = 1, kw = 1, pad_h = -1}
      : (tensor<1x1x1x1xf32>) -> tensor<1xf32>
    func.return %y : tensor<1xf32>
  }
}
"#,
        ),
        (
            "concat_oob",
            r#"
module @concat_oob {
  func.func @forward(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<1xf32> {
    %y = stablehlo.concatenate %a, %b {dimension = 0}
      : (tensor<4xf32>, tensor<4xf32>) -> tensor<1xf32>
    func.return %y : tensor<1xf32>
  }
}
"#,
        ),
        (
            "concat_bad_dim",
            r#"
module @concat_bad_dim {
  func.func @forward(%a: tensor<2xf32>, %b: tensor<2xf32>) -> tensor<4xf32> {
    %y = stablehlo.concatenate %a, %b {dimension = 3}
      : (tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#,
        ),
        (
            "slice_2d_oob",
            r#"
module @slice_2d_oob {
  func.func @forward(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %y = stablehlo.slice %x
      {start_indices = [1, 1], limit_indices = [3, 3], strides = [1, 1]}
      : (tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %y : tensor<2x2xf32>
  }
}
"#,
        ),
        (
            "slice_zero_stride",
            r#"
module @slice_zero_stride {
  func.func @forward(%x: tensor<4x4xf32>) -> tensor<2x2xf32> {
    %y = stablehlo.slice %x
      {start_indices = [0, 0], limit_indices = [2, 2], strides = [0, 1]}
      : (tensor<4x4xf32>) -> tensor<2x2xf32>
    func.return %y : tensor<2x2xf32>
  }
}
"#,
        ),
        (
            "transpose_dim_mismatch",
            r#"
module @transpose_dim_mismatch {
  func.func @forward(%x: tensor<2x4xf32>) -> tensor<2x2xf32> {
    %y = stablehlo.transpose %x, dims = [1, 0]
      : (tensor<2x4xf32>) -> tensor<2x2xf32>
    func.return %y : tensor<2x2xf32>
  }
}
"#,
        ),
        (
            "transpose_dup_perm",
            r#"
module @transpose_dup_perm {
  func.func @forward(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %y = stablehlo.transpose %x, dims = [0, 0]
      : (tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %y : tensor<2x2xf32>
  }
}
"#,
        ),
        (
            "dot_general_out_oob",
            r#"
module @dot_general_out_oob {
  func.func @forward(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<1x1xf32> {
    %y = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<1x1xf32>
    func.return %y : tensor<1x1xf32>
  }
}
"#,
        ),
        (
            "dot_general_k_mismatch",
            r#"
module @dot_general_k_mismatch {
  func.func @forward(%a: tensor<2x3xf32>, %b: tensor<5x4xf32>) -> tensor<2x4xf32> {
    %y = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<2x3xf32>, tensor<5x4xf32>) -> tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#,
        ),
        (
            "scatter_res_mismatch",
            r#"
module @scatter_res_mismatch {
  func.func @forward(
    %tbl: tensor<3x4xf32>,
    %idx: tensor<2xf32>,
    %upd: tensor<2x4xf32>
  ) -> tensor<1x4xf32> {
    %y = "stablehlo.scatter"(%tbl, %idx, %upd)
      : (tensor<3x4xf32>, tensor<2xf32>, tensor<2x4xf32>) -> tensor<1x4xf32>
    func.return %y : tensor<1x4xf32>
  }
}
"#,
        ),
        (
            "dequant_len_mismatch",
            r#"
module @dequant_len_mismatch {
  func.func @forward(%x: tensor<2xf32>) -> tensor<8xf32> {
    %y = stablehlo.uniform_dequantize %x : (tensor<2xf32>) -> tensor<8xf32>
    func.return %y : tensor<8xf32>
  }
}
"#,
        ),
    ];

    let cfg = TargetConfig::default();
    for &(label, src) in ir_bad_cases {
        let m = parse_mlir(src).unwrap_or_else(|e| panic!("failed to parse {label}: {e}"));
        assert!(
            m.verify_strict().is_err(),
            "verify_strict should reject {label}"
        );
        assert!(
            emit_c_module(&m).is_err(),
            "emit_c_module should reject {label}"
        );
        assert!(
            emit_c_module_with_config(&m, &cfg).is_err(),
            "emit_c_module_with_config should reject {label}"
        );
    }

    // Layout-specific checks: NCHW conv & gather/scatter are valid at IR level,
    // while C99 codegen rejects incompatible layouts / extents / i32-overflowing attrs.
    let nchw_conv = r#"
module @nchw_conv {
  func.func @forward(
    %x: tensor<1x3x8x8xf32>,
    %w: tensor<4x3x3x3xf32>
  ) -> tensor<1x4x6x6xf32> {
    %y = stablehlo.convolution %x, %w
      {window_strides = [1, 1], padding = [0, 0, 0, 0]}
      : (tensor<1x3x8x8xf32>, tensor<4x3x3x3xf32>) -> tensor<1x4x6x6xf32>
    func.return %y : tensor<1x4x6x6xf32>
  }
}
"#;
    let m_nchw = parse_mlir(nchw_conv).expect("parse nchw conv");
    assert!(
        m_nchw.verify_strict().is_ok(),
        "verify_strict must allow layout-agnostic NCHW convolution"
    );
    assert!(
        emit_c_module(&m_nchw).is_err(),
        "C99 NHWC emitter must reject NCHW convolution"
    );

    let c99_bad_cases: &[(&str, &str)] = &[
        (
            "gather_res_oob",
            r#"
module @gather_res_oob {
  func.func @forward(%tbl: tensor<3x4xf32>, %idx: tensor<2xf32>) -> tensor<1xf32> {
    %y = "stablehlo.gather"(%tbl, %idx) {slice_sizes = array<i64: 1, 4>}
      : (tensor<3x4xf32>, tensor<2xf32>) -> tensor<1xf32>
    func.return %y : tensor<1xf32>
  }
}
"#,
        ),
        (
            "gather_idx_short",
            r#"
module @gather_idx_short {
  func.func @forward(%tbl: tensor<3x4xf32>, %idx: tensor<1xf32>) -> tensor<4x4xf32> {
    %y = "stablehlo.gather"(%tbl, %idx) {slice_sizes = array<i64: 1, 4>}
      : (tensor<3x4xf32>, tensor<1xf32>) -> tensor<4x4xf32>
    func.return %y : tensor<4x4xf32>
  }
}
"#,
        ),
        (
            "scatter_upd_short",
            r#"
module @scatter_upd_short {
  func.func @forward(
    %tbl: tensor<3x4xf32>,
    %idx: tensor<2xf32>,
    %upd: tensor<1x2xf32>
  ) -> tensor<3x4xf32> {
    %y = "stablehlo.scatter"(%tbl, %idx, %upd)
      : (tensor<3x4xf32>, tensor<2xf32>, tensor<1x2xf32>) -> tensor<3x4xf32>
    func.return %y : tensor<3x4xf32>
  }
}
"#,
        ),
        (
            "conv_4d_ic_mismatch",
            r#"
module @conv_4d_ic_mismatch {
  func.func @forward(
    %lhs: tensor<1x4x4x4xf32>,
    %rhs: tensor<1x1x2x4xf32>
  ) -> tensor<1x4x4x4xf32> {
    %y = stablehlo.convolution %lhs, %rhs
      {window_strides = [1, 1], padding = [0, 0]}
      : (tensor<1x4x4x4xf32>, tensor<1x1x2x4xf32>) -> tensor<1x4x4x4xf32>
    func.return %y : tensor<1x4x4x4xf32>
  }
}
"#,
        ),
        (
            "conv_stride_i32_overflow",
            r#"
module @conv_stride_i32_overflow {
  func.func @forward(
    %lhs: tensor<1x4x4x2xf32>,
    %rhs: tensor<1x1x2x2xf32>
  ) -> tensor<1x1x1x2xf32> {
    %y = stablehlo.convolution %lhs, %rhs
      {stride_h = 3000000000, stride_w = 1, pad_h = 0, pad_w = 0}
      : (tensor<1x4x4x2xf32>, tensor<1x1x2x2xf32>) -> tensor<1x1x1x2xf32>
    func.return %y : tensor<1x1x1x2xf32>
  }
}
"#,
        ),
        (
            "dot_general_axis_2_nonbatched",
            r#"
module @dot_general_axis_2_nonbatched {
  func.func @forward(%a: tensor<2x2x2xf32>, %b: tensor<2x2x2xf32>) -> tensor<2x2x2x2xf32> {
    %y = stablehlo.dot_general %a, %b, contracting_dims = [2] x [0]
      : (tensor<2x2x2xf32>, tensor<2x2x2xf32>) -> tensor<2x2x2x2xf32>
    func.return %y : tensor<2x2x2x2xf32>
  }
}
"#,
        ),
        (
            "call_arg_len_mismatch",
            r#"
module @call_arg_len_mismatch {
  func.func @callee(%a: tensor<8xf32>) -> tensor<8xf32> {
    func.return %a : tensor<8xf32>
  }
  func.func @main(%x: tensor<2xf32>) -> tensor<8xf32> {
    %y = func.call @callee(%x) : (tensor<2xf32>) -> tensor<8xf32>
    func.return %y : tensor<8xf32>
  }
}
"#,
        ),
        (
            "call_res_len_mismatch",
            r#"
module @call_res_len_mismatch {
  func.func @callee(%a: tensor<8xf32>) -> tensor<8xf32> {
    func.return %a : tensor<8xf32>
  }
  func.func @main(%x: tensor<8xf32>) -> tensor<2xf32> {
    %y = func.call @callee(%x) : (tensor<8xf32>) -> tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
}
"#,
        ),
        (
            "return_len_mismatch",
            r#"
module @return_len_mismatch {
  func.func @main(%x: tensor<8xf32>) -> tensor<2xf32> {
    func.return %x : tensor<8xf32>
  }
}
"#,
        ),
    ];

    for &(label, src) in c99_bad_cases {
        let m = parse_mlir(src).unwrap_or_else(|e| panic!("failed to parse {label}: {e}"));
        assert!(
            emit_c_module(&m).is_err(),
            "emit_c_module should reject {label}"
        );
        assert!(
            emit_c_module_with_config(&m, &cfg).is_err(),
            "emit_c_module_with_config should reject {label}"
        );
    }
}

#[test]
fn test_viz_ssa_identity_schema_two_band_cards_and_color_parity() {
    use castforge::ir::{VizFormat, build_graph_json, parse_mlir, render_json, render_module};

    let mlir = r#"
module @ssa_identity_viz {
  func.func private @helper(%a: tensor<2x3xf32>) -> tensor<2x3xf32> {
    func.return %a : tensor<2x3xf32>
  }
  func.func @forward(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %w_a = stablehlo.constant dense<1.0> : tensor<2x3xf32>
    %w_b = stablehlo.constant dense<2.0> : tensor<2x3xf32>
    %w_t = stablehlo.transpose %w_a, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
    %w_merged = stablehlo.custom_call %w_a, %w_b
      {call_target_name = "castforge.merge"}
      : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
    %r0, %r1 = stablehlo.custom_call %w_merged
      {call_target_name = "castforge.split"}
      : (tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x4xi32>)
    %norm = stablehlo.composite %r0 {name = "castforge.rmsnorm"}
      : (tensor<2x3xf32>) -> tensor<2x3xf32>
    %cal = func.call @helper(%norm) : (tensor<2x3xf32>) -> tensor<2x3xf32>
    func.return %cal : tensor<2x3xf32>
  }
}
"#;
    let module = parse_mlir(mlir).expect("parse ssa_identity_viz");
    let graph = build_graph_json(&module);

    let find_node = |pred: &dyn Fn(&castforge::ir::GraphNodeJson) -> bool| {
        graph
            .nodes
            .iter()
            .find(|n| pred(n))
            .expect("expected matching graph node")
    };

    let arg = find_node(&|n| n.function_name == "forward" && n.op_name == "input_arg");
    assert_eq!(arg.result_names, vec!["%x"]);
    assert_eq!(arg.result_types, vec!["tensor<2x3xf32>"]);
    assert_eq!(arg.result_type, "tensor<2x3xf32>");
    assert_eq!(arg.target_name, None);
    assert_eq!(arg.label, "%x");

    let const_a = find_node(&|n| n.result_names == vec!["%w_a"]);
    assert_eq!(const_a.category, "constant");
    assert_eq!(const_a.label, "%w_a = stablehlo.constant");
    assert_eq!(const_a.target_name, None);

    let shape_op = find_node(&|n| n.result_names == vec!["%w_t"]);
    assert_eq!(shape_op.category, "shape");
    assert_eq!(shape_op.result_types, vec!["tensor<3x2xf32>"]);

    let custom_single = find_node(&|n| n.result_names == vec!["%w_merged"]);
    assert_eq!(
        custom_single.target_name.as_deref(),
        Some("castforge.merge")
    );
    assert_eq!(
        custom_single.label,
        "%w_merged = stablehlo.custom_call (castforge.merge)"
    );

    let multi = find_node(&|n| n.result_names == vec!["%r0", "%r1"]);
    assert_eq!(
        multi.result_types,
        vec!["tensor<2x3xf32>", "tensor<2x4xi32>"]
    );
    assert_eq!(multi.result_type, "(tensor<2x3xf32>, tensor<2x4xi32>)");
    assert_eq!(multi.target_name.as_deref(), Some("castforge.split"));
    assert_eq!(
        multi.label,
        "%r0, %r1 = stablehlo.custom_call (castforge.split)"
    );

    let comp = find_node(&|n| n.op_name == "stablehlo.composite");
    assert_eq!(comp.result_names, vec!["%norm"]);
    assert_eq!(comp.target_name.as_deref(), Some("castforge.rmsnorm"));
    assert_eq!(
        comp.label,
        "%norm = stablehlo.composite (castforge.rmsnorm)"
    );

    let call = find_node(&|n| n.op_name == "func.call");
    assert_eq!(call.result_names, vec!["%cal"]);
    assert_eq!(call.target_name.as_deref(), Some("@helper"));
    assert_eq!(call.label, "%cal = func.call (@helper)");

    let ret = find_node(&|n| n.function_name == "forward" && n.op_name == "func.return");
    assert!(ret.result_names.is_empty());
    assert!(ret.result_types.is_empty());
    assert_eq!(ret.result_type, "()");
    assert_eq!(ret.target_name, None);

    let json_txt = render_json(&module);
    for key in [
        "\"id\"",
        "\"label\"",
        "\"op_name\"",
        "\"category\"",
        "\"result_type\"",
        "\"result_names\"",
        "\"result_types\"",
        "\"target_name\"",
        "\"attributes\"",
        "\"function_name\"",
    ] {
        assert!(json_txt.contains(key), "render_json missing {key}");
    }

    let html = render_module(&module, VizFormat::Html);
    assert_eq!(html.matches("</script>").count(), 1);
    for needle in [
        concat!(
            ".cat-constant { border-color: var(--cat-constant-border); ",
            "background: var(--cat-constant-bg); }",
        ),
        concat!(
            ".cat-shape { border-color: var(--cat-shape-border); ",
            "background: var(--cat-shape-bg); }",
        ),
        "--cat-constant-border: #f59e0b;",
        "--cat-constant-bg: #382509;",
        "--cat-shape-border: #a855f7;",
        "--cat-shape-bg: #2a1442;",
        ".node-head {",
        ".node-ssa {",
        ".node-body {",
        ".node-target {",
        "<b>Target:</b>",
        "<b>Results:</b>",
        "if (edge.ssa_name)",
    ] {
        assert!(html.contains(needle), "rendered HTML missing `{needle}`");
    }

    // Weight surgery example Step 0 exposes %w_expert_a, %w_expert_b, %w_merged, castforge.merge
    let ws_src = std::fs::read_to_string("examples/weight_surgery.mlir")
        .expect("read examples/weight_surgery.mlir");
    let ws_mod = parse_mlir(&ws_src).expect("parse weight_surgery.mlir");
    let ws_graph = build_graph_json(&ws_mod);
    let n2 = ws_graph.nodes.iter().find(|n| n.id == "n2").expect("n2");
    let n3 = ws_graph.nodes.iter().find(|n| n.id == "n3").expect("n3");
    let n4 = ws_graph.nodes.iter().find(|n| n.id == "n4").expect("n4");
    assert_eq!(n2.result_names, vec!["%w_expert_a"]);
    assert_eq!(n3.result_names, vec!["%w_expert_b"]);
    assert_eq!(n4.result_names, vec!["%w_merged"]);
    assert_eq!(n4.target_name.as_deref(), Some("castforge.merge"));
}

#[test]
fn test_oob_write_composites_and_oob_read_elementwise_rejected_by_verifier_and_c99() {
    use castforge::codegen::emit_c_module;

    let bad_cases: &[(&str, &str)] = &[
        (
            "oob_write_fused_matmul_epilogue",
            r#"
module @oob_write {
  func.func @main(
    %a: tensor<64x1xf32>,
    %b: tensor<1x64xf32>,
    %bias: tensor<4096xf32>
  ) -> tensor<1xf32> {
    %0 = stablehlo.composite %a, %b, %bias
      {name = "castforge.fused_matmul_epilogue", epilogue = "bias"}
      : (tensor<64x1xf32>, tensor<1x64xf32>, tensor<4096xf32>) -> tensor<1xf32>
    func.return %0 : tensor<1xf32>
  }
}
"#,
        ),
        (
            "oob_read_reshape",
            r#"
module @oob_read {
  func.func @main(%x: tensor<1xf32>) -> tensor<1024xf32> {
    %0 = stablehlo.reshape %x : (tensor<1xf32>) -> tensor<1024xf32>
    func.return %0 : tensor<1024xf32>
  }
}
"#,
        ),
        (
            "oob_read_convert",
            r#"
module @oob_convert {
  func.func @main(%x: tensor<2xf32>) -> tensor<16xf32> {
    %0 = stablehlo.convert %x : (tensor<2xf32>) -> tensor<16xf32>
    func.return %0 : tensor<16xf32>
  }
}
"#,
        ),
        (
            "oob_read_unary_exp",
            r#"
module @oob_exp {
  func.func @main(%x: tensor<1xf32>) -> tensor<32xf32> {
    %0 = "stablehlo.exponential"(%x) : (tensor<1xf32>) -> tensor<32xf32>
    func.return %0 : tensor<32xf32>
  }
}
"#,
        ),
        (
            "oob_write_fused_moe",
            r#"
module @oob_moe {
  func.func @main(
    %x: tensor<8x4xf32>,
    %w0: tensor<4x8xf32>,
    %w1: tensor<4x8xf32>,
    %g0: tensor<8x8xf32>,
    %g1: tensor<8x8xf32>
  ) -> tensor<1xf32> {
    %0 = stablehlo.composite %x, %w0, %w1, %g0, %g1 {name = "castforge.fused_moe"}
      : (tensor<8x4xf32>, tensor<4x8xf32>, tensor<4x8xf32>,
         tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<1xf32>
    func.return %0 : tensor<1xf32>
  }
}
"#,
        ),
        (
            "oob_write_fused_attention",
            r#"
module @oob_attn {
  func.func @main(
    %q: tensor<4x4xf32>,
    %k: tensor<4x4xf32>,
    %v: tensor<4x4xf32>
  ) -> tensor<1xf32> {
    %0 = stablehlo.composite %q, %k, %v
      {name = "castforge.fused_attention", k_transposed = true}
      : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<1xf32>
    func.return %0 : tensor<1xf32>
  }
}
"#,
        ),
        (
            "oob_write_fused_qmatmul",
            r#"
module @oob_qmm {
  func.func @main(%a: tensor<4x4xf32>, %w: tensor<4x4xi8>) -> tensor<1xf32> {
    %0 = stablehlo.composite %a, %w {name = "castforge.fused_qmatmul"}
      : (tensor<4x4xf32>, tensor<4x4xi8>) -> tensor<1xf32>
    func.return %0 : tensor<1xf32>
  }
}
"#,
        ),
        (
            "oob_write_fused_gated_mlp",
            r#"
module @oob_mlp {
  func.func @main(%x: tensor<4x4xf32>, %w: tensor<4x8xf32>) -> tensor<1xf32> {
    %0 = stablehlo.composite %x, %w {name = "castforge.fused_gated_mlp"}
      : (tensor<4x4xf32>, tensor<4x8xf32>) -> tensor<1xf32>
    func.return %0 : tensor<1xf32>
  }
}
"#,
        ),
        (
            "oob_read_fused_layernorm_gamma",
            r#"
module @oob_ln {
  func.func @main(%x: tensor<2x8xf32>, %g: tensor<1xf32>) -> tensor<2x8xf32> {
    %0 = stablehlo.composite %x, %g {name = "castforge.fused_layernorm"}
      : (tensor<2x8xf32>, tensor<1xf32>) -> tensor<2x8xf32>
    func.return %0 : tensor<2x8xf32>
  }
}
"#,
        ),
        (
            "oob_read_fused_residual_rmsnorm",
            r#"
module @oob_rrms {
  func.func @main(%x: tensor<2x8xf32>, %r: tensor<1xf32>) -> tensor<2x8xf32> {
    %0 = stablehlo.composite %x, %r {name = "castforge.fused_residual_rmsnorm"}
      : (tensor<2x8xf32>, tensor<1xf32>) -> tensor<2x8xf32>
    func.return %0 : tensor<2x8xf32>
  }
}
"#,
        ),
        (
            "oob_read_fused_rope_short_cos",
            r#"
module @oob_rope {
  func.func @main(
    %x: tensor<2x4xf32>,
    %c: tensor<1xf32>,
    %s: tensor<2x4xf32>
  ) -> tensor<2x4xf32> {
    %0 = stablehlo.composite %x, %c, %s {name = "castforge.fused_rope"}
      : (tensor<2x4xf32>, tensor<1xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}
"#,
        ),
        (
            "i32_overflow_fused_matmul_epilogue",
            r#"
module @overflow_mm {
  func.func @main(
    %a: tensor<65536x1xf32>,
    %b: tensor<1x65536xf32>,
    %bias: tensor<1xf32>
  ) -> tensor<1xf32> {
    %0 = stablehlo.composite %a, %b, %bias
      {name = "castforge.fused_matmul_epilogue", epilogue = "bias"}
      : (tensor<65536x1xf32>, tensor<1x65536xf32>, tensor<1xf32>) -> tensor<1xf32>
    func.return %0 : tensor<1xf32>
  }
}
"#,
        ),
        (
            "dynamic_slice_oob",
            r#"
module @oob_dslice {
  func.func @main(%x: tensor<4xf32>, %s: tensor<i32>) -> tensor<8xf32> {
    %0 = stablehlo.dynamic_slice %x, %s {slice_sizes = array<i64: 8>}
      : (tensor<4xf32>, tensor<i32>) -> tensor<8xf32>
    func.return %0 : tensor<8xf32>
  }
}
"#,
        ),
        (
            "fused_gated_mlp_4_operands_rejected",
            r#"
module @bad_gmlp4 {
  func.func @main(
    %x: tensor<2x4xf32>,
    %w_gate: tensor<4x3xf32>,
    %w_up: tensor<4x3xf32>,
    %w_down: tensor<3x4xf32>
  ) -> tensor<2x4xf32> {
    %0 = stablehlo.composite %x, %w_gate, %w_up, %w_down
      {name = "castforge.fused_gated_mlp"}
      : (tensor<2x4xf32>, tensor<4x3xf32>, tensor<4x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}
"#,
        ),
    ];

    for (label, src) in bad_cases {
        let m = parse_mlir(src).expect(label);
        let c_res = emit_c_module(&m);
        let err = c_res.expect_err(&format!(
            "{label}: emit_c_module must reject malformed shapes"
        ));
        let msg = err.to_string();
        if *label == "fused_gated_mlp_4_operands_rejected" {
            assert!(
                msg.contains("Unsupported composite"),
                "{label}: expected Unsupported composite error, got: {msg}"
            );
        }
    }

    // Programmatically set result type to tensor<65536x65536xf32> (bypassing parser's global 1e9
    // limit without mutating global state) to verify C99 rejects int32 overflow directly.
    let mut m_ovf = parse_mlir(
        r#"
module @overflow_mm_c99 {
  func.func @main(
    %a: tensor<65536x1xf32>,
    %b: tensor<1x65536xf32>,
    %bias: tensor<1xf32>
  ) -> tensor<1xf32> {
    %0 = stablehlo.composite %a, %b, %bias
      {name = "castforge.fused_matmul_epilogue", epilogue = "bias"}
      : (tensor<65536x1xf32>, tensor<1x65536xf32>, tensor<1xf32>) -> tensor<1xf32>
    func.return %bias : tensor<1xf32>
  }
}
"#,
    )
    .expect("parse overflow_mm_c99");
    let comp_res = m_ovf
        .ops
        .values()
        .find(|op| op.is_op("stablehlo", "composite"))
        .map(|op| op.results[0])
        .expect("find composite op");
    m_ovf.values[comp_res].ty = castforge::ir::Type::Tensor(castforge::ir::TensorType::new(
        vec![
            castforge::ir::Dim::Static(65536),
            castforge::ir::Dim::Static(65536),
        ],
        castforge::ir::DType::F32,
    ));
    assert!(
        m_ovf.verify_strict().is_ok(),
        "overflow_mm_c99 should pass IR verify_strict(): {:?}",
        m_ovf.verify_strict()
    );
    let ovf_err = emit_c_module(&m_ovf).expect_err("emit_c_module must reject i32 overflow");
    assert!(
        ovf_err.to_string().contains("int32"),
        "expected int32 overflow error, got: {ovf_err}"
    );

    // Non-transposed fused_attention expects k = [d_k, seq_kv], not [seq_kv, d_k].
    let attn_nontrans_bad_k = r#"
module @attn_nontrans_bad_k {
  func.func @main(
    %q: tensor<2x4xf32>,
    %k: tensor<6x4xf32>,
    %v: tensor<6x8xf32>
  ) -> tensor<2x8xf32> {
    %0 = stablehlo.composite %q, %k, %v
      {name = "castforge.fused_attention", k_transposed = false}
      : (tensor<2x4xf32>, tensor<6x4xf32>, tensor<6x8xf32>) -> tensor<2x8xf32>
    func.return %0 : tensor<2x8xf32>
  }
}
"#;
    let m_attn = parse_mlir(attn_nontrans_bad_k).expect("parse attn_nontrans_bad_k");
    assert!(
        m_attn.verify_strict().is_err(),
        "non-transposed fused_attention with k=[seq_kv, d_k] must fail verify_strict()"
    );
}

#[test]
fn test_dynamic_dim_rejection_and_static_op_bounds_across_backends() {
    use castforge::codegen::{
        CodegenTarget, emit_c_header, emit_c_module, generate_code, try_lower_to_loop_ir,
    };
    use castforge::ir::VerifyError;
    use castforge::passes::{Pass, SpecializeShapesPass};

    // 1. Dynamic dot_general reproducer must be rejected by all static-buffer backends.
    let dyn_dot = r#"
module @oob_write {
  func.func @main(%a: tensor<?x4xf32>, %b: tensor<4x1024xf32>) -> tensor<?x1024xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<?x4xf32>, tensor<4x1024xf32>) -> tensor<?x1024xf32>
    func.return %c : tensor<?x1024xf32>
  }
}
"#;
    let dyn_mod = parse_mlir(dyn_dot).expect("parse oob_write");
    for target in [
        CodegenTarget::C,
        CodegenTarget::Rust,
        CodegenTarget::Wgsl,
        CodegenTarget::Cuda,
    ] {
        let err = generate_code(&dyn_mod, target)
            .expect_err("dynamic tensor must be rejected by static-buffer codegen");
        assert!(
            err.to_string().contains("static tensor shapes"),
            "target {target:?} unexpected error: {err}"
        );
    }
    assert!(emit_c_header(&dyn_mod).is_err());
    assert!(try_lower_to_loop_ir(&dyn_mod, &Default::default()).is_err());

    // Specializing dynamic dimensions via SpecializeShapesPass enables valid C99 codegen.
    let mut specialized = dyn_mod;
    let mut pass = SpecializeShapesPass {
        default_dim: 2,
        ..Default::default()
    };
    pass.run(&mut specialized).expect("specialize shapes");
    let c_src = emit_c_module(&specialized).expect("specialized C99 codegen should succeed");
    assert!(c_src.contains("for (int m = 0; m < 2; ++m)"));

    // 2. Mismatched static broadcast_in_dim reproducer must fail verify_strict and C99 codegen.
    let bad_bcast = r#"
module @oob_read {
  func.func @main(%x: tensor<2xf32>) -> tensor<1024xf32> {
    %y = stablehlo.broadcast_in_dim %x, dims = [0] : (tensor<2xf32>) -> tensor<1024xf32>
    func.return %y : tensor<1024xf32>
  }
}
"#;
    let bad_bcast_mod = parse_mlir(bad_bcast).expect("parse oob_read");
    assert!(matches!(
        bad_bcast_mod.verify_strict(),
        Err(VerifyError::ShapeOrAttributeMismatch { ref op_name, .. })
            if op_name == "stablehlo.broadcast_in_dim"
    ));
    assert!(emit_c_module(&bad_bcast_mod).is_err());

    // 3. Mismatched static reduce and reverse must fail verify_strict and C99 codegen.
    let bad_reduce = r#"
module @bad_reduce {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<9xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %y = stablehlo.reduce %x, %z {dimensions = [1], reducer = "stablehlo.add"}
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<9xf32>
    func.return %y : tensor<9xf32>
  }
}
"#;
    let bad_red_mod = parse_mlir(bad_reduce).expect("parse bad_reduce");
    assert!(matches!(
        bad_red_mod.verify_strict(),
        Err(VerifyError::ShapeOrAttributeMismatch { ref op_name, .. })
            if op_name == "stablehlo.reduce"
    ));
    assert!(emit_c_module(&bad_red_mod).is_err());

    let bad_reverse = r#"
module @bad_reverse {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x8xf32> {
    %y = "stablehlo.reverse"(%x) {dimensions = array<i64: 1>}
      : (tensor<2x4xf32>) -> tensor<2x8xf32>
    func.return %y : tensor<2x8xf32>
  }
}
"#;
    let bad_rev_mod = parse_mlir(bad_reverse).expect("parse bad_reverse");
    assert!(matches!(
        bad_rev_mod.verify_strict(),
        Err(VerifyError::ShapeOrAttributeMismatch { ref op_name, .. })
            if op_name == "stablehlo.reverse"
    ));
    assert!(emit_c_module(&bad_rev_mod).is_err());
}
