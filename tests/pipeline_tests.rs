use castforge::ir::{PrintOptions, parse_mlir, print_mlir, print_mlir_with_options};
use castforge::passes::{PassManager, PassRegistry};

const SAMPLE_MLIR: &str = r#"
module @test_mod {
  func.func @main(%arg0: tensor<4x8xf32>, %bias: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<4x8xf32>
    %t1 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<4x8xf32>) -> tensor<8x4xf32>
    %t2 = stablehlo.transpose %t1, dims = [1, 0] : (tensor<8x4xf32>) -> tensor<4x8xf32>
    %r1 = stablehlo.reshape %t2 : (tensor<4x8xf32>) -> tensor<32xf32>
    %r2 = stablehlo.reshape %r1 : (tensor<32xf32>) -> tensor<4x8xf32>
    %sum = stablehlo.add %r2, %bias : tensor<4x8xf32>
    %dup = stablehlo.add %r2, %bias : tensor<4x8xf32>
    %dead = stablehlo.multiply %dup, %bias : tensor<4x8xf32>
    %out = stablehlo.maximum %sum, %zero : tensor<4x8xf32>
    return %out : tensor<4x8xf32>
  }
}
"#;

#[test]
fn test_dynamic_cli_pipeline_and_fusion() {
    let registry = PassRegistry::with_builtin_passes();
    let mut module = parse_mlir(SAMPLE_MLIR).expect("parse failed");
    module.verify().expect("initial verify failed");

    let mut pm = PassManager::from_pipeline_str(&registry, "fold-views,cse,dce,fuse-elementwise")
        .expect("pipeline build failed");

    let results = pm.run(&mut module).expect("pipeline execution failed");
    assert!(results.iter().any(|r| r.changed));

    let out_mlir = print_mlir(&module);
    // Double transpose and double reshape should be eliminated
    assert!(!out_mlir.contains("stablehlo.transpose"));
    assert!(!out_mlir.contains("stablehlo.reshape"));
    // Dead multiply should be eliminated
    assert!(!out_mlir.contains("stablehlo.multiply"));
    // Add + Maximum should be fused into stablehlo.composite
    assert!(out_mlir.contains("stablehlo.composite"));
}

#[test]
fn test_generic_mlir_roundtrip() {
    let module = parse_mlir(SAMPLE_MLIR).expect("parse failed");
    let generic = print_mlir_with_options(
        &module,
        PrintOptions {
            generic_form: true,
            print_locations: false,
            ..PrintOptions::default()
        },
    );
    assert!(generic.contains("\"stablehlo.add\""));
    let reparsed = parse_mlir(&generic).expect("reparse generic failed");
    reparsed.verify().expect("reparse verify failed");
}

#[test]
fn test_constant_folding_and_algebraic_simplification() {
    let mlir = r#"
module @rmsnorm_test {
  func.func @forward(%x: tensor<4x128xf32>, %w: tensor<128x64xf32>) -> tensor<4x64xf32> {
    %c2 = stablehlo.constant dense<2.0> : tensor<4x128xf32>
    %c3 = stablehlo.constant dense<3.0> : tensor<4x128xf32>
    %c5 = stablehlo.add %c2, %c3 : tensor<4x128xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<4x128xf32>
    %one = stablehlo.constant dense<1.0> : tensor<4x128xf32>
    %x_plus_0 = stablehlo.add %x, %zero : tensor<4x128xf32>
    %x_mul_1 = stablehlo.multiply %x_plus_0, %one : tensor<4x128xf32>
    %x_conv = stablehlo.convert %x_mul_1 : (tensor<4x128xf32>) -> tensor<4x128xf32>
    %scaled = stablehlo.multiply %x_conv, %c5 : tensor<4x128xf32>
    %init = stablehlo.constant dense<0.0> : tensor<f32>
    %red = stablehlo.reduce(%scaled init: %init)
      applies stablehlo.add across dimensions = [1]
      : (tensor<4x128xf32>, tensor<f32>) -> tensor<4xf32>
    %out = stablehlo.dot_general %scaled, %w
      {lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]}
      : (tensor<4x128xf32>, tensor<128x64xf32>) -> tensor<4x64xf32>
    return %out : tensor<4x64xf32>
  }
}
"#;

    let registry = PassRegistry::with_builtin_passes();
    let mut module = parse_mlir(mlir).expect("parse failed");
    let mut pm = PassManager::from_pipeline_str(&registry, "verify-ir,canonicalize")
        .expect("pipeline build failed");
    pm.run(&mut module).expect("pipeline run failed");

    let printed = print_mlir(&module);
    // 2.0 + 3.0 should fold to dense<5.0>
    assert!(printed.contains("dense<5.0>"));
    // No-op convert, x+0, x*1, and unused reduce should all be eliminated!
    assert!(!printed.contains("stablehlo.convert"));
    assert!(!printed.contains("stablehlo.reduce"));
    assert!(printed.contains("stablehlo.dot_general"));
}

#[test]
fn test_merge_prune_and_quantize_pipeline() {
    let mlir = r#"
module @weight_surgery {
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

    pm.run(&mut module).expect("pipeline execution failed");

    let printed = print_mlir(&module);
    // 1. Donor constants w_a and w_b were merged into w_merged and DCE'd
    assert!(!printed.contains("castforge.merge"));
    // 2. Structured pruning reduced columns from 4 -> 2 (output tensor<2x2xf32>)
    assert!(printed.contains("-> tensor<2x2xf32>"));
    // 3. Quantization converted the 3x2 weight matrix into !quant.uniform + uniform_dequantize
    assert!(printed.contains("!quant.uniform<i8:f32,"));
    assert!(printed.contains("stablehlo.uniform_dequantize"));

    // Verify the quantized & pruned MLIR round-trips through the parser!
    let reparsed = parse_mlir(&printed).expect("reparse quantized mlir failed");
    reparsed.verify().expect("verify reparsed failed");
}

#[test]
fn test_run_with_trace_captures_every_pass_step() {
    let registry = PassRegistry::with_builtin_passes();
    let mut module = parse_mlir(SAMPLE_MLIR).expect("parse failed");
    let mut pm = PassManager::from_pipeline_str(&registry, "fold-views,cse,dce,fuse-elementwise")
        .expect("pipeline build failed");

    let steps = pm.run_with_trace(&mut module).expect("trace failed");
    // Initial IR + 4 passes = 5 steps
    assert_eq!(steps.len(), 5);
    assert_eq!(steps[0].label, "Initial IR");
    assert_eq!(steps[1].label, "fold-views");
    assert_eq!(steps[4].label, "fuse-elementwise");

    // Unchanged passes must reuse the prior Arc<Module> snapshot without cloning;
    // changed passes must allocate a distinct Arc<Module> snapshot.
    for pair in steps.windows(2) {
        let prev = &pair[0];
        let curr = &pair[1];
        let changed = curr.result.as_ref().is_some_and(|r| r.changed);
        if changed {
            assert!(
                !std::sync::Arc::ptr_eq(&prev.module, &curr.module),
                "changed pass `{}` should allocate a new Arc<Module> snapshot",
                curr.label
            );
        } else {
            assert!(
                std::sync::Arc::ptr_eq(&prev.module, &curr.module),
                "unchanged pass `{}` should share the previous Arc<Module> snapshot",
                curr.label
            );
        }
    }
}

#[test]
fn test_run_with_trace_expands_presets_and_matches_direct_run_verbatim() {
    use castforge::passes::{OptO1Pass, OptO2Pass, OptO3Pass, OptimizeServingPass, Pass};

    let llama_mlir = include_str!("../examples/llama_block.mlir");
    let registry = PassRegistry::with_builtin_passes();

    // 1. O1 expansion & verbatim IR equivalence
    let mut direct_o1 = parse_mlir(llama_mlir).expect("parse llama_block");
    OptO1Pass.run(&mut direct_o1).expect("OptO1Pass::run");
    let mut trace_o1 = parse_mlir(llama_mlir).expect("parse llama_block");
    let mut pm_o1 = PassManager::from_pipeline_str(&registry, "O1").expect("build O1");
    let steps_o1 = pm_o1.run_with_trace(&mut trace_o1).expect("trace O1");
    assert_eq!(steps_o1.len(), 4);
    assert_eq!(steps_o1[0].label, "Initial IR");
    assert_eq!(steps_o1[0].preset_origin, None);
    let o1_labels: Vec<&str> = steps_o1[1..].iter().map(|s| s.label.as_str()).collect();
    assert_eq!(
        o1_labels,
        vec!["inline-calls", "canonicalize", "topological-sort"]
    );
    assert!(
        steps_o1[1..]
            .iter()
            .all(|s| s.preset_origin.as_deref() == Some("O1"))
    );
    assert_eq!(print_mlir(&trace_o1), print_mlir(&direct_o1));

    // 2. O2 recursive expansion (including nested O1) & verbatim IR equivalence
    let mut direct_o2 = parse_mlir(llama_mlir).expect("parse llama_block");
    OptO2Pass.run(&mut direct_o2).expect("OptO2Pass::run");
    let mut trace_o2 = parse_mlir(llama_mlir).expect("parse llama_block");
    let mut pm_o2 = PassManager::from_pipeline_str(&registry, "O2").expect("build O2");
    let steps_o2 = pm_o2.run_with_trace(&mut trace_o2).expect("trace O2");
    assert_eq!(steps_o2.len(), 13);
    let o2_labels: Vec<&str> = steps_o2[1..].iter().map(|s| s.label.as_str()).collect();
    assert_eq!(
        o2_labels,
        vec![
            "inline-calls",
            "canonicalize",
            "topological-sort",
            "merge-weights",
            "fold-weights",
            "fuse-norm",
            "fuse-attention",
            "fuse-activations",
            "fuse-attention",
            "fuse-gemm",
            "fuse-add-max",
            "canonicalize",
        ]
    );
    assert!(
        steps_o2[1..]
            .iter()
            .all(|s| s.preset_origin.as_deref() == Some("O2"))
    );
    assert_eq!(print_mlir(&trace_o2), print_mlir(&direct_o2));

    // 3. O3 recursive expansion (including nested O2 -> O1) & verbatim IR equivalence
    let mut direct_o3 = parse_mlir(llama_mlir).expect("parse llama_block");
    OptO3Pass::default()
        .run(&mut direct_o3)
        .expect("OptO3Pass::run");
    let mut trace_o3 = parse_mlir(llama_mlir).expect("parse llama_block");
    let mut pm_o3 = PassManager::from_pipeline_str(&registry, "O3").expect("build O3");
    let steps_o3 = pm_o3.run_with_trace(&mut trace_o3).expect("trace O3");
    assert_eq!(steps_o3.len(), 20);
    assert_eq!(steps_o3[1].label, "specialize-shapes");
    assert_eq!(steps_o3[2].label, "inline-calls");
    assert_eq!(steps_o3[19].label, "topological-sort");
    assert!(
        steps_o3[1..]
            .iter()
            .all(|s| s.preset_origin.as_deref() == Some("O3"))
    );
    assert_eq!(print_mlir(&trace_o3), print_mlir(&direct_o3));

    // 4. optimize-serving expansion (all & mode-filtered) & verbatim IR equivalence
    let mut direct_srv = parse_mlir(llama_mlir).expect("parse llama_block");
    OptimizeServingPass {
        mode: "layout".to_string(),
    }
    .run(&mut direct_srv)
    .expect("OptimizeServingPass::run");
    let mut trace_srv = parse_mlir(llama_mlir).expect("parse llama_block");
    let mut pm_srv = PassManager::from_pipeline_str(&registry, "optimize-serving(mode=layout)")
        .expect("build optimize-serving");
    let steps_srv = pm_srv
        .run_with_trace(&mut trace_srv)
        .expect("trace optimize-serving");
    let srv_labels: Vec<&str> = steps_srv[1..].iter().map(|s| s.label.as_str()).collect();
    assert_eq!(
        srv_labels,
        vec![
            "sink-transposes",
            "flatten-elementwise",
            "fuse-reshape-epilogue",
        ]
    );
    assert!(
        steps_srv[1..]
            .iter()
            .all(|s| s.preset_origin.as_deref() == Some("optimize-serving"))
    );
    assert_eq!(print_mlir(&trace_srv), print_mlir(&direct_srv));

    // 5. Mixed leaf + preset pipeline keeps preset_origin scoped to preset children only
    let mut mixed = parse_mlir(llama_mlir).expect("parse llama_block");
    let mut pm_mixed =
        PassManager::from_pipeline_str(&registry, "dce,O1,cse").expect("build mixed");
    let steps_mixed = pm_mixed.run_with_trace(&mut mixed).expect("trace mixed");
    assert_eq!(steps_mixed.len(), 6);
    assert_eq!(steps_mixed[1].label, "dce");
    assert_eq!(steps_mixed[1].preset_origin, None);
    assert_eq!(steps_mixed[2].preset_origin.as_deref(), Some("O1"));
    assert_eq!(steps_mixed[4].preset_origin.as_deref(), Some("O1"));
    assert_eq!(steps_mixed[5].label, "cse");
    assert_eq!(steps_mixed[5].preset_origin, None);
}

#[test]
fn test_mlir_general_passes_inliner_symbol_dce_sccp_toposort_and_debuginfo() {
    let mlir = r#"
module @general_passes {
  func.func private @helper(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %sum = stablehlo.add %a, %b : tensor<4x8xf32> loc("helper_add")
    return %sum : tensor<4x8xf32>
  }

  func.func private @unused_fn(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    return %x : tensor<4x8xf32>
  }

  func.func @main(%arg0: tensor<4x8xf32>, %bias: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %call_res = func.call @helper(%arg0, %bias)
      : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32> loc("call_op")
    %c10 = stablehlo.constant dense<10.0> : tensor<4x8xf32>
    %c5 = stablehlo.constant dense<5.0> : tensor<4x8xf32>
    %cmp = stablehlo.compare %c10, %c5, GT
      : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xi1>
    %sel = stablehlo.select %cmp, %call_res, %arg0
      : (tensor<4x8xi1>, tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
    return %sel : tensor<4x8xf32>
  }
}
"#;

    let registry = PassRegistry::with_builtin_passes();
    let mut module = parse_mlir(mlir).expect("parse failed");
    assert_eq!(module.functions().len(), 3);

    let mut pm = PassManager::from_pipeline_str(
        &registry,
        concat!(
            "normalize-ir(mode=inline),dce,simplify-algebraic(mode=constants),",
            "canonicalize(mode=toposort),normalize-ir(debuginfo=true),",
            "verify-ir(profile=true,equiv=false,hash=false)"
        ),
    )
    .expect("pipeline build failed");

    pm.run(&mut module).expect("pipeline execution failed");

    // Both private functions (@helper and @unused_fn) should be eliminated by symbol-dce!
    assert_eq!(module.functions().len(), 1);

    let printed = print_mlir_with_options(
        &module,
        PrintOptions {
            generic_form: false,
            print_locations: true,
            ..PrintOptions::default()
        },
    );
    // func.call was inlined into stablehlo.add
    assert!(!printed.contains("func.call"));
    assert!(printed.contains("stablehlo.add"));
    // SCCP folded compare(10 > 5) -> true and select(true, %call_res, %arg0) -> %call_res
    assert!(!printed.contains("stablehlo.compare"));
    assert!(!printed.contains("stablehlo.select"));
    // strip-debuginfo reset all named locations to loc(unknown)
    assert!(!printed.contains("helper_add"));
}

#[test]
fn test_unified_dce_and_fold_constants() {
    let mlir = r#"
module @unified_passes {
  func.func private @add_vec(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
    %sum = stablehlo.add %a, %b : tensor<4xf32>
    return %sum : tensor<4xf32>
  }

  func.func private @dead_private(%x: tensor<4xf32>) -> tensor<4xf32> {
    return %x : tensor<4xf32>
  }

  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %v1 = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
    %v2 = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0]> : tensor<4xf32>
    %vsum = func.call @add_vec(%v1, %v2) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    %c1 = stablehlo.constant dense<2.0> : tensor<4xf32>
    %c2 = stablehlo.constant dense<1.0> : tensor<4xf32>
    %cmp = stablehlo.compare %c1, %c2, GT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
    %sel = stablehlo.select %cmp, %vsum, %arg0
      : (tensor<4xi1>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    return %sel : tensor<4xf32>
  }
}
"#;

    let registry = PassRegistry::with_builtin_passes();
    let mut module = parse_mlir(mlir).expect("parse failed");
    assert_eq!(module.functions().len(), 3);

    // Running just `inliner,fold-constants,dce` (or `inliner,canonicalize`) should:
    // 1. Inline @add_vec
    // 2. Fold dense<[1,2,3,4]> + dense<[10,20,30,40]> -> dense<[11,22,33,44]>
    // 3. Fold compare(2.0 > 1.0) and select -> %vsum
    // 4. Eliminate both dead private functions (@add_vec and @dead_private) via unified `dce`
    let mut pm = PassManager::from_pipeline_str(
        &registry,
        "normalize-ir(mode=inline),simplify-algebraic(mode=constants),dce",
    )
    .expect("pipeline build failed");
    pm.run(&mut module).expect("pipeline execution failed");

    assert_eq!(module.functions().len(), 1);
    let printed = print_mlir(&module);
    assert!(!printed.contains("func.call"));
    assert!(!printed.contains("stablehlo.add"));
    assert!(!printed.contains("stablehlo.compare"));
    assert!(!printed.contains("stablehlo.select"));
    assert!(printed.contains("dense<[11.0, 22.0, 33.0, 44.0]>"));
}

const SURGERY_INLINE_MLIR: &str = r#"
module @safetensors_surgery {
  func.func @forward(%x: tensor<2x3xf32>) -> tensor<2x4xf32> {
    %w_a = stablehlo.constant dense<[
      [0.1, 4.0, 0.2, 8.0],
      [0.1, 2.0, 0.1, 6.0],
      [0.2, 3.0, 0.1, 5.0]
    ]> : tensor<3x4xf32>
    %w_b = stablehlo.constant dense<[
      [0.3, 6.0, 0.4, 10.0],
      [0.1, 4.0, 0.3, 8.0],
      [0.2, 5.0, 0.1, 7.0]
    ]> : tensor<3x4xf32>
    %w_merged = stablehlo.custom_call %w_a, %w_b
      {call_target_name = "castforge.merge"}
      : (tensor<3x4xf32>, tensor<3x4xf32>) -> tensor<3x4xf32>
    %out = stablehlo.dot_general %x, %w_merged
      : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
    return %out : tensor<2x4xf32>
  }
}
"#;

#[test]
fn test_externalize_safetensors_roundtrip_and_weight_surgery() {
    let registry = PassRegistry::with_builtin_passes();
    let mut module = parse_mlir(SURGERY_INLINE_MLIR).expect("parse failed");

    // 1. Externalize inline `dense<...>` constants to `dense_resource<...>`
    let mut ext_pm = PassManager::from_pipeline_str(&registry, "fold-weights(mode=externalize)")
        .expect("pipeline build failed");
    ext_pm.run(&mut module).expect("externalize failed");

    let ext_mlir = print_mlir(&module);
    assert!(ext_mlir.contains("dense_resource<w_a> : tensor<3x4xf32>"));
    assert!(ext_mlir.contains("dense_resource<w_b> : tensor<3x4xf32>"));
    assert!(ext_mlir.contains("dialect_resources"));
    assert!(!ext_mlir.contains("dense<[["));

    // 2. Serialize TensorStore to binary `.safetensors` and reload into a fresh module
    let st_bytes = module
        .tensor_store
        .to_safetensors_bytes()
        .expect("safetensors serialize failed");

    let ext_mlir_no_res = print_mlir_with_options(
        &module,
        PrintOptions {
            emit_resources: castforge::ir::ResourceEmitPolicy::Never,
            ..PrintOptions::default()
        },
    );
    let mut reloaded_mod =
        parse_mlir(&ext_mlir_no_res).expect("reparse dense_resource mlir failed");
    assert!(reloaded_mod.tensor_store.is_empty());
    let loaded_count = reloaded_mod
        .tensor_store
        .load_safetensors_bytes(&st_bytes)
        .expect("safetensors load failed");
    assert_eq!(loaded_count, 2);

    // 3. Run full weight surgery (SLERP merge + L1 prune + i8 quantize + dce) on dense_resource IR
    let mut surgery_pm = PassManager::from_pipeline_str(
        &registry,
        "merge-weights(method=slerp,t=0.5),\
         fold-weights(mode=structured,sparsity=0.5),\
         quantize(bits=8),\
         dce",
    )
    .expect("surgery pipeline build failed");
    surgery_pm
        .run(&mut reloaded_mod)
        .expect("surgery pipeline run failed");

    let post_surgery_mlir = print_mlir(&reloaded_mod);
    assert!(post_surgery_mlir.contains("dense_resource<w_merged>"));
    assert!(post_surgery_mlir.contains("!quant.uniform<i8:f32,"));
    assert!(post_surgery_mlir.contains("stablehlo.uniform_dequantize"));
    assert!(post_surgery_mlir.contains("-> tensor<2x2xf32>"));

    // 4. Save quantized weights to `.safetensors`, reload, and inline back to `dense<...>`
    let q_st_bytes = reloaded_mod
        .tensor_store
        .to_safetensors_bytes()
        .expect("quantized safetensors serialize failed");
    let mut final_mod = parse_mlir(&post_surgery_mlir).expect("parse post surgery failed");
    final_mod
        .tensor_store
        .load_safetensors_bytes(&q_st_bytes)
        .expect("load quantized safetensors failed");

    let mut inline_pm = PassManager::from_pipeline_str(&registry, "fold-weights(mode=inline)")
        .expect("inline pipeline build failed");
    inline_pm.run(&mut final_mod).expect("inline run failed");

    let inlined_mlir = print_mlir(&final_mod);
    assert!(!inlined_mlir.contains("dense_resource<"));
    assert!(inlined_mlir.contains("dense<[["));

    // 5. Verify F16/BF16 SafeTensors round-trip and ExternalFile lazy resolution
    use castforge::ir::{
        Attribute, DType, Dim, TensorBacking, TensorEntry, TensorStore, TensorType,
    };
    let mut half_store = TensorStore::new();
    half_store.insert(TensorEntry::from_f32(
        "f16_w",
        TensorType::new(vec![Dim::Static(4)], DType::F16),
        vec![1.0, -0.5, 2.0, 0.25],
    ));
    half_store.insert(TensorEntry::from_f32(
        "bf16_w",
        TensorType::new(vec![Dim::Static(4)], DType::BF16),
        vec![3.0, -1.5, 0.5, 4.0],
    ));
    let half_bytes = half_store
        .to_safetensors_bytes()
        .expect("serialize f16/bf16");
    let mut loaded_half = TensorStore::new();
    let cnt = loaded_half
        .load_safetensors_bytes(&half_bytes)
        .expect("load f16/bf16");
    assert_eq!(cnt, 2);
    assert_eq!(loaded_half.get("f16_w").unwrap().ty.dtype, DType::F16);
    assert_eq!(loaded_half.get("bf16_w").unwrap().ty.dtype, DType::BF16);
    let f16_vals = loaded_half.get("f16_w").unwrap().as_f32_slice().unwrap();
    assert!((f16_vals[0] - 1.0).abs() < 1e-3 && (f16_vals[1] + 0.5).abs() < 1e-3);
    let bf16_vals = loaded_half.get("bf16_w").unwrap().as_f32_slice().unwrap();
    assert!((bf16_vals[0] - 3.0).abs() < 1e-2 && (bf16_vals[1] + 1.5).abs() < 1e-2);

    let tmp_path = std::env::temp_dir().join("castforge_ext_slice_test.bin");
    let raw_floats: Vec<u8> = [10.0f32, 20.0, 30.0, 40.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(&tmp_path, &raw_floats).expect("write ext bin");
    loaded_half.insert(TensorEntry {
        name: "ext_w".to_string(),
        ty: TensorType::new(vec![Dim::Static(2)], DType::F32),
        backing: TensorBacking::ExternalFile {
            path: tmp_path.clone(),
            offset: 4,
            length: 8,
        },
    });
    let resolved_ext = loaded_half
        .resolve_f32_attr(
            &Attribute::TensorRef {
                key: "ext_w".to_string(),
                ty: TensorType::new(vec![Dim::Static(2)], DType::F32),
            },
            2,
        )
        .expect("resolve ExternalFile slice");
    assert_eq!(resolved_ext, vec![20.0, 30.0]);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_passes_audit_fixes() {
    use castforge::codegen::{evaluate_module, verify_module_numerics};
    let registry = PassRegistry::with_builtin_passes();

    // 1. Reassociation with shared constant c2 must not corrupt other users of c2
    let shared_reassoc_mlir = r#"
module @shared_reassoc {
  func.func @main(%x: tensor<1x2xf32>) -> tensor<1x2xf32> {
    %c1 = stablehlo.constant dense<2.0> : tensor<1x2xf32>
    %c2 = stablehlo.constant dense<3.0> : tensor<1x2xf32>
    %t1 = stablehlo.add %x, %c1 : tensor<1x2xf32>
    %t2 = stablehlo.add %t1, %c2 : tensor<1x2xf32>
    %out = stablehlo.multiply %t2, %c2 : tensor<1x2xf32>
    func.return %out : tensor<1x2xf32>
  }
}
"#;
    let orig_reassoc = parse_mlir(shared_reassoc_mlir).unwrap();
    let mut opt_reassoc = orig_reassoc.clone();
    PassManager::from_pipeline_str(&registry, "canonicalize")
        .unwrap()
        .run(&mut opt_reassoc)
        .unwrap();
    let rep = verify_module_numerics(&orig_reassoc, &opt_reassoc, 1e-5).unwrap();
    assert!(rep.passed, "shared constant reassociation corrupted c2");

    // 2. Non-zero maximum must NOT fuse into bias_relu; commuted maximum(0.0, dot+bias) MUST fuse
    let non_zero_max_mlir = "\
module @non_zero_max {
  func.func @main(%x: tensor<2x2xf32>, %w: tensor<2x2xf32>, %b: tensor<2x2xf32>) \
      -> tensor<2x2xf32> {
    %c5 = stablehlo.constant dense<5.0> : tensor<2x2xf32>
    %dot = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] \
        : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %add = stablehlo.add %dot, %b : tensor<2x2xf32>
    %max = stablehlo.maximum %add, %c5 : tensor<2x2xf32>
    func.return %max : tensor<2x2xf32>
  }
}
";
    let orig_max = parse_mlir(non_zero_max_mlir).unwrap();
    let mut opt_max = orig_max.clone();
    PassManager::from_pipeline_str(&registry, "fuse-matmul-epilogue")
        .unwrap()
        .run(&mut opt_max)
        .unwrap();
    let max_printed = print_mlir(&opt_max);
    assert!(
        !max_printed.contains("bias_relu"),
        "maximum with 5.0 must not fuse into bias_relu"
    );
    assert!(
        verify_module_numerics(&orig_max, &opt_max, 1e-5)
            .unwrap()
            .passed
    );

    let commuted_relu_mlir = "\
module @commuted_relu {
  func.func @main(%x: tensor<2x2xf32>, %w: tensor<2x2xf32>, %b: tensor<2x2xf32>) \
      -> tensor<2x2xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<2x2xf32>
    %dot = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] \
        : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %add = stablehlo.add %dot, %b : tensor<2x2xf32>
    %max = stablehlo.maximum %z, %add : tensor<2x2xf32>
    func.return %max : tensor<2x2xf32>
  }
}
";
    let mut opt_comm_relu = parse_mlir(commuted_relu_mlir).unwrap();
    PassManager::from_pipeline_str(&registry, "fuse-matmul-epilogue")
        .unwrap()
        .run(&mut opt_comm_relu)
        .unwrap();
    assert!(print_mlir(&opt_comm_relu).contains("bias_relu"));

    // 3. Order-independent transitive private call reachability in DCE
    let call_chain_mlir = r#"
module @call_chain {
  func.func @main(%x: tensor<1x2xf32>) -> tensor<1x2xf32> {
    %y = func.call @priv_a(%x) : (tensor<1x2xf32>) -> tensor<1x2xf32>
    func.return %y : tensor<1x2xf32>
  }
  func.func private @priv_a(%a: tensor<1x2xf32>) -> tensor<1x2xf32> {
    %b = func.call @priv_b(%a) : (tensor<1x2xf32>) -> tensor<1x2xf32>
    func.return %b : tensor<1x2xf32>
  }
  func.func private @priv_b(%u: tensor<1x2xf32>) -> tensor<1x2xf32> {
    %v = stablehlo.add %u, %u : tensor<1x2xf32>
    func.return %v : tensor<1x2xf32>
  }
  func.func private @priv_dead(%d: tensor<1x2xf32>) -> tensor<1x2xf32> {
    func.return %d : tensor<1x2xf32>
  }
}
"#;
    let mut call_mod = parse_mlir(call_chain_mlir).unwrap();
    PassManager::from_pipeline_str(&registry, "dce")
        .unwrap()
        .run(&mut call_mod)
        .unwrap();
    let dce_printed = print_mlir(&call_mod);
    assert!(dce_printed.contains("@priv_a"));
    assert!(dce_printed.contains("@priv_b"));
    assert!(!dce_printed.contains("@priv_dead"));
    let out_vals = evaluate_module(&call_mod, &[vec![1.5, -2.0]]).unwrap();
    assert_eq!(out_vals[0], vec![3.0, -4.0]);

    // 4. DecomposeCompositesPass for bias_relu_residual & StripAttributesPass for schedule_loops
    let res_epi_mlir = "\
module @res_epi {
  func.func @main(%x: tensor<2x2xf32>, %w: tensor<2x2xf32>, %b: tensor<2x2xf32>, \
      %r: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<2x2xf32>
    %dot = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] \
        : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    %add = stablehlo.add %dot, %b : tensor<2x2xf32>
    %relu = stablehlo.maximum %add, %z : tensor<2x2xf32>
    %out = stablehlo.add %relu, %r : tensor<2x2xf32>
    func.return %out : tensor<2x2xf32>
  }
}
";
    let orig_res = parse_mlir(res_epi_mlir).unwrap();
    let mut fused_res = orig_res.clone();
    PassManager::from_pipeline_str(
        &registry,
        "fuse-matmul-epilogue,schedule-loops,decompose-composites,strip-attributes,normalize-ssa",
    )
    .unwrap()
    .run(&mut fused_res)
    .unwrap();
    let stripped_printed = print_mlir(&fused_res);
    assert!(!stripped_printed.contains("loop_tile_m"));
    assert!(!stripped_printed.contains("simd_vectorize"));
    assert!(
        verify_module_numerics(&orig_res, &fused_res, 1e-5)
            .unwrap()
            .passed
    );

    // 5. SplitLoopsPass DAG cross-chunk reference preservation + FuseAddMax commuted
    let dag_loop_mlir = "\
module @dag_loop {
  func.func @main(%x: tensor<2xf32>, %y: tensor<2xf32>) -> tensor<2xf32> {
    %s0 = stablehlo.add %x, %y : tensor<2xf32>
    %s1 = stablehlo.exponential %s0 : tensor<2xf32>
    %s2 = stablehlo.multiply %s1, %y : tensor<2xf32>
    %s3 = stablehlo.tanh %s2 : tensor<2xf32>
    func.return %s3 : tensor<2xf32>
  }
}
";
    let orig_dag = parse_mlir(dag_loop_mlir).unwrap();
    let mut split_dag = orig_dag.clone();
    PassManager::from_pipeline_str(&registry, "fuse-loops,split-loops,decompose-composites")
        .unwrap()
        .run(&mut split_dag)
        .unwrap();
    assert!(
        verify_module_numerics(&orig_dag, &split_dag, 1e-5)
            .unwrap()
            .passed
    );

    // 6. TopologicalSortPass min_memory idempotency & parameterize-constants -> freeze-inputs
    let mut param_mod = parse_mlir(
        "module @p {\n  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {\n    \
         %w = stablehlo.constant dense<[2.0, 3.0]> : tensor<2xf32>\n    \
         %y = stablehlo.add %x, %w : tensor<2xf32>\n    \
         func.return %y : tensor<2xf32>\n  }\n}\n",
    )
    .unwrap();
    let orig_param = param_mod.clone();
    PassManager::from_pipeline_str(&registry, "parameterize-constants,freeze-inputs")
        .unwrap()
        .run(&mut param_mod)
        .unwrap();
    assert!(
        verify_module_numerics(&orig_param, &param_mod, 1e-5)
            .unwrap()
            .passed
    );
    let mut topo_pm =
        PassManager::from_pipeline_str(&registry, "topological-sort(schedule=min_memory)").unwrap();
    let r1 = topo_pm.run(&mut param_mod).unwrap();
    assert!(r1[0].changed);
    let r2 = topo_pm.run(&mut param_mod).unwrap();
    assert!(!r2[0].changed);

    // 7. Loop schedule pass idempotency and mma_tile / outline-subgraphs option wiring
    let mut gemm_mod = parse_mlir(
        "module @g {\n  func.func @main(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) \
         -> tensor<16x16xf32> {\n    %0 = stablehlo.dot_general %a, %b, \
         contracting_dims = [1] x [0] : (tensor<16x16xf32>, tensor<16x16xf32>) -> \
         tensor<16x16xf32>\n    %1 = stablehlo.abs %0 : tensor<16x16xf32>\n    \
         func.return %1 : tensor<16x16xf32>\n  }\n}\n",
    )
    .unwrap();
    let mut sched_pm = PassManager::from_pipeline_str(
        &registry,
        "lower-tensor-cores(mma_tile=64x128x32),tile-loops,permute-loops,\
         unroll-loops,vectorize-loops,pad-for-tiling",
    )
    .unwrap();
    let s1 = sched_pm.run(&mut gemm_mod).unwrap();
    assert!(s1.iter().all(|r| r.changed));
    let s2 = sched_pm.run(&mut gemm_mod).unwrap();
    assert!(s2.iter().all(|r| !r.changed));
    assert!(gemm_mod.ops.values().any(|op| {
        op.attributes.get("castforge.mma_shape")
            == Some(&castforge::ir::Attribute::DenseIntArray(vec![64, 128, 32]))
    }));

    let mut sub_pm =
        PassManager::from_pipeline_str(&registry, "outline-subgraphs(mode=extract,target=%0)")
            .unwrap();
    let sub_res = sub_pm.run(&mut gemm_mod).unwrap();
    assert!(sub_res[0].changed);
}

#[test]
fn test_pass_instrumentation_hook_order_and_failure_callbacks() {
    use castforge::ir::Module;
    use castforge::passes::{Pass, PassInstrumentation, PassResult};
    use std::sync::{Arc, Mutex};

    struct RecordingInst {
        tag: &'static str,
        events: Arc<Mutex<Vec<String>>>,
    }

    impl PassInstrumentation for RecordingInst {
        fn run_before_iteration(&mut self, iteration: usize) {
            self.events
                .lock()
                .unwrap()
                .push(format!("{}:iter:{iteration}", self.tag));
        }

        fn run_before_pass(&mut self, pass_name: &str, _module: &Module) {
            self.events
                .lock()
                .unwrap()
                .push(format!("{}:before:{pass_name}", self.tag));
        }

        fn run_after_pass(&mut self, pass_name: &str, _module: &Module, result: &PassResult) {
            self.events
                .lock()
                .unwrap()
                .push(format!("{}:after:{pass_name}:{}", self.tag, result.changed));
        }

        fn run_after_pass_failed(
            &mut self,
            pass_name: &str,
            _module: &Module,
            err: &anyhow::Error,
        ) {
            self.events
                .lock()
                .unwrap()
                .push(format!("{}:failed:{pass_name}:{err}", self.tag));
        }
    }

    // 1. Hook ordering across multiple instrumentations (before = FIFO, after = LIFO).
    let registry = PassRegistry::with_builtin_passes();
    let mut module = parse_mlir(SAMPLE_MLIR).unwrap();
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut pm = PassManager::from_pipeline_str(&registry, "fold-views,dce").unwrap();
    pm.add_instrumentation(RecordingInst {
        tag: "outer",
        events: Arc::clone(&events),
    })
    .add_instrumentation(RecordingInst {
        tag: "inner",
        events: Arc::clone(&events),
    });

    pm.run(&mut module).unwrap();
    assert_eq!(
        *events.lock().unwrap(),
        vec![
            "outer:iter:0",
            "inner:iter:0",
            "outer:before:fold-views",
            "inner:before:fold-views",
            "inner:after:fold-views:true",
            "outer:after:fold-views:true",
            "outer:before:dce",
            "inner:before:dce",
            "inner:after:dce:false",
            "outer:after:dce:false",
        ]
    );

    // 2. Failure callback when a pass returns Err.
    struct FailingPass;
    impl Pass for FailingPass {
        fn name(&self) -> &'static str {
            "failing-pass"
        }
        fn description(&self) -> &'static str {
            "always fails"
        }
        fn run(&mut self, _module: &mut Module) -> anyhow::Result<PassResult> {
            anyhow::bail!("synthetic failure")
        }
    }

    let fail_events = Arc::new(Mutex::new(Vec::new()));
    let mut fail_pm = PassManager::new().add_pass(FailingPass);
    fail_pm
        .add_instrumentation(RecordingInst {
            tag: "outer",
            events: Arc::clone(&fail_events),
        })
        .add_instrumentation(RecordingInst {
            tag: "inner",
            events: Arc::clone(&fail_events),
        });
    let mut module2 = parse_mlir(SAMPLE_MLIR).unwrap();
    assert!(fail_pm.run(&mut module2).is_err());
    let recorded = fail_events.lock().unwrap().clone();
    assert_eq!(recorded[0], "outer:iter:0");
    assert_eq!(recorded[1], "inner:iter:0");
    assert_eq!(recorded[2], "outer:before:failing-pass");
    assert_eq!(recorded[3], "inner:before:failing-pass");
    assert!(recorded[4].starts_with("inner:failed:failing-pass:"));
    assert!(recorded[5].starts_with("outer:failed:failing-pass:"));
    assert_eq!(recorded.len(), 6);

    // 3. Failure callback when post-pass verify_strict() fails.
    let bad_mlir = r#"
module @bad_call {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %y = func.call @missing_callee(%x) : (tensor<4xf32>) -> tensor<4xf32>
    return %y : tensor<4xf32>
  }
}
"#;
    let verify_events = Arc::new(Mutex::new(Vec::new()));
    let mut verify_pm = PassManager::from_pipeline_str(&registry, "dce").unwrap();
    verify_pm.add_instrumentation(RecordingInst {
        tag: "v",
        events: Arc::clone(&verify_events),
    });
    let mut bad_mod = parse_mlir(bad_mlir).unwrap();
    assert!(verify_pm.run(&mut bad_mod).is_err());
    let v_events = verify_events.lock().unwrap().clone();
    assert_eq!(v_events[0], "v:iter:0");
    assert_eq!(v_events[1], "v:before:dce");
    assert!(v_events[2].contains("v:failed:dce:IR verification failed after pass `dce`"));
    assert_eq!(v_events.len(), 3);
}

#[test]
fn test_ir_printing_and_timing_instrumentations() {
    use castforge::passes::{
        IrPrintConfig, IrPrintingInstrumentation, PassTelemetry, PassTimingInstrumentation,
        format_pass_timing_table,
    };
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    struct SharedWriter(Arc<Mutex<Vec<u8>>>);
    impl Write for SharedWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let registry = PassRegistry::with_builtin_passes();

    // 1. Filtered before/after printing with generic form + PassTimingInstrumentation.
    let buf = Arc::new(Mutex::new(Vec::new()));
    let telemetry_buf = Arc::new(Mutex::new(Vec::new()));
    let mut pm = PassManager::from_pipeline_str(&registry, "fold-views,cse,dce").unwrap();
    pm.add_instrumentation(IrPrintingInstrumentation::new(
        SharedWriter(Arc::clone(&buf)),
        IrPrintConfig {
            print_before: vec!["cse".to_string()],
            print_after: vec!["cse".to_string()],
            print_options: PrintOptions {
                generic_form: true,
                print_locations: false,
                ..PrintOptions::default()
            },
            ..IrPrintConfig::default()
        },
    ))
    .add_instrumentation(PassTimingInstrumentation::new(Arc::clone(&telemetry_buf)));

    let mut module = parse_mlir(SAMPLE_MLIR).unwrap();
    pm.run(&mut module).unwrap();

    let dumped = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
    assert!(dumped.contains("// -----// IR Dump Before cse //----- //"));
    assert!(dumped.contains("// -----// IR Dump After cse //----- //"));
    assert!(!dumped.contains("IR Dump Before fold-views"));
    assert!(!dumped.contains("IR Dump After dce"));
    assert!(dumped.contains("\"stablehlo.add\""));

    let records = telemetry_buf.lock().unwrap().clone();
    assert_eq!(records.len(), 3);
    assert_eq!(records[0].pass_name, "fold-views");
    assert_eq!(records[1].pass_name, "cse");
    assert_eq!(records[2].pass_name, "dce");
    let json = PassManager::telemetry_to_json(&records).unwrap();
    let parsed: Vec<PassTelemetry> = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.len(), 3);
    let table = format_pass_timing_table(&records);
    assert!(table.contains("CastForge Pass Execution Timing"));
    assert!(table.contains("fold-views"));
    assert!(table.contains("Total"));

    // 2. print_after_change prints only passes that changed IR.
    let change_buf = Arc::new(Mutex::new(Vec::new()));
    let mut change_pm = PassManager::from_pipeline_str(&registry, "fold-views,fold-views").unwrap();
    change_pm.add_instrumentation(IrPrintingInstrumentation::new(
        SharedWriter(Arc::clone(&change_buf)),
        IrPrintConfig {
            print_after_change: true,
            ..IrPrintConfig::default()
        },
    ));
    let mut module2 = parse_mlir(SAMPLE_MLIR).unwrap();
    change_pm.run(&mut module2).unwrap();
    let change_dumped = String::from_utf8(change_buf.lock().unwrap().clone()).unwrap();
    assert_eq!(
        change_dumped
            .matches("// -----// IR Dump After fold-views //----- //")
            .count(),
        1
    );
}

#[test]
fn test_hook_order_across_run_modes_and_prefix_hooks() {
    use castforge::ir::Module;
    use castforge::passes::{Pass, PassInstrumentation, PassResult, PassTimingInstrumentation};
    use std::sync::{Arc, Mutex};

    struct RecordingInst {
        tag: &'static str,
        events: Arc<Mutex<Vec<String>>>,
    }

    impl PassInstrumentation for RecordingInst {
        fn run_before_iteration(&mut self, iteration: usize) {
            self.events
                .lock()
                .unwrap()
                .push(format!("{}:iter:{iteration}", self.tag));
        }

        fn run_before_pass(&mut self, pass_name: &str, _module: &Module) {
            self.events
                .lock()
                .unwrap()
                .push(format!("{}:before:{pass_name}", self.tag));
        }

        fn run_after_pass(&mut self, pass_name: &str, _module: &Module, result: &PassResult) {
            self.events
                .lock()
                .unwrap()
                .push(format!("{}:after:{pass_name}:{}", self.tag, result.changed));
        }

        fn run_after_pass_failed(
            &mut self,
            pass_name: &str,
            _module: &Module,
            err: &anyhow::Error,
        ) {
            self.events
                .lock()
                .unwrap()
                .push(format!("{}:failed:{pass_name}:{err}", self.tag));
        }
    }

    struct FailingPass;
    impl Pass for FailingPass {
        fn name(&self) -> &'static str {
            "failing-pass"
        }
        fn description(&self) -> &'static str {
            "always fails"
        }
        fn run(&mut self, _module: &mut Module) -> anyhow::Result<PassResult> {
            anyhow::bail!("synthetic failure")
        }
    }

    struct NoopPass;
    impl Pass for NoopPass {
        fn name(&self) -> &'static str {
            "noop-pass"
        }
        fn description(&self) -> &'static str {
            "no-op pass"
        }
        fn run(&mut self, _module: &mut Module) -> anyhow::Result<PassResult> {
            Ok(PassResult::unchanged(self.name()))
        }
    }

    struct SleepAfterPassInst(std::time::Duration);
    impl PassInstrumentation for SleepAfterPassInst {
        fn run_after_pass(&mut self, _pass_name: &str, _module: &Module, _result: &PassResult) {
            std::thread::sleep(self.0);
        }
    }

    #[derive(Copy, Clone, Debug)]
    enum Mode {
        Run,
        Trace,
        Telemetry,
    }

    let exec_mode = |pm: &mut PassManager, module: &mut Module, mode: Mode| -> anyhow::Result<()> {
        match mode {
            Mode::Run => pm.run(module).map(|_| ()),
            Mode::Trace => pm.run_with_trace(module).map(|_| ()),
            Mode::Telemetry => pm.run_with_telemetry(module).map(|_| ()),
        }
    };

    let registry = PassRegistry::with_builtin_passes();
    let bad_mlir = r#"
module @bad_call_modes {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %y = func.call @missing_callee(%x) : (tensor<4xf32>) -> tensor<4xf32>
    return %y : tensor<4xf32>
  }
}
"#;

    let expected_success = vec![
        "outer:iter:0",
        "inner:iter:0",
        "outer:before:fold-views",
        "inner:before:fold-views",
        "inner:after:fold-views:true",
        "outer:after:fold-views:true",
        "outer:before:dce",
        "inner:before:dce",
        "inner:after:dce:false",
        "outer:after:dce:false",
    ];

    for mode in [Mode::Run, Mode::Trace, Mode::Telemetry] {
        // 1. Success hook order: before FIFO, after LIFO.
        let mut module = parse_mlir(SAMPLE_MLIR).unwrap();
        let events = Arc::new(Mutex::new(Vec::new()));
        let mut pm = PassManager::from_pipeline_str(&registry, "fold-views,dce").unwrap();
        pm.add_instrumentation(RecordingInst {
            tag: "outer",
            events: Arc::clone(&events),
        })
        .add_instrumentation(RecordingInst {
            tag: "inner",
            events: Arc::clone(&events),
        });
        exec_mode(&mut pm, &mut module, mode).unwrap();
        assert_eq!(*events.lock().unwrap(), expected_success, "mode={mode:?}");

        // 2. Pass failure hook order: failed LIFO.
        let mut fail_mod = parse_mlir(SAMPLE_MLIR).unwrap();
        let fail_events = Arc::new(Mutex::new(Vec::new()));
        let mut fail_pm = PassManager::new().add_pass(FailingPass);
        fail_pm
            .add_instrumentation(RecordingInst {
                tag: "outer",
                events: Arc::clone(&fail_events),
            })
            .add_instrumentation(RecordingInst {
                tag: "inner",
                events: Arc::clone(&fail_events),
            });
        assert!(exec_mode(&mut fail_pm, &mut fail_mod, mode).is_err());
        let recorded = fail_events.lock().unwrap().clone();
        assert_eq!(recorded.len(), 6, "mode={mode:?}");
        assert_eq!(recorded[0], "outer:iter:0");
        assert_eq!(recorded[1], "inner:iter:0");
        assert_eq!(recorded[2], "outer:before:failing-pass");
        assert_eq!(recorded[3], "inner:before:failing-pass");
        assert!(recorded[4].starts_with("inner:failed:failing-pass:Pass `failing-pass` failed"));
        assert!(recorded[5].starts_with("outer:failed:failing-pass:Pass `failing-pass` failed"));

        // 3. Strict IR verification failure hook order: failed LIFO.
        let mut bad_mod = parse_mlir(bad_mlir).unwrap();
        let verify_events = Arc::new(Mutex::new(Vec::new()));
        let mut verify_pm = PassManager::from_pipeline_str(&registry, "dce").unwrap();
        verify_pm
            .add_instrumentation(RecordingInst {
                tag: "outer",
                events: Arc::clone(&verify_events),
            })
            .add_instrumentation(RecordingInst {
                tag: "inner",
                events: Arc::clone(&verify_events),
            });
        assert!(exec_mode(&mut verify_pm, &mut bad_mod, mode).is_err());
        let v_events = verify_events.lock().unwrap().clone();
        assert_eq!(v_events.len(), 6, "mode={mode:?}");
        assert_eq!(v_events[0], "outer:iter:0");
        assert_eq!(v_events[1], "inner:iter:0");
        assert_eq!(v_events[2], "outer:before:dce");
        assert_eq!(v_events[3], "inner:before:dce");
        assert!(v_events[4].contains("inner:failed:dce:IR verification failed after pass `dce`"));
        assert!(v_events[5].contains("outer:failed:dce:IR verification failed after pass `dce`"));
    }

    // 4. run_prefix dispatches hooks in standard order (0 emits none, 1 emits before/after).
    let prefix_events = Arc::new(Mutex::new(Vec::new()));
    let mut prefix_pm = PassManager::new().add_pass(NoopPass).add_pass(FailingPass);
    prefix_pm.add_instrumentation(RecordingInst {
        tag: "prefix",
        events: Arc::clone(&prefix_events),
    });
    let sample_mod = parse_mlir(SAMPLE_MLIR).unwrap();
    let (_m0, h0) = prefix_pm.run_prefix(&sample_mod, 0).unwrap();
    assert!(h0.is_empty());
    assert!(prefix_events.lock().unwrap().is_empty());
    let (_m1, h1) = prefix_pm.run_prefix(&sample_mod, 1).unwrap();
    assert_eq!(h1.len(), 1);
    assert_eq!(
        *prefix_events.lock().unwrap(),
        vec![
            "prefix:iter:0",
            "prefix:before:noop-pass",
            "prefix:after:noop-pass:false",
        ]
    );

    // 5. run_with_telemetry elapsed_us excludes verification & after-pass hooks,
    //    while PassTimingInstrumentation continues to measure across them.
    let mut tel_mod = parse_mlir(SAMPLE_MLIR).unwrap();
    let inst_records = Arc::new(Mutex::new(Vec::new()));
    let mut tel_pm = PassManager::new().add_pass(NoopPass);
    tel_pm
        .add_instrumentation(PassTimingInstrumentation::new(Arc::clone(&inst_records)))
        .add_instrumentation(SleepAfterPassInst(std::time::Duration::from_millis(15)));
    let telemetry = tel_pm.run_with_telemetry(&mut tel_mod).unwrap();
    assert_eq!(telemetry.len(), 1);
    let inst_timing = inst_records.lock().unwrap();
    assert_eq!(inst_timing.len(), 1);
    assert!(telemetry[0].elapsed_us < 10_000);
    assert!(inst_timing[0].elapsed_us >= 15_000);
    assert!(telemetry[0].elapsed_us < inst_timing[0].elapsed_us);
}

#[test]
fn test_run_prefix_and_failure_instrumentation_capture_ir_and_timing() {
    use castforge::passes::{
        IrPrintConfig, IrPrintingInstrumentation, Pass, PassResult, PassTelemetry,
        PassTimingInstrumentation, format_pass_timing_table,
    };
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    struct SharedWriter(Arc<Mutex<Vec<u8>>>);
    impl Write for SharedWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    struct FailingPass;
    impl Pass for FailingPass {
        fn name(&self) -> &'static str {
            "failing-test-pass"
        }
        fn description(&self) -> &'static str {
            "Always returns an error"
        }
        fn run(&mut self, _module: &mut castforge::ir::Module) -> anyhow::Result<PassResult> {
            anyhow::bail!("simulated pass error")
        }
    }

    let registry = PassRegistry::with_builtin_passes();
    let module = parse_mlir(SAMPLE_MLIR).unwrap();

    // 1. PassManager::run_prefix invokes registered IR printing and timing instrumentations.
    let prefix_ir = Arc::new(Mutex::new(Vec::new()));
    let prefix_tel = Arc::new(Mutex::new(Vec::new()));
    let mut prefix_pm = PassManager::from_pipeline_str(&registry, "fold-views,cse,dce").unwrap();
    prefix_pm
        .add_instrumentation(IrPrintingInstrumentation::new(
            SharedWriter(Arc::clone(&prefix_ir)),
            IrPrintConfig {
                print_after_all: true,
                ..IrPrintConfig::default()
            },
        ))
        .add_instrumentation(PassTimingInstrumentation::new(Arc::clone(&prefix_tel)));
    let (_out_mod, prefix_res) = prefix_pm.run_prefix(&module, 2).unwrap();
    assert_eq!(prefix_res.len(), 2);
    let prefix_dumped = String::from_utf8(prefix_ir.lock().unwrap().clone()).unwrap();
    assert!(prefix_dumped.contains("// -----// IR Dump After fold-views //----- //"));
    assert!(prefix_dumped.contains("// -----// IR Dump After cse //----- //"));
    assert!(!prefix_dumped.contains("IR Dump After dce"));
    let prefix_records = prefix_tel.lock().unwrap().clone();
    assert_eq!(prefix_records.len(), 2);
    assert_eq!(prefix_records[0].pass_name, "fold-views");
    assert_eq!(prefix_records[1].pass_name, "cse");
    assert!(!prefix_records[0].failed && !prefix_records[1].failed);

    // 2. Failing pass dumps failing IR banner and records failing PassTelemetry entry.
    let fail_ir = Arc::new(Mutex::new(Vec::new()));
    let fail_tel = Arc::new(Mutex::new(Vec::new()));
    let mut fail_pm = PassManager::from_pipeline_str(&registry, "dce").unwrap();
    fail_pm.push_boxed(Box::new(FailingPass));
    fail_pm
        .add_instrumentation(IrPrintingInstrumentation::new(
            SharedWriter(Arc::clone(&fail_ir)),
            IrPrintConfig {
                print_after_all: true,
                ..IrPrintConfig::default()
            },
        ))
        .add_instrumentation(PassTimingInstrumentation::new(Arc::clone(&fail_tel)));
    let mut fail_mod = module.clone();
    let err = fail_pm.run(&mut fail_mod).unwrap_err();
    assert!(format!("{err:#}").contains("simulated pass error"));

    let fail_dumped = String::from_utf8(fail_ir.lock().unwrap().clone()).unwrap();
    assert!(fail_dumped.contains("// -----// IR Dump After dce //----- //"));
    assert!(fail_dumped.contains("// -----// IR Dump After failing-test-pass Failed //----- //"));
    assert!(fail_dumped.contains("module @test_mod"));

    let fail_records = fail_tel.lock().unwrap().clone();
    assert_eq!(fail_records.len(), 2);
    assert_eq!(fail_records[0].pass_name, "dce");
    assert!(!fail_records[0].failed);
    assert_eq!(fail_records[1].pass_name, "failing-test-pass");
    assert!(fail_records[1].failed);
    assert_eq!(
        fail_records[1].live_ops_before,
        fail_records[1].live_ops_after
    );
    let table = format_pass_timing_table(&fail_records);
    assert!(table.contains("failing-test-pass"));
    assert!(table.contains("FAILED"));

    // 3. Inactive IR print filter does not dump on failure.
    let filtered_ir = Arc::new(Mutex::new(Vec::new()));
    let mut filtered_pm = PassManager::new();
    filtered_pm.push_boxed(Box::new(FailingPass));
    filtered_pm.add_instrumentation(IrPrintingInstrumentation::new(
        SharedWriter(Arc::clone(&filtered_ir)),
        IrPrintConfig {
            print_after: vec!["dce".to_string()],
            ..IrPrintConfig::default()
        },
    ));
    let mut filtered_mod = module;
    assert!(filtered_pm.run(&mut filtered_mod).is_err());
    assert!(filtered_ir.lock().unwrap().is_empty());

    // 4. Backward compatibility: PassTelemetry JSON without `failed` deserializes as false.
    let legacy_json = r#"[{
        "iteration": 0,
        "pass_name": "dce",
        "tier": "rewrite",
        "changed": false,
        "elapsed_us": 12,
        "live_ops_before": 4,
        "live_ops_after": 4,
        "ops_created": 0,
        "ops_modified": 0,
        "ops_removed": 0
    }]"#;
    let parsed: Vec<PassTelemetry> = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(parsed.len(), 1);
    assert!(!parsed[0].failed);
}

#[test]
fn test_schedule_min_memory_exact_equivalence_and_edge_cases() {
    use castforge::ir::{Module, OpId, ValueDef, ValueId};
    use std::collections::{HashMap, HashSet};

    fn ref_collect_op_operands(module: &Module, op_id: OpId) -> Vec<ValueId> {
        let mut vals = Vec::new();
        let Some(op) = module.ops.get(op_id) else {
            return vals;
        };
        vals.extend(op.operands.iter().copied());
        let mut region_stack = op.regions.clone();
        while let Some(reg_id) = region_stack.pop() {
            let Some(reg) = module.regions.get(reg_id) else {
                continue;
            };
            for &blk_id in &reg.blocks {
                let Some(blk) = module.blocks.get(blk_id) else {
                    continue;
                };
                for &inner_op_id in &blk.ops {
                    if let Some(inner_op) = module.ops.get(inner_op_id) {
                        vals.extend(inner_op.operands.iter().copied());
                        region_stack.extend(inner_op.regions.iter().copied());
                    }
                }
            }
        }
        vals
    }

    fn ref_val_bytes(module: &Module, val_id: ValueId) -> i64 {
        module.values[val_id]
            .ty
            .as_tensor()
            .and_then(|t| {
                let elems = t.num_elements()?;
                Some(((elems.max(1) * (t.dtype.bit_width() as i64)) + 7) / 8)
            })
            .unwrap_or(4)
    }

    // Reference implementation matching the original O(N^2 log N) scheduler.
    fn reference_schedule_min_memory(module: &Module, orig_ops: &[OpId]) -> Vec<OpId> {
        let block_op_set: HashSet<OpId> = orig_ops.iter().copied().collect();
        let mut non_term_ops: Vec<OpId> = Vec::new();
        let mut terminators: Vec<OpId> = Vec::new();
        for &op_id in orig_ops {
            let is_term = module
                .ops
                .get(op_id)
                .is_some_and(|o| o.is_op("func", "return") || o.is_op("stablehlo", "return"));
            if is_term {
                terminators.push(op_id);
            } else {
                non_term_ops.push(op_id);
            }
        }

        let mut in_degree: HashMap<OpId, usize> = HashMap::new();
        let mut users: HashMap<OpId, Vec<OpId>> = HashMap::new();
        let mut remaining_uses: HashMap<ValueId, usize> = HashMap::new();

        for &op_id in &non_term_ops {
            in_degree.insert(op_id, 0);
            if module.ops.contains_key(op_id) {
                let mut preds: HashSet<OpId> = HashSet::new();
                for v in ref_collect_op_operands(module, op_id) {
                    *remaining_uses.entry(v).or_insert(0) += 1;
                    if let ValueDef::OpResult { op: prod_op, .. } = module.values[v].def
                        && block_op_set.contains(&prod_op)
                        && prod_op != op_id
                    {
                        preds.insert(prod_op);
                    }
                }
                if let Some(deg) = in_degree.get_mut(&op_id) {
                    *deg = preds.len();
                }
                for p in preds {
                    users.entry(p).or_default().push(op_id);
                }
            }
        }
        for &term_id in &terminators {
            for v in ref_collect_op_operands(module, term_id) {
                *remaining_uses.entry(v).or_insert(0) += 1;
            }
        }

        let orig_pos: HashMap<OpId, usize> = non_term_ops
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();
        let mut ready: Vec<OpId> = non_term_ops
            .iter()
            .copied()
            .filter(|id| in_degree.get(id).copied().unwrap_or(0) == 0)
            .collect();
        let mut scheduled: Vec<OpId> = Vec::with_capacity(orig_ops.len());

        while !ready.is_empty() {
            ready.sort_by_key(|&op_id| {
                let op = &module.ops[op_id];
                let is_const = op.is_op("stablehlo", "constant");
                let alloc_bytes: i64 = if is_const {
                    0
                } else {
                    op.results.iter().map(|&r| ref_val_bytes(module, r)).sum()
                };
                let mut freed_bytes: i64 = 0;
                for v in ref_collect_op_operands(module, op_id) {
                    if remaining_uses.get(&v).copied().unwrap_or(0) == 1 {
                        freed_bytes += ref_val_bytes(module, v);
                    }
                }
                let net_delta = alloc_bytes - freed_bytes;
                let const_rank = i32::from(!is_const);
                (
                    const_rank,
                    net_delta,
                    orig_pos.get(&op_id).copied().unwrap_or(0),
                )
            });

            let chosen = ready.remove(0);
            scheduled.push(chosen);

            for v in ref_collect_op_operands(module, chosen) {
                if let Some(cnt) = remaining_uses.get_mut(&v) {
                    *cnt = cnt.saturating_sub(1);
                }
            }
            if let Some(succs) = users.get(&chosen) {
                for &succ in succs {
                    if let Some(deg) = in_degree.get_mut(&succ) {
                        *deg = deg.saturating_sub(1);
                        if *deg == 0 {
                            ready.push(succ);
                        }
                    }
                }
            }
        }

        for &op_id in &non_term_ops {
            if !scheduled.contains(&op_id) {
                scheduled.push(op_id);
            }
        }
        scheduled.extend(terminators);
        scheduled
    }

    fn assert_matches_reference(module: &Module, pipeline: &str) {
        let expected: Vec<_> = module
            .blocks
            .keys()
            .filter_map(|blk| {
                let ops = module.block_ops(blk);
                (ops.len() > 1).then(|| (blk, reference_schedule_min_memory(module, &ops)))
            })
            .collect();

        let registry = PassRegistry::with_builtin_passes();
        let mut actual_mod = module.clone();
        let mut pm = PassManager::from_pipeline_str(&registry, pipeline).unwrap();
        let r1 = pm.run(&mut actual_mod).unwrap();
        assert!(r1[0].changed);

        for (blk, exp_ops) in &expected {
            assert_eq!(actual_mod.block_ops(*blk), *exp_ops);
        }
        assert!(print_mlir(&actual_mod).contains("castforge.min_memory_scheduled = true"));

        let r2 = pm.run(&mut actual_mod).unwrap();
        assert!(!r2[0].changed);
    }

    // 1. Constants, shared operands (3->2->1 lazy updates), duplicate operands (2->1->0 & 3->2->1),
    //    varied tensor byte sizes, tie-breaking, and nested regions capturing outer values.
    let complex_mlir = r#"
module @min_mem_complex {
  func.func @main(%x: tensor<16xf32>, %y: tensor<16xf32>) -> tensor<16xf32> {
    %c_large = stablehlo.constant dense<1.0> : tensor<64xf32>
    %c_small = stablehlo.constant dense<2.0> : tensor<16xf32>
    %dup_self = stablehlo.add %x, %x : tensor<16xf32>
    %shared = stablehlo.multiply %x, %y : tensor<16xf32>
    %dup_three = stablehlo.add %shared, %shared : tensor<16xf32>
    %big_use = stablehlo.abs %c_large : tensor<64xf32>
    %big_use2 = stablehlo.negate %big_use : tensor<64xf32>
    %big_slice = stablehlo.slice %big_use2 [0:16] : (tensor<64xf32>) -> tensor<16xf32>
    %late_shared = stablehlo.add %shared, %c_small : tensor<16xf32>
    %loop_out = stablehlo.while %dup_self : (tensor<16xf32>) -> tensor<16xf32> {
      ^bb0(%w: tensor<16xf32>):
        %inner_add = stablehlo.add %w, %late_shared : tensor<16xf32>
        %inner_mul = stablehlo.multiply %inner_add, %dup_three : tensor<16xf32>
        stablehlo.return %inner_mul : tensor<16xf32>
    }
    %merged = stablehlo.add %loop_out, %big_slice : tensor<16xf32>
    %final_val = stablehlo.add %merged, %y : tensor<16xf32>
    func.return %final_val : tensor<16xf32>
  }
}
"#;
    let complex_mod = parse_mlir(complex_mlir).unwrap();
    complex_mod.verify().unwrap();
    assert_matches_reference(&complex_mod, "topological-sort(schedule=min_memory)");
    assert_matches_reference(&complex_mod, "canonicalize(mode=min_memory)");

    // 2. Cyclic / malformed block fallback preserves unscheduled ops in original order
    //    before terminators (run pass directly since cyclic IR intentionally fails SSA verify).
    let mut cyclic_mod = parse_mlir(
        "module @cyclic {\n  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n    \
         %a = stablehlo.add %x, %x : tensor<4xf32>\n    \
         %b = stablehlo.multiply %a, %x : tensor<4xf32>\n    \
         %c = stablehlo.constant dense<1.0> : tensor<4xf32>\n    \
         func.return %b : tensor<4xf32>\n  }\n}\n",
    )
    .unwrap();
    let fn_id = cyclic_mod.functions()[0];
    let blk_id = cyclic_mod.regions[cyclic_mod.ops[fn_id].regions[0]].blocks[0];
    let ops = cyclic_mod.block_ops(blk_id);
    let op_a = ops[0];
    let op_b = ops[1];
    let res_b = cyclic_mod.ops[op_b].results[0];
    cyclic_mod.ops[op_a].operands[1] = res_b;
    let expected_cyclic = reference_schedule_min_memory(&cyclic_mod, &cyclic_mod.block_ops(blk_id));
    let mut topo_pass = castforge::passes::TopologicalSortPass {
        mode: "min_memory".to_string(),
    };
    castforge::passes::Pass::run(&mut topo_pass, &mut cyclic_mod).unwrap();
    assert_eq!(cyclic_mod.block_ops(blk_id), expected_cyclic);
}

#[test]
fn test_schedule_min_memory_scaling_8_to_64_layers() {
    use std::fmt::Write as _;
    use std::time::Instant;

    fn build_synthetic_llama_mlir(layers: usize) -> String {
        let mut s = String::new();
        s.push_str(
            "module @synth_llama {\n  func.func @main(%h0: tensor<4x64xf32>) \
             -> tensor<4x64xf32> {\n",
        );
        for l in 0..layers {
            let prev = format!("%h{l}");
            let next = format!("%h{}", l + 1);
            let _ = writeln!(
                s,
                "    %wq_{l} = stablehlo.constant dense<0.1> : tensor<64x64xf32>\n    \
                 %wk_{l} = stablehlo.constant dense<0.2> : tensor<64x64xf32>\n    \
                 %wv_{l} = stablehlo.constant dense<0.3> : tensor<64x64xf32>\n    \
                 %wo_{l} = stablehlo.constant dense<0.4> : tensor<64x64xf32>\n    \
                 %wg_{l} = stablehlo.constant dense<0.5> : tensor<64x64xf32>\n    \
                 %wu_{l} = stablehlo.constant dense<0.6> : tensor<64x64xf32>\n    \
                 %wd_{l} = stablehlo.constant dense<0.7> : tensor<64x64xf32>\n    \
                 %eps_{l} = stablehlo.constant dense<1.0e-5> : tensor<4x64xf32>\n    \
                 %sq_{l} = stablehlo.multiply {prev}, {prev} : tensor<4x64xf32>\n    \
                 %norm_{l} = stablehlo.add %sq_{l}, %eps_{l} : tensor<4x64xf32>\n    \
                 %n_{l} = stablehlo.multiply {prev}, %norm_{l} : tensor<4x64xf32>\n    \
                 %q_{l} = stablehlo.dot_general %n_{l}, %wq_{l}, \
                   contracting_dims = [1] x [0] : (tensor<4x64xf32>, tensor<64x64xf32>) \
                   -> tensor<4x64xf32>\n    \
                 %k_{l} = stablehlo.dot_general %n_{l}, %wk_{l}, \
                   contracting_dims = [1] x [0] : (tensor<4x64xf32>, tensor<64x64xf32>) \
                   -> tensor<4x64xf32>\n    \
                 %v_{l} = stablehlo.dot_general %n_{l}, %wv_{l}, \
                   contracting_dims = [1] x [0] : (tensor<4x64xf32>, tensor<64x64xf32>) \
                   -> tensor<4x64xf32>\n    \
                 %qk_{l} = stablehlo.add %q_{l}, %k_{l} : tensor<4x64xf32>\n    \
                 %att_{l} = stablehlo.multiply %qk_{l}, %v_{l} : tensor<4x64xf32>\n    \
                 %o_{l} = stablehlo.dot_general %att_{l}, %wo_{l}, \
                   contracting_dims = [1] x [0] : (tensor<4x64xf32>, tensor<64x64xf32>) \
                   -> tensor<4x64xf32>\n    \
                 %res1_{l} = stablehlo.add {prev}, %o_{l} : tensor<4x64xf32>\n    \
                 %g_{l} = stablehlo.dot_general %res1_{l}, %wg_{l}, \
                   contracting_dims = [1] x [0] : (tensor<4x64xf32>, tensor<64x64xf32>) \
                   -> tensor<4x64xf32>\n    \
                 %u_{l} = stablehlo.dot_general %res1_{l}, %wu_{l}, \
                   contracting_dims = [1] x [0] : (tensor<4x64xf32>, tensor<64x64xf32>) \
                   -> tensor<4x64xf32>\n    \
                 %act_{l} = stablehlo.tanh %g_{l} : tensor<4x64xf32>\n    \
                 %mlp_{l} = stablehlo.multiply %act_{l}, %u_{l} : tensor<4x64xf32>\n    \
                 %down_{l} = stablehlo.dot_general %mlp_{l}, %wd_{l}, \
                   contracting_dims = [1] x [0] : (tensor<4x64xf32>, tensor<64x64xf32>) \
                   -> tensor<4x64xf32>\n    \
                 {next} = stablehlo.add %res1_{l}, %down_{l} : tensor<4x64xf32>"
            );
        }
        let _ = writeln!(s, "    func.return %h{layers} : tensor<4x64xf32>\n  }}\n}}");
        s
    }

    let registry = PassRegistry::with_builtin_passes();
    let mod_8 = parse_mlir(&build_synthetic_llama_mlir(8)).unwrap();
    let mod_64 = parse_mlir(&build_synthetic_llama_mlir(64)).unwrap();

    // Warmup + verify idempotency on 64 layers.
    let mut pm =
        PassManager::from_pipeline_str(&registry, "canonicalize(mode=min_memory)").unwrap();
    let mut check_64 = mod_64.clone();
    let r1 = pm.run(&mut check_64).unwrap();
    assert!(r1[0].changed);
    check_64.verify().unwrap();
    let r2 = pm.run(&mut check_64).unwrap();
    assert!(!r2[0].changed);

    // Measure median of 5 runs for 8 layers vs 64 layers (scheduler only, no per-pass verify).
    let measure_median_us = |base: &castforge::ir::Module| -> u128 {
        use castforge::passes::Pass;
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let mut m = base.clone();
            let mut pass = castforge::passes::TopologicalSortPass {
                mode: "min_memory".to_string(),
            };
            let t0 = Instant::now();
            let _ = pass.run(&mut m).unwrap();
            let elapsed = t0.elapsed().as_micros();
            m.verify().unwrap();
            samples.push(elapsed);
        }
        samples.sort_unstable();
        samples[samples.len() / 2]
    };

    let t8 = measure_median_us(&mod_8).max(1);
    let t64 = measure_median_us(&mod_64);
    let ratio = (t64 as f64) / (t8 as f64);
    assert!(
        ratio < 20.0,
        "expected near-linear scaling from 8 to 64 layers, got {ratio:.2}x \
         (8L={t8}us, 64L={t64}us)"
    );
}

#[test]
fn test_sink_transpose_through_broadcast_in_dim() {
    use castforge::passes::Pass;

    let mlir = r#"
module @sink_bcast {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<3x4x2xf32> {
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<2x4xf32>) -> tensor<4x2xf32>
    %b = stablehlo.broadcast_in_dim %t, dims = [1, 2]
      : (tensor<4x2xf32>) -> tensor<3x4x2xf32>
    func.return %b : tensor<3x4x2xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).unwrap();
    let mut pass = castforge::passes::SinkTransposesPass;
    let res = pass.run(&mut module).unwrap();
    assert!(
        res.changed,
        "expected transpose to sink past broadcast_in_dim"
    );
    module.verify().unwrap();

    let printed = print_mlir(&module);
    let bcast_pos = printed
        .find("stablehlo.broadcast_in_dim")
        .expect("broadcast");
    let trans_pos = printed.find("stablehlo.transpose").expect("transpose");
    assert!(
        bcast_pos < trans_pos,
        "expected broadcast_in_dim before transpose after sinking:\n{printed}"
    );
}

#[test]
fn test_fuse_gemm_dequant_with_bias_relu_and_residual() {
    use castforge::passes::Pass;

    // 1. dot_general(x, uniform_dequantize(w_q)) + bias + ReLU
    let relu_mlir = r#"
module @qmatmul_relu {
  func.func @main(
    %x: tensor<2x4xf32>,
    %wq: tensor<4x4x!quant.uniform<i8:f32, 0.5:0>>,
    %bias: tensor<2x4xf32>
  ) -> tensor<2x4xf32> {
    %w = stablehlo.uniform_dequantize %wq
      : (tensor<4x4x!quant.uniform<i8:f32, 0.5:0>>) -> tensor<4x4xf32>
    %mm = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %biased = stablehlo.add %mm, %bias : tensor<2x4xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<2x4xf32>
    %out = stablehlo.maximum %biased, %zero : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    let mut mod_relu = parse_mlir(relu_mlir).unwrap();
    let res_relu = castforge::passes::FuseGemmPass::default()
        .run(&mut mod_relu)
        .unwrap();
    assert!(res_relu.changed);
    mod_relu.verify().unwrap();
    let p_relu = print_mlir(&mod_relu);
    assert!(
        p_relu.contains("castforge.fused_qmatmul"),
        "expected fused_qmatmul for bias+relu:\n{p_relu}"
    );
    assert!(
        !p_relu.contains("stablehlo.uniform_dequantize"),
        "expected uniform_dequantize to be fused away:\n{p_relu}"
    );

    // 2. dot_general(x, uniform_dequantize(w_q)) + residual
    let res_mlir = r#"
module @qmatmul_res {
  func.func @main(
    %x: tensor<2x4xf32>,
    %wq: tensor<4x4x!quant.uniform<i8:f32, 0.5:0>>,
    %res: tensor<2x4xf32>
  ) -> tensor<2x4xf32> {
    %w = stablehlo.uniform_dequantize %wq
      : (tensor<4x4x!quant.uniform<i8:f32, 0.5:0>>) -> tensor<4x4xf32>
    %mm = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>
    %out = stablehlo.add %mm, %res : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    let mut mod_res = parse_mlir(res_mlir).unwrap();
    let res_out = castforge::passes::FuseGemmPass::default()
        .run(&mut mod_res)
        .unwrap();
    assert!(res_out.changed);
    mod_res.verify().unwrap();
    let p_res = print_mlir(&mod_res);
    assert!(
        p_res.contains("castforge.fused_qmatmul"),
        "expected fused_qmatmul for residual:\n{p_res}"
    );
}

#[test]
fn test_fuse_norm_single_traversal_all_patterns() {
    use castforge::passes::Pass;

    let mlir = r#"
module @norm_all {
  func.func @main(
    %xr: tensor<2x4xf32>,
    %wr: tensor<2x4xf32>,
    %xl: tensor<2x4xf32>,
    %gl: tensor<2x4xf32>,
    %bl: tensor<2x4xf32>,
    %xs: tensor<2x4xf32>,
    %xlog: tensor<2x4xf32>
  ) -> tensor<2x4xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<f32>
    %n = stablehlo.constant dense<4.0> : tensor<2xf32>
    %eps = stablehlo.constant dense<0.00001> : tensor<2xf32>

    // RMSNorm
    %r_sq = stablehlo.multiply %xr, %xr : tensor<2x4xf32>
    %r_sum = stablehlo.reduce(%r_sq init: %z)
      applies stablehlo.add across dimensions = [1]
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %r_mean = stablehlo.divide %r_sum, %n : tensor<2xf32>
    %r_ve = stablehlo.add %r_mean, %eps : tensor<2xf32>
    %r_inv = stablehlo.rsqrt %r_ve : tensor<2xf32>
    %r_b = stablehlo.broadcast_in_dim %r_inv, dims = [0]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    %r_norm = stablehlo.multiply %xr, %r_b : tensor<2x4xf32>
    %r_out = stablehlo.multiply %r_norm, %wr : tensor<2x4xf32>

    // LayerNorm
    %l_sum = stablehlo.reduce(%xl init: %z)
      applies stablehlo.add across dimensions = [1]
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %l_mean = stablehlo.divide %l_sum, %n : tensor<2xf32>
    %l_mb = stablehlo.broadcast_in_dim %l_mean, dims = [0]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    %l_xc = stablehlo.subtract %xl, %l_mb : tensor<2x4xf32>
    %l_sq = stablehlo.multiply %l_xc, %l_xc : tensor<2x4xf32>
    %l_vsum = stablehlo.reduce(%l_sq init: %z)
      applies stablehlo.add across dimensions = [1]
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %l_var = stablehlo.divide %l_vsum, %n : tensor<2xf32>
    %l_ve = stablehlo.add %l_var, %eps : tensor<2xf32>
    %l_inv = stablehlo.rsqrt %l_ve : tensor<2xf32>
    %l_ib = stablehlo.broadcast_in_dim %l_inv, dims = [0]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    %l_norm = stablehlo.multiply %l_xc, %l_ib : tensor<2x4xf32>
    %l_scaled = stablehlo.multiply %l_norm, %gl : tensor<2x4xf32>
    %l_out = stablehlo.add %l_scaled, %bl : tensor<2x4xf32>

    // Softmax
    %s_e = stablehlo.exponential %xs : tensor<2x4xf32>
    %s_sum = stablehlo.reduce(%s_e init: %z)
      applies stablehlo.add across dimensions = [1]
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %s_sb = stablehlo.broadcast_in_dim %s_sum, dims = [0]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    %s_out = stablehlo.divide %s_e, %s_sb : tensor<2x4xf32>

    // LogSoftmax
    %g_e = stablehlo.exponential %xlog : tensor<2x4xf32>
    %g_sum = stablehlo.reduce(%g_e init: %z)
      applies stablehlo.add across dimensions = [1]
      : (tensor<2x4xf32>, tensor<f32>) -> tensor<2xf32>
    %g_sb = stablehlo.broadcast_in_dim %g_sum, dims = [0]
      : (tensor<2xf32>) -> tensor<2x4xf32>
    %g_sm = stablehlo.divide %g_e, %g_sb : tensor<2x4xf32>
    %g_out = stablehlo.log %g_sm : tensor<2x4xf32>

    %t0 = stablehlo.add %r_out, %l_out : tensor<2x4xf32>
    %t1 = stablehlo.add %s_out, %g_out : tensor<2x4xf32>
    %out = stablehlo.add %t0, %t1 : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).unwrap();
    let res = castforge::passes::FuseNormPass::default()
        .run(&mut module)
        .unwrap();
    assert!(res.changed);
    module.verify().unwrap();

    let printed = print_mlir(&module);
    for expected in [
        "castforge.fused_rmsnorm",
        "castforge.fused_layernorm",
        "castforge.fused_softmax",
        "castforge.fused_log_softmax",
    ] {
        assert!(
            printed.contains(expected),
            "missing {expected} after FuseNormPass::default():\n{printed}"
        );
    }
}
