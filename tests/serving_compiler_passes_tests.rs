//! Commercial-readiness serving integration tests covering fusion, shape canonicalization,
//! memory planning, effect chains, LoopIR lowering, and device dtype validation passes.
#![cfg(feature = "serving")]

use castforge::codegen::{BackendRegistry, TargetConfig, evaluate_module, lower_to_loop_ir};
use castforge::ir::{DType, Dim, Location, TensorEntry, TensorType, parse_mlir};
use castforge::passes::{
    DEFAULT_MAX_KERNELS_IN_FUSION_SET, DeviceTargetArch, PassManager, PassRegistry,
    ROWWISE_CHEAP_OP_COST, ROWWISE_EXPENSIVE_OP_COST, anonymize_symbolic_dims,
    await_hanging_effect_chains, compress_splat_constants, defer_allocs_to_first_use,
    elide_redundant_state_transfers, eliminate_implied_dependencies, flatten_elementwise_chains,
    fuse_locations, fuse_reshape_epilogue, fuse_sole_use_prologues, hoist_exec_invariant_ops,
    hoist_symbolic_dim_expressions, is_supported_arch_dtype, legalize_rowwise_reduction_launch,
    mark_cuda_graph_stable_tensors, merge_adjacent_parallel_loops, merge_duplicate_shape_ops,
    merge_identical_functions, plan_concat_in_place, plan_kernel_sequence_fusion,
    promote_narrow_accumulators, reuse_dead_loop_buffers, stamp_fused_provenance,
    validate_target_device_dtypes,
};

#[test]
fn test_strided_nan_check_sanitizer_pass_and_gpu_lowering() {
    // 5 floating-point compute ops (indices 0, 1, 2, 3, 4).
    // With `sanitize-numerics(stride=2,all=true,clamp_max=1024)`, only indices 0, 2, 4
    // (3 out of 5 ops) should receive `castforge.nan_guard`!
    let mlir = r#"
module @strided_nan_check {
  func.func @main(%x: tensor<2x4xf32>, %y: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.add %x, %y : tensor<2x4xf32>
    %1 = stablehlo.multiply %0, %x : tensor<2x4xf32>
    %2 = stablehlo.subtract %1, %y : tensor<2x4xf32>
    %3 = stablehlo.exponential %2 : tensor<2x4xf32>
    %4 = stablehlo.tanh %3 : tensor<2x4xf32>
    func.return %4 : tensor<2x4xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).unwrap();
    let reg = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(
        &reg,
        "sanitize-numerics(stride=2,all=true,clamp_max=1024.0)",
    )
    .unwrap();
    let res = pm.run(&mut module).unwrap();
    assert_eq!(res[0].ops_created, 3);

    let printed = castforge::ir::print_mlir(&module);
    assert!(printed.contains("sample_index = 0"));
    assert!(printed.contains("sample_index = 2"));
    assert!(printed.contains("sample_index = 4"));
    assert!(!printed.contains("sample_index = 1"));
    assert!(!printed.contains("sample_index = 3"));

    // Verify CUDA and C codegen emit finite clamps for `castforge.nan_guard`
    let backend_reg = BackendRegistry::with_builtin_backends();
    let cuda_src = backend_reg
        .generate("cuda", &module, &TargetConfig::default())
        .unwrap();
    assert!(cuda_src.contains("isnan("));
    assert!(cuda_src.contains("-1024.0f"));
    assert!(cuda_src.contains("1024.0f"));
}

#[test]
fn test_splat_constant_compression_and_cuda_graph_capture_stability() {
    let mlir = r#"
module @splat_and_cuda_graph {
  func.func @main(%x: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %c = stablehlo.constant dense_resource<uniform_w> : tensor<4x4xf32>
    %0 = stablehlo.add %x, %c : tensor<4x4xf32>
    %1 = stablehlo.tanh %0 : tensor<4x4xf32>
    func.return %1 : tensor<4x4xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).unwrap();
    module.tensor_store.insert(TensorEntry::from_f32(
        "uniform_w",
        TensorType::new(vec![Dim::Static(4), Dim::Static(4)], DType::F32),
        vec![2.5f32; 16],
    ));

    let input = vec![1.0f32; 16];
    let out_before = evaluate_module(&module, std::slice::from_ref(&input)).unwrap();

    // Compress uniform constants with >= 8 elements into 1-element scalar + broadcast_in_dim
    let compressed = compress_splat_constants(&mut module, 8);
    assert_eq!(compressed, 1);
    assert!(module.tensor_store.get("uniform_w").is_none());

    let out_after = evaluate_module(&module, &[input]).unwrap();
    assert_eq!(out_before, out_after);

    let report = mark_cuda_graph_stable_tensors(&mut module);
    assert!(report.is_capture_safe);
    assert!(report.blocking_ops.is_empty());
    assert_eq!(report.dynamic_input_count, 1);
    assert!(report.stable_value_count >= 2);

    let printed = castforge::ir::print_mlir(&module);
    assert!(printed.contains("stablehlo.broadcast_in_dim"));
    assert!(printed.contains("castforge.cuda_graph_capturable = true"));
    assert!(printed.contains("castforge.cuda_graph_stable = true"));
}

#[test]
fn test_prologue_input_fusion_into_gather_and_gemm() {
    let mlir = r#"
module @prologue_fusion {
  func.func @main(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %0 = stablehlo.tanh %x : tensor<4x4xf32>
    %1 = stablehlo.dot_general %0, %w : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    func.return %1 : tensor<4x4xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).unwrap();
    let x = vec![0.5f32; 16];
    let w = vec![1.0f32; 16];
    let out_before = evaluate_module(&module, &[x.clone(), w.clone()]).unwrap();

    let fused = fuse_sole_use_prologues(&mut module);
    assert_eq!(fused, 1);

    let printed = castforge::ir::print_mlir(&module);
    assert!(!printed.contains("stablehlo.tanh"));
    assert!(printed.contains("castforge.prologue_op = \"tanh\""));

    let out_after = evaluate_module(&module, &[x, w]).unwrap();
    assert_eq!(out_before, out_after);

    let backend_reg = BackendRegistry::with_builtin_backends();
    let cuda_src = backend_reg
        .generate("cuda", &module, &TargetConfig::default())
        .unwrap();
    assert!(cuda_src.contains("tanhf("));
}

#[test]
fn test_bounded_kernel_sequence_fusion_horizon_and_device_contexts() {
    assert_eq!(DEFAULT_MAX_KERNELS_IN_FUSION_SET, 16);

    let mlir = r#"
module @sequence_fusion {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.abs %x : tensor<4xf32>
    %1 = stablehlo.tanh %0 : tensor<4xf32>
    %2 = stablehlo.negate %1 : tensor<4xf32>
    %3 = stablehlo.exponential %2 {castforge.stream_id = 1} : tensor<4xf32>
    %4 = stablehlo.all_reduce %3 : tensor<4xf32>
    %5 = stablehlo.log %4 {castforge.device = "gpu:1"} : tensor<4xf32>
    func.return %5 : tensor<4xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).unwrap();
    // Cap at max_kernels_per_set = 2:
    // - Set 0: [%0 (abs), %1 (tanh)] on ("gpu:0", stream 0) -> capped at 2
    // - Set 1: [%2 (negate)] on ("gpu:0", stream 0)
    // - Set 2: [%3 (exponential)] on ("gpu:0", stream 1) -> context switch
    // - %4 (all_reduce) is a collective barrier -> breaks active set and is excluded
    // - Set 3: [%5 (log)] on ("gpu:1", stream 0) -> device context switch
    let sets = plan_kernel_sequence_fusion(&mut module, 2);
    assert_eq!(sets.len(), 4);

    assert_eq!(sets[0].set_id, 0);
    assert_eq!(sets[0].device_context, "gpu:0");
    assert_eq!(sets[0].stream_id, 0);
    assert_eq!(sets[0].op_names, vec!["stablehlo.abs", "stablehlo.tanh"]);

    assert_eq!(sets[1].set_id, 1);
    assert_eq!(sets[1].op_names, vec!["stablehlo.negate"]);

    assert_eq!(sets[2].set_id, 2);
    assert_eq!(sets[2].stream_id, 1);
    assert_eq!(sets[2].op_names, vec!["stablehlo.exponential"]);

    assert_eq!(sets[3].set_id, 3);
    assert_eq!(sets[3].device_context, "gpu:1");
    assert_eq!(sets[3].op_names, vec!["stablehlo.log"]);
}

#[test]
fn test_fused_location_provenance_preservation_across_lowering() {
    let fused_loc = fuse_locations(&[
        Location::Named("attn_q_tanh".to_string()),
        Location::Unknown,
        Location::FileLineCol {
            file: "llama.py".to_string(),
            line: 142,
            col: 8,
        },
        Location::Named("attn_q_tanh".to_string()), // duplicate should be deduplicated
    ]);
    assert_eq!(
        fused_loc,
        Location::Named("attn_q_tanh+llama.py:142:8".to_string())
    );

    let mlir = r#"
module @provenance_fusion {
  func.func @main(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %0 = stablehlo.tanh %x : tensor<4x4xf32>
    %1 = stablehlo.dot_general %0, %w : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    func.return %1 : tensor<4x4xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).unwrap();
    // Stamp constituent source locations on `tanh` and `dot_general` before prologue fusion
    for (_, op) in module.ops.iter_mut() {
        if op.is_op("stablehlo", "tanh") {
            op.location = Location::Named("layer0.input_tanh".to_string());
        } else if op.is_op("stablehlo", "dot_general") {
            stamp_fused_provenance(
                op,
                &[Location::FileLineCol {
                    file: "model.py".to_string(),
                    line: 88,
                    col: 12,
                }],
            );
        }
    }

    let fused = fuse_sole_use_prologues(&mut module);
    assert_eq!(fused, 1);

    let backend_reg = BackendRegistry::with_builtin_backends();
    let cuda_src = backend_reg
        .generate("cuda", &module, &TargetConfig::default())
        .unwrap();
    assert!(cuda_src.contains("Provenance: layer0.input_tanh+model.py:88:12"));
}

#[test]
fn test_anonymize_symbolic_dims_and_merge_identical_functions() {
    let mlir = r#"
module @dedup_funcs {
  func.func @layer_b(%x: tensor<sym_bxf32>) -> tensor<sym_bxf32> {
    %0 = stablehlo.tanh %x : tensor<sym_bxf32>
    %1 = stablehlo.abs %0 : tensor<sym_bxf32>
    func.return %1 : tensor<sym_bxf32>
  }
  func.func @layer_a(%y: tensor<sym_axf32>) -> tensor<sym_axf32> {
    %p = stablehlo.tanh %y : tensor<sym_axf32>
    %q = stablehlo.abs %p : tensor<sym_axf32>
    func.return %q : tensor<sym_axf32>
  }
  func.func @main(%in: tensor<?xf32>) -> tensor<?xf32> {
    %t0 = func.call @layer_b(%in) : (tensor<?xf32>) -> tensor<?xf32>
    %t1 = func.call @layer_a(%t0) : (tensor<?xf32>) -> tensor<?xf32>
    func.return %t1 : tensor<?xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).unwrap();
    for &fn_id in &module.functions() {
        let sym = module.ops[fn_id]
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str())
            .unwrap()
            .to_string();
        module.ops[fn_id].location = Location::Named(format!("src_{sym}"));
    }

    // 1. Anonymize symbolic dimensions (`sym_a`, `sym_b` -> `?`) so `@layer_a` and `@layer_b`
    // become structurally identical
    let anon_count = anonymize_symbolic_dims(&mut module);
    assert!(anon_count >= 6);
    assert_eq!(anonymize_symbolic_dims(&mut module), 0); // idempotent

    // 2. Merge identical functions -> `@layer_a` is chosen lexicographically over `@layer_b`,
    // `@layer_b` is removed, its location is fused into `@layer_a`, and both `func.call` ops
    // now invoke `@layer_a`!
    let merged = merge_identical_functions(&mut module);
    assert_eq!(merged, 1);
    assert_eq!(module.functions().len(), 2);

    let printed = castforge::ir::print_mlir(&module);
    assert!(printed.contains("func.func @layer_a("));
    assert!(!printed.contains("func.func @layer_b("));
    assert_eq!(printed.matches("func.call @layer_a(").count(), 2);
    assert!(printed.contains("src_layer_a+src_layer_b"));
}

#[test]
fn test_reshape_epilogue_fusion_into_matmul_bias_tanh() {
    let mlir = concat!(
        "module @reshape_epilogue {\n",
        "  func.func @main(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>, ",
        "%b: tensor<4x4xf32>) -> tensor<2x2x4xf32> {\n",
        "    %dot = stablehlo.dot_general %x, %w ",
        ": (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>\n",
        "    %r0 = stablehlo.reshape %dot : (tensor<4x4xf32>) -> tensor<2x2x4xf32>\n",
        "    %rb = stablehlo.reshape %b : (tensor<4x4xf32>) -> tensor<2x2x4xf32>\n",
        "    %add = stablehlo.add %r0, %rb : tensor<2x2x4xf32>\n",
        "    %act = stablehlo.tanh %add : tensor<2x2x4xf32>\n",
        "    func.return %act : tensor<2x2x4xf32>\n",
        "  }\n",
        "}\n",
    );
    let mut module = parse_mlir(mlir).unwrap();
    let x = vec![0.25f32; 16];
    let w = vec![0.5f32; 16];
    let b = vec![0.1f32; 16];
    let out_before = evaluate_module(&module, &[x.clone(), w.clone(), b.clone()]).unwrap();

    // Commute `reshape` past `add` and `tanh` and fuse into `castforge.fused_matmul_epilogue`
    let commuted = fuse_reshape_epilogue(&mut module);
    assert_eq!(commuted, 2);

    let printed = castforge::ir::print_mlir(&module);
    assert!(printed.contains("castforge.fused_matmul_epilogue"));
    assert!(printed.contains("epilogue = \"bias_tanh\""));
    assert_eq!(printed.matches("stablehlo.reshape").count(), 1);

    let out_after = evaluate_module(&module, &[x, w, b]).unwrap();
    assert_eq!(out_before, out_after);
}

#[test]
fn test_promote_narrow_accumulators_and_epilogue_downcast_codegen() {
    let mlir = concat!(
        "module @narrow_accum {\n",
        "  func.func @main(%x: tensor<4x4xbf16>, %w: tensor<4x4xbf16>) -> tensor<4x4xbf16> {\n",
        "    %0 = stablehlo.dot_general %x, %w ",
        ": (tensor<4x4xbf16>, tensor<4x4xbf16>) -> tensor<4x4xbf16>\n",
        "    func.return %0 : tensor<4x4xbf16>\n",
        "  }\n",
        "}\n",
    );
    let mut module = parse_mlir(mlir).unwrap();
    let promoted = promote_narrow_accumulators(&mut module);
    assert_eq!(promoted, 1);
    assert_eq!(promote_narrow_accumulators(&mut module), 0); // idempotent

    let printed = castforge::ir::print_mlir(&module);
    assert!(printed.contains("castforge.accumulator_dtype = \"f32\""));
    assert!(printed.contains("castforge.epilogue_downcast = \"bf16\""));

    let backend_reg = BackendRegistry::with_builtin_backends();
    let cuda_src = backend_reg
        .generate("cuda", &module, &TargetConfig::default())
        .unwrap();
    assert!(cuda_src.contains("Mixed-precision accumulator (f32, epilogue downcast -> bf16)"));
}

#[test]
fn test_flatten_elementwise_chains_eliminates_interior_reshapes() {
    let mlir = concat!(
        "module @flatten_elemwise {\n",
        "  func.func @main(%x: tensor<2x4xf32>) -> tensor<4x2xf32> {\n",
        "    %0 = stablehlo.tanh %x : tensor<2x4xf32>\n",
        "    %1 = stablehlo.reshape %0 : (tensor<2x4xf32>) -> tensor<4x2xf32>\n",
        "    %2 = stablehlo.abs %1 : tensor<4x2xf32>\n",
        "    func.return %2 : tensor<4x2xf32>\n",
        "  }\n",
        "}\n",
    );
    let mut module = parse_mlir(mlir).unwrap();
    let input = vec![-0.5, 0.25, -1.0, 0.75, -0.2, 0.4, -0.8, 0.1];
    let out_before = evaluate_module(&module, std::slice::from_ref(&input)).unwrap();

    // Flatten both `tanh` (`2x4`) and `abs` (`4x2`) to 1D `tensor<8xf32>` and fold the
    // interior `2x4 -> 4x2` reshape so `tanh` and `abs` become adjacent 1D operations!
    let flattened = flatten_elementwise_chains(&mut module);
    assert_eq!(flattened, 2);
    assert_eq!(flatten_elementwise_chains(&mut module), 0); // idempotent

    let printed = castforge::ir::print_mlir(&module);
    assert!(printed.contains("stablehlo.tanh"));
    assert!(printed.contains("tensor<8xf32>"));

    let out_after = evaluate_module(&module, &[input]).unwrap();
    assert_eq!(out_before, out_after);
}

#[test]
fn test_elide_redundant_state_transfers_store_load_and_dead_store() {
    let mlir = concat!(
        "module @elide_state {\n",
        "  func.func @main(%buf: tensor<8xf32>, %p1: tensor<4xf32>, ",
        "%p2: tensor<4xf32>, %idx: tensor<i32>) -> tensor<4xf32> {\n",
        "    %u1 = stablehlo.dynamic_update_slice %buf, %p1, %idx ",
        ": (tensor<8xf32>, tensor<4xf32>, tensor<i32>) -> tensor<8xf32>\n",
        "    %u2 = stablehlo.dynamic_update_slice %u1, %p2, %idx ",
        ": (tensor<8xf32>, tensor<4xf32>, tensor<i32>) -> tensor<8xf32>\n",
        "    %sl = stablehlo.dynamic_slice %u2, %idx ",
        ": (tensor<8xf32>, tensor<i32>) -> tensor<4xf32>\n",
        "    %off = stablehlo.composite %sl {name = \"castforge.kv_offload\"} ",
        ": (tensor<4xf32>) -> tensor<4xf32>\n",
        "    %rel = stablehlo.composite %off {name = \"castforge.kv_reload\"} ",
        ": (tensor<4xf32>) -> tensor<4xf32>\n",
        "    func.return %rel : tensor<4xf32>\n",
        "  }\n",
        "}\n",
    );
    let mut module = parse_mlir(mlir).unwrap();
    // 1. `%u1` is overwritten by `%u2` at the exact same `%idx` -> `%u1` elided (1)
    // 2. `%sl` reads exact slice written by `%u2` -> forwards `%p2`, elides `%sl` + `%u2` (2)
    // 3. `%rel` reloads `%off` -> forwards `%p2` and elides `%rel` + `%off` (2)
    let elided = elide_redundant_state_transfers(&mut module);
    assert_eq!(elided, 5);

    let printed = castforge::ir::print_mlir(&module);
    assert!(!printed.contains("dynamic_update_slice"));
    assert!(!printed.contains("dynamic_slice"));
    assert!(!printed.contains("kv_offload"));
    assert!(!printed.contains("kv_reload"));
    assert!(printed.contains("return %p2 : tensor<4xf32>"));
}

#[test]
fn test_validate_target_device_dtypes_across_cpu_wgsl_and_gpu_profiles() {
    assert!(is_supported_arch_dtype(
        DeviceTargetArch::X86_64,
        &DType::BF16
    ));
    assert!(is_supported_arch_dtype(
        DeviceTargetArch::X86_64,
        &DType::F16
    ));
    assert!(!is_supported_arch_dtype(
        DeviceTargetArch::X86_64,
        &DType::F8E4M3FN
    ));
    assert!(is_supported_arch_dtype(
        DeviceTargetArch::AArch64,
        &DType::BF16
    ));
    assert!(!is_supported_arch_dtype(
        DeviceTargetArch::AArch64,
        &DType::F16
    ));
    assert!(!is_supported_arch_dtype(
        DeviceTargetArch::Wgsl,
        &DType::BF16
    ));
    assert!(is_supported_arch_dtype(
        DeviceTargetArch::GpuSm90,
        &DType::F8E4M3FN
    ));

    let mlir = concat!(
        "module @validate_devices {\n",
        "  func.func @main(%x: tensor<4xf8E4M3FN>) -> tensor<4xf8E4M3FN> {\n",
        "    %0 = stablehlo.abs %x : tensor<4xf8E4M3FN>\n",
        "    func.return %0 : tensor<4xf8E4M3FN>\n",
        "  }\n",
        "}\n",
    );
    let module = parse_mlir(mlir).unwrap();

    // `GpuSm90` supports `f8E4M3FN` natively -> 0 diagnostics
    assert!(validate_target_device_dtypes(&module, DeviceTargetArch::GpuSm90).is_empty());

    // `X86_64` rejects sub-16-bit floats (`f8E4M3FN`) on both block arg and `stablehlo.abs`
    let x86_diags = validate_target_device_dtypes(&module, DeviceTargetArch::X86_64);
    assert_eq!(x86_diags.len(), 2);
    assert_eq!(x86_diags[0].dtype, DType::F8E4M3FN);
    assert!(
        x86_diags[0]
            .message
            .contains("The f8E4M3FN data type is not supported on device 'cpu:x86_64'.")
    );
}

#[test]
fn test_defer_allocs_to_first_use_shrinks_loop_ir_live_ranges() {
    use castforge::ir::loops::{LoopKernel, LoopModule, LoopStmt};

    // Construct a kernel where `buf_late` and `buf_dead` are hoisted to the top of the function
    // before `buf_early`'s loop, inflating peak live memory across the first loop.
    use castforge::ir::{BinaryLoopOp, IndexExpr, LoopExpr};
    let mut loop_mod = LoopModule {
        name: "defer_test".to_string(),
        kernels: vec![LoopKernel {
            name: "main".to_string(),
            params: vec![("arg0".to_string(), 16)],
            output: ("out0".to_string(), 16),
            is_private: false,
            buffer_dtypes: Default::default(),
            body: vec![
                LoopStmt::Alloc {
                    name: "buf_early".to_string(),
                    len: 16,
                },
                LoopStmt::Alloc {
                    name: "buf_late".to_string(),
                    len: 16,
                },
                LoopStmt::Alloc {
                    name: "buf_dead".to_string(),
                    len: 16,
                },
                LoopStmt::For {
                    var: "i".to_string(),
                    lower: 0,
                    upper: 16,
                    step: 1,
                    parallel: true,
                    vectorized: true,
                    unroll: 4,
                    body: vec![LoopStmt::Assign {
                        dst: "buf_early".to_string(),
                        index: IndexExpr::var("i"),
                        expr: LoopExpr::binary(
                            BinaryLoopOp::Add,
                            LoopExpr::load("arg0", IndexExpr::var("i")),
                            LoopExpr::f32(1.0),
                        ),
                    }],
                },
                LoopStmt::For {
                    var: "i".to_string(),
                    lower: 0,
                    upper: 16,
                    step: 1,
                    parallel: true,
                    vectorized: true,
                    unroll: 4,
                    body: vec![LoopStmt::Assign {
                        dst: "buf_late".to_string(),
                        index: IndexExpr::var("i"),
                        expr: LoopExpr::binary(
                            BinaryLoopOp::Mul,
                            LoopExpr::load("buf_early", IndexExpr::var("i")),
                            LoopExpr::f32(2.0),
                        ),
                    }],
                },
            ],
        }],
    };

    // Also verify `lower_to_loop_ir` + `defer_allocs_to_first_use` works on a parsed MLIR module
    let mlir = r#"
module @chain {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    %0 = stablehlo.abs %x : tensor<8xf32>
    %1 = stablehlo.negate %0 : tensor<8xf32>
    return %1 : tensor<8xf32>
  }
}
"#;
    let parsed = parse_mlir(mlir).expect("valid MLIR");
    let mut lowered = lower_to_loop_ir(&parsed, &TargetConfig::default());
    let _ = defer_allocs_to_first_use(&mut lowered);

    let changed = defer_allocs_to_first_use(&mut loop_mod);
    // `buf_late` deferred past first `For` loop + `buf_dead` eliminated = 2
    assert_eq!(changed, 2);
    let body = &loop_mod.kernels[0].body;
    assert_eq!(body.len(), 4);
    assert!(matches!(&body[0], LoopStmt::Alloc { name, .. } if name == "buf_early"));
    assert!(matches!(&body[1], LoopStmt::For { .. }));
    assert!(matches!(&body[2], LoopStmt::Alloc { name, .. } if name == "buf_late"));
    assert!(matches!(&body[3], LoopStmt::For { .. }));
}

#[test]
fn test_merge_duplicate_shape_materializations_and_provenance() {
    let mlir = r#"
module @shape_dedup {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<8xf32> {
    %r0 = stablehlo.reshape %x : (tensor<2x4xf32>) -> tensor<8xf32>
    %r1 = stablehlo.reshape %x : (tensor<2x4xf32>) -> tensor<8xf32>
    %i0 = stablehlo.iota {iota_dimension = 0 : i64} : tensor<8xf32>
    %i1 = stablehlo.iota {iota_dimension = 0 : i64} : tensor<8xf32>
    %sum0 = stablehlo.add %r0, %r1 : tensor<8xf32>
    %sum1 = stablehlo.add %i0, %i1 : tensor<8xf32>
    %out = stablehlo.add %sum0, %sum1 : tensor<8xf32>
    return %out : tensor<8xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).expect("valid MLIR");
    // Assign named locations to the two reshapes so we can verify provenance fusion
    let func_id = module.functions()[0];
    let func_reg = module.ops[func_id].regions[0];
    let func_block = module.regions[func_reg].blocks[0];
    let op_ids = module.blocks[func_block].ops.clone();
    module.ops[op_ids[0]].location = Location::Named("reshape_lhs".to_string());
    module.ops[op_ids[1]].location = Location::Named("reshape_rhs".to_string());

    let merged = merge_duplicate_shape_ops(&mut module);
    // Both duplicate `%r1` (`stablehlo.reshape`) and duplicate `%i1` (`stablehlo.iota`) are merged!
    assert_eq!(merged, 2);

    let remaining_ops = &module.blocks[func_block].ops;
    let primary_reshape = &module.ops[remaining_ops[0]];
    assert_eq!(primary_reshape.name.to_string(), "stablehlo.reshape");
    assert_eq!(
        primary_reshape.location,
        Location::Named("reshape_lhs+reshape_rhs".to_string())
    );

    let printed = castforge::ir::print_mlir(&module);
    assert_eq!(printed.matches("stablehlo.reshape").count(), 1);
    assert_eq!(printed.matches("stablehlo.iota").count(), 1);
}

#[test]
fn test_plan_concat_in_place_alignment_and_offset_computation() {
    use castforge::ir::Attribute;

    // Case 1: Two distinct op-produced `tensor<4x16xf32>` slices (256 bytes each) concatenated
    // along dimension 0 -> aligned to 64 bytes, uniform stride = true, offsets = [0, 256]
    // Case 2: Unaligned `tensor<3xf32>` (12 bytes) preceding `tensor<4xf32>` -> rejected for 64B!
    let mlir = r#"
module @concat_inplace {
  func.func @main(%x: tensor<4x16xf32>, %u: tensor<3xf32>, %v: tensor<4xf32>) -> tensor<8x16xf32> {
    %a = stablehlo.abs %x : tensor<4x16xf32>
    %b = stablehlo.negate %x : tensor<4x16xf32>
    %c_ok = stablehlo.concatenate %a, %b : (tensor<4x16xf32>, tensor<4x16xf32>) -> tensor<8x16xf32>
    %u1 = stablehlo.abs %u : tensor<3xf32>
    %v1 = stablehlo.abs %v : tensor<4xf32>
    %c_bad = stablehlo.concatenate %u1, %v1 : (tensor<3xf32>, tensor<4xf32>) -> tensor<7xf32>
    return %c_ok : tensor<8x16xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).expect("valid MLIR");
    let planned = plan_concat_in_place(&mut module, 64);
    assert_eq!(planned, 1);

    let func_id = module.functions()[0];
    let func_block = module.regions[module.ops[func_id].regions[0]].blocks[0];
    let ops = &module.blocks[func_block].ops;
    let c_ok_op = &module.ops[ops[2]];
    assert_eq!(
        c_ok_op.attributes.get("castforge.concat_in_place"),
        Some(&Attribute::Bool(true))
    );
    assert_eq!(
        c_ok_op.attributes.get("castforge.concat_uniform_stride"),
        Some(&Attribute::Bool(true))
    );
    assert_eq!(
        c_ok_op
            .attributes
            .get("castforge.concat_slice_byte_offsets"),
        Some(&Attribute::DenseIntArray(vec![0, 256]))
    );

    // Unaligned concat (`%u1` is 12 bytes, not a multiple of 64) must NOT be marked in-place!
    let c_unaligned_op = &module.ops[ops[5]];
    assert!(
        !c_unaligned_op
            .attributes
            .contains_key("castforge.concat_in_place")
    );
}

#[test]
fn test_legalize_rowwise_reduction_launch_cost_model_and_attributes() {
    use castforge::ir::Attribute;

    assert_eq!(ROWWISE_CHEAP_OP_COST, 1);
    assert_eq!(ROWWISE_EXPENSIVE_OP_COST, 16);

    let mlir = r#"
module @rowwise_cost {
  func.func @main(%x: tensor<4x128xf16>, %i: tensor<f16>) -> tensor<4x128xf16> {
    %a = stablehlo.add %x, %x : tensor<4x128xf16>
    %r = stablehlo.reduce %a, %i : (tensor<4x128xf16>, tensor<f16>) -> tensor<4xf16>
    %sm = "castforge.softmax"(%x) {axis = 1 : i64} : (tensor<4x128xf16>) -> tensor<4x128xf16>
    return %sm : tensor<4x128xf16>
  }
}
"#;
    let mut module = parse_mlir(mlir).expect("valid MLIR");
    // Threshold = 16:
    // - `%r` (`stablehlo.reduce` fed by cheap `stablehlo.add`): cost = 1 + 1 = 2 (< 16),
    //   `num_phases = 1`, `accum_bits = 32` (promoted from `f16`), `cols = Some(128)`
    // - `%sm` (`castforge.softmax`): cost = 2*16 + 3 = 35 (>= 16 -> expensive!),
    //   `num_phases = 2`, `cols = Some(128)`
    let plans = legalize_rowwise_reduction_launch(&mut module, 16);
    assert_eq!(plans.len(), 2);

    assert_eq!(plans[0].op_name, "stablehlo.reduce");
    assert_eq!(plans[0].element_cost, 2);
    assert!(!plans[0].computationally_expensive);
    assert_eq!(plans[0].num_phases, 1);
    assert_eq!(plans[0].accum_bits, 32);
    assert_eq!(plans[0].cols, Some(128));

    assert_eq!(plans[1].op_name, "castforge.softmax");
    assert_eq!(plans[1].element_cost, 35);
    assert!(plans[1].computationally_expensive);
    assert_eq!(plans[1].num_phases, 2);
    assert_eq!(plans[1].accum_bits, 32);
    assert_eq!(plans[1].cols, Some(128));

    let sm_op = &module.ops[plans[1].op_id];
    assert_eq!(
        sm_op.attributes.get("castforge.rowwise_expensive"),
        Some(&Attribute::Bool(true))
    );
    assert_eq!(
        sm_op.attributes.get("castforge.rowwise_cols"),
        Some(&Attribute::Int(128))
    );
}

#[test]
fn test_reuse_dead_loop_buffers_by_use_count_and_disjoint_liveness() {
    use castforge::ir::loops::{LoopKernel, LoopModule, LoopStmt};

    // `buf_a` (len 16) is used in statements 0 and 1 (2 uses).
    // `buf_b` (len 16) is used in statements 2 and 3 (2 uses, strictly after `buf_a`).
    // `buf_c` (len 32) has different length -> not merged with `buf_a`.
    use castforge::ir::{BinaryLoopOp, IndexExpr, LoopExpr};
    let mut loop_mod = LoopModule {
        name: "reuse_test".to_string(),
        kernels: vec![LoopKernel {
            name: "main".to_string(),
            params: vec![("x".to_string(), 16)],
            output: ("out".to_string(), 16),
            is_private: false,
            buffer_dtypes: Default::default(),
            body: vec![
                LoopStmt::Alloc {
                    name: "buf_a".to_string(),
                    len: 16,
                },
                LoopStmt::Alloc {
                    name: "buf_b".to_string(),
                    len: 16,
                },
                LoopStmt::Alloc {
                    name: "buf_c".to_string(),
                    len: 32,
                },
                LoopStmt::Assign {
                    dst: "buf_a".to_string(),
                    index: IndexExpr::c(0),
                    expr: LoopExpr::binary(
                        BinaryLoopOp::Add,
                        LoopExpr::load("x", IndexExpr::c(0)),
                        LoopExpr::f32(1.0),
                    ),
                },
                LoopStmt::Assign {
                    dst: "buf_c".to_string(),
                    index: IndexExpr::c(0),
                    expr: LoopExpr::binary(
                        BinaryLoopOp::Mul,
                        LoopExpr::load("buf_a", IndexExpr::c(0)),
                        LoopExpr::f32(2.0),
                    ),
                },
                LoopStmt::Assign {
                    dst: "buf_b".to_string(),
                    index: IndexExpr::c(0),
                    expr: LoopExpr::binary(
                        BinaryLoopOp::Add,
                        LoopExpr::load("buf_c", IndexExpr::c(0)),
                        LoopExpr::f32(3.0),
                    ),
                },
                LoopStmt::Assign {
                    dst: "out".to_string(),
                    index: IndexExpr::c(0),
                    expr: LoopExpr::load("buf_b", IndexExpr::c(0)),
                },
            ],
        }],
    };

    let reused = reuse_dead_loop_buffers(&mut loop_mod);
    assert_eq!(reused, 1);

    let printed = format!("{loop_mod}");
    assert!(printed.contains("alloc buf_a: f32[16]"));
    assert!(!printed.contains("alloc buf_b"));
    assert!(printed.contains("out[0] = buf_a[0]"));
}

#[test]
fn test_hoist_exec_invariant_ops_trivial_filter_and_slot_assignment() {
    use castforge::ir::Attribute;

    // `%x_abs` depends on runtime argument `%x` (not invariant).
    // `%c0` (`stablehlo.constant`) + `%w_trans` (`stablehlo.transpose` of `%c0`) form a non-trivial
    // execution-invariant subgraph placed AFTER `%x_abs` -> should be lifted & hoisted to top!
    // `%i_trivial` (`stablehlo.iota`) only feeds runtime `%out` -> trivial op, NOT lifted!
    let mlir = r#"
module @exec_invariant {
  func.func @main(%x: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %x_abs = stablehlo.abs %x : tensor<4x4xf32>
    %c0 = stablehlo.constant dense<2.0> : tensor<4x4xf32>
    %w_t = stablehlo.transpose %c0 : (tensor<4x4xf32>) -> tensor<4x4xf32>
    %i_trivial = stablehlo.iota {iota_dimension = 0 : i64} : tensor<4x4xf32>
    %sum = stablehlo.add %x_abs, %w_t : tensor<4x4xf32>
    %out = stablehlo.add %sum, %i_trivial : tensor<4x4xf32>
    return %out : tensor<4x4xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).expect("valid MLIR");
    let cached = hoist_exec_invariant_ops(&mut module);
    assert_eq!(cached, 1);

    let func_id = module.functions()[0];
    let func_block = module.regions[module.ops[func_id].regions[0]].blocks[0];
    let ops = &module.blocks[func_block].ops;

    // `%c0` and `%w_trans` are hoisted to positions 0 and 1 before `%x_abs`!
    assert_eq!(module.ops[ops[0]].name.to_string(), "stablehlo.constant");
    assert_eq!(module.ops[ops[1]].name.to_string(), "stablehlo.transpose");
    assert_eq!(
        module.ops[ops[1]]
            .attributes
            .get("castforge.exec_invariant_slot"),
        Some(&Attribute::Int(0))
    );
    assert_eq!(module.ops[ops[2]].name.to_string(), "stablehlo.abs");

    // Standalone trivial `%i_trivial` (`stablehlo.iota`) is NOT marked `exec_invariant_init`
    let iota_op = &module.ops[ops[3]];
    assert_eq!(iota_op.name.to_string(), "stablehlo.iota");
    assert!(
        !iota_op
            .attributes
            .contains_key("castforge.exec_invariant_init")
    );
}

#[test]
fn test_hoist_symbolic_dim_expressions_deduplication_and_aliasing() {
    use castforge::ir::{Attribute, Type};

    let mlir = r#"
module @param_expr {
  func.func @main(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = stablehlo.abs %x : tensor<4x8xf32>
    %1 = stablehlo.negate %0 : tensor<4x8xf32>
    return %1 : tensor<4x8xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).expect("valid MLIR");
    let func_id = module.functions()[0];
    let func_block = module.regions[module.ops[func_id].regions[0]].blocks[0];
    let arg_val = module.blocks[func_block].arguments[0];
    let op0_res = module.ops[module.blocks[func_block].ops[0]].results[0];
    let op1_res = module.ops[module.blocks[func_block].ops[1]].results[0];

    // Inject compound symbolic dimension expressions: `"batch*seq"` (used twice) and `"hidden+64"`
    // plus a simple identifier `"batch"` (which should NOT be hoisted as a complex expression).
    let complex_ty = Type::Tensor(TensorType {
        shape: vec![
            Dim::Symbolic("batch".to_string()),
            Dim::Symbolic("batch*seq".to_string()),
            Dim::Symbolic("hidden+64".to_string()),
        ],
        dtype: DType::F32,
        encoding: None,
    });
    module.values[arg_val].ty = complex_ty.clone();
    module.values[op0_res].ty = complex_ty.clone();
    module.values[op1_res].ty = complex_ty;

    let hoisted = hoist_symbolic_dim_expressions(&mut module);
    // 2 unique compound expressions (`"batch*seq"` -> `param_expr_0`, `"hidden+64"` -> `1`)
    assert_eq!(hoisted, 2);

    let Type::Tensor(ref rewritten_tt) = module.values[op0_res].ty else {
        panic!("expected tensor type");
    };
    assert_eq!(
        rewritten_tt.shape,
        vec![
            Dim::Symbolic("batch".to_string()),
            Dim::Symbolic("param_expr_0".to_string()),
            Dim::Symbolic("param_expr_1".to_string()),
        ]
    );

    let Some(Attribute::Dictionary(decls)) = module.ops[func_id]
        .attributes
        .get("castforge.param_expr_decls")
    else {
        panic!("expected castforge.param_expr_decls dictionary attribute");
    };
    assert_eq!(
        decls.get("param_expr_0"),
        Some(&Attribute::String("batch*seq".to_string()))
    );
    assert_eq!(
        decls.get("param_expr_1"),
        Some(&Attribute::String("hidden+64".to_string()))
    );
}

#[test]
fn test_merge_adjacent_parallel_loops_forwards_yield_and_rejects_cross_iter_hazard() {
    use castforge::ir::loops::{LoopKernel, LoopModule, LoopStmt};

    // Kernel 0: Producer writes `tmp[i] = x[i] + 1.0`, consumer reads `tmp[i] * 2.0` -> merged!
    // `tmp` is used only by the consumer -> `tmp`'s `Alloc` and store are dropped!
    // Kernel 1: Consumer reads `tmp[i + 1]` (cross-iteration stencil hazard) -> NOT merged!
    use castforge::ir::{BinaryLoopOp, IndexExpr, LoopExpr};
    let mut loop_mod = LoopModule {
        name: "merge_parallels".to_string(),
        kernels: vec![
            LoopKernel {
                name: "pointwise_ok".to_string(),
                params: vec![("x".to_string(), 16)],
                output: ("out".to_string(), 16),
                is_private: false,
                buffer_dtypes: Default::default(),
                body: vec![
                    LoopStmt::Alloc {
                        name: "tmp".to_string(),
                        len: 16,
                    },
                    LoopStmt::For {
                        var: "i".to_string(),
                        lower: 0,
                        upper: 16,
                        step: 1,
                        parallel: true,
                        vectorized: true,
                        unroll: 4,
                        body: vec![LoopStmt::Assign {
                            dst: "tmp".to_string(),
                            index: IndexExpr::var("i"),
                            expr: LoopExpr::binary(
                                BinaryLoopOp::Add,
                                LoopExpr::load("x", IndexExpr::var("i")),
                                LoopExpr::f32(1.0),
                            ),
                        }],
                    },
                    LoopStmt::For {
                        var: "i".to_string(),
                        lower: 0,
                        upper: 16,
                        step: 1,
                        parallel: true,
                        vectorized: true,
                        unroll: 4,
                        body: vec![LoopStmt::Assign {
                            dst: "out".to_string(),
                            index: IndexExpr::var("i"),
                            expr: LoopExpr::binary(
                                BinaryLoopOp::Mul,
                                LoopExpr::load("tmp", IndexExpr::var("i")),
                                LoopExpr::f32(2.0),
                            ),
                        }],
                    },
                ],
            },
            LoopKernel {
                name: "cross_iter_hazard".to_string(),
                params: vec![("x".to_string(), 16)],
                output: ("out".to_string(), 16),
                is_private: false,
                buffer_dtypes: Default::default(),
                body: vec![
                    LoopStmt::Alloc {
                        name: "tmp".to_string(),
                        len: 16,
                    },
                    LoopStmt::For {
                        var: "i".to_string(),
                        lower: 0,
                        upper: 16,
                        step: 1,
                        parallel: true,
                        vectorized: true,
                        unroll: 1,
                        body: vec![LoopStmt::Assign {
                            dst: "tmp".to_string(),
                            index: IndexExpr::var("i"),
                            expr: LoopExpr::binary(
                                BinaryLoopOp::Add,
                                LoopExpr::load("x", IndexExpr::var("i")),
                                LoopExpr::f32(1.0),
                            ),
                        }],
                    },
                    LoopStmt::For {
                        var: "i".to_string(),
                        lower: 0,
                        upper: 16,
                        step: 1,
                        parallel: true,
                        vectorized: false,
                        unroll: 1,
                        body: vec![LoopStmt::Assign {
                            dst: "out".to_string(),
                            index: IndexExpr::var("i"),
                            expr: LoopExpr::binary(
                                BinaryLoopOp::Mul,
                                LoopExpr::load(
                                    "tmp",
                                    IndexExpr::add(IndexExpr::var("i"), IndexExpr::c(1)),
                                ),
                                LoopExpr::f32(2.0),
                            ),
                        }],
                    },
                ],
            },
        ],
    };

    let merged = merge_adjacent_parallel_loops(&mut loop_mod);
    assert_eq!(merged, 1);

    // Kernel 0 now has a single `For` loop (and `alloc tmp` was eliminated!)
    assert_eq!(loop_mod.kernels[0].body.len(), 1);
    let printed_k0 = format!("{}", loop_mod);
    assert!(printed_k0.contains("out[i] = (x[i] + 1.0) * 2.0"));

    // Kernel 1 (cross-iteration hazard `tmp[i + 1]`) remains unmerged (Alloc + 2 For loops)
    assert_eq!(loop_mod.kernels[1].body.len(), 3);
}

#[test]
fn test_await_hanging_effect_chains_inserts_barrier_before_terminator() {
    use castforge::ir::Attribute;

    // `%offload` (`castforge.kv_offload`) is an asynchronous effectful op whose result is unused
    // (`use_empty()`), while `%y` (`stablehlo.abs`) is returned by `func.return`.
    let mlir = r#"
module @fixup_overhangs {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %offload = "castforge.kv_offload"(%x) {slot = 0 : i64} : (tensor<4xf32>) -> tensor<4xf32>
    %y = stablehlo.abs %x : tensor<4xf32>
    return %y : tensor<4xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).expect("valid MLIR");
    let awaited = await_hanging_effect_chains(&mut module);
    assert_eq!(awaited, 1);

    let func_id = module.functions()[0];
    let func_block = module.regions[module.ops[func_id].regions[0]].blocks[0];
    let ops = &module.blocks[func_block].ops;
    assert_eq!(ops.len(), 4);
    assert_eq!(module.ops[ops[2]].name.to_string(), "castforge.chain_await");
    assert_eq!(
        module.ops[ops[3]]
            .attributes
            .get("castforge.awaited_hanging_chains"),
        Some(&Attribute::Int(1))
    );

    // Running `await_hanging_effect_chains` a second time is idempotent (`%offload` is now used
    // by `castforge.chain_await`!)
    assert_eq!(await_hanging_effect_chains(&mut module), 0);
}

#[test]
fn test_eliminate_implied_dependencies_transitive_reduction_and_cycle_safety() {
    // Node 0: []
    // Node 1: [0]
    // Node 2: [1, 0] -> edge `2 -> 0` is implied transitively via `2 -> 1 -> 0`!
    // Node 3: [2, 1, 0] -> edges `3 -> 1` and `3 -> 0` are implied via `3 -> 2 -> 1 -> 0`!
    let dag = vec![vec![], vec![0], vec![1, 0], vec![2, 1, 0]];
    let (reduced, eliminated) = eliminate_implied_dependencies(&dag);
    assert_eq!(eliminated, 3);
    assert_eq!(reduced, vec![vec![], vec![0], vec![1], vec![2]]);

    // Malformed cycle (`0 -> 1 -> 0`) must terminate cleanly without hanging
    let cyclic = vec![vec![1], vec![0]];
    let (_, cyc_elim) = eliminate_implied_dependencies(&cyclic);
    assert_eq!(cyc_elim, 2);
}
