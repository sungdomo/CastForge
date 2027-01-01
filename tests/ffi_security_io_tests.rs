//! Core C FFI ABI, untrusted input hardening, lazy SafeTensors I/O, extended ONNX operators,
//! structural caching, and profiler range emission integration tests.

use castforge::codegen::{
    BackendRegistry, CompilationCache, TargetConfig, compute_function_structural_hashes,
    compute_module_structural_hash, evaluate_module,
};
use castforge::ffi::{
    castforge_compile_mlir, castforge_free_string, castforge_optimize_mlir, castforge_version,
};
use castforge::ir::formats::{import_gguf_bytes, import_onnx_json};
use castforge::ir::{DType, Dim, TensorBacking, TensorEntry, TensorStore, TensorType, parse_mlir};
use castforge::passes::{PassManager, PassRegistry};
use std::ffi::{CStr, CString, c_char};
use std::ptr;

#[test]
fn test_c_ffi_abi_optimize_compile_and_error_handling() {
    unsafe {
        let ver_ptr = castforge_version();
        assert!(!ver_ptr.is_null());
        let ver = CStr::from_ptr(ver_ptr).to_str().unwrap();
        assert_eq!(ver, "1.0.0");

        let mlir = CString::new(
            r#"
module @ffi_test {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<2x4xf32>
    %a = stablehlo.add %x, %z : tensor<2x4xf32>
    %b = stablehlo.maximum %a, %z : tensor<2x4xf32>
    func.return %b : tensor<2x4xf32>
  }
}
"#,
        )
        .unwrap();
        let preset = CString::new("O2").unwrap();
        let mut out_mlir: *mut c_char = ptr::null_mut();
        let mut out_tel: *mut c_char = ptr::null_mut();
        let mut out_err: *mut c_char = ptr::null_mut();

        let rc = castforge_optimize_mlir(
            mlir.as_ptr(),
            preset.as_ptr(),
            &raw mut out_mlir,
            &raw mut out_tel,
            &raw mut out_err,
        );
        assert_eq!(rc, 0);
        assert!(!out_mlir.is_null());
        assert!(!out_tel.is_null());
        assert!(out_err.is_null());

        let opt_str = CStr::from_ptr(out_mlir).to_str().unwrap().to_string();
        let tel_str = CStr::from_ptr(out_tel).to_str().unwrap().to_string();
        castforge_free_string(out_mlir);
        castforge_free_string(out_tel);

        assert!(opt_str.contains("func.func @main"));
        assert!(tel_str.contains("\"pass_name\""));
        assert!(tel_str.contains("\"elapsed_us\""));

        for target in ["rust", "c", "wgsl"] {
            let target_c = CString::new(target).unwrap();
            let mut out_code: *mut c_char = ptr::null_mut();
            let mut err_ptr: *mut c_char = ptr::null_mut();
            let rc = castforge_compile_mlir(
                mlir.as_ptr(),
                preset.as_ptr(),
                target_c.as_ptr(),
                &raw mut out_code,
                &raw mut err_ptr,
            );
            assert_eq!(rc, 0);
            assert!(!out_code.is_null());
            let code_str = CStr::from_ptr(out_code).to_str().unwrap().to_string();
            assert!(!code_str.is_empty());
            castforge_free_string(out_code);
        }

        // Verify FFI error handling on invalid target
        let bad_target = CString::new("unknown_gpu").unwrap();
        let mut out_code: *mut c_char = ptr::null_mut();
        let mut err_ptr: *mut c_char = ptr::null_mut();
        let rc = castforge_compile_mlir(
            mlir.as_ptr(),
            preset.as_ptr(),
            bad_target.as_ptr(),
            &raw mut out_code,
            &raw mut err_ptr,
        );
        assert_ne!(rc, 0);
        assert!(!err_ptr.is_null());
        let err_msg = CStr::from_ptr(err_ptr).to_str().unwrap().to_string();
        assert!(err_msg.contains("Unknown codegen target"));
        castforge_free_string(err_ptr);
    }
}

#[test]
fn test_untrusted_input_hardening_and_resource_quotas() {
    // 1. Tensor dimension overflow guard in MLIR parser
    let overflow_mlir = r#"
module @overflow {
  func.func @main(%x: tensor<1000000000x1000000000xf32>) -> tensor<1000000000x1000000000xf32> {
    func.return %x : tensor<1000000000x1000000000xf32>
  }
}
"#;
    assert!(
        parse_mlir(overflow_mlir).is_err(),
        "Parser must reject overflowing static tensor dimensions"
    );

    // 2. Negative static dimension guard in MLIR parser
    let neg_dim_mlir = r#"
module @neg {
  func.func @main(%x: tensor<-4x4xf32>) -> tensor<-4x4xf32> {
    func.return %x : tensor<-4x4xf32>
  }
}
"#;
    assert!(
        parse_mlir(neg_dim_mlir).is_err(),
        "Parser must reject negative static tensor dimensions"
    );

    // 3. Deep region nesting limit (> 64 nested regions)
    let mut deep_mlir = String::from("module @deep {\n  func.func @main(%x: tensor<2xf32>) {\n");
    for _ in 0..70 {
        deep_mlir.push_str("    \"scf.if\"(%x) {\n");
    }
    for _ in 0..70 {
        deep_mlir.push_str("    }\n");
    }
    deep_mlir.push_str("    func.return\n  }\n}\n");
    assert!(
        parse_mlir(&deep_mlir).is_err(),
        "Parser must reject region nesting exceeding MAX_REGION_NESTING_DEPTH"
    );

    // 4. SafeTensors oversized header guard (> 100 MiB claimed in 8-byte prefix)
    let mut bad_st = Vec::new();
    let huge_hdr: u64 = 500 * 1024 * 1024;
    bad_st.extend_from_slice(&huge_hdr.to_le_bytes());
    bad_st.extend_from_slice(b"{}");
    assert!(
        TensorStore::from_safetensors_bytes(&bad_st).is_err(),
        "SafeTensors loader must reject headers > 100 MiB"
    );

    // 5. GGUF excessive tensor count guard
    let mut bad_gguf = Vec::new();
    bad_gguf.extend_from_slice(b"GGUF");
    bad_gguf.extend_from_slice(&3u32.to_le_bytes());
    bad_gguf.extend_from_slice(&1_000_000u64.to_le_bytes()); // tensor_count > 65536
    bad_gguf.extend_from_slice(&0u64.to_le_bytes());
    assert!(
        import_gguf_bytes(&bad_gguf).is_err(),
        "GGUF importer must reject excessive header tensor counts"
    );
}

#[test]
fn test_lazy_safetensors_external_file_indexing_and_telemetry() {
    let mut store = TensorStore::new();
    store.insert(TensorEntry::from_f32(
        "layer0.weight",
        TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
        vec![1.5, -2.5, 3.5, 4.5],
    ));

    let tmp_path = std::env::temp_dir().join("castforge_lazy_test.safetensors");
    store.save_safetensors_file(&tmp_path).unwrap();

    let mut lazy_store = TensorStore::new();
    let count = lazy_store.load_safetensors_lazy_file(&tmp_path).unwrap();
    assert_eq!(count, 1);

    let entry = lazy_store.get("layer0.weight").unwrap();
    assert!(matches!(entry.backing, TensorBacking::ExternalFile { .. }));

    // Round-trip lazy store back to bytes (reads ExternalFile slice on demand)
    let roundtrip_bytes = lazy_store.to_safetensors_bytes().unwrap();
    let reloaded = TensorStore::from_safetensors_bytes(&roundtrip_bytes).unwrap();
    let vals = reloaded
        .get("layer0.weight")
        .unwrap()
        .as_f32_slice()
        .unwrap();
    assert_eq!(vals, &[1.5, -2.5, 3.5, 4.5]);
    let _ = std::fs::remove_file(&tmp_path);

    // Verify structured telemetry JSON on an optimization pipeline
    let mut module = parse_mlir(
        r#"
module @tel {
  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %z = stablehlo.constant dense<0.0> : tensor<2x2xf32>
    %a = stablehlo.add %x, %z : tensor<2x2xf32>
    func.return %a : tensor<2x2xf32>
  }
}
"#,
    )
    .unwrap();
    let reg = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(&reg, "O1").unwrap();
    let telemetry = pm.run_with_telemetry(&mut module).unwrap();
    assert!(!telemetry.is_empty());
    assert!(telemetry.iter().any(|t| t.changed));
}

#[test]
fn test_extended_onnx_operators_einsum_tile_topk_and_negative_axes() {
    let onnx_json = r#"{
  "name": "extended_onnx",
  "inputs": [
    { "name": "x", "shape": [2, 2], "dtype": "f32" }
  ],
  "initializers": [
    { "name": "w", "shape": [2, 2], "values": [1.0, 2.0, 3.0, 4.0] }
  ],
  "nodes": [
    {
      "op_type": "Einsum",
      "inputs": ["x", "w"],
      "outputs": ["mm"],
      "output_shape": [2, 2],
      "attrs": { "equation": "ij,jk->ik" }
    },
    {
      "op_type": "Tile",
      "inputs": ["mm"],
      "outputs": ["tiled"],
      "output_shape": [2, 4],
      "attrs": {}
    },
    {
      "op_type": "TopK",
      "inputs": ["tiled"],
      "outputs": ["top2"],
      "output_shape": [2, 2],
      "attrs": { "k": 2 }
    },
    {
      "op_type": "ReduceSum",
      "inputs": ["top2"],
      "outputs": ["out"],
      "output_shape": [2],
      "attrs": { "axis": -1 }
    }
  ],
  "outputs": [
    { "name": "out", "shape": [2], "dtype": "f32" }
  ]
}"#;

    let module = import_onnx_json(onnx_json).unwrap();
    let out = evaluate_module(&module, &[vec![1.0_f32, 0.0, 0.0, 1.0]])
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    // x = I_2, so mm = w = [[1, 2], [3, 4]]
    // tiled = [[1, 2, 1, 2], [3, 4, 3, 4]]
    // top2 = [[2, 2], [4, 4]]
    // ReduceSum(axis=-1) = [4.0, 8.0]
    assert_eq!(out, vec![4.0, 8.0]);
}

#[test]
fn test_subgraph_structural_hash_and_compilation_cache() {
    let mlir_layer_0 = r#"
module @decoder_block_0 {
  func.func @layer_0(%x0: tensor<2x4xf32>, %w0: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %sum0 = stablehlo.add %x0, %w0 : tensor<2x4xf32>
    %act0 = stablehlo.tanh %sum0 : tensor<2x4xf32>
    func.return %act0 : tensor<2x4xf32>
  }
}
"#;
    let mlir_layer_31 = r#"
module @decoder_block_31 {
  func.func @layer_31(%hidden: tensor<2x4xf32>, %weight: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %added = stablehlo.add %hidden, %weight : tensor<2x4xf32>
    %out = stablehlo.tanh %added : tensor<2x4xf32>
    func.return %out : tensor<2x4xf32>
  }
}
"#;
    let mod_0 = parse_mlir(mlir_layer_0).unwrap();
    let mod_31 = parse_mlir(mlir_layer_31).unwrap();

    // Despite different module, function, and SSA variable names, structural hashes match!
    assert_eq!(
        compute_module_structural_hash(&mod_0),
        compute_module_structural_hash(&mod_31)
    );

    let registry = BackendRegistry::with_builtin_backends();
    let config = TargetConfig::default();
    let mut cache = CompilationCache::new();

    // First compilation: cold miss
    let (code_0, hit_0) = registry
        .generate_cached("c", &mod_0, &config, &mut cache)
        .unwrap();
    assert!(!hit_0);
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 0);
    assert_eq!(cache.len(), 1);

    // Second compilation of structurally identical decoder block 31: warm hit in O(1)
    let (code_31, hit_31) = registry
        .generate_cached("c", &mod_31, &config, &mut cache)
        .unwrap();
    assert!(hit_31);
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 1);
    assert_eq!(cache.len(), 1);
    assert_eq!(code_0, code_31);

    // Multi-function module with 3 identical decoder layers and 1 main function:
    let multi_layer_mlir = r#"
module @transformer_3_layers {
  func.func @layer_0(%x: tensor<2x4xf32>, %w: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.add %x, %w : tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
  func.func @layer_1(%a: tensor<2x4xf32>, %b: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.add %a, %b : tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
  func.func @layer_2(%p: tensor<2x4xf32>, %q: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.add %p, %q : tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
  func.func @main(%in: tensor<2x4xf32>, %w: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.multiply %in, %w : tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}
"#;
    let multi_mod = parse_mlir(multi_layer_mlir).unwrap();
    let fn_hashes = compute_function_structural_hashes(&multi_mod);
    assert_eq!(fn_hashes.len(), 4);
    assert_eq!(fn_hashes[0].1, fn_hashes[1].1);
    assert_eq!(fn_hashes[1].1, fn_hashes[2].1);
    assert_ne!(fn_hashes[0].1, fn_hashes[3].1);
    assert_eq!(CompilationCache::analyze_layer_reuse(&multi_mod), (2, 4));
}

#[test]
fn test_nvtx_roctx_hardware_profiler_range_emission() {
    let mlir = r#"
module @profiler_test {
  func.func @main(%x: tensor<2x4xf32>, %y: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %0 = stablehlo.add %x, %y : tensor<2x4xf32>
    func.return %0 : tensor<2x4xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).unwrap();
    let pass_reg = PassRegistry::with_builtin_passes();
    let mut pm =
        PassManager::from_pipeline_str(&pass_reg, "instrument-profiling(filter=all)").unwrap();
    pm.run(&mut module).unwrap();

    let backend_reg = BackendRegistry::with_builtin_backends();
    let cfg = TargetConfig::default();

    let c_src = backend_reg.generate("c", &module, &cfg).unwrap();
    assert!(c_src.contains("#ifdef CASTFORGE_ENABLE_NVTX"));
    assert!(c_src.contains("#include <nvToolsExt.h>"));
    assert!(c_src.contains("nvtxRangePushA(\"stablehlo.add\");"));
    assert!(c_src.contains("nvtxRangePop();"));

    let cuda_src = backend_reg.generate("cuda", &module, &cfg).unwrap();
    assert!(cuda_src.contains("#ifdef CASTFORGE_ENABLE_NVTX"));
    assert!(cuda_src.contains("#include <nvToolsExt.h>"));
    assert!(cuda_src.contains("cudaError_t main_cuda_launch("));
    assert!(cuda_src.contains("nvtxRangePushA(\"main:stablehlo.add\");"));
    assert!(cuda_src.contains("nvtxRangePop();"));

    let hip_src = backend_reg.generate("hip", &module, &cfg).unwrap();
    assert!(hip_src.contains("#ifdef CASTFORGE_ENABLE_ROCTX"));
    assert!(hip_src.contains("#include <roctx.h>"));
    assert!(hip_src.contains("hipError_t main_hip_launch("));
    assert!(hip_src.contains("roctxRangePushA(\"main:stablehlo.add\");"));
    assert!(hip_src.contains("roctxRangePop();"));

    let rust_src = backend_reg.generate("rust", &module, &cfg).unwrap();
    assert!(rust_src.contains("// [profile:region(id=0, label=\"stablehlo.add\")]"));
    assert!(rust_src.contains("std::hint::black_box(\"stablehlo.add\")"));
}

#[test]
fn test_c_header_matches_capi_exports() {
    use std::path::Path;

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let capi_src = std::fs::read_to_string(root.join("crates/castforge-capi/src/lib.rs"))
        .expect("read castforge-capi lib.rs");
    let header_src = std::fs::read_to_string(root.join("include/castforge.h"))
        .expect("read include/castforge.h");

    let mut capi_exports: Vec<String> = Vec::new();
    for line in capi_src.lines() {
        if let Some(idx) = line.find("extern \"C\" fn ") {
            let after = &line[idx + "extern \"C\" fn ".len()..];
            if let Some(paren) = after.find('(') {
                let sym = after[..paren].trim();
                if sym.starts_with("castforge_") {
                    capi_exports.push(sym.to_string());
                }
            }
        }
    }
    capi_exports.sort();
    capi_exports.dedup();
    assert!(
        !capi_exports.is_empty(),
        "no C ABI exports parsed from lib.rs"
    );

    let mut header_decls: Vec<String> = Vec::new();
    for line in header_src.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') || trimmed.starts_with("/*") || trimmed.starts_with('*') {
            continue;
        }
        if let Some(paren) = trimmed.find('(') {
            let prefix = &trimmed[..paren];
            if let Some(sym) = prefix
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .rfind(|s| !s.is_empty())
                && sym.starts_with("castforge_")
            {
                header_decls.push(sym.to_string());
            }
        }
    }
    header_decls.sort();
    header_decls.dedup();

    assert_eq!(
        capi_exports, header_decls,
        "include/castforge.h declarations drifted from crates/castforge-capi/src/lib.rs"
    );

    let expected_abi = format!(
        "#define CASTFORGE_ABI_VERSION {}U",
        castforge::ffi::castforge_abi_version()
    );
    assert!(
        header_src.contains(&expected_abi),
        "include/castforge.h missing matching `{expected_abi}`"
    );
}

#[test]
fn test_lazy_splats_end_to_end_ffi_passes_and_loop_lowering() {
    use castforge::codegen::TargetConfig;
    use castforge::ir::{ConstFillValues, LoopStmt};
    use castforge::passes::Pass;
    use castforge::passes::loops::lower_to_loop_ir;
    use castforge::passes::weights::ExternalizeWeightsPass;
    use std::ffi::{CStr, CString};
    use std::fmt::Write as _;

    let mut splat_mlir =
        String::from("module @splat10 {\n  func.func @main() -> tensor<16777216xf32> {\n");
    for i in 0..10 {
        let lit = if i % 2 == 0 { "0.0" } else { "[0.0]" };
        let _ = writeln!(
            splat_mlir,
            "    %c{i} = stablehlo.constant dense<{lit}> : tensor<16777216xf32>"
        );
    }
    splat_mlir.push_str("    func.return %c0 : tensor<16777216xf32>\n  }\n}\n");

    // Default parse defers inline dense literals without populating tensor_store.
    let deferred = parse_mlir(&splat_mlir).unwrap();
    assert_eq!(deferred.tensor_store.len(), 0);
    assert_eq!(deferred.tensor_store.materialized_bytes(), 0);

    // Eager inline dense parsing stores lazy splat entries without materializing 64 MiB vectors.
    let mut module = castforge::ir::MlirParser::new()
        .with_eager_inline_dense(true)
        .parse_module(&splat_mlir)
        .unwrap();
    assert_eq!(module.tensor_store.len(), 10);
    assert_eq!(module.tensor_store.materialized_bytes(), 0);

    // Externalize and re-inline large splats without materializing 64 MiB vectors.
    let mut ext_pass = ExternalizeWeightsPass {
        min_elements: 2,
        inline: false,
    };
    let ext_res = ext_pass.run(&mut module).unwrap();
    assert!(ext_res.changed);
    assert_eq!(module.tensor_store.materialized_bytes(), 0);

    // Lower externalized lazy splat to LoopIR and verify it stays ConstFillValues::Splat.
    let loop_mod = lower_to_loop_ir(&module, &TargetConfig::default());
    let has_splat_fill = loop_mod.kernels.iter().any(|k| {
        k.body.iter().any(|s| {
            matches!(
                s,
                LoopStmt::ConstFill {
                    values: ConstFillValues::Splat {
                        len: 16_777_216,
                        ..
                    },
                    ..
                }
            )
        })
    });
    assert!(has_splat_fill);

    // Verify externalized large splat works in FoldConstantsPass, C99, and Rust codegen.
    let main_fn = module.functions()[0];
    let entry_block = module.regions[module.ops[main_fn].regions[0]].blocks[0];
    let first_op = module.blocks[entry_block].ops[0];
    let first_val = module.ops[first_op].results[0];
    assert_eq!(
        castforge::passes::FoldConstantsPass::const_splat(&module, first_val),
        Some(0.0)
    );
    assert_eq!(module.tensor_store.materialized_bytes(), 0);
    let c_code = castforge::codegen::emit_c_module(&module).unwrap();
    assert!(c_code.contains("WORKSPACE_F32_ELEMS ((size_t)167772160ULL)"));
    assert!(c_code.contains("calloc(167772160, sizeof(float))"));
    let rust_code = castforge::codegen::emit_rust_module(&module).unwrap();
    assert!(rust_code.contains("vec![0.0_f32; 16777216]"));

    let mut inl_pass = ExternalizeWeightsPass {
        min_elements: 2,
        inline: true,
    };
    let inl_res = inl_pass.run(&mut module).unwrap();
    assert!(inl_res.changed);
    assert_eq!(module.tensor_store.materialized_bytes(), 0);

    // Verify C FFI handles 10 large splats cleanly without OOM.
    let c_mlir = CString::new(splat_mlir).unwrap();
    let c_pipe = CString::new("dce").unwrap();
    let mut out_mlir: *mut c_char = ptr::null_mut();
    let mut out_err: *mut c_char = ptr::null_mut();
    let status = unsafe {
        castforge_optimize_mlir(
            c_mlir.as_ptr(),
            c_pipe.as_ptr(),
            &raw mut out_mlir,
            ptr::null_mut(),
            &raw mut out_err,
        )
    };
    assert_eq!(status, 0);
    assert!(out_err.is_null());
    assert!(!out_mlir.is_null());
    let out_str = unsafe { CStr::from_ptr(out_mlir) }.to_str().unwrap();
    assert!(out_str.contains("stablehlo.constant"));
    unsafe { castforge_free_string(out_mlir) };
}

#[test]
fn test_lazy_safetensors_quantized_i8_parity_loop_lowering_and_ffi() {
    use castforge::codegen::{
        TargetConfig, emit_c_module, emit_rust_module, emit_wgsl_module_with_config,
        evaluate_function, inspect_module, lower_to_loop_ir, try_lower_to_loop_ir,
    };
    use castforge::ir::{DType, Dim, TensorBacking, TensorEntry, TensorStore, TensorType};
    use castforge::passes::{ExternalizeWeightsPass, Pass, PruneWeightsPass};

    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("castforge_lazy_parity_{pid}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // Build a SafeTensors file containing both F32 and quantized I8 (with scale & zero_point).
    let mut store = TensorStore::new();
    store.insert(TensorEntry::from_f32(
        "w_f32",
        TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
        vec![1.5, -0.5, 2.0, 0.25],
    ));
    store.insert(TensorEntry {
        name: "w_q".to_string(),
        ty: TensorType::new(
            vec![Dim::Static(2), Dim::Static(2)],
            DType::QuantUniform {
                storage_type: Box::new(DType::I8),
                expressed_type: Box::new(DType::F32),
                scale: "0.5".to_string(),
                zero_point: 1,
            },
        ),
        backing: TensorBacking::QuantizedI8 {
            data: vec![-1, 1, 3, 5],
            scale: 0.5,
            zero_point: 1,
        },
    });
    let st_path = dir.join("weights.safetensors");
    store
        .save_safetensors_file(&st_path)
        .expect("save weights.safetensors");

    let q_mlir = concat!(
        "module @q_parity {\n",
        "  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {\n",
        "    %wq = stablehlo.constant dense_resource<w_q> : ",
        "tensor<2x2x!quant.uniform<i8:f32, 0.5:1>>\n",
        "    %wf = stablehlo.constant dense_resource<w_f32> : tensor<2x2xf32>\n",
        "    %dq = stablehlo.uniform_dequantize %wq : ",
        "(tensor<2x2x!quant.uniform<i8:f32, 0.5:1>>) -> tensor<2x2xf32>\n",
        "    %s1 = stablehlo.add %x, %dq : tensor<2x2xf32>\n",
        "    %s2 = stablehlo.add %s1, %wf : tensor<2x2xf32>\n",
        "    func.return %s2 : tensor<2x2xf32>\n",
        "  }\n",
        "}\n",
    );

    let mut eager_mod = parse_mlir(q_mlir).expect("parse eager q_mlir");
    eager_mod
        .tensor_store
        .load_safetensors_file(&st_path)
        .expect("eager load");
    let mut lazy_mod = parse_mlir(q_mlir).expect("parse lazy q_mlir");
    lazy_mod
        .tensor_store
        .load_safetensors_lazy_file(&st_path)
        .expect("lazy load");
    assert_eq!(lazy_mod.tensor_store.materialized_bytes(), 0);
    assert!(matches!(
        lazy_mod.tensor_store.get("w_q").expect("w_q").backing,
        TensorBacking::ExternalFile { .. }
    ));

    // 1. Inspect parity
    assert_eq!(
        serde_json::to_value(inspect_module(&lazy_mod)).expect("lazy inspect json"),
        serde_json::to_value(inspect_module(&eager_mod)).expect("eager inspect json")
    );

    // 2. Eval parity
    let inputs = vec![vec![1.0_f32, 2.0, 3.0, 4.0]];
    let eager_out =
        evaluate_function(&eager_mod, eager_mod.functions()[0], &inputs).expect("eager eval");
    let lazy_out =
        evaluate_function(&lazy_mod, lazy_mod.functions()[0], &inputs).expect("lazy eval");
    assert_eq!(lazy_out, eager_out);

    // 3. C / Rust / WGSL codegen parity
    assert_eq!(
        emit_c_module(&lazy_mod).expect("lazy c"),
        emit_c_module(&eager_mod).expect("eager c")
    );
    assert_eq!(
        emit_rust_module(&lazy_mod).expect("lazy rust"),
        emit_rust_module(&eager_mod).expect("eager rust")
    );
    let wgsl_cfg = TargetConfig::default();
    assert_eq!(
        emit_wgsl_module_with_config(&lazy_mod, &wgsl_cfg).expect("lazy wgsl"),
        emit_wgsl_module_with_config(&eager_mod, &wgsl_cfg).expect("eager wgsl")
    );

    // 4. Prune & externalize-inline parity for quantized I8 + F32 constants
    let mut eager_inline = eager_mod.clone();
    let mut lazy_inline = lazy_mod.clone();
    ExternalizeWeightsPass {
        min_elements: 2,
        inline: true,
    }
    .run(&mut eager_inline)
    .expect("eager inline");
    ExternalizeWeightsPass {
        min_elements: 2,
        inline: true,
    }
    .run(&mut lazy_inline)
    .expect("lazy inline");
    assert_eq!(
        castforge::ir::print_mlir(&lazy_inline),
        castforge::ir::print_mlir(&eager_inline)
    );

    let mut eager_prune = eager_mod.clone();
    let mut lazy_prune = lazy_mod.clone();
    PruneWeightsPass::default()
        .run(&mut eager_prune)
        .expect("eager prune");
    PruneWeightsPass::default()
        .run(&mut lazy_prune)
        .expect("lazy prune");
    let no_resources = castforge::ir::PrintOptions {
        emit_resources: castforge::ir::ResourceEmitPolicy::Never,
        ..castforge::ir::PrintOptions::default()
    };
    assert_eq!(
        castforge::ir::print_mlir_with_options(&lazy_prune, no_resources),
        castforge::ir::print_mlir_with_options(&eager_prune, no_resources)
    );
    assert!(!castforge::ir::print_mlir(&lazy_prune).contains("dialect_resources"));
    assert!(castforge::ir::print_mlir(&eager_prune).contains("dialect_resources"));

    // 5. SafeTensors export parity
    let eager_export = castforge::ir::collect_module_tensors(&eager_mod)
        .to_safetensors_bytes()
        .expect("eager export");
    let lazy_export = castforge::ir::collect_module_tensors(&lazy_mod)
        .to_safetensors_bytes()
        .expect("lazy export");
    let eager_reloaded =
        TensorStore::from_safetensors_bytes(&eager_export).expect("reload eager export");
    let lazy_reloaded =
        TensorStore::from_safetensors_bytes(&lazy_export).expect("reload lazy export");
    assert_eq!(
        lazy_reloaded.get("w_q").expect("w_q").ty,
        eager_reloaded.get("w_q").expect("w_q").ty
    );
    assert_eq!(
        lazy_reloaded.get("w_q").expect("w_q").to_f32_vec().unwrap(),
        eager_reloaded
            .get("w_q")
            .expect("w_q")
            .to_f32_vec()
            .unwrap()
    );

    // 6. Loop lowering parity (both strict and non-strict) for ExternalFile constants
    let loop_mlir = r#"
module @loop_lazy {
  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %w_f32 = stablehlo.constant dense_resource<w_f32> : tensor<2x2xf32>
    %y = stablehlo.add %x, %w_f32 : tensor<2x2xf32>
    func.return %y : tensor<2x2xf32>
  }
}
"#;
    let mut eager_loop_mod = parse_mlir(loop_mlir).expect("parse eager loop_mlir");
    eager_loop_mod
        .tensor_store
        .load_safetensors_file(&st_path)
        .expect("eager loop load");
    let mut lazy_loop_mod = parse_mlir(loop_mlir).expect("parse lazy loop_mlir");
    lazy_loop_mod
        .tensor_store
        .load_safetensors_lazy_file(&st_path)
        .expect("lazy loop load");
    let cfg = TargetConfig::default();
    let eager_strict = try_lower_to_loop_ir(&eager_loop_mod, &cfg).expect("eager strict");
    let lazy_strict = try_lower_to_loop_ir(&lazy_loop_mod, &cfg).expect("lazy strict");
    assert_eq!(format!("{lazy_strict:?}"), format!("{eager_strict:?}"));
    let eager_nonstrict = lower_to_loop_ir(&eager_loop_mod, &cfg);
    let lazy_nonstrict = lower_to_loop_ir(&lazy_loop_mod, &cfg);
    assert_eq!(
        format!("{lazy_nonstrict:?}"),
        format!("{eager_nonstrict:?}")
    );

    // 7. Create a sharded SafeTensors index manifest pointing to weights.safetensors
    let idx_path = dir.join("model.safetensors.index.json");
    std::fs::write(
        &idx_path,
        concat!(
            r#"{"metadata":{},"weight_map":{"#,
            r#""w_f32":"weights.safetensors","w_q":"weights.safetensors"}}"#,
        ),
    )
    .expect("write index.json");

    // 8. Verify all four C FFI entry points with both single-file and sharded index weights
    let c_mlir = CString::new(q_mlir).expect("c_mlir");
    let c_empty = CString::new("").expect("c_empty");
    let c_target = CString::new("c").expect("c_target");
    let c_fn = CString::new("main").expect("c_fn");
    let c_inputs = CString::new("[[1.0, 2.0, 3.0, 4.0]]").expect("c_inputs");
    let c_fmt = CString::new("safetensors").expect("c_fmt");

    let mut ffi_codes = Vec::new();
    let mut ffi_inspects = Vec::new();
    let mut ffi_runs = Vec::new();

    for (idx, w_file) in [&st_path, &idx_path].iter().enumerate() {
        let c_w = CString::new(w_file.to_str().expect("utf8 path")).expect("c_w");

        let mut out_code: *mut c_char = ptr::null_mut();
        let mut out_err: *mut c_char = ptr::null_mut();
        let st = unsafe {
            castforge::ffi::castforge_compile_mlir_with_config(
                c_mlir.as_ptr(),
                c_empty.as_ptr(),
                c_target.as_ptr(),
                c_empty.as_ptr(),
                c_w.as_ptr(),
                &raw mut out_code,
                &raw mut out_err,
            )
        };
        assert_eq!(st, 0, "ffi codegen failed for {w_file:?}");
        assert!(out_err.is_null());
        ffi_codes.push(
            unsafe { CStr::from_ptr(out_code) }
                .to_str()
                .expect("utf8")
                .to_string(),
        );
        unsafe { castforge_free_string(out_code) };

        let mut out_rep: *mut c_char = ptr::null_mut();
        let mut out_err: *mut c_char = ptr::null_mut();
        let st = unsafe {
            castforge::ffi::castforge_inspect_mlir(
                c_mlir.as_ptr(),
                c_empty.as_ptr(),
                c_w.as_ptr(),
                &raw mut out_rep,
                &raw mut out_err,
            )
        };
        assert_eq!(st, 0, "ffi inspect failed for {w_file:?}");
        assert!(out_err.is_null());
        ffi_inspects.push(
            unsafe { CStr::from_ptr(out_rep) }
                .to_str()
                .expect("utf8")
                .to_string(),
        );
        unsafe { castforge_free_string(out_rep) };

        let mut out_run: *mut c_char = ptr::null_mut();
        let mut out_err: *mut c_char = ptr::null_mut();
        let st = unsafe {
            castforge::ffi::castforge_run_mlir(
                c_mlir.as_ptr(),
                c_fn.as_ptr(),
                c_inputs.as_ptr(),
                c_w.as_ptr(),
                &raw mut out_run,
                &raw mut out_err,
            )
        };
        assert_eq!(st, 0, "ffi run failed for {w_file:?}");
        assert!(out_err.is_null());
        ffi_runs.push(
            unsafe { CStr::from_ptr(out_run) }
                .to_str()
                .expect("utf8")
                .to_string(),
        );
        unsafe { castforge_free_string(out_run) };

        let export_out = dir.join(format!("ffi_exported_{idx}.safetensors"));
        let c_out = CString::new(export_out.to_str().expect("utf8")).expect("c_out");
        let mut out_err: *mut c_char = ptr::null_mut();
        let st = unsafe {
            castforge::ffi::castforge_export_model(
                c_mlir.as_ptr(),
                c_out.as_ptr(),
                c_fmt.as_ptr(),
                c_empty.as_ptr(),
                c_w.as_ptr(),
                &raw mut out_err,
            )
        };
        assert_eq!(st, 0, "ffi export failed for {w_file:?}");
        assert!(out_err.is_null());
        assert!(export_out.is_file());
    }

    assert_eq!(ffi_codes[0], ffi_codes[1]);
    assert_eq!(ffi_inspects[0], ffi_inspects[1]);
    assert_eq!(ffi_runs[0], ffi_runs[1]);

    // 9. Verify LoadWeightsTranslator loads both single-file and index lazily
    #[cfg(feature = "cli")]
    {
        use castforge::cli::chain::LoadWeightsTranslator;
        use castforge::ir::{Payload, Translator};

        for w_file in [&st_path, &idx_path] {
            let mut tr = LoadWeightsTranslator {
                path: w_file.clone(),
            };
            let base = parse_mlir(q_mlir).expect("parse for chain");
            let loaded = tr
                .translate(Payload::from_ir(base))
                .expect("LoadWeightsTranslator::translate")
                .into_ir()
                .expect("into_ir");
            assert_eq!(loaded.tensor_store.materialized_bytes(), 0);
            assert!(matches!(
                loaded.tensor_store.get("w_q").expect("w_q").backing,
                TensorBacking::ExternalFile { .. }
            ));
            assert!(matches!(
                loaded.tensor_store.get("w_f32").expect("w_f32").backing,
                TensorBacking::ExternalFile { .. }
            ));
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}
