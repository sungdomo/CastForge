//! Tests for WGSL dispatch metadata export, limit validation, emit-only GPU diagnostics,
//! and end-to-end `wgpu` execution across library APIs, `CastForgeSession` FFI, and CLI.

use castforge::codegen::{
    CodegenTarget, HardwareRoofline, JitAutotuneOptions, TargetConfig,
    WGPU_MAX_STAGES_PER_QUERY_SET, WGPU_QUERY_RESOLVE_ALIGNMENT, WgpuDispatchLimits,
    WgslBindingKind, WgslStorageType, align_up_u64, autotune_module_jit_with_options,
    emit_wgsl_module_with_metadata, jit_execute_and_benchmark, plan_timestamp_query_chunks,
    validate_dispatch_plan_limits,
};
use castforge::ir::parse_mlir;

const SINGLE_STAGE_ADD_MLIR: &str = r#"
module @single_stage_add {
  func.func @forward(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
    %c = stablehlo.add %a, %b : tensor<8xf32>
    func.return %c : tensor<8xf32>
  }
}
"#;

const MULTI_STAGE_ARENA_MLIR: &str = r#"
module @multi_stage_arena {
  func.func @forward(%x: tensor<4x4xf32>, %w: tensor<4x4xf32>, %b: tensor<4x4xf32>)
      -> tensor<4x4xf32> {
    %mm = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
    %sum = stablehlo.add %mm, %b : tensor<4x4xf32>
    %zero = stablehlo.constant dense<0.0> : tensor<4x4xf32>
    %relu = stablehlo.maximum %sum, %zero : tensor<4x4xf32>
    %scaled = stablehlo.multiply %relu, %b : tensor<4x4xf32>
    func.return %scaled : tensor<4x4xf32>
  }
}
"#;

const I32_ADD_MLIR: &str = r#"
module @i32_add {
  func.func @forward(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %c = stablehlo.add %a, %b : tensor<4xi32>
    func.return %c : tensor<4xi32>
  }
}
"#;

const MULTI_OUTPUT_MLIR: &str = r#"
module @multi_output {
  func.func @forward(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<8xf32>)
      -> (tensor<4xf32>, tensor<8xf32>) {
    %sum = stablehlo.add %a, %b : tensor<4xf32>
    %sq = stablehlo.multiply %c, %c : tensor<8xf32>
    func.return %sum, %sq : tensor<4xf32>, tensor<8xf32>
  }
}
"#;

#[test]
fn test_wgsl_metadata_single_stage_and_i32() {
    let module = parse_mlir(SINGLE_STAGE_ADD_MLIR).expect("parse single-stage MLIR");
    let cfg = TargetConfig {
        wgsl_workgroup_size: 32,
        ..TargetConfig::default()
    };
    let compiled = emit_wgsl_module_with_metadata(&module, &cfg).expect("emit WGSL metadata");
    assert_eq!(compiled.kernels.len(), 1);
    let plan = &compiled.kernels[0];
    assert_eq!(plan.kernel_name, "forward");
    assert_eq!(plan.workgroup_size, 32);
    assert_eq!(plan.arena_elems, 0);
    assert!(plan.non_arena_workspaces.is_empty());
    assert_eq!(plan.outputs.len(), 1);
    assert_eq!(plan.outputs[0].elem_count, 8);
    assert_eq!(plan.outputs[0].storage_type, WgslStorageType::F32);
    assert_eq!(plan.bindings.len(), 3);
    assert_eq!(plan.bindings[0].binding, 0);
    assert_eq!(
        plan.bindings[0].kind,
        WgslBindingKind::Input { param_index: 0 }
    );
    assert!(plan.bindings[0].read_only);
    assert_eq!(plan.bindings[1].binding, 1);
    assert_eq!(
        plan.bindings[1].kind,
        WgslBindingKind::Input { param_index: 1 }
    );
    assert_eq!(plan.bindings[2].binding, 2);
    assert_eq!(
        plan.bindings[2].kind,
        WgslBindingKind::Output { output_index: 0 }
    );
    assert!(!plan.bindings[2].read_only);
    assert_eq!(plan.stages.len(), 1);
    assert_eq!(plan.stages[0].entry_point, "forward_wgsl");
    assert_eq!(plan.stages[0].workgroups_x, 1);
    assert!(compiled.shader_source.contains("fn forward_wgsl("));

    let i32_mod = parse_mlir(I32_ADD_MLIR).expect("parse i32 MLIR");
    let i32_compiled =
        emit_wgsl_module_with_metadata(&i32_mod, &TargetConfig::default()).expect("emit i32 WGSL");
    let i32_plan = &i32_compiled.kernels[0];
    assert_eq!(i32_plan.outputs.len(), 1);
    assert_eq!(i32_plan.outputs[0].storage_type, WgslStorageType::I32);
    assert!(
        i32_plan
            .bindings
            .iter()
            .all(|b| b.storage_type == WgslStorageType::I32)
    );
}

#[test]
fn test_wgsl_metadata_multi_stage_with_arena() {
    let module = parse_mlir(MULTI_STAGE_ARENA_MLIR).expect("parse multi-stage MLIR");
    let compiled = emit_wgsl_module_with_metadata(&module, &TargetConfig::default())
        .expect("emit multi-stage WGSL");
    assert_eq!(compiled.kernels.len(), 1);
    let plan = &compiled.kernels[0];
    assert!(
        plan.arena_elems > 0 || !plan.non_arena_workspaces.is_empty(),
        "expected workspace or cf_arena allocation for multi-stage module"
    );
    assert!(
        plan.stages.len() >= 2,
        "expected multiple compute stages, got {}",
        plan.stages.len()
    );
    for stage in &plan.stages {
        assert!(
            compiled
                .shader_source
                .contains(&format!("fn {}(", stage.entry_point)),
            "missing emitted entry point `{}`",
            stage.entry_point
        );
        assert!(stage.extent >= 1);
        assert!(stage.workgroups_x >= 1);
    }
}

#[test]
fn test_wgsl_dispatch_plan_limit_validation() {
    let module = parse_mlir(MULTI_STAGE_ARENA_MLIR).expect("parse multi-stage MLIR");
    let compiled =
        emit_wgsl_module_with_metadata(&module, &TargetConfig::default()).expect("emit WGSL");
    let plan = &compiled.kernels[0];

    let generous = WgpuDispatchLimits {
        max_storage_buffers_per_shader_stage: 16,
        max_storage_buffer_binding_size: 1 << 20,
        max_buffer_size: 1 << 20,
        max_compute_workgroup_size_x: 256,
        max_compute_invocations_per_workgroup: 256,
        max_compute_workgroups_per_dimension: 65535,
    };
    validate_dispatch_plan_limits(plan, &generous).expect("generous limits should pass");

    let low_bindings = WgpuDispatchLimits {
        max_storage_buffers_per_shader_stage: 2,
        ..generous
    };
    let err = validate_dispatch_plan_limits(plan, &low_bindings)
        .expect_err("should fail on binding count limit");
    assert!(
        err.to_string()
            .contains("max_storage_buffers_per_shader_stage")
    );

    let low_buf_size = WgpuDispatchLimits {
        max_storage_buffer_binding_size: 4,
        ..generous
    };
    let err = validate_dispatch_plan_limits(plan, &low_buf_size)
        .expect_err("should fail on storage binding size limit");
    assert!(err.to_string().contains("max_storage_buffer_binding_size"));

    let low_wg = WgpuDispatchLimits {
        max_compute_workgroup_size_x: 16,
        ..generous
    };
    let err = validate_dispatch_plan_limits(plan, &low_wg)
        .expect_err("should fail on workgroup size limit");
    assert!(err.to_string().contains("max_compute_workgroup_size_x"));
}

#[test]
fn test_wgsl_metadata_multi_output_and_storage_binding_limit() {
    let module = parse_mlir(MULTI_OUTPUT_MLIR).expect("parse multi-output MLIR");
    let compiled = emit_wgsl_module_with_metadata(&module, &TargetConfig::default())
        .expect("emit multi-output WGSL");
    assert_eq!(compiled.kernels.len(), 1);
    let plan = &compiled.kernels[0];
    assert_eq!(plan.outputs.len(), 2);
    assert_eq!(plan.outputs[0].elem_count, 4);
    assert_eq!(plan.outputs[0].storage_type, WgslStorageType::F32);
    assert_eq!(plan.outputs[1].elem_count, 8);
    assert_eq!(plan.outputs[1].storage_type, WgslStorageType::F32);

    let out_bindings: Vec<_> = plan
        .bindings
        .iter()
        .filter(|b| matches!(b.kind, WgslBindingKind::Output { .. }))
        .collect();
    assert_eq!(out_bindings.len(), 2);
    assert_eq!(
        out_bindings[0].kind,
        WgslBindingKind::Output { output_index: 0 }
    );
    assert!(!out_bindings[0].read_only);
    assert_eq!(
        out_bindings[1].kind,
        WgslBindingKind::Output { output_index: 1 }
    );
    assert!(!out_bindings[1].read_only);

    let too_few_bindings = WgpuDispatchLimits {
        max_storage_buffers_per_shader_stage: (plan.bindings.len() as u32).saturating_sub(1),
        max_storage_buffer_binding_size: 1 << 20,
        max_buffer_size: 1 << 20,
        max_compute_workgroup_size_x: 256,
        max_compute_invocations_per_workgroup: 256,
        max_compute_workgroups_per_dimension: 65535,
    };
    let err = validate_dispatch_plan_limits(plan, &too_few_bindings)
        .expect_err("should reject multi-output shader exceeding storage binding limit");
    assert!(
        err.to_string()
            .contains("max_storage_buffers_per_shader_stage"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_emit_only_gpu_targets_return_clear_diagnostic() {
    let module = parse_mlir(SINGLE_STAGE_ADD_MLIR).expect("parse MLIR");
    let roofline = HardwareRoofline::default();
    for target in [
        CodegenTarget::Cuda,
        CodegenTarget::Msl,
        CodegenTarget::Hip,
        CodegenTarget::OpenCl,
    ] {
        let bench_err = jit_execute_and_benchmark(&module, target, &TargetConfig::default(), 1, 1)
            .expect_err("emit-only GPU target should fail in bench");
        let bench_msg = bench_err.to_string();
        assert!(bench_msg.contains("emit-only"), "got: {bench_msg}");
        assert!(bench_msg.contains("wgsl"), "got: {bench_msg}");

        let tune_err = autotune_module_jit_with_options(
            &module,
            &roofline,
            &JitAutotuneOptions {
                top_k_empirically: 1,
                allow_analytical_fallback: false,
                target,
                tuning_db_path: None,
                cache_compile_failures: false,
                ..JitAutotuneOptions::default()
            },
        )
        .expect_err("emit-only GPU target should fail in autotune");
        let tune_msg = tune_err.to_string();
        assert!(tune_msg.contains("emit-only"), "got: {tune_msg}");
        assert!(tune_msg.contains("wgsl"), "got: {tune_msg}");
    }
}

#[test]
fn test_timestamp_query_chunk_planning_and_alignment() {
    assert_eq!(
        align_up_u64(0, WGPU_QUERY_RESOLVE_ALIGNMENT).expect("align 0"),
        0
    );
    assert_eq!(
        align_up_u64(16, WGPU_QUERY_RESOLVE_ALIGNMENT).expect("align 16"),
        256
    );
    assert_eq!(
        align_up_u64(256, WGPU_QUERY_RESOLVE_ALIGNMENT).expect("align 256"),
        256
    );
    assert_eq!(
        align_up_u64(257, WGPU_QUERY_RESOLVE_ALIGNMENT).expect("align 257"),
        512
    );
    assert!(align_up_u64(16, 0).is_err());

    let (chunks_1, total_1) =
        plan_timestamp_query_chunks(1, WGPU_MAX_STAGES_PER_QUERY_SET).expect("1 stage");
    assert_eq!(chunks_1, vec![(1, 0)]);
    assert_eq!(total_1, 256);

    let (chunks_16, total_16) =
        plan_timestamp_query_chunks(16, WGPU_MAX_STAGES_PER_QUERY_SET).expect("16 stages");
    assert_eq!(chunks_16, vec![(16, 0)]);
    assert_eq!(total_16, 256);

    let (chunks_17, total_17) =
        plan_timestamp_query_chunks(17, WGPU_MAX_STAGES_PER_QUERY_SET).expect("17 stages");
    assert_eq!(chunks_17, vec![(17, 0)]);
    assert_eq!(total_17, 512);

    let (chunks_many, total_many) =
        plan_timestamp_query_chunks(5000, WGPU_MAX_STAGES_PER_QUERY_SET).expect("5000 stages");
    assert_eq!(chunks_many.len(), 3);
    assert_eq!(chunks_many[0], (2048, 0));
    assert_eq!(chunks_many[1], (2048, 32_768));
    assert_eq!(chunks_many[2], (904, 65_536));
    for &(count, offset) in &chunks_many {
        assert!(count <= WGPU_MAX_STAGES_PER_QUERY_SET);
        assert_eq!(offset % WGPU_QUERY_RESOLVE_ALIGNMENT, 0);
    }
    assert_eq!(total_many % WGPU_QUERY_RESOLVE_ALIGNMENT, 0);
    assert!(total_many >= 65_536 + (904 * 16));
}

#[cfg(not(feature = "gpu-wgpu"))]
#[test]
fn test_wgsl_execution_without_feature_returns_actionable_error() {
    use castforge::codegen::{
        WgpuDeviceOptions, execute_wgsl_module, execute_wgsl_module_profiled,
        execute_wgsl_module_with_device, list_wgpu_devices,
    };
    use castforge::ffi::{
        CastForgeSession, castforge_free_string, castforge_list_devices, castforge_session_create,
    };
    use std::ffi::{CStr, CString};

    let list_err = list_wgpu_devices().expect_err("list_wgpu_devices should require gpu-wgpu");
    assert!(
        list_err.to_string().contains("--features gpu-wgpu"),
        "unexpected list_wgpu_devices error: {list_err}"
    );

    let mut devs_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
    let mut list_err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
    let list_rc = unsafe { castforge_list_devices(&raw mut devs_ptr, &raw mut list_err_ptr) };
    assert_ne!(list_rc, 0);
    assert!(devs_ptr.is_null());
    assert!(!list_err_ptr.is_null());
    let list_ffi_msg = unsafe { CStr::from_ptr(list_err_ptr) }
        .to_string_lossy()
        .into_owned();
    unsafe { castforge_free_string(list_err_ptr) };
    assert!(
        list_ffi_msg.contains("--features gpu-wgpu"),
        "unexpected castforge_list_devices error: {list_ffi_msg}"
    );

    let module = parse_mlir(SINGLE_STAGE_ADD_MLIR).expect("parse MLIR");
    let err = execute_wgsl_module(
        &module,
        &TargetConfig::default(),
        Some("forward"),
        &[vec![1.0; 8], vec![2.0; 8]],
    )
    .expect_err("should require gpu-wgpu feature");
    assert!(
        err.to_string().contains("--features gpu-wgpu"),
        "unexpected error: {err}"
    );

    let prof_err = execute_wgsl_module_profiled(
        &module,
        &TargetConfig::default(),
        Some("forward"),
        &[vec![1.0; 8], vec![2.0; 8]],
    )
    .expect_err("profiled execution should require gpu-wgpu feature");
    assert!(
        prof_err.to_string().contains("--features gpu-wgpu"),
        "unexpected profiled error: {prof_err}"
    );

    let dev_err = execute_wgsl_module_with_device(
        &module,
        &TargetConfig::default(),
        Some("forward"),
        &[vec![1.0; 8], vec![2.0; 8]],
        &WgpuDeviceOptions {
            device: Some("vulkan://0".to_string()),
            allow_cpu_fallback: false,
        },
    )
    .expect_err("execute_wgsl_module_with_device should require gpu-wgpu");
    assert!(
        dev_err.to_string().contains("--features gpu-wgpu"),
        "unexpected error: {dev_err}"
    );

    let mlir_c = CString::new(SINGLE_STAGE_ADD_MLIR).expect("CString");
    let cfg_c = CString::new(r#"{"execution_mode":"wgpu"}"#).expect("CString");
    let mut sess: *mut CastForgeSession = std::ptr::null_mut();
    let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
    let rc = unsafe {
        castforge_session_create(
            mlir_c.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            cfg_c.as_ptr(),
            &raw mut sess,
            &raw mut err_ptr,
        )
    };
    assert_ne!(rc, 0);
    assert!(sess.is_null());
    assert!(!err_ptr.is_null());
    let msg = unsafe { CStr::from_ptr(err_ptr) }
        .to_string_lossy()
        .into_owned();
    unsafe { castforge_free_string(err_ptr) };
    assert!(
        msg.contains("--features gpu-wgpu"),
        "unexpected FFI error: {msg}"
    );
    assert!(
        msg.contains("castforge-capi"),
        "expected castforge-capi build hint in FFI error: {msg}"
    );
}

#[cfg(feature = "gpu-wgpu")]
mod gpu_tests {
    use super::*;
    use castforge::codegen::{
        AutotuneCandidateStatus, JitBenchmarkOptions, WgpuExecutor, benchmark_wgsl_module,
        compare_output_tensors_with_tol, evaluate_function, generate_synthetic_inputs,
        jit_execute_and_benchmark_with_options,
    };
    use castforge::ffi::{
        CastForgeDType, CastForgeSession, CastForgeTensor, castforge_free_string,
        castforge_free_tensors, castforge_session_create, castforge_session_destroy,
        castforge_session_metadata, castforge_session_run,
    };
    use std::ffi::{CStr, CString};

    fn run_session_f32_case(mlir: &str, input_sets: &[Vec<(Vec<i64>, Vec<f32>)>]) {
        let module = parse_mlir(mlir).expect("parse MLIR");
        let fn_id = module.functions()[0];

        let mlir_c = CString::new(mlir).expect("CString");
        let cfg_c = CString::new(r#"{"execution_mode":"wgpu"}"#).expect("CString");
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();

        let rc = unsafe {
            castforge_session_create(
                mlir_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg_c.as_ptr(),
                &raw mut sess,
                &raw mut err_ptr,
            )
        };
        if rc != 0 {
            let msg = if err_ptr.is_null() {
                "unknown error".to_string()
            } else {
                let s = unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { castforge_free_string(err_ptr) };
                s
            };
            panic!("castforge_session_create(wgpu) failed: {msg}");
        }
        assert!(!sess.is_null());

        let mut meta_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
        let meta_rc =
            unsafe { castforge_session_metadata(sess, &raw mut meta_ptr, &raw mut err_ptr) };
        assert_eq!(meta_rc, 0);
        let meta_str = unsafe { CStr::from_ptr(meta_ptr) }
            .to_string_lossy()
            .into_owned();
        unsafe { castforge_free_string(meta_ptr) };
        let meta_json: serde_json::Value =
            serde_json::from_str(&meta_str).expect("parse session metadata JSON");
        assert_eq!(meta_json["execution_mode"], "wgpu");

        for inputs in input_sets {
            let ref_inputs: Vec<Vec<f32>> = inputs.iter().map(|(_, v)| v.clone()).collect();
            let expected = evaluate_function(&module, fn_id, &ref_inputs).expect("CPU eval");

            let mut byte_bufs: Vec<Vec<u8>> = inputs
                .iter()
                .map(|(_, vals)| vals.iter().flat_map(|v| v.to_le_bytes()).collect())
                .collect();
            let mut shapes: Vec<Vec<i64>> = inputs.iter().map(|(s, _)| s.clone()).collect();
            let tensors: Vec<CastForgeTensor> = byte_bufs
                .iter_mut()
                .zip(shapes.iter_mut())
                .map(|(bytes, shape)| CastForgeTensor {
                    data: bytes.as_mut_ptr(),
                    byte_len: bytes.len(),
                    shape: shape.as_mut_ptr(),
                    rank: shape.len(),
                    dtype: CastForgeDType::F32 as i32,
                })
                .collect();

            let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
            let mut out_num: usize = 0;
            let run_rc = unsafe {
                castforge_session_run(
                    sess,
                    tensors.as_ptr(),
                    tensors.len(),
                    &raw mut out_ptr,
                    &raw mut out_num,
                    &raw mut err_ptr,
                )
            };
            assert_eq!(run_rc, 0, "castforge_session_run failed");
            assert_eq!(out_num, 1);
            assert!(!out_ptr.is_null());

            let out_tensor = unsafe { &*out_ptr };
            let out_bytes =
                unsafe { std::slice::from_raw_parts(out_tensor.data, out_tensor.byte_len) };
            let actual: Vec<f32> = out_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            unsafe { castforge_free_tensors(out_ptr, out_num) };

            let rep = compare_output_tensors_with_tol(&expected, &[actual], 1e-4, 1e-4)
                .expect("compare outputs");
            assert!(
                rep.passed,
                "session output mismatch: {}",
                rep.format_failure()
            );
        }

        unsafe { castforge_session_destroy(sess) };
    }

    #[test]
    fn test_wgpu_executor_single_stage_multi_stage_and_i32() {
        let add_mod = parse_mlir(SINGLE_STAGE_ADD_MLIR).expect("parse add MLIR");
        let add_exec = WgpuExecutor::compile(&add_mod, &TargetConfig::default(), Some("forward"))
            .expect("compile add");
        let a = vec![1.0, 2.0, 3.0, 4.0, -1.5, 0.25, 10.0, 0.0];
        let b = vec![0.5, -2.0, 1.0, 2.0, 1.5, 0.75, -3.0, 42.0];
        let out = add_exec
            .execute(&[a.clone(), b.clone()])
            .expect("execute add");
        let expected =
            evaluate_function(&add_mod, add_mod.functions()[0], &[a, b]).expect("CPU eval");
        let rep = compare_output_tensors_with_tol(&expected, &[out], 1e-5, 1e-5).expect("cmp");
        assert!(rep.passed, "{}", rep.format_failure());

        let i32_mod = parse_mlir(I32_ADD_MLIR).expect("parse i32 MLIR");
        let i32_exec = WgpuExecutor::compile(&i32_mod, &TargetConfig::default(), Some("forward"))
            .expect("compile i32 add");
        let i32_out = i32_exec
            .execute(&[vec![1.0, -5.0, 10.0, 100.0], vec![2.0, 8.0, -3.0, 23.0]])
            .expect("execute i32 add");
        assert_eq!(i32_out, vec![3.0, 3.0, 7.0, 123.0]);

        let arena_mod = parse_mlir(MULTI_STAGE_ARENA_MLIR).expect("parse arena MLIR");
        let arena_exec =
            WgpuExecutor::compile(&arena_mod, &TargetConfig::default(), Some("forward"))
                .expect("compile multi-stage arena");
        let synth = generate_synthetic_inputs(&arena_mod, Some(arena_mod.functions()[0]))
            .expect("synthetic inputs");
        let arena_out = arena_exec.execute(&synth).expect("execute multi-stage");
        let arena_expected =
            evaluate_function(&arena_mod, arena_mod.functions()[0], &synth).expect("CPU eval");
        let arena_rep = compare_output_tensors_with_tol(&arena_expected, &[arena_out], 1e-4, 1e-4)
            .expect("cmp");
        assert!(arena_rep.passed, "{}", arena_rep.format_failure());
    }

    #[test]
    fn test_wgpu_bench_and_autotune_with_tuning_db() {
        let module = parse_mlir(MULTI_STAGE_ARENA_MLIR).expect("parse MLIR");
        let bench = jit_execute_and_benchmark_with_options(
            &module,
            CodegenTarget::Wgsl,
            &TargetConfig::default(),
            &JitBenchmarkOptions {
                warmup: 1,
                iterations: 3,
                repetitions: 1,
                ..JitBenchmarkOptions::default()
            },
        )
        .expect("WGSL bench should succeed");
        assert_eq!(bench.target, CodegenTarget::Wgsl);
        assert!(bench.numerics_verified);
        assert!(bench.min_latency_ns > 0.0);

        let db_path =
            std::env::temp_dir().join(format!("castforge_wgsl_tune_{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&db_path);
        let report = autotune_module_jit_with_options(
            &module,
            &HardwareRoofline::default(),
            &JitAutotuneOptions {
                top_k_empirically: 2,
                allow_analytical_fallback: false,
                target: CodegenTarget::Wgsl,
                tuning_db_path: Some(&db_path),
                cache_compile_failures: false,
                ..JitAutotuneOptions::default()
            },
        )
        .expect("WGSL autotune should succeed");
        assert_eq!(report.best.status, AutotuneCandidateStatus::JitVerified);
        assert!(db_path.exists(), "expected JSONL tuning DB to be written");
        let db_text = std::fs::read_to_string(&db_path).expect("read tuning DB");
        assert!(db_text.contains("\"Wgsl\""));
        let _ = std::fs::remove_file(&db_path);
    }

    #[test]
    fn test_wgpu_session_single_and_multi_stage_repeated_runs() {
        run_session_f32_case(
            SINGLE_STAGE_ADD_MLIR,
            &[
                vec![
                    (vec![8], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
                    (vec![8], vec![8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]),
                ],
                vec![
                    (vec![8], vec![-1.0, 0.5, 2.5, -3.0, 4.0, 0.0, 1.25, -0.75]),
                    (vec![8], vec![2.0, 1.5, -0.5, 3.0, -4.0, 9.0, 0.75, 0.75]),
                ],
            ],
        );

        run_session_f32_case(
            MULTI_STAGE_ARENA_MLIR,
            &[
                vec![
                    (vec![4, 4], (0..16).map(|i| (i as f32) * 0.1).collect()),
                    (
                        vec![4, 4],
                        (0..16).map(|i| ((i % 5) as f32) * 0.2).collect(),
                    ),
                    (vec![4, 4], vec![0.5; 16]),
                ],
                vec![
                    (
                        vec![4, 4],
                        (0..16).map(|i| -0.5 + (i as f32) * 0.15).collect(),
                    ),
                    (
                        vec![4, 4],
                        (0..16).map(|i| 0.3 - ((i % 4) as f32) * 0.1).collect(),
                    ),
                    (vec![4, 4], vec![-0.25; 16]),
                ],
            ],
        );
    }

    #[cfg(feature = "cli")]
    #[test]
    fn test_cli_wgsl_run_bench_and_autotune() {
        use std::process::Command;

        let bin = env!("CARGO_BIN_EXE_castforge");
        let model_path =
            std::env::temp_dir().join(format!("castforge_wgsl_cli_{}.mlir", std::process::id()));
        std::fs::write(&model_path, MULTI_STAGE_ARENA_MLIR).expect("write temp MLIR");

        let run_out = Command::new(bin)
            .args([
                "run",
                model_path.to_str().expect("path"),
                "--target",
                "wgsl",
                "--json",
            ])
            .output()
            .expect("run castforge run --target wgsl");
        assert!(
            run_out.status.success(),
            "castforge run failed: {}",
            String::from_utf8_lossy(&run_out.stderr)
        );
        let run_json: serde_json::Value =
            serde_json::from_slice(&run_out.stdout).expect("parse run JSON");
        assert_eq!(run_json["target"], "wgsl");
        assert_eq!(run_json["passed"], true);

        let bench_out = Command::new(bin)
            .args([
                "bench",
                model_path.to_str().expect("path"),
                "-t",
                "wgsl",
                "--warmup",
                "1",
                "--iters",
                "2",
                "--json",
            ])
            .output()
            .expect("run castforge bench -t wgsl");
        assert!(
            bench_out.status.success(),
            "castforge bench failed: {}",
            String::from_utf8_lossy(&bench_out.stderr)
        );
        let bench_json: serde_json::Value =
            serde_json::from_slice(&bench_out.stdout).expect("parse bench JSON");
        assert_eq!(bench_json["numerics_verified"], true);

        let tune_out = Command::new(bin)
            .args([
                "autotune",
                model_path.to_str().expect("path"),
                "--bench-jit",
                "-t",
                "wgsl",
                "--top-k",
                "2",
                "--json",
            ])
            .output()
            .expect("run castforge autotune --bench-jit -t wgsl");
        assert!(
            tune_out.status.success(),
            "castforge autotune failed: {}",
            String::from_utf8_lossy(&tune_out.stderr)
        );
        let tune_json: serde_json::Value =
            serde_json::from_slice(&tune_out.stdout).expect("parse autotune JSON");
        assert_eq!(tune_json["best"]["status"]["kind"], "jit_verified");

        let cuda_err = Command::new(bin)
            .args([
                "run",
                model_path.to_str().expect("path"),
                "--target",
                "cuda",
            ])
            .output()
            .expect("run castforge run --target cuda");
        assert!(!cuda_err.status.success());
        let stderr = String::from_utf8_lossy(&cuda_err.stderr);
        assert!(stderr.contains("emit-only"), "got: {stderr}");
        assert!(stderr.contains("wgsl"), "got: {stderr}");

        let _ = std::fs::remove_file(&model_path);
    }

    #[test]
    fn test_wgpu_fast_dense_f32_hex_const_execution_on_lavapipe() {
        use castforge::ir::{DType, Dim, TensorEntry, TensorType};

        let mlir = r#"
module @wgpu_fast_hex_const {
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
        let inputs: Vec<Vec<f32>> = vec![(0..72).map(|i| (i as f32) * 0.125 - 2.0).collect()];
        let expected: Vec<f32> = inputs[0]
            .iter()
            .zip(vals.iter())
            .map(|(a, b)| a + b)
            .collect();

        let mut module = parse_mlir(mlir).expect("parse wgpu_fast_hex_const");
        let ty = TensorType::new(vec![Dim::Static(72)], DType::F32);
        module
            .tensor_store
            .insert(TensorEntry::from_f32("wk", ty, vals));

        let cfg = TargetConfig::default();
        let exec = WgpuExecutor::compile(&module, &cfg, Some("forward")).expect("compile wgpu");
        let got = exec.execute(&inputs).expect("execute wgpu");
        assert_eq!(got.len(), expected.len());
        for (idx, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            let diff = (g - e).abs();
            assert!(diff < 1e-5, "idx={idx}: got={g} expected={e} diff={diff}");
        }
    }

    #[derive(Clone, Copy)]
    struct SendSyncSessionPtr(*const CastForgeSession);
    // SAFETY: CastForgeSession is designed to allow concurrent immutable calls to
    // castforge_session_run across threads; WgpuExecutor serializes GPU buffer access.
    unsafe impl Send for SendSyncSessionPtr {}
    unsafe impl Sync for SendSyncSessionPtr {}

    #[test]
    fn test_wgpu_concurrent_executor_and_ffi_session_run() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        let module = Arc::new(parse_mlir(MULTI_STAGE_ARENA_MLIR).expect("parse multi-stage MLIR"));
        let fn_id = module.functions()[0];
        let exec = Arc::new(
            WgpuExecutor::compile(&module, &TargetConfig::default(), Some("forward"))
                .expect("compile multi-stage wgpu executor"),
        );

        let num_threads = 6;
        let iters_per_thread = 6;
        let barrier = Arc::new(Barrier::new(num_threads));
        let mut handles = Vec::with_capacity(num_threads);

        for tid in 0..num_threads {
            let exec = Arc::clone(&exec);
            let module = Arc::clone(&module);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                for iter in 0..iters_per_thread {
                    let seed = (tid * 100 + iter) as f32;
                    let x: Vec<f32> = (0..16).map(|i| seed * 0.03 + (i as f32) * 0.1).collect();
                    let w: Vec<f32> = (0..16)
                        .map(|i| ((i + tid) % 5) as f32 * 0.2 - 0.3)
                        .collect();
                    let b: Vec<f32> = vec![0.25 + (tid as f32) * 0.1; 16];
                    let expected =
                        evaluate_function(&module, fn_id, &[x.clone(), w.clone(), b.clone()])
                            .expect("CPU reference eval");
                    let actual = exec.execute(&[x, w, b]).expect("concurrent wgpu execute");
                    let rep = compare_output_tensors_with_tol(&expected, &[actual], 1e-4, 1e-4)
                        .expect("compare outputs");
                    assert!(
                        rep.passed,
                        "thread {tid} iter {iter} WgpuExecutor mismatch: {}",
                        rep.format_failure()
                    );
                }
            }));
        }
        for h in handles {
            h.join().expect("WgpuExecutor worker thread panicked");
        }

        // Now test concurrent FFI castforge_session_run on one shared CastForgeSession.
        let mlir_c = CString::new(MULTI_STAGE_ARENA_MLIR).expect("CString");
        let cfg_c = CString::new(r#"{"execution_mode":"wgpu"}"#).expect("CString");
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg_c.as_ptr(),
                &raw mut sess,
                &raw mut err_ptr,
            )
        };
        assert_eq!(rc, 0, "castforge_session_create(wgpu) failed");
        assert!(!sess.is_null());

        let shared_sess = SendSyncSessionPtr(sess);
        let ffi_barrier = Arc::new(Barrier::new(num_threads));
        let mut ffi_handles = Vec::with_capacity(num_threads);

        for tid in 0..num_threads {
            let module = Arc::clone(&module);
            let barrier = Arc::clone(&ffi_barrier);
            ffi_handles.push(thread::spawn(move || {
                let sess_ptr = shared_sess;
                barrier.wait();
                for iter in 0..iters_per_thread {
                    let seed = (tid * 50 + iter + 1) as f32;
                    let x: Vec<f32> = (0..16).map(|i| seed * 0.05 - (i as f32) * 0.08).collect();
                    let w: Vec<f32> = (0..16)
                        .map(|i| ((i + iter + tid) % 7) as f32 * 0.15 - 0.2)
                        .collect();
                    let b: Vec<f32> = vec![0.1 + (iter as f32) * 0.05; 16];
                    let expected =
                        evaluate_function(&module, fn_id, &[x.clone(), w.clone(), b.clone()])
                            .expect("CPU reference eval");

                    let mut byte_bufs: Vec<Vec<u8>> = [x, w, b]
                        .iter()
                        .map(|vals| vals.iter().flat_map(|v| v.to_le_bytes()).collect())
                        .collect();
                    let mut shapes: Vec<Vec<i64>> = vec![vec![4, 4]; 3];
                    let tensors: Vec<CastForgeTensor> = byte_bufs
                        .iter_mut()
                        .zip(shapes.iter_mut())
                        .map(|(bytes, shape)| CastForgeTensor {
                            data: bytes.as_mut_ptr(),
                            byte_len: bytes.len(),
                            shape: shape.as_mut_ptr(),
                            rank: shape.len(),
                            dtype: CastForgeDType::F32 as i32,
                        })
                        .collect();

                    let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
                    let mut out_num: usize = 0;
                    let mut run_err: *mut std::ffi::c_char = std::ptr::null_mut();
                    let run_rc = unsafe {
                        castforge_session_run(
                            sess_ptr.0,
                            tensors.as_ptr(),
                            tensors.len(),
                            &raw mut out_ptr,
                            &raw mut out_num,
                            &raw mut run_err,
                        )
                    };
                    if run_rc != 0 {
                        let msg = if run_err.is_null() {
                            "unknown error".to_string()
                        } else {
                            let s = unsafe { CStr::from_ptr(run_err) }
                                .to_string_lossy()
                                .into_owned();
                            unsafe { castforge_free_string(run_err) };
                            s
                        };
                        panic!("thread {tid} iter {iter} castforge_session_run failed: {msg}");
                    }
                    assert_eq!(out_num, 1);
                    let out_tensor = unsafe { &*out_ptr };
                    let out_bytes =
                        unsafe { std::slice::from_raw_parts(out_tensor.data, out_tensor.byte_len) };
                    let actual: Vec<f32> = out_bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&chunk| f32::from_le_bytes(chunk))
                        .collect();
                    unsafe { castforge_free_tensors(out_ptr, out_num) };

                    let rep = compare_output_tensors_with_tol(&expected, &[actual], 1e-4, 1e-4)
                        .expect("compare FFI outputs");
                    assert!(
                        rep.passed,
                        "thread {tid} iter {iter} FFI session mismatch: {}",
                        rep.format_failure()
                    );
                }
            }));
        }
        for h in ffi_handles {
            h.join().expect("FFI session worker thread panicked");
        }

        unsafe { castforge_session_destroy(sess) };
    }

    #[test]
    fn test_wgpu_repeated_execute_and_benchmark_exact_outputs() {
        let add_mod = parse_mlir(SINGLE_STAGE_ADD_MLIR).expect("parse add MLIR");
        let add_exec = WgpuExecutor::compile(&add_mod, &TargetConfig::default(), Some("forward"))
            .expect("compile add");

        let f32_cases = [
            (
                vec![1.0, 2.0, 3.0, 4.0, -1.5, 0.25, 10.0, 0.0],
                vec![0.5, -2.0, 1.0, 2.0, 1.5, 0.75, -3.0, 42.0],
            ),
            (
                vec![-8.0, 7.5, -6.25, 5.0, -4.0, 3.125, -2.0, 1.0],
                vec![8.0, -7.5, 6.25, -5.0, 4.0, -3.125, 2.0, -1.0],
            ),
            (
                vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            ),
        ];

        for (a, b) in &f32_cases {
            let got = add_exec
                .execute(&[a.clone(), b.clone()])
                .expect("repeated execute f32");
            let expected =
                evaluate_function(&add_mod, add_mod.functions()[0], &[a.clone(), b.clone()])
                    .expect("CPU eval");
            let rep =
                compare_output_tensors_with_tol(&expected, &[got], 1e-5, 1e-5).expect("cmp f32");
            assert!(rep.passed, "{}", rep.format_failure());
        }

        // Verify error paths leave the executor and reusable staging buffer healthy.
        let wrong_count = add_exec
            .execute(&[vec![1.0; 8]])
            .expect_err("wrong input count should fail");
        assert!(wrong_count.to_string().contains("expects 2 input"));
        let wrong_len = add_exec
            .execute(&[vec![1.0; 4], vec![2.0; 8]])
            .expect_err("wrong element count should fail");
        assert!(wrong_len.to_string().contains("element count mismatch"));

        let post_err_out = add_exec
            .execute(&[f32_cases[0].0.clone(), f32_cases[0].1.clone()])
            .expect("execute after error should succeed");
        let post_err_expected = evaluate_function(
            &add_mod,
            add_mod.functions()[0],
            &[f32_cases[0].0.clone(), f32_cases[0].1.clone()],
        )
        .expect("CPU eval");
        let post_err_rep =
            compare_output_tensors_with_tol(&post_err_expected, &[post_err_out], 1e-5, 1e-5)
                .expect("cmp post-error");
        assert!(post_err_rep.passed, "{}", post_err_rep.format_failure());

        // Repeated I32 executions reuse scratch and staging buffers.
        let i32_mod = parse_mlir(I32_ADD_MLIR).expect("parse i32 MLIR");
        let i32_exec = WgpuExecutor::compile(&i32_mod, &TargetConfig::default(), Some("forward"))
            .expect("compile i32");
        let i32_cases = [
            (
                vec![1.0, -5.0, 10.0, 100.0],
                vec![2.0, 8.0, -3.0, 23.0],
                vec![3.0, 3.0, 7.0, 123.0],
            ),
            (
                vec![-10.0, 0.0, 42.0, -7.0],
                vec![10.0, 99.0, -2.0, -3.0],
                vec![0.0, 99.0, 40.0, -10.0],
            ),
        ];
        for (a, b, expected) in &i32_cases {
            let got = i32_exec
                .execute(&[a.clone(), b.clone()])
                .expect("repeated execute i32");
            assert_eq!(&got, expected);
        }

        // Direct benchmark_wgsl_module check on multi-stage arena kernel.
        let arena_mod = parse_mlir(MULTI_STAGE_ARENA_MLIR).expect("parse arena MLIR");
        let synth = generate_synthetic_inputs(&arena_mod, Some(arena_mod.functions()[0]))
            .expect("synthetic inputs");
        let arena_expected =
            evaluate_function(&arena_mod, arena_mod.functions()[0], &synth).expect("CPU eval");

        let (rep_samples, bench_out, op_profiles) = benchmark_wgsl_module(
            &arena_mod,
            &TargetConfig::default(),
            Some("forward"),
            &synth,
            2,
            4,
            2,
            0.0,
            false,
        )
        .expect("benchmark_wgsl_module should succeed");
        assert!(op_profiles.is_none());
        assert_eq!(rep_samples.len(), 2);
        for samples in &rep_samples {
            assert_eq!(samples.len(), 4);
            assert!(samples.iter().all(|&ns| ns > 0.0));
        }
        let bench_rep = compare_output_tensors_with_tol(&arena_expected, &[bench_out], 1e-4, 1e-4)
            .expect("cmp benchmark output");
        assert!(bench_rep.passed, "{}", bench_rep.format_failure());

        // Also verify warmup = 0 still returns exact output.
        let (zero_warmup_samples, zero_warmup_out, zero_warmup_profiles) = benchmark_wgsl_module(
            &add_mod,
            &TargetConfig::default(),
            Some("forward"),
            &[f32_cases[2].0.clone(), f32_cases[2].1.clone()],
            0,
            2,
            1,
            0.0,
            false,
        )
        .expect("benchmark_wgsl_module with warmup=0 should succeed");
        assert!(zero_warmup_profiles.is_none());
        assert_eq!(zero_warmup_samples.len(), 1);
        assert_eq!(zero_warmup_samples[0].len(), 2);
        let add_expected = evaluate_function(
            &add_mod,
            add_mod.functions()[0],
            &[f32_cases[2].0.clone(), f32_cases[2].1.clone()],
        )
        .expect("CPU eval");
        let zw_rep = compare_output_tensors_with_tol(&add_expected, &[zero_warmup_out], 1e-5, 1e-5)
            .expect("cmp zero-warmup output");
        assert!(zw_rep.passed, "{}", zw_rep.format_failure());
    }

    #[test]
    fn test_wgpu_executor_profiled_and_host_fallback() {
        for (label, mlir) in [
            ("single_stage", SINGLE_STAGE_ADD_MLIR),
            ("multi_stage", MULTI_STAGE_ARENA_MLIR),
        ] {
            let module = parse_mlir(mlir).expect("parse MLIR");
            let fn_id = module.functions()[0];
            let inputs = generate_synthetic_inputs(&module, Some(fn_id)).expect("synthetic inputs");
            let expected = evaluate_function(&module, fn_id, &inputs).expect("CPU eval");

            let exec = WgpuExecutor::compile(&module, &TargetConfig::default(), Some("forward"))
                .expect("compile wgpu executor");
            let stage_count = exec.plan().stages.len();

            let (out_prof, records) = exec
                .execute_profiled(&inputs)
                .expect("execute_profiled should succeed");
            let rep = compare_output_tensors_with_tol(&expected, &[out_prof], 1e-4, 1e-4)
                .expect("compare profiled output");
            assert!(rep.passed, "{label} profiled: {}", rep.format_failure());
            assert_eq!(records.len(), stage_count, "{label} record count mismatch");
            for rec in &records {
                assert_eq!(rec.dialect, "wgsl");
                assert_eq!(rec.calls, 1);
                assert!(rec.min_ns.is_finite() && rec.min_ns >= 0.0);
                assert!(rec.avg_ns.is_finite() && rec.avg_ns >= 0.0);
                assert!(rec.total_ns.is_finite() && rec.total_ns >= 0.0);
                assert!(rec.pct_total.is_finite() && rec.pct_total >= 0.0);
            }

            let (out_fb, fb_records) = exec
                .execute_profiled_host_fallback(&inputs)
                .expect("host fallback profiled execution should succeed");
            let rep_fb = compare_output_tensors_with_tol(&expected, &[out_fb], 1e-4, 1e-4)
                .expect("compare fallback output");
            assert!(
                rep_fb.passed,
                "{label} fallback: {}",
                rep_fb.format_failure()
            );
            assert_eq!(
                fb_records.len(),
                stage_count,
                "{label} fallback record count mismatch"
            );
            for rec in &fb_records {
                assert_eq!(rec.dialect, "wgsl");
                assert_eq!(rec.calls, 1);
                assert!(rec.total_ns.is_finite() && rec.total_ns >= 0.0);
            }
        }
    }

    #[test]
    fn test_wgpu_bench_profile_ops_populates_and_omits_records() {
        let module = parse_mlir(MULTI_STAGE_ARENA_MLIR).expect("parse MLIR");
        let profiled_cfg = TargetConfig::default().with_profile_ops(true);
        let bench_prof = jit_execute_and_benchmark_with_options(
            &module,
            CodegenTarget::Wgsl,
            &profiled_cfg,
            &JitBenchmarkOptions {
                warmup: 1,
                iterations: 3,
                repetitions: 2,
                ..JitBenchmarkOptions::default()
            },
        )
        .expect("profiled WGSL bench should succeed");
        assert_eq!(bench_prof.target, CodegenTarget::Wgsl);
        assert!(bench_prof.numerics_verified);
        let recs = bench_prof
            .op_profiles
            .as_deref()
            .expect("op_profiles should be populated when profile_ops is true");
        assert!(recs.len() >= 2, "expected multi-stage op_profiles");
        for rec in recs {
            assert_eq!(rec.dialect, "wgsl");
            assert_eq!(rec.calls, 6);
            assert!(rec.min_ns.is_finite() && rec.min_ns >= 0.0);
            assert!(rec.avg_ns.is_finite() && rec.avg_ns >= 0.0);
            assert!(rec.total_ns.is_finite() && rec.total_ns >= 0.0);
        }

        let default_bench = jit_execute_and_benchmark_with_options(
            &module,
            CodegenTarget::Wgsl,
            &TargetConfig::default(),
            &JitBenchmarkOptions {
                warmup: 1,
                iterations: 2,
                repetitions: 1,
                ..JitBenchmarkOptions::default()
            },
        )
        .expect("default WGSL bench should succeed");
        assert!(default_bench.op_profiles.is_none());
    }

    #[cfg(feature = "cli")]
    fn assert_valid_chrome_trace(
        path: &std::path::Path,
        min_events: usize,
    ) -> Vec<serde_json::Value> {
        let raw = std::fs::read_to_string(path).expect("read Chrome trace JSON");
        let doc: serde_json::Value = serde_json::from_str(&raw).expect("parse Chrome trace JSON");
        let events = doc
            .get("traceEvents")
            .and_then(|v| v.as_array())
            .expect("traceEvents array")
            .clone();
        assert!(
            events.len() >= min_events,
            "expected at least {min_events} trace events, got {}",
            events.len()
        );
        for ev in &events {
            assert!(ev.get("name").and_then(|v| v.as_str()).is_some());
            assert!(ev.get("cat").and_then(|v| v.as_str()).is_some());
            assert_eq!(ev.get("ph").and_then(|v| v.as_str()), Some("X"));
            assert!(ev.get("ts").and_then(|v| v.as_f64()).is_some());
            assert!(ev.get("dur").and_then(|v| v.as_f64()).is_some());
            assert_eq!(ev.get("pid").and_then(|v| v.as_i64()), Some(1));
            assert_eq!(ev.get("tid").and_then(|v| v.as_i64()), Some(1));
            let args = ev.get("args").and_then(|v| v.as_object()).expect("args");
            assert!(args.contains_key("result"));
            assert!(args.contains_key("shape"));
            assert!(args.contains_key("dtype"));
            assert!(args.contains_key("calls"));
        }
        events
    }

    #[test]
    fn test_wgpu_list_devices_ffi_and_multi_session_selection() {
        use castforge::codegen::{WgpuDeviceOptions, list_wgpu_devices};
        use castforge::ffi::castforge_list_devices;

        let devices = list_wgpu_devices().expect("list_wgpu_devices");
        assert!(!devices.is_empty(), "expected at least one wgpu adapter");
        for dev in &devices {
            assert!(
                dev.uri.contains("://"),
                "expected canonical URI, got {}",
                dev.uri
            );
            assert!(!dev.name.is_empty());
            assert!(dev.limits.max_compute_workgroup_size_x > 0);
        }

        // Verify C FFI castforge_list_devices returns matching JSON.
        let mut devs_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
        let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
        let rc = unsafe { castforge_list_devices(&raw mut devs_ptr, &raw mut err_ptr) };
        assert_eq!(rc, 0, "castforge_list_devices failed");
        assert!(!devs_ptr.is_null());
        let json_str = unsafe { CStr::from_ptr(devs_ptr) }
            .to_string_lossy()
            .into_owned();
        unsafe { castforge_free_string(devs_ptr) };
        let parsed: serde_json::Value =
            serde_json::from_str(&json_str).expect("parse castforge_list_devices JSON");
        let ffi_devs = parsed["devices"].as_array().expect("devices array");
        assert_eq!(ffi_devs.len(), devices.len());
        assert_eq!(ffi_devs[0]["uri"], devices[0].uri);

        // Selecting an unknown URI fails and lists available adapters.
        let module = parse_mlir(SINGLE_STAGE_ADD_MLIR).expect("parse MLIR");
        let bad_err = WgpuExecutor::compile_with_device(
            &module,
            &TargetConfig::default(),
            Some("forward"),
            &WgpuDeviceOptions {
                device: Some("vulkan://999".to_string()),
                allow_cpu_fallback: true,
            },
        )
        .err()
        .expect("unknown URI should fail");
        let bad_msg = bad_err.to_string();
        assert!(bad_msg.contains("vulkan://999"), "got: {bad_msg}");
        assert!(bad_msg.contains(&devices[0].uri), "got: {bad_msg}");

        // If the host only has CPU adapters, --no-cpu-fallback must reject auto mode.
        if devices.iter().all(|d| d.is_cpu) {
            let no_cpu_err = WgpuExecutor::compile_with_device(
                &module,
                &TargetConfig::default(),
                Some("forward"),
                &WgpuDeviceOptions {
                    device: Some("auto".to_string()),
                    allow_cpu_fallback: false,
                },
            )
            .err()
            .expect("no-cpu-fallback on CPU-only host should fail");
            assert!(
                no_cpu_err.to_string().contains(&devices[0].uri),
                "got: {no_cpu_err}"
            );
        }

        // Two executors created in the same process with explicit selectors both work.
        let first_uri = devices[0].uri.clone();
        let second_uri = devices
            .get(1)
            .map(|d| d.uri.clone())
            .unwrap_or_else(|| first_uri.clone());
        let exec1 = WgpuExecutor::compile_with_device(
            &module,
            &TargetConfig::default(),
            Some("forward"),
            &WgpuDeviceOptions {
                device: Some(first_uri.clone()),
                allow_cpu_fallback: true,
            },
        )
        .expect("compile exec1");
        let exec2 = WgpuExecutor::compile_with_device(
            &module,
            &TargetConfig::default(),
            Some("forward"),
            &WgpuDeviceOptions {
                device: Some(second_uri.clone()),
                allow_cpu_fallback: true,
            },
        )
        .expect("compile exec2");
        assert_eq!(exec1.device_uri(), first_uri);
        assert_eq!(exec2.device_uri(), second_uri);

        let a = vec![1.0_f32; 8];
        let b = vec![2.0_f32; 8];
        assert_eq!(
            exec1.execute(&[a.clone(), b.clone()]).expect("e1"),
            vec![3.0; 8]
        );
        assert_eq!(exec2.execute(&[a, b]).expect("e2"), vec![3.0; 8]);

        // Two FFI sessions with explicit device URIs report their bound device in metadata.
        let mlir_c = CString::new(SINGLE_STAGE_ADD_MLIR).expect("CString");
        let cfg1 = CString::new(
            serde_json::json!({
                "execution_mode": "wgpu",
                "device": first_uri,
            })
            .to_string(),
        )
        .expect("cfg1");
        let cfg2 = CString::new(
            serde_json::json!({
                "execution_mode": "wgpu",
                "device": second_uri,
            })
            .to_string(),
        )
        .expect("cfg2");
        let mut s1: *mut CastForgeSession = std::ptr::null_mut();
        let mut s2: *mut CastForgeSession = std::ptr::null_mut();
        let mut e1: *mut std::ffi::c_char = std::ptr::null_mut();
        let mut e2: *mut std::ffi::c_char = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                castforge_session_create(
                    mlir_c.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg1.as_ptr(),
                    &raw mut s1,
                    &raw mut e1,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                castforge_session_create(
                    mlir_c.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg2.as_ptr(),
                    &raw mut s2,
                    &raw mut e2,
                )
            },
            0
        );

        let mut meta_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
        assert_eq!(
            unsafe { castforge_session_metadata(s1, &raw mut meta_ptr, &raw mut e1) },
            0
        );
        let meta_str = unsafe { CStr::from_ptr(meta_ptr) }
            .to_string_lossy()
            .into_owned();
        unsafe { castforge_free_string(meta_ptr) };
        let meta_json: serde_json::Value = serde_json::from_str(&meta_str).expect("meta JSON");
        assert_eq!(meta_json["device_uri"], devices[0].uri);
        assert!(meta_json["adapter_name"].is_string());

        unsafe {
            castforge_session_destroy(s1);
            castforge_session_destroy(s2);
        }
    }

    #[cfg(feature = "cli")]
    #[test]
    fn test_cli_wgsl_run_and_bench_profile_ops_and_chrome_trace() {
        use std::process::Command;

        let bin = env!("CARGO_BIN_EXE_castforge");
        let pid = std::process::id();

        for (label, mlir, min_stages) in [
            ("single", SINGLE_STAGE_ADD_MLIR, 1usize),
            ("multi", MULTI_STAGE_ARENA_MLIR, 2usize),
        ] {
            let model_path =
                std::env::temp_dir().join(format!("castforge_wgsl_prof_{label}_{pid}.mlir"));
            std::fs::write(&model_path, mlir).expect("write temp MLIR");
            let model_s = model_path.to_str().expect("model path");

            // 1. `castforge run -t wgsl --profile-ops --trace-out` (text)
            let run_trace =
                std::env::temp_dir().join(format!("castforge_wgsl_run_{label}_{pid}.json"));
            let _ = std::fs::remove_file(&run_trace);
            let run_text = Command::new(bin)
                .args([
                    "run",
                    model_s,
                    "-t",
                    "wgsl",
                    "--profile-ops",
                    "--trace-out",
                    run_trace.to_str().expect("trace path"),
                ])
                .output()
                .expect("run castforge run -t wgsl --profile-ops");
            assert!(
                run_text.status.success(),
                "run text failed ({label}): {}",
                String::from_utf8_lossy(&run_text.stderr)
            );
            let run_stdout = String::from_utf8_lossy(&run_text.stdout);
            assert!(run_stdout.contains("=== Per-Operator Runtime Profile ==="));
            assert!(run_stdout.contains("Chrome Trace written to:"));
            let run_events = assert_valid_chrome_trace(&run_trace, min_stages);
            assert_eq!(run_events[0]["args"]["calls"], 1);
            let _ = std::fs::remove_file(&run_trace);

            // 2. `castforge run -t wgsl --profile-ops --trace-out --json`
            let run_json_trace =
                std::env::temp_dir().join(format!("castforge_wgsl_run_json_{label}_{pid}.json"));
            let _ = std::fs::remove_file(&run_json_trace);
            let run_json_out = Command::new(bin)
                .args([
                    "run",
                    model_s,
                    "-t",
                    "wgsl",
                    "--profile-ops",
                    "--trace-out",
                    run_json_trace.to_str().expect("trace path"),
                    "--json",
                ])
                .output()
                .expect("run castforge run -t wgsl --profile-ops --json");
            assert!(
                run_json_out.status.success(),
                "run json failed ({label}): {}",
                String::from_utf8_lossy(&run_json_out.stderr)
            );
            let run_json: serde_json::Value =
                serde_json::from_slice(&run_json_out.stdout).expect("parse run json");
            assert_eq!(run_json["target"], "wgsl");
            assert_eq!(run_json["passed"], true);
            let run_ops = run_json["op_profiles"]
                .as_array()
                .expect("op_profiles array in wgsl run json");
            assert!(run_ops.len() >= min_stages);
            let _ = assert_valid_chrome_trace(&run_json_trace, min_stages);
            let _ = std::fs::remove_file(&run_json_trace);

            // 3. `castforge bench -t wgsl --profile-ops --trace-out` (text)
            let bench_trace =
                std::env::temp_dir().join(format!("castforge_wgsl_bench_{label}_{pid}.json"));
            let _ = std::fs::remove_file(&bench_trace);
            let bench_text = Command::new(bin)
                .args([
                    "bench",
                    model_s,
                    "-t",
                    "wgsl",
                    "--warmup",
                    "1",
                    "--iters",
                    "3",
                    "--profile-ops",
                    "--trace-out",
                    bench_trace.to_str().expect("trace path"),
                ])
                .output()
                .expect("run castforge bench -t wgsl --profile-ops");
            assert!(
                bench_text.status.success(),
                "bench text failed ({label}): {}",
                String::from_utf8_lossy(&bench_text.stderr)
            );
            let bench_stdout = String::from_utf8_lossy(&bench_text.stdout);
            assert!(bench_stdout.contains("=== Per-Operator Runtime Profile ==="));
            assert!(bench_stdout.contains("Whole Function (avg):"));
            assert!(bench_stdout.contains("Chrome Trace written to:"));
            let bench_events = assert_valid_chrome_trace(&bench_trace, min_stages);
            assert_eq!(bench_events[0]["args"]["calls"], 3);
            let _ = std::fs::remove_file(&bench_trace);

            // 4. `castforge bench -t wgsl --trace-out --json` (implicit --profile-ops)
            let bench_json_trace =
                std::env::temp_dir().join(format!("castforge_wgsl_bench_json_{label}_{pid}.json"));
            let _ = std::fs::remove_file(&bench_json_trace);
            let bench_json_out = Command::new(bin)
                .args([
                    "bench",
                    model_s,
                    "-t",
                    "wgsl",
                    "--warmup",
                    "1",
                    "--iters",
                    "2",
                    "--trace-out",
                    bench_json_trace.to_str().expect("trace path"),
                    "--json",
                ])
                .output()
                .expect("run castforge bench -t wgsl --trace-out --json");
            assert!(
                bench_json_out.status.success(),
                "bench json failed ({label}): {}",
                String::from_utf8_lossy(&bench_json_out.stderr)
            );
            let bench_json: serde_json::Value =
                serde_json::from_slice(&bench_json_out.stdout).expect("parse bench json");
            assert_eq!(bench_json["numerics_verified"], true);
            let bench_ops = bench_json["op_profiles"]
                .as_array()
                .expect("op_profiles array in wgsl bench json");
            assert!(bench_ops.len() >= min_stages);
            assert_eq!(bench_ops[0]["calls"], 2);
            let _ = assert_valid_chrome_trace(&bench_json_trace, min_stages);
            let _ = std::fs::remove_file(&bench_json_trace);

            // 5. Default run & bench without profiling omit op_profiles and Chrome Trace line
            let def_run = Command::new(bin)
                .args(["run", model_s, "-t", "wgsl"])
                .output()
                .expect("default run wgsl");
            assert!(def_run.status.success());
            let def_run_stdout = String::from_utf8_lossy(&def_run.stdout);
            assert!(!def_run_stdout.contains("=== Per-Operator Runtime Profile ==="));
            assert!(!def_run_stdout.contains("Chrome Trace written to:"));

            let def_bench = Command::new(bin)
                .args([
                    "bench", model_s, "-t", "wgsl", "--warmup", "1", "--iters", "2",
                ])
                .output()
                .expect("default bench wgsl");
            assert!(def_bench.status.success());
            let def_bench_stdout = String::from_utf8_lossy(&def_bench.stdout);
            assert!(!def_bench_stdout.contains("=== Per-Operator Runtime Profile ==="));
            assert!(!def_bench_stdout.contains("Chrome Trace written to:"));

            let _ = std::fs::remove_file(&model_path);
        }
    }

    #[cfg(feature = "cli")]
    #[test]
    fn test_cli_list_devices_and_device_selection() {
        use std::process::Command;

        let bin = env!("CARGO_BIN_EXE_castforge");
        let list_out = Command::new(bin)
            .args(["list-devices", "--json"])
            .output()
            .expect("castforge list-devices --json");
        assert!(
            list_out.status.success(),
            "list-devices failed: {}",
            String::from_utf8_lossy(&list_out.stderr)
        );
        let list_json: serde_json::Value =
            serde_json::from_slice(&list_out.stdout).expect("parse list-devices JSON");
        let devs = list_json["devices"].as_array().expect("devices array");
        assert!(!devs.is_empty());
        let first_uri = devs[0]["uri"].as_str().expect("uri str");

        let model_path = std::env::temp_dir().join(format!(
            "castforge_wgsl_dev_cli_{}.mlir",
            std::process::id()
        ));
        std::fs::write(&model_path, SINGLE_STAGE_ADD_MLIR).expect("write temp MLIR");

        let run_out = Command::new(bin)
            .args([
                "run",
                model_path.to_str().expect("path"),
                "-t",
                "wgsl",
                "--device",
                first_uri,
                "--json",
            ])
            .output()
            .expect("castforge run --device");
        assert!(
            run_out.status.success(),
            "run --device failed: {}",
            String::from_utf8_lossy(&run_out.stderr)
        );
        let run_json: serde_json::Value =
            serde_json::from_slice(&run_out.stdout).expect("parse run JSON");
        assert_eq!(run_json["device_uri"], first_uri);
        assert!(run_json["adapter_name"].is_string());

        let bad_run = Command::new(bin)
            .args([
                "run",
                model_path.to_str().expect("path"),
                "-t",
                "wgsl",
                "--device",
                "vulkan://999",
            ])
            .output()
            .expect("castforge run --device vulkan://999");
        assert!(!bad_run.status.success());
        let stderr = String::from_utf8_lossy(&bad_run.stderr);
        assert!(stderr.contains(first_uri), "stderr: {stderr}");

        let _ = std::fs::remove_file(&model_path);
    }

    #[test]
    fn test_wgpu_multi_output_executor_and_session_matches_interpreter() {
        let module = parse_mlir(MULTI_OUTPUT_MLIR).expect("parse multi-output MLIR");
        let fn_id = module.functions()[0];
        let a = vec![1.0_f32, -2.5, 3.0, 4.25];
        let b = vec![0.5_f32, 2.5, -1.0, 5.75];
        let c = vec![1.0_f32, -2.0, 3.0, -4.0, 0.5, 1.5, -2.5, 6.0];
        let expected =
            evaluate_function(&module, fn_id, &[a.clone(), b.clone(), c.clone()]).expect("eval");
        assert_eq!(expected.len(), 2);

        let exec = WgpuExecutor::compile(&module, &TargetConfig::default(), Some("forward"))
            .expect("compile multi-output wgpu");
        let actual_all = exec
            .execute_all(&[a.clone(), b.clone(), c.clone()])
            .expect("execute_all multi-output wgpu");
        assert_eq!(actual_all.len(), 2);
        let rep = compare_output_tensors_with_tol(&expected, &actual_all, 1e-4, 1e-4)
            .expect("compare executor outputs");
        assert!(rep.passed, "{}", rep.format_failure());

        let mlir_c = CString::new(MULTI_OUTPUT_MLIR).expect("CString");
        let cfg_c = CString::new(r#"{"execution_mode":"wgpu"}"#).expect("CString");
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg_c.as_ptr(),
                &raw mut sess,
                &raw mut err_ptr,
            )
        };
        assert_eq!(rc, 0, "multi-output wgpu session create failed");
        assert!(!sess.is_null());

        let mut a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut c_bytes: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut shape4 = [4_i64];
        let mut shape8 = [8_i64];
        let tensors = [
            CastForgeTensor {
                data: a_bytes.as_mut_ptr(),
                byte_len: a_bytes.len(),
                shape: shape4.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: b_bytes.as_mut_ptr(),
                byte_len: b_bytes.len(),
                shape: shape4.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
            CastForgeTensor {
                data: c_bytes.as_mut_ptr(),
                byte_len: c_bytes.len(),
                shape: shape8.as_mut_ptr(),
                rank: 1,
                dtype: CastForgeDType::F32 as i32,
            },
        ];

        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_num: usize = 0;
        let run_rc = unsafe {
            castforge_session_run(
                sess,
                tensors.as_ptr(),
                tensors.len(),
                &raw mut out_ptr,
                &raw mut out_num,
                &raw mut err_ptr,
            )
        };
        assert_eq!(run_rc, 0, "multi-output wgpu session run failed");
        assert_eq!(out_num, 2);

        let mut session_outs: Vec<Vec<f32>> = Vec::with_capacity(out_num);
        for i in 0..out_num {
            let t = unsafe { &*out_ptr.add(i) };
            let out_bytes = unsafe { std::slice::from_raw_parts(t.data, t.byte_len) };
            let vals: Vec<f32> = out_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&chunk| f32::from_le_bytes(chunk))
                .collect();
            session_outs.push(vals);
        }
        assert_eq!(session_outs[0].len(), 4);
        assert_eq!(session_outs[1].len(), 8);

        let sess_rep = compare_output_tensors_with_tol(&expected, &session_outs, 1e-4, 1e-4)
            .expect("compare session outputs");
        assert!(sess_rep.passed, "{}", sess_rep.format_failure());

        unsafe {
            castforge_free_tensors(out_ptr, out_num);
            castforge_session_destroy(sess);
        }
    }

    #[test]
    fn test_wgpu_multi_output_profiled_and_benchmark_verification() {
        use castforge::codegen::{
            TIMING_SOURCE_GPU_TIMESTAMP, TIMING_SOURCE_HOST_SYNC_FALLBACK, format_op_profile_table,
            serialize_chrome_trace_json, trace_spans_from_records,
        };

        let module = parse_mlir(MULTI_OUTPUT_MLIR).expect("parse multi-output MLIR");
        let fn_id = module.functions()[0];
        let inputs = generate_synthetic_inputs(&module, Some(fn_id)).expect("synthetic inputs");
        let expected = evaluate_function(&module, fn_id, &inputs).expect("CPU eval");
        assert_eq!(expected.len(), 2);

        let exec = WgpuExecutor::compile(&module, &TargetConfig::default(), Some("forward"))
            .expect("compile multi-output WgpuExecutor");

        // 1. Profiled multi-output execution stamps timing_source and returns all outputs.
        let (prof_outs, prof_recs) = exec
            .execute_profiled_all(&inputs)
            .expect("execute_profiled_all");
        assert_eq!(prof_outs.len(), 2);
        let prof_rep = compare_output_tensors_with_tol(&expected, &prof_outs, 1e-4, 1e-4)
            .expect("compare profiled multi-outputs");
        assert!(prof_rep.passed, "{}", prof_rep.format_failure());
        assert!(!prof_recs.is_empty());
        let expected_src = if exec.supports_timestamp_query() {
            TIMING_SOURCE_GPU_TIMESTAMP
        } else {
            TIMING_SOURCE_HOST_SYNC_FALLBACK
        };
        for rec in &prof_recs {
            assert_eq!(rec.timing_source.as_deref(), Some(expected_src));
        }

        // 2. Host fallback stamps host_sync_fallback in records, table notice, and Chrome trace.
        let (fb_outs, fb_recs) = exec
            .execute_profiled_host_fallback_all(&inputs)
            .expect("execute_profiled_host_fallback_all");
        assert_eq!(fb_outs.len(), 2);
        let fb_rep = compare_output_tensors_with_tol(&expected, &fb_outs, 1e-4, 1e-4)
            .expect("compare fallback multi-outputs");
        assert!(fb_rep.passed, "{}", fb_rep.format_failure());
        for rec in &fb_recs {
            assert_eq!(
                rec.timing_source.as_deref(),
                Some(TIMING_SOURCE_HOST_SYNC_FALLBACK)
            );
        }
        let fb_table = format_op_profile_table(&fb_recs, None);
        assert!(fb_table.contains("Timing source: host_sync_fallback"));
        assert!(fb_table.contains("GPU timestamp queries were unavailable"));
        let fb_spans = trace_spans_from_records(&fb_recs, "wgsl");
        let fb_trace: serde_json::Value = serde_json::from_str(
            &serialize_chrome_trace_json(&fb_spans, "wgsl").expect("serialize fallback trace"),
        )
        .expect("parse fallback trace");
        assert_eq!(
            fb_trace["traceEvents"][0]["args"]["timing_source"],
            TIMING_SOURCE_HOST_SYNC_FALLBACK
        );

        // 3. Profiled WGSL benchmark verifies all outputs while preserving `outputs` compat.
        let bench = jit_execute_and_benchmark_with_options(
            &module,
            CodegenTarget::Wgsl,
            &TargetConfig::default().with_profile_ops(true),
            &JitBenchmarkOptions {
                warmup: 1,
                iterations: 2,
                repetitions: 2,
                inputs: Some(inputs),
                ..JitBenchmarkOptions::default()
            },
        )
        .expect("multi-output profiled WGSL bench");
        assert!(bench.numerics_verified, "{}", bench.format_failure());
        assert_eq!(bench.all_outputs.len(), 2);
        assert_eq!(bench.outputs, bench.all_outputs[0]);
        assert_eq!(bench.all_outputs[1].len(), 8);
        let bench_recs = bench.op_profiles.as_deref().expect("bench op_profiles");
        assert!(!bench_recs.is_empty());
        for rec in bench_recs {
            assert_eq!(rec.calls, 4);
            assert_eq!(rec.timing_source.as_deref(), Some(expected_src));
        }

        // 4. Corrupting output tensor index 1 must fail multi-output verification.
        let mut corrupted = bench.all_outputs.clone();
        corrupted[1][0] += 1.0;
        let bad_rep = compare_output_tensors_with_tol(&expected, &corrupted, 1e-4, 1e-4)
            .expect("compare corrupted outputs");
        assert!(!bad_rep.passed);
        assert_eq!(
            bad_rep.worst_mismatch.map(|m| m.output_index),
            Some(1),
            "mismatch must pinpoint output tensor 1"
        );
    }

    #[cfg(feature = "cli")]
    #[test]
    fn test_cli_wgsl_multi_output_run_and_bench_and_timing_source() {
        use castforge::codegen::{TIMING_SOURCE_GPU_TIMESTAMP, TIMING_SOURCE_HOST_SYNC_FALLBACK};
        use std::process::Command;

        let bin = env!("CARGO_BIN_EXE_castforge");
        let pid = std::process::id();
        let model_path = std::env::temp_dir().join(format!("castforge_wgsl_multi_out_{pid}.mlir"));
        let run_trace = std::env::temp_dir().join(format!("castforge_wgsl_multi_run_{pid}.json"));
        let bench_trace =
            std::env::temp_dir().join(format!("castforge_wgsl_multi_bench_{pid}.json"));
        std::fs::write(&model_path, MULTI_OUTPUT_MLIR).expect("write multi-output MLIR");
        let model_s = model_path.to_str().expect("model path");

        // 1. `castforge run -t wgsl --profile-ops --trace-out --json` returns all outputs.
        let run_out = Command::new(bin)
            .args([
                "run",
                model_s,
                "-t",
                "wgsl",
                "--profile-ops",
                "--trace-out",
                run_trace.to_str().expect("run trace"),
                "--json",
            ])
            .output()
            .expect("run castforge run -t wgsl multi-output");
        assert!(
            run_out.status.success(),
            "multi-output run failed: {}",
            String::from_utf8_lossy(&run_out.stderr)
        );
        let run_json: serde_json::Value =
            serde_json::from_slice(&run_out.stdout).expect("parse run json");
        assert_eq!(run_json["passed"], true);
        let run_outputs = run_json["outputs"].as_array().expect("outputs array");
        assert_eq!(run_outputs.len(), 2);
        assert_eq!(run_outputs[0].as_array().expect("out0").len(), 4);
        assert_eq!(run_outputs[1].as_array().expect("out1").len(), 8);
        let run_ops = run_json["op_profiles"].as_array().expect("op_profiles");
        let run_src = run_ops[0]["timing_source"]
            .as_str()
            .expect("timing_source in run op_profiles");
        assert!(
            run_src == TIMING_SOURCE_GPU_TIMESTAMP || run_src == TIMING_SOURCE_HOST_SYNC_FALLBACK,
            "unexpected timing_source: {run_src}"
        );
        let run_events = assert_valid_chrome_trace(&run_trace, 1);
        assert_eq!(run_events[0]["args"]["timing_source"], run_src);

        // 2. `castforge run -t wgsl --profile-ops` (text) prints Timing source line.
        let run_text = Command::new(bin)
            .args(["run", model_s, "-t", "wgsl", "--profile-ops"])
            .output()
            .expect("run text multi-output");
        assert!(run_text.status.success());
        let run_stdout = String::from_utf8_lossy(&run_text.stdout);
        assert!(run_stdout.contains("Numerical verification: PASSED"));
        assert!(run_stdout.contains(&format!("Timing source: {run_src}")));

        // 3. `castforge bench -t wgsl --profile-ops --trace-out --json` verifies all outputs.
        let bench_out = Command::new(bin)
            .args([
                "bench",
                model_s,
                "-t",
                "wgsl",
                "--warmup",
                "1",
                "--iters",
                "2",
                "--profile-ops",
                "--trace-out",
                bench_trace.to_str().expect("bench trace"),
                "--json",
            ])
            .output()
            .expect("run castforge bench -t wgsl multi-output");
        assert!(
            bench_out.status.success(),
            "multi-output bench failed: {}",
            String::from_utf8_lossy(&bench_out.stderr)
        );
        let bench_json: serde_json::Value =
            serde_json::from_slice(&bench_out.stdout).expect("parse bench json");
        assert_eq!(bench_json["numerics_verified"], true);
        let all_outs = bench_json["all_outputs"]
            .as_array()
            .expect("all_outputs array");
        assert_eq!(all_outs.len(), 2);
        assert_eq!(bench_json["outputs"], all_outs[0]);
        assert_eq!(all_outs[1].as_array().expect("bench out1").len(), 8);
        let bench_ops = bench_json["op_profiles"].as_array().expect("op_profiles");
        let bench_src = bench_ops[0]["timing_source"]
            .as_str()
            .expect("timing_source in bench op_profiles");
        assert_eq!(bench_src, run_src);
        let bench_events = assert_valid_chrome_trace(&bench_trace, 1);
        assert_eq!(bench_events[0]["args"]["timing_source"], bench_src);

        let _ = std::fs::remove_file(&model_path);
        let _ = std::fs::remove_file(&run_trace);
        let _ = std::fs::remove_file(&bench_trace);
    }

    fn create_wgpu_session(mlir: &str) -> *mut CastForgeSession {
        let mlir_c = CString::new(mlir).expect("CString");
        let cfg_c = CString::new(r#"{"execution_mode":"wgpu"}"#).expect("CString");
        let mut sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                cfg_c.as_ptr(),
                &raw mut sess,
                &raw mut err_ptr,
            )
        };
        if rc != 0 {
            let msg = if err_ptr.is_null() {
                "unknown error".to_string()
            } else {
                let s = unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { castforge_free_string(err_ptr) };
                s
            };
            panic!("castforge_session_create(wgpu) failed: {msg}");
        }
        assert!(!sess.is_null());
        sess
    }

    fn run_session_raw(
        sess: *mut CastForgeSession,
        mut inputs: Vec<(Vec<u8>, Vec<i64>, CastForgeDType)>,
    ) -> Result<Vec<(Vec<u8>, CastForgeDType)>, String> {
        let tensors: Vec<CastForgeTensor> = inputs
            .iter_mut()
            .map(|(bytes, shape, dtype)| CastForgeTensor {
                data: bytes.as_mut_ptr(),
                byte_len: bytes.len(),
                shape: shape.as_mut_ptr(),
                rank: shape.len(),
                dtype: *dtype as i32,
            })
            .collect();
        let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
        let mut out_num: usize = 0;
        let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_run(
                sess,
                tensors.as_ptr(),
                tensors.len(),
                &raw mut out_ptr,
                &raw mut out_num,
                &raw mut err_ptr,
            )
        };
        if rc != 0 {
            let msg = if err_ptr.is_null() {
                "unknown error".to_string()
            } else {
                let s = unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { castforge_free_string(err_ptr) };
                s
            };
            return Err(msg);
        }
        let mut results = Vec::with_capacity(out_num);
        let slice = unsafe { std::slice::from_raw_parts(out_ptr, out_num) };
        for t in slice {
            let data = if t.byte_len == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(t.data, t.byte_len) }.to_vec()
            };
            let dtype = CastForgeDType::from_raw(t.dtype).expect("valid output dtype");
            results.push((data, dtype));
        }
        unsafe { castforge_free_tensors(out_ptr, out_num) };
        Ok(results)
    }

    #[test]
    fn test_wgpu_raw_bytes_executor_exact_i32_u32_and_validation() {
        let i32_mod = parse_mlir(I32_ADD_MLIR).expect("parse i32 MLIR");
        let i32_exec = WgpuExecutor::compile(&i32_mod, &TargetConfig::default(), Some("forward"))
            .expect("compile i32 add");

        // Exact 32-bit signed integers above 2^24 (would lose precision via f32).
        let a_i32 = [16_777_217_i32, i32::MAX - 2, -16_777_219, 1_000_000_001];
        let b_i32 = [1_i32, 1, -2, 2_345_678];
        let a_bytes: Vec<u8> = a_i32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_i32.iter().flat_map(|v| v.to_le_bytes()).collect();

        let out_bytes = i32_exec
            .execute_raw_bytes(&[a_bytes.as_slice(), b_bytes.as_slice()])
            .expect("execute_raw_bytes i32");
        let got_i32: Vec<i32> = out_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        assert_eq!(
            got_i32,
            vec![16_777_218, i32::MAX - 1, -16_777_221, 1_002_345_679]
        );

        // Input validation errors before queue.write_buffer.
        let count_err = i32_exec
            .execute_raw_bytes_all(&[a_bytes.as_slice()])
            .expect_err("wrong input count must fail");
        assert!(count_err.to_string().contains("expects 2"), "{count_err}");

        let align_err = i32_exec
            .execute_raw_bytes_all(&[&a_bytes[..3], b_bytes.as_slice()])
            .expect_err("misaligned byte slice must fail");
        assert!(align_err.to_string().contains("not aligned"), "{align_err}");

        let len_err = i32_exec
            .execute_raw_bytes_all(&[&a_bytes[..8], b_bytes.as_slice()])
            .expect_err("wrong byte length must fail");
        assert!(
            len_err.to_string().contains("byte length mismatch"),
            "{len_err}"
        );

        // Exact 32-bit unsigned integers above 2^24 via session FFI.
        let u32_mlir = r#"
module @u32_add_mod {
  func.func @forward(%a: tensor<4xui32>, %b: tensor<4xui32>) -> tensor<4xui32> {
    %c = stablehlo.add %a, %b : tensor<4xui32>
    func.return %c : tensor<4xui32>
  }
}
"#;
        let u32_sess = create_wgpu_session(u32_mlir);
        let a_u32 = [16_777_217_u32, u32::MAX - 5, 3_000_000_001, 0];
        let b_u32 = [2_u32, 4, 17, 16_777_219];
        let u32_outs = run_session_raw(
            u32_sess,
            vec![
                (
                    a_u32.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    vec![4],
                    CastForgeDType::U32,
                ),
                (
                    b_u32.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    vec![4],
                    CastForgeDType::U32,
                ),
            ],
        )
        .expect("u32 wgpu session run");
        unsafe { castforge_session_destroy(u32_sess) };
        assert_eq!(u32_outs.len(), 1);
        assert_eq!(u32_outs[0].1, CastForgeDType::U32);
        let got_u32: Vec<u32> = u32_outs[0]
            .0
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert_eq!(
            got_u32,
            vec![16_777_219, u32::MAX - 1, 3_000_000_018, 16_777_219]
        );

        // Also verify i32 precision above 2^24 through CastForgeSession FFI.
        let i32_sess = create_wgpu_session(I32_ADD_MLIR);
        let i32_outs = run_session_raw(
            i32_sess,
            vec![
                (a_bytes, vec![4], CastForgeDType::I32),
                (b_bytes, vec![4], CastForgeDType::I32),
            ],
        )
        .expect("i32 wgpu session run");
        unsafe { castforge_session_destroy(i32_sess) };
        assert_eq!(i32_outs[0].1, CastForgeDType::I32);
        let sess_i32: Vec<i32> = i32_outs[0]
            .0
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        assert_eq!(
            sess_i32,
            vec![16_777_218, i32::MAX - 1, -16_777_221, 1_002_345_679]
        );
    }

    #[test]
    fn test_wgpu_session_i1_i64_f16_bf16_matches_interpreter() {
        let mlir = r#"
module @wgpu_mixed_dtype_mod {
  func.func @forward(
    %a: tensor<4xi64>,
    %b: tensor<4xf16>,
    %c: tensor<4xbf16>,
    %d: tensor<4xi1>,
    %e: tensor<4xf32>
  ) -> (tensor<4xi64>, tensor<4xf16>, tensor<4xbf16>, tensor<4xi1>, tensor<4xf32>) {
    %o0 = stablehlo.add %a, %a : tensor<4xi64>
    %o1 = stablehlo.add %b, %b : tensor<4xf16>
    %o2 = stablehlo.add %c, %c : tensor<4xbf16>
    %sq = stablehlo.multiply %e, %e : tensor<4xf32>
    %o4 = stablehlo.select %d, %sq, %e
      : (tensor<4xi1>, tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
    func.return %o0, %o1, %o2, %d, %o4
      : tensor<4xi64>, tensor<4xf16>, tensor<4xbf16>, tensor<4xi1>, tensor<4xf32>
  }
}
"#;
        let wgpu_sess = create_wgpu_session(mlir);
        let mlir_c = CString::new(mlir).expect("CString");
        let interp_cfg = CString::new(r#"{"execution_mode":"interpreter"}"#).expect("CString");
        let mut interp_sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir_c.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                interp_cfg.as_ptr(),
                &raw mut interp_sess,
                &raw mut err_ptr,
            )
        };
        assert_eq!(rc, 0, "interpreter session create failed");

        let i64_bytes: Vec<u8> = [10_i64, -25, 1_000_000, 0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f16_bytes: Vec<u8> = [1.0_f32, -2.5, 0.5, 4.0]
            .iter()
            .flat_map(|&v| castforge::ir::f32_to_f16_bits(v).to_le_bytes())
            .collect();
        let bf16_bytes: Vec<u8> = [1.5_f32, -3.0, 0.25, 8.0]
            .iter()
            .flat_map(|&v| castforge::ir::f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        // Include non-canonical non-zero byte (2u8) to verify i1 canonicalization.
        let i1_bytes: Vec<u8> = vec![0u8, 1u8, 2u8, 0u8];
        let f32_bytes: Vec<u8> = [1.5_f32, -2.0, 3.25, 0.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let make_inputs = || {
            vec![
                (i64_bytes.clone(), vec![4], CastForgeDType::I64),
                (f16_bytes.clone(), vec![4], CastForgeDType::F16),
                (bf16_bytes.clone(), vec![4], CastForgeDType::BF16),
                (i1_bytes.clone(), vec![4], CastForgeDType::I1),
                (f32_bytes.clone(), vec![4], CastForgeDType::F32),
            ]
        };

        let wgpu_outs = run_session_raw(wgpu_sess, make_inputs()).expect("wgpu run");
        let interp_outs = run_session_raw(interp_sess, make_inputs()).expect("interpreter run");

        unsafe {
            castforge_session_destroy(wgpu_sess);
            castforge_session_destroy(interp_sess);
        }

        assert_eq!(wgpu_outs.len(), 5);
        assert_eq!(interp_outs.len(), 5);
        for idx in 0..5 {
            assert_eq!(
                wgpu_outs[idx].1, interp_outs[idx].1,
                "dtype mismatch at {idx}"
            );
            assert_eq!(
                wgpu_outs[idx].0, interp_outs[idx].0,
                "bytes mismatch at {idx}"
            );
        }
    }

    #[test]
    fn test_wgpu_session_supports_narrow_ints_u64_f64_and_rejects_oob_64bit() {
        let mlir = r#"
module @wgpu_extra_dtypes {
  func.func @forward(
    %a: tensor<4xi8>,
    %b: tensor<4xui8>,
    %c: tensor<4xi16>,
    %d: tensor<4xui16>,
    %e: tensor<4xui64>,
    %f: tensor<4xf64>
  ) -> (
    tensor<4xi8>,
    tensor<4xui8>,
    tensor<4xi16>,
    tensor<4xui16>,
    tensor<4xui64>,
    tensor<4xf64>
  ) {
    %o0 = stablehlo.add %a, %a : tensor<4xi8>
    %o1 = stablehlo.add %b, %b : tensor<4xui8>
    %o2 = stablehlo.add %c, %c : tensor<4xi16>
    %o3 = stablehlo.add %d, %d : tensor<4xui16>
    %o4 = stablehlo.add %e, %e : tensor<4xui64>
    %o5 = stablehlo.add %f, %f : tensor<4xf64>
    func.return %o0, %o1, %o2, %o3, %o4, %o5
      : tensor<4xi8>, tensor<4xui8>, tensor<4xi16>, tensor<4xui16>, tensor<4xui64>, tensor<4xf64>
  }
}
"#;
        // Default WGPU session rejects f64 tensors unless allow_lossy_narrowing is enabled.
        {
            let mlir_c = CString::new(mlir).expect("CString");
            let cfg_c = CString::new(r#"{"execution_mode":"wgpu"}"#).expect("CString");
            let mut rejected_sess: *mut CastForgeSession = std::ptr::null_mut();
            let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_create(
                    mlir_c.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg_c.as_ptr(),
                    &raw mut rejected_sess,
                    &raw mut err_ptr,
                )
            };
            assert_ne!(rc, 0, "default WGPU session must reject f64");
            assert!(rejected_sess.is_null());
            let msg = unsafe { CStr::from_ptr(err_ptr) }
                .to_string_lossy()
                .into_owned();
            unsafe { castforge_free_string(err_ptr) };
            assert!(msg.contains("f64"), "got: {msg}");
            assert!(msg.contains("allow_lossy_narrowing: true"), "got: {msg}");
        }

        // Opting in with allow_lossy_narrowing: true allows f64 narrowing on WGPU while keeping
        // 64-bit integer 32-bit range checks active.
        let sess = {
            let mlir_c = CString::new(mlir).expect("CString");
            let cfg_c = CString::new(r#"{"execution_mode":"wgpu","allow_lossy_narrowing":true}"#)
                .expect("CString");
            let mut s: *mut CastForgeSession = std::ptr::null_mut();
            let mut err_ptr: *mut std::ffi::c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_create(
                    mlir_c.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    cfg_c.as_ptr(),
                    &raw mut s,
                    &raw mut err_ptr,
                )
            };
            if rc != 0 {
                let msg = if err_ptr.is_null() {
                    "unknown error".to_string()
                } else {
                    let text = unsafe { CStr::from_ptr(err_ptr) }
                        .to_string_lossy()
                        .into_owned();
                    unsafe { castforge_free_string(err_ptr) };
                    text
                };
                panic!("castforge_session_create(wgpu, allow_lossy_narrowing=true) failed: {msg}");
            }
            s
        };
        let i8_in = [(-10_i8) as u8, 0, 15, 50].to_vec();
        let u8_in = vec![0u8, 1, 20, 100];
        let i16_in: Vec<u8> = [-1000_i16, 0, 500, 10_000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u16_in: Vec<u8> = [0_u16, 100, 1000, 20_000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u64_in: Vec<u8> = [0_u64, 5, 1_000_000, 10_000_000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f64_in: Vec<u8> = [1.5_f64, -2.25, 0.0, 4.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let outs = run_session_raw(
            sess,
            vec![
                (i8_in.clone(), vec![4], CastForgeDType::I8),
                (u8_in.clone(), vec![4], CastForgeDType::U8),
                (i16_in.clone(), vec![4], CastForgeDType::I16),
                (u16_in.clone(), vec![4], CastForgeDType::U16),
                (u64_in, vec![4], CastForgeDType::U64),
                (f64_in.clone(), vec![4], CastForgeDType::F64),
            ],
        )
        .expect("wgpu extra dtypes run");

        assert_eq!(outs[0].0, [(-20_i8) as u8, 0, 30, 100]);
        assert_eq!(outs[1].0, vec![0u8, 2, 40, 200]);
        let got_i16: Vec<i16> = outs[2]
            .0
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i16::from_le_bytes(c))
            .collect();
        assert_eq!(got_i16, vec![-2000, 0, 1000, 20_000]);
        let got_u16: Vec<u16> = outs[3]
            .0
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        assert_eq!(got_u16, vec![0, 200, 2000, 40_000]);
        let got_u64: Vec<u64> = outs[4]
            .0
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| u64::from_le_bytes(c))
            .collect();
        assert_eq!(got_u64, vec![0, 10, 2_000_000, 20_000_000]);
        let got_f64: Vec<f64> = outs[5]
            .0
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect();
        assert_eq!(got_f64, vec![3.0, -4.5, 0.0, 9.0]);

        // Passing a u64 above u32::MAX returns a descriptive error naming input index and dtype.
        let oob_u64: Vec<u8> = [0_u64, u64::from(u32::MAX) + 1, 2, 3]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u64_err = run_session_raw(
            sess,
            vec![
                (i8_in, vec![4], CastForgeDType::I8),
                (u8_in, vec![4], CastForgeDType::U8),
                (i16_in, vec![4], CastForgeDType::I16),
                (u16_in, vec![4], CastForgeDType::U16),
                (oob_u64, vec![4], CastForgeDType::U64),
                (f64_in, vec![4], CastForgeDType::F64),
            ],
        )
        .expect_err("out-of-range u64 must fail");
        assert!(u64_err.contains("input 4"), "got: {u64_err}");
        assert!(u64_err.contains("ui64"), "got: {u64_err}");
        unsafe { castforge_session_destroy(sess) };

        // Passing an i64 outside i32::MIN..=i32::MAX returns a descriptive error.
        let i64_mlir = r#"
module @wgpu_i64_oob {
  func.func @forward(%x: tensor<2xi64>) -> tensor<2xi64> {
    %y = stablehlo.add %x, %x : tensor<2xi64>
    func.return %y : tensor<2xi64>
  }
}
"#;
        let i64_sess = create_wgpu_session(i64_mlir);
        let too_high: Vec<u8> = [0_i64, i64::from(i32::MAX) + 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let high_err = run_session_raw(i64_sess, vec![(too_high, vec![2], CastForgeDType::I64)])
            .expect_err("i64 > i32::MAX must fail");
        assert!(high_err.contains("input 0"), "got: {high_err}");
        assert!(high_err.contains("i64"), "got: {high_err}");

        let too_low: Vec<u8> = [i64::from(i32::MIN) - 1, 0_i64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let low_err = run_session_raw(i64_sess, vec![(too_low, vec![2], CastForgeDType::I64)])
            .expect_err("i64 < i32::MIN must fail");
        assert!(low_err.contains("input 0"), "got: {low_err}");
        assert!(low_err.contains("i64"), "got: {low_err}");
        unsafe { castforge_session_destroy(i64_sess) };
    }

    #[test]
    fn test_wgpu_session_free_dim_overrides_and_shape_jit_lru_cache() {
        use castforge::ffi::{
            CastForgeDType, CastForgeSession, CastForgeTensor, ShapeCacheStats,
            castforge_free_string, castforge_free_tensors, castforge_session_create,
            castforge_session_destroy, castforge_session_run,
        };
        use std::ffi::{CStr, CString, c_char};

        fn take_err(ptr: *mut c_char) -> String {
            if ptr.is_null() {
                return String::new();
            }
            let s = unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned();
            unsafe { castforge_free_string(ptr) };
            s
        }

        fn run_2in(
            sess: *const CastForgeSession,
            shape: &[i64],
            a: &[f32],
            b: &[f32],
        ) -> Result<(Vec<i64>, Vec<f32>), String> {
            let mut a_bytes: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut b_bytes: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut sh_a = shape.to_vec();
            let mut sh_b = shape.to_vec();
            let inputs = [
                CastForgeTensor {
                    data: a_bytes.as_mut_ptr(),
                    byte_len: a_bytes.len(),
                    shape: sh_a.as_mut_ptr(),
                    rank: sh_a.len(),
                    dtype: CastForgeDType::F32 as i32,
                },
                CastForgeTensor {
                    data: b_bytes.as_mut_ptr(),
                    byte_len: b_bytes.len(),
                    shape: sh_b.as_mut_ptr(),
                    rank: sh_b.len(),
                    dtype: CastForgeDType::F32 as i32,
                },
            ];
            let mut out_ptr: *mut CastForgeTensor = std::ptr::null_mut();
            let mut out_count: usize = 0;
            let mut err: *mut c_char = std::ptr::null_mut();
            let rc = unsafe {
                castforge_session_run(
                    sess,
                    inputs.as_ptr(),
                    inputs.len(),
                    &raw mut out_ptr,
                    &raw mut out_count,
                    &raw mut err,
                )
            };
            if rc != 0 {
                return Err(take_err(err));
            }
            assert_eq!(out_count, 1);
            let out_slice = unsafe { std::slice::from_raw_parts(out_ptr, out_count) };
            let out_shape = unsafe {
                std::slice::from_raw_parts(out_slice[0].shape, out_slice[0].rank).to_vec()
            };
            let out_bytes = unsafe {
                std::slice::from_raw_parts(out_slice[0].data, out_slice[0].byte_len).to_vec()
            };
            unsafe { castforge_free_tensors(out_ptr, out_count) };
            let out_vals = CastForgeDType::F32.decode_to_f32_vec(&out_bytes)?;
            Ok((out_shape, out_vals))
        }

        let mlir = CString::new(
            "module @wgpu_sym {\n\
               func.func @add(%a: tensor<batchxseqx4xf32>, %b: tensor<batchxseqx4xf32>) \
                   -> tensor<batchxseqx4xf32> {\n\
                 %c = stablehlo.add %a, %b : tensor<batchxseqx4xf32>\n\
                 func.return %c : tensor<batchxseqx4xf32>\n\
               }\n\
             }\n",
        )
        .expect("mlir");

        // 1. Eager wgpu session with free_dim_overrides
        let fixed_cfg =
            CString::new(r#"{"execution_mode":"wgpu","free_dim_overrides":{"batch":2,"seq":3}}"#)
                .expect("fixed cfg");
        let mut fixed_sess: *mut CastForgeSession = std::ptr::null_mut();
        let mut err: *mut c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                fixed_cfg.as_ptr(),
                &raw mut fixed_sess,
                &raw mut err,
            )
        };
        assert_eq!(rc, 0, "wgpu fixed create failed: {}", take_err(err));
        assert!(unsafe { &*fixed_sess }.shape_cache_stats().is_none());

        let a0: Vec<f32> = (0..24).map(|i| (i as f32) * 0.5).collect();
        let b0: Vec<f32> = (0..24).map(|i| (i as f32) + 1.0).collect();
        let (sh_fixed, vals_fixed) =
            run_2in(fixed_sess, &[2, 3, 4], &a0, &b0).expect("wgpu fixed run");
        assert_eq!(sh_fixed, vec![2, 3, 4]);
        for i in 0..24 {
            assert!((vals_fixed[i] - (a0[i] + b0[i])).abs() < 1e-4);
        }
        let bad = run_2in(fixed_sess, &[3, 3, 4], &[1.0; 36], &[2.0; 36])
            .expect_err("mismatched shape must fail");
        assert!(bad.contains("shape mismatch"));
        unsafe { castforge_session_destroy(fixed_sess) };

        // 2. Dynamic wgpu session without overrides: multi-shape, cache hit, LRU eviction
        let jit_cfg =
            CString::new(r#"{"execution_mode":"wgpu","shape_cache_size":2}"#).expect("jit cfg");
        let mut jit_sess: *mut CastForgeSession = std::ptr::null_mut();
        let rc_jit = unsafe {
            castforge_session_create(
                mlir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                jit_cfg.as_ptr(),
                &raw mut jit_sess,
                &raw mut err,
            )
        };
        assert_eq!(rc_jit, 0, "wgpu jit create failed: {}", take_err(err));
        let jit_ref = unsafe { &*jit_sess };
        assert_eq!(
            jit_ref.shape_cache_stats(),
            Some(ShapeCacheStats {
                len: 0,
                capacity: 2,
                hits: 0,
                misses: 0,
                evictions: 0,
            })
        );

        let (sh0, v0) = run_2in(jit_sess, &[2, 3, 4], &a0, &b0).expect("wgpu run 0");
        assert_eq!(sh0, vec![2, 3, 4]);
        for i in 0..24 {
            assert!((v0[i] - (a0[i] + b0[i])).abs() < 1e-4);
        }
        let (_, v0_hit) = run_2in(jit_sess, &[2, 3, 4], &a0, &b0).expect("wgpu run 0 hit");
        assert_eq!(v0, v0_hit);
        let st_hit = jit_ref.shape_cache_stats().expect("stats");
        assert_eq!(
            (st_hit.len, st_hit.hits, st_hit.misses, st_hit.evictions),
            (1, 1, 1, 0)
        );

        let a1 = vec![1.5_f32; 3 * 2 * 4];
        let b1 = vec![2.5_f32; 3 * 2 * 4];
        let (sh1, v1) = run_2in(jit_sess, &[3, 2, 4], &a1, &b1).expect("wgpu run 1");
        assert_eq!(sh1, vec![3, 2, 4]);
        assert!(v1.iter().all(|&v| (v - 4.0).abs() < 1e-4));

        let a2 = vec![3.0_f32; 16];
        let b2 = vec![-1.0_f32; 16];
        let (sh2, v2) = run_2in(jit_sess, &[4, 1, 4], &a2, &b2).expect("wgpu run 2");
        assert_eq!(sh2, vec![4, 1, 4]);
        assert!(v2.iter().all(|&v| (v - 2.0).abs() < 1e-4));

        let st_evict = jit_ref.shape_cache_stats().expect("stats");
        assert_eq!(
            (
                st_evict.len,
                st_evict.hits,
                st_evict.misses,
                st_evict.evictions
            ),
            (2, 1, 3, 1)
        );
        unsafe { castforge_session_destroy(jit_sess) };
    }

    #[test]
    fn test_wgpu_hoisted_multi_kb_weights_and_repeated_inference() {
        use castforge::ir::{DType, Dim, TensorEntry, TensorType};

        // 64x64 weight matrix (4096 f32s = 16 KiB) + 64-element bias (256 B).
        let mlir = r#"
module @linear_16kb {
  func.func @forward(%x: tensor<4x64xf32>) -> tensor<4x64xf32> {
    %w = stablehlo.constant dense_resource<w_mat> : tensor<64x64xf32>
    %b = stablehlo.constant dense_resource<b_vec> : tensor<4x64xf32>
    %mm = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<4x64xf32>, tensor<64x64xf32>) -> tensor<4x64xf32>
    %y = stablehlo.add %mm, %b : tensor<4x64xf32>
    func.return %y : tensor<4x64xf32>
  }
}
"#;
        let w_data: Vec<f32> = (0..4096)
            .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.01)
            .collect();
        let b_data: Vec<f32> = (0..256)
            .map(|i| (((i * 13) % 29) as f32 - 14.0) * 0.05)
            .collect();

        let mut module = parse_mlir(mlir).expect("parse linear_16kb MLIR");
        module.tensor_store.insert(TensorEntry::from_f32(
            "w_mat",
            TensorType::new(vec![Dim::Static(64), Dim::Static(64)], DType::F32),
            w_data.clone(),
        ));
        module.tensor_store.insert(TensorEntry::from_f32(
            "b_vec",
            TensorType::new(vec![Dim::Static(4), Dim::Static(64)], DType::F32),
            b_data.clone(),
        ));

        let cfg = TargetConfig::default();
        let compiled =
            emit_wgsl_module_with_metadata(&module, &cfg).expect("emit WGSL with metadata");
        let plan = &compiled.kernels[0];

        // 1. Both weights are hoisted into a single read-only Constants binding with zero fill
        //    stages and bounded shader text (no 1024-element private array literals).
        let const_bindings: Vec<_> = plan
            .bindings
            .iter()
            .filter(|b| b.kind == WgslBindingKind::Constants)
            .collect();
        assert_eq!(const_bindings.len(), 1, "expected one Constants binding");
        assert!(const_bindings[0].read_only);
        assert!(!const_bindings[0].needs_zero_init);
        assert_eq!(
            const_bindings[0].byte_size,
            plan.const_buffer_data.len() as u64
        );
        assert!(
            plan.const_buffer_data.len() >= (4096 + 256) * 4,
            "packed const payload must contain all weight and bias bytes"
        );
        assert_eq!(
            plan.stages.len(),
            2,
            "expected only dot_general and add stages (zero ConstFill stages), got {:?}",
            plan.stages
        );
        assert!(
            compiled.shader_source.len() < 4096,
            "WGSL shader text must stay bounded without embedded weight literals (got {} bytes)",
            compiled.shader_source.len()
        );
        assert!(
            !compiled.shader_source.contains("var _cf_data")
                && !compiled.shader_source.contains("for (var _ci"),
            "hoisted weights must not emit private array literals or fill loops:\n{}",
            compiled.shader_source
        );

        // 2. Compile once and run repeated inferences with different inputs; persistent constant
        //    storage buffer must produce exact numerical outputs on every call.
        let exec = WgpuExecutor::compile(&module, &cfg, None).expect("compile WgpuExecutor");
        for run in 0..3usize {
            let x: Vec<f32> = (0..256)
                .map(|i| (((i + run * 19) % 23) as f32 - 11.0) * 0.1)
                .collect();
            let got = exec
                .execute(std::slice::from_ref(&x))
                .expect("execute WgpuExecutor");
            assert_eq!(got.len(), 256);
            for r in 0..4 {
                for c in 0..64 {
                    let mut acc = 0.0_f32;
                    for k in 0..64 {
                        acc += x[r * 64 + k] * w_data[k * 64 + c];
                    }
                    let expected = acc + b_data[r * 64 + c];
                    assert!(
                        (got[r * 64 + c] - expected).abs() < 1e-3,
                        "run {run} mismatch at ({r},{c}): got {}, expected {expected}",
                        got[r * 64 + c]
                    );
                }
            }
        }
    }

    #[test]
    fn test_wgpu_hoisted_int_consts_and_unhoisted_const_output() {
        use castforge::ir::{DType, Dim, TensorEntry, TensorType};

        // 1. Hoisted i32 dense + splat constants executed via raw bytes on GPU.
        let int_mlir = r#"
module @hoisted_i32 {
  func.func @forward(%x: tensor<4xi32>) -> tensor<4xi32> {
    %c1 = stablehlo.constant dense<[-10, 0, 7, 123]> : tensor<4xi32>
    %c2 = stablehlo.constant dense<5> : tensor<4xi32>
    %s1 = stablehlo.add %x, %c1 : tensor<4xi32>
    %s2 = stablehlo.add %s1, %c2 : tensor<4xi32>
    func.return %s2 : tensor<4xi32>
  }
}
"#;
        let int_mod = parse_mlir(int_mlir).expect("parse hoisted_i32");
        let int_exec =
            WgpuExecutor::compile(&int_mod, &TargetConfig::default(), None).expect("compile i32");
        assert!(
            int_exec
                .plan()
                .bindings
                .iter()
                .any(|b| b.kind == WgslBindingKind::Constants && b.read_only)
        );
        let in_i32 = [1_i32, -2, 3, -4];
        let in_bytes: Vec<u8> = in_i32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out_bytes = int_exec
            .execute_raw_bytes(&[&in_bytes])
            .expect("execute hoisted i32");
        let out_i32: Vec<i32> = out_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        assert_eq!(out_i32, vec![-4, 3, 15, 124]);

        // 2. Direct constant output (1500 elements > 1024 WGSL chunk size) remains unhoisted,
        //    uses gid.x bounds checks without quadratic loops, and produces exact output on GPU.
        let const_out_mlir = r#"
module @direct_const_out {
  func.func @forward() -> tensor<1500xf32> {
    %c = stablehlo.constant dense_resource<c_out> : tensor<1500xf32>
    func.return %c : tensor<1500xf32>
  }
}
"#;
        let expected: Vec<f32> = (0..1500).map(|i| (i as f32) * 0.5 - 300.0).collect();
        let mut const_out_mod = parse_mlir(const_out_mlir).expect("parse direct_const_out");
        const_out_mod.tensor_store.insert(TensorEntry::from_f32(
            "c_out",
            TensorType::new(vec![Dim::Static(1500)], DType::F32),
            expected.clone(),
        ));
        let compiled = emit_wgsl_module_with_metadata(&const_out_mod, &TargetConfig::default())
            .expect("emit direct_const_out WGSL");
        assert!(
            !compiled.shader_source.contains("for (var _ci"),
            "direct constant output must not emit unguarded per-thread loops:\n{}",
            compiled.shader_source
        );
        let exec = WgpuExecutor::compile(&const_out_mod, &TargetConfig::default(), None)
            .expect("compile direct_const_out");
        let got = exec.execute(&[]).expect("execute direct_const_out");
        assert_eq!(got, expected);
    }
}
