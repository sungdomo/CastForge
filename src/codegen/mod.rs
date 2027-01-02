//! Liveness analyzer, interval-coloring arena [`MemoryPlan`], progressive [`LoopModule`] IR,
//! Roofline & native JIT schedule auto-tuner, reference IR interpreter, and multi-target code
//! generator (Rust, C99, WebGPU WGSL, NVIDIA CUDA, Apple Metal, C/C++ header, and native shared
//! library) (`castforge::codegen`).

pub mod autotune;
pub mod backend;
pub mod config;
pub mod cost_model;
pub mod disk_cache;
pub mod eval;
pub mod inspect;
pub mod memory_plan;
mod op_helpers;
pub mod profiler;
mod table_format;
pub mod targets;
pub mod wgpu_runtime;

pub use crate::ir::loops::{
    BinaryLoopOp, CmpLoopOp, ConstFillValues, IndexExpr, LoopCond, LoopDType, LoopExpr, LoopKernel,
    LoopModule, LoopStmt, UnaryLoopOp,
};
pub use crate::passes::loops::{
    LoopPass, OptimizeLoopIrPass, OptimizeLoopIrTranslator, TensorToLoopTranslator,
    lower_to_loop_ir, try_lower_to_loop_ir,
};
pub use autotune::{
    AutotuneCandidate, AutotuneCandidateStatus, AutotuneReport, AutotuneScheduleTranslator,
    AutotuneSearchSpace, CompiledJitBinary, JitAutotuneOptions, JitBenchmarkOptions,
    JitBenchmarkResult, JitRepetitionAggregates, JitRepetitionResult, TUNING_RECORD_SCHEMA_VERSION,
    TuningDatabase, TuningRecord, VerificationSkipReason, apply_schedule_to_module,
    autotune_module, autotune_module_jit, autotune_module_jit_with_fallback,
    autotune_module_jit_with_options, autotune_module_with_search_space,
    build_benchmark_result_from_samples, compile_jit_benchmark, compute_workload_hash,
    execute_compiled_jit_benchmark, jit_execute_and_benchmark,
    jit_execute_and_benchmark_with_options,
};
pub use backend::{
    BackendRegistry, C99Backend, CodegenBackend, CompilationCache, CudaBackend,
    CustomBackendTranslator, HipBackend, MslBackend, OpenClBackend, RustBackend, WgslBackend,
    compute_function_structural_hashes, compute_module_structural_hash,
    compute_region_structural_hash, emit_c_like_loop_stmt,
};
pub use config::{
    CodegenTarget, CodegenTranslator, MemoryPlanTranslator, RooflineReportTranslator, format_c_f32,
    format_rust_f32, format_wgsl_f32, generate_code, generate_code_multi_with_config,
    generate_code_with_config, write_c_f32, write_c_f32_hex_array, write_rust_f32,
    write_rust_f32_bits_array, write_wgsl_f32, write_wgsl_f32_hex_array,
};
pub(crate) use config::{
    MAX_INLINE_CONST_ELEMS, STACK_ARENA_MAX_ELEMS, compute_strides, conv2d_params,
    create_secure_temp_dir, ensure_static_tensor_shapes, estimate_module_output_capacity,
    matmul_dims_ex, module_has_native_non_f32_signature, run_command_with_timeout,
    sanitize_comment, sanitize_ident, sanitize_label, scatter_update_kind, splat_f32_attr,
    tensor_len, tensor_shape_dims, value_ident,
};
pub use cost_model::{
    BottleneckKind, DEFAULT_DENSE_CONST_FAST_THRESHOLD, GemmLoopOrder, HardwareRoofline,
    MAX_GPU_WORKGROUP_SIZE, ModuleCostReport, OpCostProfile, SimdIsa, TargetConfig,
    analyze_module_cost, analyze_module_cost_with_roofline, validate_thread_count,
    validate_workgroup_size,
};
pub use disk_cache::{
    ARTIFACT_SESSION_ABI_VERSION, ArtifactMetadata, ArtifactTensorSpec, CACHE_DIR_ENV,
    CACHE_MAX_BYTES_ENV, CompiledArtifact, DEFAULT_CACHE_MAX_BYTES, DiskArtifactCache,
    DiskCacheCleanReport, DiskCacheReport, ModuleArtifactDigest, NO_CACHE_ENV, ResolvedCacheDir,
    compiler_version_fingerprint, compute_artifact_cache_key,
    compute_artifact_cache_key_with_openmp, current_host_triple, format_byte_size,
    has_valid_binary_magic, is_cache_disabled_by_env, parse_byte_size, resolve_cache_dir,
    resolve_cache_dir_detailed, resolve_cache_max_bytes, sha256_file_hex, sha256_hex,
    sidecar_path_for_lib,
};
pub(crate) use disk_cache::{read_regular_file_bounded, warn_implicit_cache_fallback_once};
pub use eval::{
    BisectReport, BisectStep, FunctionTraceResult, IntermediateDiffSummary, IntermediateTensorDiff,
    IntermediateTensorSnapshot, NonFiniteKind, NumericDiffReport, NumericMismatchDetail,
    NumericVerificationReport, OmittedSubgraphCounts, TensorMatchKind, TensorSide,
    UnmatchedTensorInfo, bisect_module_snapshots, compare_intermediate_tensors,
    compare_output_tensors, compare_output_tensors_with_metrics, compare_output_tensors_with_tol,
    evaluate_function, evaluate_function_profiled, evaluate_function_with_trace, evaluate_module,
    evaluate_module_profiled, format_tensor_type_label, generate_synthetic_inputs,
    verify_module_numerics,
};
pub use inspect::{
    FunctionSummary, ModuleInspectionReport, WeightTensorSummary, inspect_module,
    inspect_tensor_store_only,
};
pub use memory_plan::{
    BufferAllocation, LiveInterval, MemoryPlan, build_function_memory_plan, build_memory_plan,
    compute_block_liveness, compute_module_liveness,
};
pub(crate) use memory_plan::{ModuleMemoryPlanSummary, build_module_function_memory_plans};
pub(crate) use op_helpers::{
    BatchedDotGeneralDims, ConcatenateInput, DotGeneralPlan, FusedAttentionParams,
    FusedGatedMlpParams, FusedLoopArg, Im2ColParams, MatmulEpilogue, QMatmulParams,
    ReduceWindowGeneralPlan, ReduceWindowNchwPool2dPlan, ReduceWindowPlan, ReduceWindowReducer,
    ReduceWindowSpec, SlicePlan, batched_dot_general_dims, broadcast_in_dim_index_expr,
    concatenate_plan, dot_general_plan, fused_attention_params, fused_gated_mlp_params,
    gather_index_plan, im2col_params, norm_params, packed_rhs_index_expr,
    parse_fused_loop_chain_steps, parse_matmul_epilogue, qmatmul_params,
    reduce_non_trailing_index_expr, reduce_window_general_plan, reduce_window_plan,
    resolve_fused_loop_args, reverse_dimensions, reverse_index_expr, rowwise_shape, slice_plan,
    transpose_nd_index_expr,
};
pub use profiler::{
    OpProfileMeta, OpProfileRecord, OpProfiler, TIMING_SOURCE_GPU_TIMESTAMP,
    TIMING_SOURCE_HOST_SYNC_FALLBACK, TraceSpan, current_trace_tid, finalize_op_profile_records,
    format_op_profile_table, serialize_chrome_trace_json,
    serialize_chrome_trace_json_with_metadata, trace_spans_from_records, write_chrome_trace,
    write_chrome_trace_with_metadata,
};
pub(crate) use profiler::{collect_module_profiled_ops, is_profiled_codegen_op};
#[cfg(feature = "cli")]
pub(crate) use targets::plan_native_compile;
pub use targets::{
    CHeaderTranslator, CompiledNativeOutput, NativeCompileOptions, NativeEmitFormat,
    SharedLibTranslator, WgslBindingDesc, WgslBindingKind, WgslCompiledModule,
    WgslKernelDispatchPlan, WgslOutputDesc, WgslStageDispatch, WgslStorageType,
    compile_native_artifact, compile_native_artifact_detailed, compile_shared_lib,
    compile_shared_lib_cached, emit_c_from_loop_ir, emit_c_from_loop_ir_with_config, emit_c_header,
    emit_c_header_with_config, emit_c_module, emit_c_module_with_config, emit_cuda_from_loop_ir,
    emit_cuda_module_with_config, emit_hip_from_loop_ir, emit_hip_module_with_config,
    emit_msl_from_loop_ir, emit_msl_from_loop_ir_with_config, emit_msl_module_with_config,
    emit_opencl_from_loop_ir, emit_opencl_from_loop_ir_with_config, emit_opencl_module_with_config,
    emit_rust_from_loop_ir, emit_rust_module, emit_rust_module_with_config, emit_wgsl_from_loop_ir,
    emit_wgsl_from_loop_ir_with_workgroup, emit_wgsl_module, emit_wgsl_module_with_config,
    emit_wgsl_module_with_metadata, emit_wgsl_with_metadata_from_loop_ir,
};
pub use wgpu_runtime::{
    WGPU_DEVICE_ENV, WGPU_MAX_STAGES_PER_QUERY_SET, WGPU_QUERY_RESOLVE_ALIGNMENT, WgpuAdapterProbe,
    WgpuDeviceInfo, WgpuDeviceOptions, WgpuDeviceSelector, WgpuDispatchLimits, WgpuExecutionResult,
    WgpuExecutor, WgslBenchmarkOutput, WgslBenchmarkWithDeviceOutput, align_up_u64,
    benchmark_wgsl_module, benchmark_wgsl_module_with_device, emit_only_gpu_target_error,
    execute_wgsl_module, execute_wgsl_module_all, execute_wgsl_module_profiled,
    execute_wgsl_module_profiled_with_device, execute_wgsl_module_with_device,
    format_available_adapters, list_wgpu_devices, parse_device_selector,
    plan_timestamp_query_chunks, probe_adapter_info, select_adapter_from_list,
    select_adapter_index, validate_dispatch_plan_limits,
};
