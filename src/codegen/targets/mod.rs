//! Target-specific code emitters (`c`, `gpu_c`, `rust`, `wgsl`).

pub mod c;
mod c_composites;
mod const_resolve;
pub mod gpu_c;
pub mod loop_emit;
mod loop_gemm;
pub mod rust;
mod rust_composites;
pub mod wgsl;

pub(crate) use c::required_function_arena_f32_len;
pub use c::{
    CHeaderTranslator, CompiledNativeOutput, NativeCompileOptions, NativeEmitFormat,
    SharedLibTranslator, compile_native_artifact, compile_native_artifact_detailed,
    compile_shared_lib, compile_shared_lib_cached, emit_c_from_loop_ir,
    emit_c_from_loop_ir_with_config, emit_c_header, emit_c_header_with_config, emit_c_module,
    emit_c_module_with_config,
};
#[cfg(feature = "cli")]
pub(crate) use c_composites::plan_native_compile;
pub(crate) use c_composites::{
    compile_shared_lib_cached_for_session, format_openmp_explicit_error,
    format_openmp_fallback_warning, recompile_shared_lib_cached,
};
pub(super) use const_resolve::{resolve_const_f32_values, resolve_const_i8_values};
pub use gpu_c::{
    emit_cuda_from_loop_ir, emit_cuda_module_with_config, emit_hip_from_loop_ir,
    emit_hip_module_with_config, emit_msl_from_loop_ir, emit_msl_from_loop_ir_with_config,
    emit_msl_module_with_config, emit_opencl_from_loop_ir, emit_opencl_from_loop_ir_with_config,
    emit_opencl_module_with_config,
};
pub use rust::{emit_rust_from_loop_ir, emit_rust_module, emit_rust_module_with_config};
pub(crate) use rust_composites::emit_rust_from_loop_ir_with_threshold;
pub use wgsl::{
    WgslBindingDesc, WgslBindingKind, WgslCompiledModule, WgslKernelDispatchPlan, WgslOutputDesc,
    WgslStageDispatch, WgslStorageType, emit_wgsl_from_loop_ir,
    emit_wgsl_from_loop_ir_with_workgroup, emit_wgsl_module, emit_wgsl_module_with_config,
    emit_wgsl_module_with_metadata, emit_wgsl_with_metadata_from_loop_ir,
};
