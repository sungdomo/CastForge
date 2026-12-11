//! Serving runtime subsystems and graph compiler optimization passes.
//!
//! Core serving functionality lives in the standalone `castforge-serving` crate and is
//! re-exported here along with root-crate integration helpers for [`crate::codegen`] and
//! [`crate::passes::fuse`].

pub use castforge_serving::*;

pub use crate::passes::fuse::{
    EngineKvFormat, InjectKvCachePass, JengaPoolGeometry, KvAttentionMaskKind, KvLayerGroup,
    KvPageSpec, LowerFlashDecodingPass, LowerPagedAttentionPass, LowerTreeAttentionPass,
    analyze_kv_layer_groups, longest_full_attention_hit, longest_joint_prefix_hit,
    longest_sliding_window_hit, plan_jenga_kv_geometry,
};

/// Analyzes and stamps `castforge.cuda_graph_stable = true` onto operations whose tensor operands
/// and results reside in address-stable arena slots or constant weights, and stamps
/// `castforge.cuda_graph_capturable` on each `func.func` operation.
pub fn mark_cuda_graph_stable_tensors(module: &mut crate::ir::Module) -> CudaGraphCaptureReport {
    let plan = crate::codegen::build_memory_plan(module);
    castforge_serving::kv_attention::mark_cuda_graph_stable_tensors_with(module, |res| {
        plan.allocation_for(res)
            .is_some_and(|a| a.arena_slot.is_some() || a.inplace_from.is_some())
    })
}

/// Fuses elementwise epilogue consumers across an intervening `stablehlo.reshape` into a
/// preceding `dot_general` or `fused_matmul_epilogue` and invokes
/// [`crate::passes::FuseMatmulEpiloguePass`] so `matmul -> reshape -> bias -> activation` collapses
/// into `fused_matmul_epilogue -> reshape`.
pub fn fuse_reshape_epilogue(module: &mut crate::ir::Module) -> usize {
    use crate::passes::Pass;
    castforge_serving::kv_pools::fuse_reshape_epilogue_with(module, |m| {
        let _ = crate::passes::FuseMatmulEpiloguePass.run(m);
    })
}
