//! Built-in A-to-B IR optimization, fusion, quantization, loop-scheduling, and surgery passes
//! (`castforge::passes`).
//!
//! Core pass execution and verification infrastructure ([`Pass`], [`PassManager`],
//! [`PassRegistry`], [`VerifyIrPass`]) is provided directly by `castforge::passes` (and
//! `castforge::verify`).

pub mod canonicalize;
pub mod distributed;
pub mod fuse;
pub mod loops;
pub mod memory;
pub mod normalize;
pub mod quantize;
pub mod registry;
#[cfg(feature = "serving")]
pub mod serving;
pub mod shapes;
pub mod weights;

pub use canonicalize::{
    CanonicalizePass, ConvertLayoutPass, CsePass, DeadCodeEliminationPass, FoldConstantsPass,
    FoldViewsPass, HoistConstantsPass, HoistLoopInvariantsPass, SimplifyAlgebraicPass,
    SinkTransposesPass, TopologicalSortPass, sink_transpose_through_elementwise_and_broadcast,
    unpermute_slice,
};
pub use distributed::{
    AutodiffPass, CoalesceAllReducePass, ScheduleStreamsPass, ShardDistributedPass,
    ShardExpertsPass, ShardFsdpPass, ShardPipelineParallelPass, ShardRingAttentionPass,
    ShardSpmdPass,
};
pub use fuse::{
    DecomposeCompositesPass, EngineKvFormat, FlattenElementwisePass, FuseActivationsPass,
    FuseAddMaxPass, FuseAttentionPass, FuseDequantMatmulPass, FuseElementwisePass, FuseFmaPass,
    FuseGatedMlpPass, FuseGeluPass, FuseGemmPass, FuseHorizontalDotPass, FuseLayerNormPass,
    FuseLinearCrossEntropyPass, FuseLoopsPass, FuseMapReducePass, FuseMatmulEpiloguePass,
    FuseMegakernelPass, FuseMlaPass, FuseMoePass, FuseNormPass, FuseReshapeEpiloguePass,
    FuseResidualNormPass, FuseRmsNormPass, FuseRopePass, FuseSoftmaxPass, FuseSwiGluPass,
    InjectKvCachePass, JengaPoolGeometry, KvAttentionMaskKind, KvLayerGroup, KvPageSpec,
    LowerFlashDecodingPass, LowerPagedAttentionPass, LowerTreeAttentionPass, SplitLoopsPass,
    analyze_kv_layer_groups, flatten_elementwise_chains, fuse_reshape_epilogue,
    fuse_reshape_epilogue_with, longest_full_attention_hit, longest_joint_prefix_hit,
    longest_sliding_window_hit, match_gelu_op, match_gelu_val, match_silu_val,
    plan_jenga_kv_geometry,
};
pub use loops::{
    LoopPass, LowerConvToGemmPass, LowerTensorCoresPass, OptimizeLoopIrPass,
    OptimizeLoopIrTranslator, PadForTilingPass, PermuteLoopsPass, ScheduleLoopsPass,
    SplitLargeGemmPass, TensorToLoopTranslator, TileLoopsPass, UnrollLoopsPass, VectorizeLoopsPass,
    lower_to_loop_ir, try_lower_to_loop_ir,
};
pub use memory::{
    BufferizeInplacePass, EliminateConcatCopiesPass, OffloadActivationsPass, OptimizeMemoryPass,
    RematerializePass,
};
pub use normalize::{
    BisectPassesPass, ComposeFunctionsPass, DedupFunctionsPass, ExternalCmdStatus,
    ExtractSubgraphPass, FreezeInputsPass, HashIrPass, InlineCallsPass, InstrumentProfilingPass,
    NormalizeIrPass, NormalizeSsaPass, OutlineKernelsPass, OutlineSubgraphsPass,
    ParameterizeConstantsPass, PrintOpStatsPass, ReduceConfig, ReduceIrPass, ReduceReport,
    RooflineSummary, SanitizeNumericsPass, StripAttributesPass, StripDebugInfoPass,
    TapIntermediatesPass, TempMlirFile, UnrollCallsPass, VerifyEquivPass, VerifyIrPass,
    VerifyShapesPass, analyze_roofline, build_reduced_block_candidate,
    build_reduced_functions_candidate, compute_structural_hash, count_compute_ops,
    ddmin_reduce_module, link_modules, run_external_command_on_mlir, run_external_command_on_path,
};
pub use quantize::{
    CalibrateQuantizePass, InsertQatStePass, LowerMixedPrecisionPass,
    PromoteNarrowAccumulatorsPass, QuantizeFp4Pass, QuantizeFp8Pass, QuantizeGroupwisePass,
    QuantizePass, QuantizeWeightsPass, RotateHadamardPass, SmoothQuantizePass,
    promote_narrow_accumulators, quantize_symmetric_f32,
};
pub use registry::{
    BinaryBisectReport, IrPrintConfig, IrPrintingInstrumentation, OptO1Pass, OptO2Pass, OptO3Pass,
    OptimizeServingPass, OptionParser, Pass, PassCatalog, PassCatalogEntry, PassDescriptor,
    PassFactory, PassInstrumentation, PassManager, PassOptionSpec, PassOptions, PassRegistry,
    PassResult, PassStepConfig, PassTelemetry, PassTimingInstrumentation, PassTraceStep,
    PassTranslator, PipelineConfig, PipelineSettings, PrefixCheckResult, format_pass_timing_table,
    parse_pass_spec_item, pass_catalog, split_pipeline_spec,
};
#[cfg(feature = "serving")]
pub use serving::*;
pub use shapes::{BucketShapesPass, PruneTokensPass, ResizeBatchPass, SpecializeShapesPass};
pub use weights::{
    BakeDoraPass, BakeLoraPass, ExternalizeWeightsPass, FoldBatchNormPass, FoldNormWeightsPass,
    FoldWeightsPass, MergeMethod, MergeTaskVectorsPass, MergeWeightsPass, PackWeightsPass,
    PairwiseMergeWeightsPass, Prune2To4Pass, PruneActivationsPass, PruneStructuredPass,
    PruneWeightsPass, apply_2to4_mask, merge_f32_tensors, prune_2d_columns_by_l1,
};

/// Allocates a single-result operation with `custom_syntax = true` and `Location::Unknown`,
/// splices it into `block_id` immediately before `before_op`, and returns its result `ValueId`.
pub(crate) fn insert_op_before(
    module: &mut crate::ir::Module,
    block_id: crate::ir::BlockId,
    before_op: crate::ir::OpId,
    name: crate::ir::OpName,
    operands: &[crate::ir::ValueId],
    attrs: indexmap::IndexMap<String, crate::ir::Attribute>,
    out_ty: crate::ir::Type,
) -> crate::ir::ValueId {
    let op_id = module.insert_operation_before(
        block_id,
        before_op,
        name,
        smallvec::SmallVec::from_slice(operands),
        vec![(None, out_ty)],
        attrs,
        Vec::new(),
        true,
        crate::ir::Location::Unknown,
    );
    module.ops[op_id].results[0]
}
