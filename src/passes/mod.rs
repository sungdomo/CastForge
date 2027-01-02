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
    BisectPassesPass, ComposeFunctionsPass, DedupFunctionsPass, EXTERNAL_CMD_OUTPUT_LIMIT,
    ExternalCmdOutput, ExternalCmdStatus, ExtractSubgraphPass, FreezeInputsPass, HashIrPass,
    InlineCallsPass, InstrumentProfilingPass, InterestingnessResult, NormalizeIrPass,
    NormalizeSsaPass, OutlineKernelsPass, OutlineSubgraphsPass, ParameterizeConstantsPass,
    PrintOpStatsPass, ReduceConfig, ReduceIrPass, ReduceReport, RooflineSummary,
    SanitizeNumericsPass, StripAttributesPass, StripDebugInfoPass, TapIntermediatesPass,
    TempMlirFile, UnrollCallsPass, VerifyEquivPass, VerifyIrPass, VerifyShapesPass,
    analyze_roofline, build_reduced_block_candidate, build_reduced_functions_candidate,
    compute_structural_hash, count_compute_ops, ddmin_reduce_module,
    ddmin_reduce_module_with_diagnostics, link_modules, run_external_command_on_mlir,
    run_external_command_on_mlir_with_options, run_external_command_on_mlir_with_weights,
    run_external_command_on_path, run_external_command_on_path_with_weights,
};
pub use quantize::{
    CalibrateQuantizePass, CalibrationObserver, FilterTracker, InsertQatStePass, LoadedTensorF32,
    LowerMixedPrecisionPass, PromoteNarrowAccumulatorsPass, QuantizeConfig, QuantizeFilter,
    QuantizeFp4Pass, QuantizeFp8Pass, QuantizeGroupwisePass, QuantizePass, QuantizeWeightsPass,
    RotateHadamardPass, SmoothQuantizePass, expand_calibration_paths, glob_match,
    load_f32_tensor_file, parse_calibration_data_option, parse_filter_list_option,
    promote_narrow_accumulators, quantize_symmetric_f32,
};
pub use registry::{
    BinaryBisectReport, CrashReplayContext, CrashReproducerArtifact,
    CrashReproducerInstrumentation, CrashReproducerMode, IrPrintConfig, IrPrintingInstrumentation,
    IrTreeDumpInstrumentation, OptO1Pass, OptO2Pass, OptO3Pass, OptimizeServingPass, OptionParser,
    Pass, PassCatalog, PassCatalogEntry, PassDescriptor, PassFactory, PassInstrumentation,
    PassManager, PassOptionSpec, PassOptions, PassRegistry, PassResult, PassStepConfig,
    PassTelemetry, PassTimingInstrumentation, PassTraceStep, PassTranslator, PipelineConfig,
    PipelineSettings, PrefixCheckResult, format_pass_step_spec, format_pass_timing_table,
    parse_pass_spec_item, pass_catalog, split_pipeline_spec,
};
#[cfg(feature = "serving")]
pub use serving::*;
mod helpers;
pub(crate) use helpers::{insert_op_before, rewriter_insert_op_before};
pub use shapes::{BucketShapesPass, PruneTokensPass, ResizeBatchPass, SpecializeShapesPass};
pub use weights::{
    BakeDoraPass, BakeLoraPass, ExternalizeWeightsPass, FoldBatchNormPass, FoldNormWeightsPass,
    FoldWeightsPass, MergeMethod, MergeTaskVectorsPass, MergeWeightsPass, PackWeightsPass,
    PairwiseMergeWeightsPass, Prune2To4Pass, PruneActivationsPass, PruneStructuredPass,
    PruneWeightsPass, apply_2to4_mask, merge_f32_tensors, prune_2d_columns_by_l1,
};
