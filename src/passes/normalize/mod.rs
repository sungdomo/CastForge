//! Unified IR Normalization, Subgraph Outlining/Inlining/Extraction, Input Freezing,
//! Parameterization, Activation Tapping & Verification (`normalize-ir`, `verify-ir`).

pub mod inliner;
pub mod outline;
pub mod reduce;
pub mod surgery;
pub mod verify;

pub use inliner::{DedupFunctionsPass, ExtractSubgraphPass, InlineCallsPass, ReduceIrPass};
pub use outline::{
    ComposeFunctionsPass, OutlineKernelsPass, OutlineSubgraphsPass, UnrollCallsPass, link_modules,
};
pub use reduce::{
    ExternalCmdStatus, ReduceConfig, ReduceReport, TempMlirFile, build_reduced_block_candidate,
    build_reduced_functions_candidate, count_compute_ops, ddmin_reduce_module,
    run_external_command_on_mlir, run_external_command_on_path,
};
pub use surgery::{
    FreezeInputsPass, NormalizeIrPass, NormalizeSsaPass, ParameterizeConstantsPass,
    StripAttributesPass, StripDebugInfoPass, TapIntermediatesPass,
};
pub use verify::{
    BisectPassesPass, HashIrPass, InstrumentProfilingPass, PrintOpStatsPass, RooflineSummary,
    SanitizeNumericsPass, VerifyEquivPass, VerifyIrPass, VerifyShapesPass, analyze_roofline,
    compute_structural_hash,
};
