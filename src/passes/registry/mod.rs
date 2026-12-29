//! Built-in [`PassRegistry`], [`PassManager`], and optimization presets (`src/passes/registry`).

pub mod families;
mod leaf;
mod lowering;
pub mod manager;
pub mod options;
pub mod presets;

pub use manager::{
    BinaryBisectReport, CrashReplayContext, CrashReproducerArtifact,
    CrashReproducerInstrumentation, CrashReproducerMode, IrPrintConfig, IrPrintingInstrumentation,
    IrTreeDumpInstrumentation, Pass, PassCatalog, PassCatalogEntry, PassDescriptor, PassFactory,
    PassInstrumentation, PassManager, PassOptionSpec, PassOptions, PassRegistry, PassResult,
    PassStepConfig, PassTelemetry, PassTimingInstrumentation, PassTraceStep, PassTranslator,
    PipelineConfig, PipelineSettings, PrefixCheckResult, format_pass_step_spec,
    format_pass_timing_table, parse_pass_spec_item, pass_catalog, split_pipeline_spec,
};
pub use options::OptionParser;
pub use presets::{OptO1Pass, OptO2Pass, OptO3Pass, OptimizeServingPass};
