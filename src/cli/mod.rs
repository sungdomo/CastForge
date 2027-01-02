//! Command-line interface (`castforge`) for the CastForge AI Model IR Transformation,
//! Optimization, Visualization, and Code Generation Suite.

pub mod args;
mod bench_compare;
pub mod chain;
pub mod commands;
pub mod config;
mod diagnostics;
pub mod doctor;
pub mod inspect;
mod io;
pub mod output;
#[cfg(feature = "serving")]
pub mod serve;

pub use args::{
    AutotuneArgs, BenchArgs, BenchCompareMetric, BytecodeEmitArgs, CacheArgs, CacheCommand, Cli,
    CodegenArgs, ColorChoiceArg, Commands, DiffArgs, ExportArgs, MlirPrintArgs, OptArgs,
    ReduceArgs, ResourceEmitArgs, RunArgs, SplitInputArgs, VerifyDiagnosticsArg,
};
pub use chain::{
    LoadWeightsTranslator, build_translator_chain, build_translator_chain_with_input,
    build_translator_chain_with_weights,
};
pub use commands::run;
pub use config::{
    AutotuneProjectConfig, BenchProjectConfig, ChainProjectConfig, CodegenProjectConfig,
    ConfigSource, DiffProjectConfig, ExportProjectConfig, ImportProjectConfig,
    InspectProjectConfig, LinkProjectConfig, LoadedConfig, LoadedProjectConfig,
    MAX_PROJECT_CONFIG_BYTES, OptProjectConfig, PROJECT_CONFIG_FILENAMES, ParseProjectConfig,
    ProfileProjectConfig, ProjectConfig, ReduceProjectConfig, RunProjectConfig, ServeProjectConfig,
    VizProjectConfig, discover_project_config, load_cli_config, load_explicit_config,
};
pub(crate) use diagnostics::{
    InputChunk, ObservedDiagnostic, diagnostic_from_parse_error, diagnostics_from_anyhow_error,
    diagnostics_from_shape_errors, diagnostics_from_verify_error, load_mlir_module,
    parse_mlir_bytes_with_diagnostics, parse_mlir_with_diagnostics_at_offset, source_label,
    split_input_chunks, verify_chunk_diagnostics,
};
pub use doctor::{
    CompiledFeatures, DoctorCheck, DoctorOptions, DoctorReport, DoctorStatus, DoctorSummary,
    collect_doctor_report, format_doctor_json, format_doctor_text, run_doctor,
};
pub use inspect::{
    ArchProfileInfo, ArchProfileSpec, ArtifactInspectionReport, ArtifactSha256Status,
    FunctionSummary, ModuleInspectionReport, TargetBackendInfo, TargetCatalog, TranslatorStageInfo,
    WeightTensorSummary, inspect_artifact_path, inspect_module, run_inspect, run_list_devices,
    run_list_targets, target_catalog,
};
pub(crate) use inspect::{is_external_model_path, is_safetensors_path, load_any_module};
#[cfg(test)]
pub(crate) use io::open_exclusive_temp;
pub(crate) use io::{atomic_write_bytes, read_input_bytes, write_text_output};
