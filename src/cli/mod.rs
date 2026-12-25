//! Command-line interface (`castforge`) for the CastForge AI Model IR Transformation,
//! Optimization, Visualization, and Code Generation Suite.

pub mod args;
pub mod chain;
pub mod commands;
pub mod inspect;

pub use args::{Cli, Commands};
pub use chain::{
    LoadWeightsTranslator, build_translator_chain, build_translator_chain_with_weights,
};
pub use commands::run;
pub use inspect::{
    ArchProfileInfo, ArchProfileSpec, FunctionSummary, ModuleInspectionReport, TargetBackendInfo,
    TargetCatalog, TranslatorStageInfo, WeightTensorSummary, inspect_module, run_inspect,
    run_list_targets, target_catalog,
};

use crate::ir::{Module, parse_mlir, render_parse_error_with_color, should_use_color};
use anyhow::Result;
use std::io::IsTerminal;
use std::path::PathBuf;

/// Returns the display label for a CLI input path (file path or `<stdin>`).
pub(crate) fn source_label(input: Option<&PathBuf>) -> String {
    match input {
        Some(path) if path.as_os_str() != "-" => path.display().to_string(),
        _ => "<stdin>".to_string(),
    }
}

/// Parses MLIR text for a CLI command, rendering source-snippet diagnostics with the failing
/// file path or `<stdin>` on error.
pub(crate) fn parse_mlir_with_diagnostics(src: &str, input: Option<&PathBuf>) -> Result<Module> {
    let label = source_label(input);
    let use_color = should_use_color(std::io::stderr().is_terminal());
    parse_mlir(src).map_err(|err| {
        anyhow::anyhow!(
            "{}",
            render_parse_error_with_color(&label, src, &err, use_color)
        )
    })
}
