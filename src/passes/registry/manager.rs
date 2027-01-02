//! Core [`Pass`] trait, [`PassManager`], [`PassRegistry`], [`PipelineConfig`], and [`PassResult`]
//! infrastructure (`src/ir/pass_manager.rs`).

use crate::ir::{
    Module, Payload, PrintOptions, ResourcePrintReport, Translator, TranslatorChain,
    print_mlir_with_options, print_mlir_with_report,
};
use anyhow::{Context, Result, anyhow};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

/// Declarative specification of a single `key=value` option accepted by a pass in
/// `config/passes.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassOptionSpec {
    pub name: String,
    pub default: String,
    pub desc: String,
}

fn default_pass_tier() -> String {
    "rewrite".to_string()
}

/// Declarative metadata entry for a single pass in `config/passes.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassCatalogEntry {
    pub name: String,
    pub family: String,
    #[serde(default = "default_pass_tier")]
    pub tier: String,
    pub description: String,
    #[serde(default)]
    pub child_passes: Vec<String>,
    #[serde(default)]
    pub options: Vec<PassOptionSpec>,
}

/// Top-level declarative pass catalog parsed from `config/passes.toml`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PassCatalog {
    #[serde(default)]
    pub pass: Vec<PassCatalogEntry>,
}

/// Returns the compile-time embedded [`PassCatalog`] parsed from `config/passes.toml`.
pub fn pass_catalog() -> &'static PassCatalog {
    static CATALOG: LazyLock<PassCatalog> = LazyLock::new(|| {
        toml::from_str(include_str!("../../../config/passes.toml"))
            .expect("config/passes.toml must be valid TOML matching PassCatalog")
    });
    &CATALOG
}

/// Statistics and change status returned by a single pass execution.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PassResult {
    pub pass_name: String,
    pub changed: bool,
    pub ops_removed: usize,
    pub ops_modified: usize,
    pub ops_created: usize,
}

impl PassResult {
    /// Returns an unchanged [`PassResult`] for `pass_name`.
    pub fn unchanged(pass_name: &str) -> Self {
        Self {
            pass_name: pass_name.to_string(),
            changed: false,
            ops_removed: 0,
            ops_modified: 0,
            ops_created: 0,
        }
    }

    /// Re-labels this [`PassResult`] with `pass_name` (used when a composite pass delegates to a
    /// child pass).
    pub fn with_name(mut self, pass_name: &str) -> Self {
        self.pass_name = pass_name.to_string();
        self
    }

    /// Aggregates a sequence of child [`PassResult`]s into a single composite result for
    /// `pass_name`.
    pub fn aggregate(pass_name: &str, steps: &[PassResult]) -> Self {
        Self {
            pass_name: pass_name.to_string(),
            changed: steps.iter().any(|r| r.changed),
            ops_removed: steps.iter().map(|r| r.ops_removed).sum(),
            ops_modified: steps.iter().map(|r| r.ops_modified).sum(),
            ops_created: steps.iter().map(|r| r.ops_created).sum(),
        }
    }

    /// Executes an ordered sequence of lower-level child passes on `module` and aggregates their
    /// results under `pass_name`.
    pub fn run_sequence(
        pass_name: &str,
        module: &mut Module,
        children: &mut [&mut dyn Pass],
    ) -> Result<Self> {
        let mut steps = Vec::with_capacity(children.len());
        for child in children {
            steps.push(child.run(module)?);
        }
        Ok(Self::aggregate(pass_name, &steps))
    }
}

/// Snapshot of the IR before/after a pass for step-by-step visual debugging.
#[derive(Debug, Clone)]
pub struct PassTraceStep {
    pub step_index: usize,
    pub label: String,
    pub preset_origin: Option<String>,
    pub result: Option<PassResult>,
    pub module: Arc<Module>,
}

/// Outcome of checking a module after executing a pass prefix during binary bisection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefixCheckResult {
    /// Prefix succeeded with no failure detected.
    Passed,
    /// Prefix triggered a failure with a diagnostic message.
    Failed { reason: String },
}

/// Output of executing a pass pipeline prefix: `(resulting_module, pass_results)`.
pub type PrefixRunOutput = (Module, Vec<PassResult>);

/// Summary of binary pass bisection over a [`PassManager`] pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryBisectReport {
    /// Total number of passes in the pipeline (`N`).
    pub total_passes: usize,
    /// Number of prefix evaluations executed during bisection.
    pub evaluations: usize,
    /// First failing pass as `(1-based index, pass_name, failure_reason)`, if any.
    pub first_failing_pass: Option<(usize, String, String)>,
    /// True when the baseline (`k = 0`) itself failed before any pass executed.
    pub baseline_failed: bool,
}

/// Structured telemetry record captured per pass invocation for enterprise observability.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassTelemetry {
    pub iteration: usize,
    pub pass_name: String,
    #[serde(default = "default_pass_tier")]
    pub tier: String,
    pub changed: bool,
    pub elapsed_us: u64,
    pub live_ops_before: usize,
    pub live_ops_after: usize,
    pub ops_created: usize,
    pub ops_modified: usize,
    pub ops_removed: usize,
    #[serde(default)]
    pub failed: bool,
}

/// Callback interface for observing [`PassManager`] execution without cloning the [`Module`].
///
/// Multiple instrumentations may be registered on a [`PassManager`] via
/// [`PassManager::add_instrumentation`]. `run_before_pass` callbacks execute in registration
/// order, while `run_after_pass` and `run_after_pass_failed` execute in reverse (LIFO) order so
/// inner instrumentations (such as timing) exclude outer instrumentations (such as IR printing).
pub trait PassInstrumentation: Send {
    /// Invoked at the start of each fixpoint iteration (0-indexed).
    fn run_before_iteration(&mut self, _iteration: usize) {}

    /// Invoked immediately before `pass_name` executes on `module`.
    fn run_before_pass(&mut self, _pass_name: &str, _module: &Module) {}

    /// Invoked immediately after `pass_name` succeeds (and passes verification if enabled).
    fn run_after_pass(&mut self, _pass_name: &str, _module: &Module, _result: &PassResult) {}

    /// Invoked when `pass_name` returns an error or post-pass `module.verify_strict()` fails.
    fn run_after_pass_failed(&mut self, _pass_name: &str, _module: &Module, _err: &anyhow::Error) {}
}

/// Configuration controlling which passes trigger IR dumps in [`IrPrintingInstrumentation`]
/// and [`IrTreeDumpInstrumentation`].
#[derive(Debug, Clone, Default)]
pub struct IrPrintConfig {
    /// Print IR before every executed pass.
    pub print_before_all: bool,
    /// Print IR after every executed pass.
    pub print_after_all: bool,
    /// Print IR after passes only when [`PassResult::changed`] is `true`.
    pub print_after_change: bool,
    /// Print IR after a pass fails or post-pass verification fails, even when no other print
    /// flags are enabled.
    pub print_after_failure: bool,
    /// Print IR before any pass whose name is in this list.
    pub print_before: Vec<String>,
    /// Print IR after any pass whose name is in this list.
    pub print_after: Vec<String>,
    /// Formatting options forwarded to [`print_mlir_with_options`].
    pub print_options: PrintOptions,
}

impl IrPrintConfig {
    /// Returns `true` if IR should be dumped before `pass_name` executes.
    pub fn should_print_before(&self, pass_name: &str) -> bool {
        self.print_before_all || self.print_before.iter().any(|p| p == pass_name)
    }

    /// Returns `true` if IR should be dumped after `pass_name` succeeds with `result`.
    pub fn should_print_after(&self, pass_name: &str, result: &PassResult) -> bool {
        let matches_pass = if self.print_after_all {
            true
        } else if !self.print_after.is_empty() {
            self.print_after.iter().any(|p| p == pass_name)
        } else {
            self.print_after_change
        };
        if !matches_pass {
            return false;
        }
        if self.print_after_change {
            result.changed
        } else {
            true
        }
    }

    /// Returns `true` if IR should be dumped when `pass_name` fails or fails verification.
    pub fn should_print_after_failure(&self, pass_name: &str) -> bool {
        self.print_after_failure
            || self.print_after_all
            || self.print_after.iter().any(|p| p == pass_name)
            || (self.print_after_change && self.print_after.is_empty())
            || self.should_print_before(pass_name)
    }
}

/// Built-in [`PassInstrumentation`] that streams formatted MLIR snapshots to a writer without
/// cloning the [`Module`].
pub struct IrPrintingInstrumentation<W: Write + Send> {
    writer: W,
    config: IrPrintConfig,
}

impl<W: Write + Send> IrPrintingInstrumentation<W> {
    /// Creates a new streaming IR printing instrumentation writing to `writer`.
    pub fn new(writer: W, config: IrPrintConfig) -> Self {
        Self { writer, config }
    }

    fn should_print_before(&self, pass_name: &str) -> bool {
        self.config.should_print_before(pass_name)
    }

    fn should_print_after(&self, pass_name: &str, result: &PassResult) -> bool {
        self.config.should_print_after(pass_name, result)
    }

    fn should_print_after_failure(&self, pass_name: &str) -> bool {
        self.config.should_print_after_failure(pass_name)
    }

    fn write_dump(&mut self, banner: &str, module: &Module) {
        let ir = print_mlir_with_options(module, self.config.print_options);
        let _ = writeln!(self.writer, "{banner}");
        let _ = write!(self.writer, "{ir}");
        if !ir.ends_with('\n') {
            let _ = writeln!(self.writer);
        }
        let _ = self.writer.flush();
    }
}

impl IrPrintingInstrumentation<std::io::Stderr> {
    /// Creates a streaming IR printing instrumentation that writes directly to `stderr`.
    pub fn to_stderr(config: IrPrintConfig) -> Self {
        Self::new(std::io::stderr(), config)
    }
}

impl<W: Write + Send> PassInstrumentation for IrPrintingInstrumentation<W> {
    fn run_before_pass(&mut self, pass_name: &str, module: &Module) {
        if self.should_print_before(pass_name) {
            let banner = format!("// -----// IR Dump Before {pass_name} //----- //");
            self.write_dump(&banner, module);
        }
    }

    fn run_after_pass(&mut self, pass_name: &str, module: &Module, result: &PassResult) {
        if self.should_print_after(pass_name, result) {
            let banner = format!("// -----// IR Dump After {pass_name} //----- //");
            self.write_dump(&banner, module);
        }
    }

    fn run_after_pass_failed(&mut self, pass_name: &str, module: &Module, _err: &anyhow::Error) {
        if self.should_print_after_failure(pass_name) {
            let banner = format!("// -----// IR Dump After {pass_name} Failed //----- //");
            self.write_dump(&banner, module);
        } else {
            let _ = self.writer.flush();
        }
    }
}

fn sanitize_pass_filename_component(pass_name: &str) -> String {
    let sanitized: String = pass_name
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.is_empty() {
        "pass".to_string()
    } else {
        sanitized
    }
}

/// Built-in [`PassInstrumentation`] that writes ordered, zero-padded `.mlir` snapshots into a
/// target directory without cloning the [`Module`] or flooding `stderr`.
pub struct IrTreeDumpInstrumentation {
    dir: PathBuf,
    config: IrPrintConfig,
    counter: usize,
    dir_created: bool,
}

impl IrTreeDumpInstrumentation {
    /// Creates a directory-backed IR dump instrumentation targeting `dir`.
    pub fn new(dir: impl Into<PathBuf>, config: IrPrintConfig) -> Self {
        Self {
            dir: dir.into(),
            config,
            counter: 0,
            dir_created: false,
        }
    }

    /// Returns the target directory path for IR snapshots.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn write_snapshot(&mut self, stage: &str, pass_name: &str, banner: &str, module: &Module) {
        if !self.dir_created {
            if let Err(err) = fs::create_dir_all(&self.dir) {
                eprintln!(
                    "[castforge:warn] failed to create IR dump directory {}: {err}",
                    self.dir.display()
                );
                return;
            }
            self.dir_created = true;
        }
        let sanitized = sanitize_pass_filename_component(pass_name);
        let filename = format!("{:03}_{stage}_{sanitized}.mlir", self.counter);
        let path = self.dir.join(&filename);
        let tmp_path = self
            .dir
            .join(format!(".{filename}.{}.tmp", std::process::id()));
        let ir = print_mlir_with_options(module, self.config.print_options);
        let mut content = String::with_capacity(banner.len() + ir.len() + 2);
        let _ = writeln!(content, "{banner}");
        content.push_str(&ir);
        if !content.ends_with('\n') {
            content.push('\n');
        }
        if let Err(err) = fs::write(&tmp_path, content.as_bytes()) {
            let _ = fs::remove_file(&tmp_path);
            eprintln!(
                "[castforge:warn] failed to write IR dump {}: {err}",
                path.display()
            );
            return;
        }
        if let Err(err) = fs::rename(&tmp_path, &path) {
            let _ = fs::remove_file(&tmp_path);
            eprintln!(
                "[castforge:warn] failed to commit IR dump {}: {err}",
                path.display()
            );
            return;
        }
        self.counter += 1;
    }
}

impl PassInstrumentation for IrTreeDumpInstrumentation {
    fn run_before_pass(&mut self, pass_name: &str, module: &Module) {
        if self.config.should_print_before(pass_name) {
            let banner = format!("// -----// IR Dump Before {pass_name} //----- //");
            self.write_snapshot("before", pass_name, &banner, module);
        }
    }

    fn run_after_pass(&mut self, pass_name: &str, module: &Module, result: &PassResult) {
        if self.config.should_print_after(pass_name, result) {
            let banner = format!("// -----// IR Dump After {pass_name} //----- //");
            self.write_snapshot("after", pass_name, &banner, module);
        }
    }

    fn run_after_pass_failed(&mut self, pass_name: &str, module: &Module, _err: &anyhow::Error) {
        if self.config.should_print_after_failure(pass_name) {
            let banner = format!("// -----// IR Dump After {pass_name} Failed //----- //");
            self.write_snapshot("failed", pass_name, &banner, module);
        }
    }
}

/// Snapshot granularity for [`CrashReproducerInstrumentation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrashReproducerMode {
    /// Snapshot the initial module once before the first pass runs and emit the full pipeline.
    Global,
    /// Snapshot the module before every pass and emit only the failing pass step.
    Local,
}

/// Execution and verification context recorded alongside a [`CrashReproducerArtifact`]
/// so the formatted `// Replay:` header accurately reproduces the failing invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct CrashReplayContext {
    /// Whether `PassManager::verify_after_each_pass` was enabled.
    pub verify_after_each_pass: bool,
    /// Configured `PassManager::max_iterations` (minimum 1).
    pub max_iterations: usize,
    /// Zero-based pass-manager iteration index active when the failure occurred.
    pub failing_iteration: Option<usize>,
    /// Optional `--config` path used to construct the `PassManager`.
    pub config_path: Option<PathBuf>,
    /// Optional external `-w` / `--weights` path loaded into the module.
    pub weights_path: Option<PathBuf>,
    /// Whether post-pass `--verify-shapes` was enabled.
    pub verify_shapes: bool,
    /// Whether post-pass `--verify-numerics` was enabled.
    pub verify_numerics: bool,
    /// Optional explicit `--atol` / `--tolerance` value for `--verify-numerics`.
    pub atol: Option<f32>,
    /// Optional explicit `--rtol` value for `--verify-numerics`.
    pub rtol: Option<f32>,
    /// Optional raw `--inputs` specification passed for `--verify-numerics`.
    pub raw_inputs: Option<String>,
    /// Optional `--input-file` paths passed for `--verify-numerics`.
    pub input_files: Vec<PathBuf>,
}

impl Default for CrashReplayContext {
    fn default() -> Self {
        Self {
            verify_after_each_pass: true,
            max_iterations: 1,
            failing_iteration: None,
            config_path: None,
            weights_path: None,
            verify_shapes: false,
            verify_numerics: false,
            atol: None,
            rtol: None,
            raw_inputs: None,
            input_files: Vec::new(),
        }
    }
}

/// Captured crash reproducer payload generated when a pass or post-pass verifier fails.
#[derive(Debug, Clone)]
pub struct CrashReproducerArtifact {
    pub failing_pass: String,
    pub error_summary: String,
    pub replay_pipeline: String,
    pub mode: CrashReproducerMode,
    pub replay_context: CrashReplayContext,
    pub module: Module,
}

fn sanitize_reproducer_comment(s: &str) -> String {
    s.replace("\r\n", "\n")
        .replace('\r', "\n")
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" | ")
}

fn escape_reproducer_quoted(s: &str) -> String {
    sanitize_reproducer_comment(s)
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
}

impl CrashReproducerArtifact {
    /// Formats this reproducer as a standalone, parseable `.mlir` document with a leading
    /// comment header describing the failing pass, error summary, and canonical replay command,
    /// and returns the [`ResourcePrintReport`] describing any inlined or omitted weights.
    pub fn format_mlir_with_report(
        &self,
        print_options: PrintOptions,
    ) -> (String, ResourcePrintReport) {
        let mode_label = match self.mode {
            CrashReproducerMode::Global => "global",
            CrashReproducerMode::Local => "local",
        };
        let sanitized_pass = sanitize_reproducer_comment(&self.failing_pass);
        let sanitized_err = sanitize_reproducer_comment(&self.error_summary);
        let sanitized_pipeline = sanitize_reproducer_comment(&self.replay_pipeline);
        let escaped_replay = escape_reproducer_quoted(&self.replay_pipeline);
        let (ir, report) = print_mlir_with_report(&self.module, print_options);
        let ctx = &self.replay_context;
        let max_iters = ctx.max_iterations.max(1);

        let mut replay_cmd = String::from("castforge opt <reproducer.mlir>");
        if self.mode == CrashReproducerMode::Global
            && let Some(ref cfg_path) = ctx.config_path
        {
            let escaped_cfg = escape_reproducer_quoted(&cfg_path.display().to_string());
            let _ = write!(replay_cmd, " --config \"{escaped_cfg}\"");
        } else {
            let _ = write!(replay_cmd, " -p \"{escaped_replay}\"");
        }
        if !ctx.verify_after_each_pass {
            replay_cmd.push_str(" --verify-each=false");
        }
        if !report.omitted.is_empty()
            && let Some(ref weights_path) = ctx.weights_path
        {
            let escaped_weights = escape_reproducer_quoted(&weights_path.display().to_string());
            let _ = write!(replay_cmd, " -w \"{escaped_weights}\"");
        }
        if ctx.verify_shapes {
            replay_cmd.push_str(" --verify-shapes");
        }
        if ctx.verify_numerics {
            replay_cmd.push_str(" --verify-numerics");
            if let Some(atol) = ctx.atol {
                let _ = write!(replay_cmd, " --atol {atol}");
            }
            if let Some(rtol) = ctx.rtol {
                let _ = write!(replay_cmd, " --rtol {rtol}");
            }
            if let Some(ref raw_inputs) = ctx.raw_inputs {
                let escaped_inputs = escape_reproducer_quoted(raw_inputs);
                let _ = write!(replay_cmd, " --inputs \"{escaped_inputs}\"");
            }
            for input_file in &ctx.input_files {
                let escaped_file = escape_reproducer_quoted(&input_file.display().to_string());
                let _ = write!(replay_cmd, " --input-file \"{escaped_file}\"");
            }
        }

        let mut out = String::with_capacity(ir.len() + 384);
        let _ = writeln!(out, "// -----// CastForge Crash Reproducer //----- //");
        let _ = writeln!(out, "// Mode: {mode_label}");
        let _ = writeln!(out, "// Failing pass: {sanitized_pass}");
        if let Some(iter) = ctx.failing_iteration {
            let _ = writeln!(out, "// Iteration: {iter} (max_iterations={max_iters})");
        } else if max_iters > 1 {
            let _ = writeln!(out, "// Max iterations: {max_iters}");
        }
        let _ = writeln!(out, "// Verify each pass: {}", ctx.verify_after_each_pass);
        if let Some(ref weights_path) = ctx.weights_path {
            let sanitized_weights =
                sanitize_reproducer_comment(&weights_path.display().to_string());
            if !report.omitted.is_empty() {
                let _ = writeln!(
                    out,
                    "// Weights: {sanitized_weights} (external; {} resource(s) omitted from \
                     inline IR)",
                    report.omitted.len()
                );
            } else if report.emitted_count > 0 {
                let _ = writeln!(
                    out,
                    "// Weights: {sanitized_weights} (inlined {} resource(s))",
                    report.emitted_count
                );
            } else {
                let _ = writeln!(out, "// Weights: {sanitized_weights}");
            }
        } else if !report.omitted.is_empty() {
            let _ = writeln!(
                out,
                "// Weights: {} resource(s) omitted from inline IR",
                report.omitted.len()
            );
        } else if report.emitted_count > 0 {
            let _ = writeln!(
                out,
                "// Weights: inlined {} resource(s)",
                report.emitted_count
            );
        }
        let _ = writeln!(out, "// Error: {sanitized_err}");
        let _ = writeln!(out, "// Pass pipeline: {sanitized_pipeline}");
        let _ = writeln!(out, "// Replay: {replay_cmd}");
        out.push_str(&ir);
        if !out.ends_with('\n') {
            out.push('\n');
        }
        (out, report)
    }

    /// Formats this reproducer as a standalone, parseable `.mlir` document with a leading
    /// comment header describing the failing pass, error summary, and canonical replay pipeline.
    pub fn format_mlir(&self, print_options: PrintOptions) -> String {
        self.format_mlir_with_report(print_options).0
    }
}

/// Built-in [`PassInstrumentation`] that captures a pre-pipeline (global) or pre-pass (local)
/// [`Module`] snapshot whenever a pass or post-pass `verify_strict()` check fails.
pub struct CrashReproducerInstrumentation {
    mode: CrashReproducerMode,
    pipeline_steps: Vec<PassStepConfig>,
    full_pipeline: String,
    current_iteration: usize,
    current_step_index: usize,
    replay_context: CrashReplayContext,
    snapshot: Option<Module>,
    captured: Arc<Mutex<Option<CrashReproducerArtifact>>>,
}

impl CrashReproducerInstrumentation {
    /// Creates a new crash reproducer instrumentation writing any captured
    /// [`CrashReproducerArtifact`] into `captured`.
    pub fn new(
        mode: CrashReproducerMode,
        pipeline_steps: Vec<PassStepConfig>,
        captured: Arc<Mutex<Option<CrashReproducerArtifact>>>,
    ) -> Self {
        let full_pipeline = pipeline_steps
            .iter()
            .map(format_pass_step_spec)
            .collect::<Vec<_>>()
            .join(",");
        Self {
            mode,
            pipeline_steps,
            full_pipeline,
            current_iteration: 0,
            current_step_index: 0,
            replay_context: CrashReplayContext::default(),
            snapshot: None,
            captured,
        }
    }

    /// Attaches execution and verification replay metadata to captured artifacts.
    pub fn with_replay_context(mut self, replay_context: CrashReplayContext) -> Self {
        self.replay_context = replay_context;
        self
    }

    /// Returns a cloned handle to the shared captured reproducer slot.
    pub fn captured(&self) -> Arc<Mutex<Option<CrashReproducerArtifact>>> {
        Arc::clone(&self.captured)
    }

    fn replay_pipeline_for_failure(&self, pass_name: &str) -> String {
        match self.mode {
            CrashReproducerMode::Global => {
                if self.full_pipeline.is_empty() {
                    pass_name.to_string()
                } else {
                    self.full_pipeline.clone()
                }
            }
            CrashReproducerMode::Local => self
                .pipeline_steps
                .get(self.current_step_index)
                .filter(|step| step.pass == pass_name)
                .map(format_pass_step_spec)
                .unwrap_or_else(|| pass_name.to_string()),
        }
    }
}

impl PassInstrumentation for CrashReproducerInstrumentation {
    fn run_before_iteration(&mut self, iteration: usize) {
        self.current_iteration = iteration;
        self.current_step_index = 0;
    }

    fn run_before_pass(&mut self, _pass_name: &str, module: &Module) {
        match self.mode {
            CrashReproducerMode::Global => {
                if self.snapshot.is_none() {
                    self.snapshot = Some(module.clone());
                }
            }
            CrashReproducerMode::Local => {
                self.snapshot = Some(module.clone());
            }
        }
    }

    fn run_after_pass(&mut self, _pass_name: &str, _module: &Module, _result: &PassResult) {
        self.current_step_index += 1;
    }

    fn run_after_pass_failed(&mut self, pass_name: &str, module: &Module, err: &anyhow::Error) {
        let snapshot = self.snapshot.clone().unwrap_or_else(|| module.clone());
        let mut replay_context = self.replay_context.clone();
        replay_context.failing_iteration = Some(self.current_iteration);
        let artifact = CrashReproducerArtifact {
            failing_pass: pass_name.to_string(),
            error_summary: format!("{err:#}"),
            replay_pipeline: self.replay_pipeline_for_failure(pass_name),
            mode: self.mode,
            replay_context,
            module: snapshot,
        };
        if let Ok(mut guard) = self.captured.lock() {
            *guard = Some(artifact);
        }
    }
}

/// Built-in [`PassInstrumentation`] that collects per-pass wall-clock timing and [`PassTelemetry`]
/// into a shared buffer.
pub struct PassTimingInstrumentation {
    iteration: usize,
    current_start: Option<std::time::Instant>,
    current_live_ops_before: usize,
    records: Arc<Mutex<Vec<PassTelemetry>>>,
}

impl PassTimingInstrumentation {
    /// Creates a new timing instrumentation appending [`PassTelemetry`] entries into `records`.
    pub fn new(records: Arc<Mutex<Vec<PassTelemetry>>>) -> Self {
        Self {
            iteration: 0,
            current_start: None,
            current_live_ops_before: 0,
            records,
        }
    }

    /// Returns a cloned handle to the shared [`PassTelemetry`] buffer.
    pub fn records(&self) -> Arc<Mutex<Vec<PassTelemetry>>> {
        Arc::clone(&self.records)
    }
}

impl PassInstrumentation for PassTimingInstrumentation {
    fn run_before_iteration(&mut self, iteration: usize) {
        self.iteration = iteration;
    }

    fn run_before_pass(&mut self, _pass_name: &str, module: &Module) {
        self.current_live_ops_before = module.live_ops().len();
        self.current_start = Some(std::time::Instant::now());
    }

    fn run_after_pass(&mut self, _pass_name: &str, module: &Module, result: &PassResult) {
        let elapsed_us = self
            .current_start
            .take()
            .map_or(0, |t| t.elapsed().as_micros() as u64);
        let live_ops_after = module.live_ops().len();
        if let Ok(mut guard) = self.records.lock() {
            guard.push(PassTelemetry {
                iteration: self.iteration,
                pass_name: result.pass_name.clone(),
                tier: pass_tier(&result.pass_name).to_string(),
                changed: result.changed,
                elapsed_us,
                live_ops_before: self.current_live_ops_before,
                live_ops_after,
                ops_created: result.ops_created,
                ops_modified: result.ops_modified,
                ops_removed: result.ops_removed,
                failed: false,
            });
        }
    }

    fn run_after_pass_failed(&mut self, pass_name: &str, module: &Module, _err: &anyhow::Error) {
        let elapsed_us = self
            .current_start
            .take()
            .map_or(0, |t| t.elapsed().as_micros() as u64);
        let live_ops_after = module.live_ops().len();
        if let Ok(mut guard) = self.records.lock() {
            guard.push(PassTelemetry {
                iteration: self.iteration,
                pass_name: pass_name.to_string(),
                tier: pass_tier(pass_name).to_string(),
                changed: false,
                elapsed_us,
                live_ops_before: self.current_live_ops_before,
                live_ops_after,
                ops_created: 0,
                ops_modified: 0,
                ops_removed: 0,
                failed: true,
            });
        }
    }
}

/// Formats a slice of [`PassTelemetry`] records into a human-readable ASCII timing table.
pub fn format_pass_timing_table(telemetry: &[PassTelemetry]) -> String {
    let total_us: u64 = telemetry.iter().map(|t| t.elapsed_us).sum();
    let total_ms = total_us as f64 / 1_000.0;

    let mut out = String::new();
    let _ = writeln!(
        out,
        "===-------------------------------------------------------------------------==="
    );
    let _ = writeln!(
        out,
        "                       CastForge Pass Execution Timing"
    );
    let _ = writeln!(
        out,
        "===-------------------------------------------------------------------------==="
    );
    let _ = writeln!(
        out,
        "  {:<24} {:>12} {:>8} {:>16}  {:<7}",
        "Pass", "Wall Time", "Pct", "Ops (bef->aft)", "Changed"
    );
    let _ = writeln!(
        out,
        "  {:-<24} {:-<12} {:-<8} {:-<16}  {:-<7}",
        "", "", "", "", ""
    );

    for rec in telemetry {
        let ms = rec.elapsed_us as f64 / 1_000.0;
        let pct = if total_us > 0 {
            (rec.elapsed_us as f64 / total_us as f64) * 100.0
        } else {
            0.0
        };
        let ops_col = format!("{} -> {}", rec.live_ops_before, rec.live_ops_after);
        let status_col = if rec.failed {
            "FAILED"
        } else if rec.changed {
            "true"
        } else {
            "false"
        };
        let _ = writeln!(
            out,
            "  {:<24} {:>9.3} ms {:>7.1}% {:>16}  {:<7}",
            rec.pass_name, ms, pct, ops_col, status_col
        );
    }

    let _ = writeln!(
        out,
        "  {:-<24} {:-<12} {:-<8} {:-<16}  {:-<7}",
        "", "", "", "", ""
    );
    let total_pct = if total_us > 0 { 100.0 } else { 0.0 };
    let _ = writeln!(
        out,
        "  {:<24} {:>9.3} ms {:>7.1}%",
        "Total", total_ms, total_pct
    );
    out
}

/// Resolves the execution tier of `pass_name` from `config/passes.toml`, defaulting to `"rewrite"`.
pub fn pass_tier(pass_name: &str) -> &'static str {
    pass_catalog()
        .pass
        .iter()
        .find(|e| e.name == pass_name)
        .map(|e| e.tier.as_str())
        .unwrap_or("rewrite")
}

/// Resolves the effective tier of a pass invocation, accounting for composite and preset passes
/// that dispatch to `hint` or `simulation` child passes depending on their options.
pub fn effective_tier_for_pass_spec(pass_name: &str, opts: &PassOptions) -> &'static str {
    match pass_name {
        "optimize-serving" | "schedule-loops" => "hint",
        "quantize" => {
            let scheme = opts.get("scheme").map(|s| s.trim().to_ascii_lowercase());
            let bits = opts.get("bits").and_then(|s| s.trim().parse::<u8>().ok());
            if matches!(
                scheme.as_deref(),
                Some("fp8" | "nvfp4" | "fp4" | "mxfp4" | "awq" | "gptq" | "smoothquant" | "fake")
            ) || opts.contains_key("salient_ratio")
                || opts.contains_key("format")
                || opts.contains_key("mxfp8")
                || bits == Some(4)
            {
                "simulation"
            } else {
                pass_tier(pass_name)
            }
        }
        "fuse-attention" => {
            let kind = opts
                .get("kind")
                .or_else(|| opts.get("mode"))
                .map(|s| s.trim().to_ascii_lowercase());
            if matches!(
                kind.as_deref(),
                Some("paged" | "mla" | "flash_decoding" | "tree")
            ) || opts.contains_key("kv_lora_rank")
                || opts.contains_key("latent_rank")
                || opts.contains_key("split_kv")
                || opts.contains_key("draft_tokens")
            {
                "hint"
            } else {
                pass_tier(pass_name)
            }
        }
        "shard-distributed" => {
            let mode = opts.get("mode").map(|s| s.trim().to_ascii_lowercase());
            if matches!(mode.as_deref(), Some("pp" | "fsdp" | "ring_cp" | "ep")) {
                "hint"
            } else {
                pass_tier(pass_name)
            }
        }
        "prune-weights" => {
            let mode = opts.get("mode").map(|s| s.trim().to_ascii_lowercase());
            if mode.as_deref() == Some("activation_sparse") {
                "hint"
            } else {
                pass_tier(pass_name)
            }
        }
        "specialize-shapes" => {
            if opts.contains_key("token_prune_ratio") {
                "hint"
            } else {
                pass_tier(pass_name)
            }
        }
        _ => pass_tier(pass_name),
    }
}

/// Key-value options passed to a Pass via CLI (`pass(k=v)`) or config file (`TOML`/`JSON`).
pub type PassOptions = IndexMap<String, String>;

/// Core trait implemented by all IR transformation, optimization, verification, and surgery passes.
///
/// Passes form a two-tier hierarchy:
/// - **Leaf passes** perform a single optimization (or tightly related single-traversal family).
/// - **Composite passes** (`is_composite() == true`) orchestrate a sequence of lower-level passes
///   listed in [`Pass::child_passes`].
pub trait Pass: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn run(&mut self, module: &mut Module) -> Result<PassResult>;

    /// Names of lower-level passes orchestrated by this pass (`&[]` for leaf passes).
    fn child_passes(&self) -> &'static [&'static str] {
        &[]
    }

    /// Returns `true` if this pass is a higher-level composite pass containing child passes.
    fn is_composite(&self) -> bool {
        !self.child_passes().is_empty()
    }

    /// Expands a composite preset pass into its ordered sequence of concrete child passes for
    /// step-by-step trace execution. Returns `None` for leaf passes.
    fn expand_for_trace(&self) -> Option<Vec<Box<dyn Pass>>> {
        None
    }

    /// Supplies CLI-level calibration dataset paths to calibration-aware passes when no
    /// pass-local `calibration_data` option was configured.
    fn set_calibration_data(&mut self, _paths: &[PathBuf]) {}

    /// Configures quiet mode so passes suppress non-fatal diagnostic warnings to stderr.
    fn set_quiet(&mut self, _quiet: bool) {}
}

impl Translator for Box<dyn Pass> {
    fn name(&self) -> &str {
        (**self).name()
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "ir"
    }

    fn translate(&mut self, input: Payload) -> Result<Payload> {
        let mut module = input.into_ir()?;
        (**self).run(&mut module)?;
        Ok(Payload::from_ir(module))
    }
}

/// Adapter wrapping any concrete [`Pass`] as a [`Translator`].
pub struct PassTranslator<P: Pass>(pub P);

impl<P: Pass> Translator for PassTranslator<P> {
    fn name(&self) -> &str {
        self.0.name()
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "ir"
    }

    fn translate(&mut self, input: Payload) -> Result<Payload> {
        let mut module = input.into_ir()?;
        self.0.run(&mut module)?;
        Ok(Payload::from_ir(module))
    }
}

/// Declarative configuration file format (`pipeline.toml` or `.json`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineConfig {
    #[serde(default)]
    pub settings: PipelineSettings,
    #[serde(default)]
    pub pipeline: Vec<PassStepConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineSettings {
    #[serde(default = "default_true")]
    pub verify_after_each_pass: bool,
    #[serde(default = "default_one")]
    pub max_iterations: usize,
}

fn default_true() -> bool {
    true
}
fn default_one() -> usize {
    1
}

impl Default for PipelineSettings {
    fn default() -> Self {
        Self {
            verify_after_each_pass: true,
            max_iterations: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassStepConfig {
    pub pass: String,
    #[serde(default)]
    pub options: IndexMap<String, String>,
}

#[derive(Copy, Clone)]
struct ExecutionOptions {
    run_hooks: bool,
    collect_timing: bool,
    expand_presets: bool,
}

#[derive(Copy, Clone, Default)]
struct PassTimingSample {
    elapsed_us: u64,
    live_ops_before: usize,
}

/// Formats a single [`PassStepConfig`] into a canonical replayable pass specification string
/// (for example, `quantize(bits=8)` or `dce`).
pub fn format_pass_step_spec(step: &PassStepConfig) -> String {
    if step.options.is_empty() {
        return step.pass.clone();
    }
    let formatted_opts: Vec<String> = step
        .options
        .iter()
        .map(|(k, v)| {
            let needs_quote = v.is_empty()
                || v.chars()
                    .any(|c| c.is_whitespace() || matches!(c, ',' | '(' | ')' | '|' | '"' | '\''));
            if needs_quote {
                if v.contains('"') && !v.contains('\'') {
                    format!("{k}='{v}'")
                } else {
                    let escaped = v
                        .replace('\\', "\\\\")
                        .replace('"', "\\\"")
                        .replace('\r', "\\r")
                        .replace('\n', "\\n");
                    format!("{k}=\"{escaped}\"")
                }
            } else {
                format!("{k}={v}")
            }
        })
        .collect();
    format!("{}({})", step.pass, formatted_opts.join(","))
}

fn format_child_pass_tree(
    out: &mut String,
    registry: &PassRegistry,
    children: &[&str],
    depth: usize,
    ancestors: &mut HashSet<String>,
) {
    let indent = "   ".repeat(depth);
    for &child in children {
        let _ = writeln!(out, "// {indent}-> {child}");
        if ancestors.insert(child.to_string()) {
            if let Some(entry) = registry.catalog_entry(child)
                && !entry.child_passes.is_empty()
            {
                let nested: Vec<&str> = entry.child_passes.iter().map(String::as_str).collect();
                format_child_pass_tree(out, registry, &nested, depth + 1, ancestors);
            }
            ancestors.remove(child);
        }
    }
}

/// Orchestrates static, CLI-driven, or config-file-driven pass execution.
pub struct PassManager {
    passes: Vec<Box<dyn Pass>>,
    step_configs: Vec<PassStepConfig>,
    instrumentations: Vec<Box<dyn PassInstrumentation>>,
    pub verify_after_each_pass: bool,
    pub max_iterations: usize,
}

impl Default for PassManager {
    fn default() -> Self {
        Self::new()
    }
}

impl PassManager {
    pub fn new() -> Self {
        Self {
            passes: Vec::new(),
            step_configs: Vec::new(),
            instrumentations: Vec::new(),
            verify_after_each_pass: true,
            max_iterations: 1,
        }
    }

    /// Add a pass statically in Rust code.
    pub fn add_pass<P: Pass + 'static>(mut self, pass: P) -> Self {
        let name = pass.name().to_string();
        self.passes.push(Box::new(pass));
        self.step_configs.push(PassStepConfig {
            pass: name,
            options: IndexMap::new(),
        });
        self
    }

    /// Add a boxed pass dynamically.
    pub fn push_boxed(&mut self, pass: Box<dyn Pass>) {
        let name = pass.name().to_string();
        self.passes.push(pass);
        self.step_configs.push(PassStepConfig {
            pass: name,
            options: IndexMap::new(),
        });
    }

    fn push_boxed_with_config(&mut self, pass: Box<dyn Pass>, step: PassStepConfig) {
        self.passes.push(pass);
        self.step_configs.push(step);
    }

    /// Registers a [`PassInstrumentation`] hook on this [`PassManager`].
    ///
    /// Multiple instrumentations can be registered. `run_before_pass` hooks run in registration
    /// order; `run_after_pass` and `run_after_pass_failed` hooks run in reverse registration order.
    pub fn add_instrumentation<I: PassInstrumentation + 'static>(&mut self, inst: I) -> &mut Self {
        self.instrumentations.push(Box::new(inst));
        self
    }

    /// Returns the number of passes configured in this [`PassManager`].
    pub fn len(&self) -> usize {
        self.passes.len()
    }

    /// Returns `true` if this [`PassManager`] contains no passes.
    pub fn is_empty(&self) -> bool {
        self.passes.is_empty()
    }

    /// Returns the registered names of all passes scheduled in this [`PassManager`].
    pub fn pass_names(&self) -> Vec<&'static str> {
        self.passes.iter().map(|p| Pass::name(p.as_ref())).collect()
    }

    /// Returns the recorded canonical [`PassStepConfig`] entries for all scheduled passes.
    pub fn step_configs(&self) -> &[PassStepConfig] {
        &self.step_configs
    }

    /// Formats the scheduled passes and their configured options into a canonical, replayable
    /// pipeline string suitable for `castforge opt -p`.
    pub fn canonical_pipeline_spec(&self) -> String {
        self.step_configs
            .iter()
            .map(format_pass_step_spec)
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Formats the canonical pass pipeline along with configured options and recursively expanded
    /// composite child passes for `--dump-pass-pipeline`.
    pub fn format_pass_pipeline(&self, registry: &PassRegistry) -> String {
        let mut out = String::new();
        let canonical = self.canonical_pipeline_spec();
        let _ = writeln!(out, "// Pass pipeline: {canonical}");
        for (idx, (pass, step)) in self.passes.iter().zip(&self.step_configs).enumerate() {
            let step_spec = format_pass_step_spec(step);
            let _ = writeln!(out, "//   {}. {step_spec}", idx + 1);
            let direct_children = pass.child_passes();
            if !direct_children.is_empty() {
                let mut ancestors = HashSet::new();
                ancestors.insert(pass.name().to_string());
                format_child_pass_tree(&mut out, registry, direct_children, 2, &mut ancestors);
            } else if let Some(entry) = registry.catalog_entry(pass.name())
                && !entry.child_passes.is_empty()
            {
                let mut ancestors = HashSet::new();
                ancestors.insert(pass.name().to_string());
                let child_refs: Vec<&str> = entry.child_passes.iter().map(String::as_str).collect();
                format_child_pass_tree(&mut out, registry, &child_refs, 2, &mut ancestors);
            }
        }
        out
    }

    /// Returns `(pass_name, child_passes)` pairs for all passes scheduled in this [`PassManager`].
    pub fn scheduled_pass_children(&self) -> Vec<(&'static str, &'static [&'static str])> {
        self.passes
            .iter()
            .map(|p| (Pass::name(p.as_ref()), p.child_passes()))
            .collect()
    }

    /// Propagates CLI-provided calibration dataset paths to all calibration-aware passes.
    pub fn set_calibration_data(&mut self, paths: &[PathBuf]) {
        if paths.is_empty() {
            return;
        }
        for pass in &mut self.passes {
            pass.set_calibration_data(paths);
        }
    }

    /// Propagates quiet mode to all scheduled passes to suppress non-fatal warnings.
    pub fn set_quiet(&mut self, quiet: bool) {
        for pass in &mut self.passes {
            pass.set_quiet(quiet);
        }
    }

    /// Converts this [`PassManager`] into a [`TranslatorChain`] of `ir -> ir` stages.
    pub fn into_translator_chain(self) -> TranslatorChain {
        let mut chain = TranslatorChain::new();
        for pass in self.passes {
            chain.push(Box::new(pass));
        }
        chain
    }

    /// Build a `PassManager` from a CLI pipeline specification string, e.g.:
    /// `"fold-views,cse,dce,fuse-elementwise"`
    pub fn from_pipeline_str(registry: &PassRegistry, spec: &str) -> Result<Self> {
        let mut pm = Self::new();
        for item in split_pipeline_spec(spec) {
            let item = item.trim();
            if item.is_empty() {
                continue;
            }
            let (name, opts) = parse_pass_spec_item(item)?;
            let pass = registry.create_pass(&name, &opts)?;
            pm.push_boxed_with_config(
                pass,
                PassStepConfig {
                    pass: name,
                    options: opts,
                },
            );
        }
        pm.set_quiet(crate::diagnostics::is_quiet());
        Ok(pm)
    }

    /// Build a `PassManager` from a `PipelineConfig` (loaded from TOML or JSON).
    pub fn from_config(registry: &PassRegistry, config: &PipelineConfig) -> Result<Self> {
        let mut pm = Self::new();
        pm.verify_after_each_pass = config.settings.verify_after_each_pass;
        pm.max_iterations = config.settings.max_iterations.max(1);
        for step in &config.pipeline {
            let pass = registry.create_pass(&step.pass, &step.options)?;
            pm.push_boxed_with_config(pass, step.clone());
        }
        pm.set_quiet(crate::diagnostics::is_quiet());
        Ok(pm)
    }

    /// Parse a TOML configuration string into a `PassManager`.
    pub fn from_toml_str(registry: &PassRegistry, toml_str: &str) -> Result<Self> {
        let cfg: PipelineConfig = toml::from_str(toml_str)?;
        Self::from_config(registry, &cfg)
    }

    fn execute_single_pass(
        instrumentations: &mut [Box<dyn PassInstrumentation>],
        verify_after_each_pass: bool,
        pass: &mut dyn Pass,
        module: &mut Module,
        options: ExecutionOptions,
    ) -> Result<(PassResult, Option<PassTimingSample>)> {
        let pass_name = pass.name().to_string();
        if options.run_hooks {
            for inst in instrumentations.iter_mut() {
                inst.run_before_pass(&pass_name, module);
            }
        }
        let start = options
            .collect_timing
            .then(|| (module.live_ops().len(), std::time::Instant::now()));
        let res = match pass
            .run(module)
            .with_context(|| format!("Pass `{pass_name}` failed"))
        {
            Ok(res) => res,
            Err(err) => {
                if options.run_hooks {
                    for inst in instrumentations.iter_mut().rev() {
                        inst.run_after_pass_failed(&pass_name, module, &err);
                    }
                }
                return Err(err);
            }
        };
        let timing = start.map(|(live_ops_before, t0)| PassTimingSample {
            elapsed_us: t0.elapsed().as_micros() as u64,
            live_ops_before,
        });
        if verify_after_each_pass
            && let Err(err) = module
                .verify_strict()
                .with_context(|| format!("IR verification failed after pass `{pass_name}`"))
        {
            if options.run_hooks {
                for inst in instrumentations.iter_mut().rev() {
                    inst.run_after_pass_failed(&pass_name, module, &err);
                }
            }
            return Err(err);
        }
        if options.run_hooks {
            for inst in instrumentations.iter_mut().rev() {
                inst.run_after_pass(&pass_name, module, &res);
            }
        }
        Ok((res, timing))
    }

    fn flatten_expanded_children(children: Vec<Box<dyn Pass>>, out: &mut Vec<Box<dyn Pass>>) {
        for child in children {
            if let Some(nested) = child.expand_for_trace() {
                Self::flatten_expanded_children(nested, out);
            } else {
                out.push(child);
            }
        }
    }

    fn execute_passes<F>(
        &mut self,
        module: &mut Module,
        limit: usize,
        options: ExecutionOptions,
        mut on_pass: F,
    ) -> Result<()>
    where
        F: FnMut(usize, PassResult, &Module, Option<PassTimingSample>, Option<&str>),
    {
        let limit = limit.min(self.passes.len());
        for iter in 0..self.max_iterations.max(1) {
            if options.run_hooks {
                for inst in &mut self.instrumentations {
                    inst.run_before_iteration(iter);
                }
            }
            let mut any_changed = false;
            for pass in &mut self.passes[..limit] {
                if options.expand_presets
                    && let Some(children) = pass.expand_for_trace()
                {
                    let preset_name = pass.name();
                    let mut flattened = Vec::new();
                    Self::flatten_expanded_children(children, &mut flattened);
                    for mut leaf in flattened {
                        let (res, timing) = Self::execute_single_pass(
                            &mut self.instrumentations,
                            self.verify_after_each_pass,
                            leaf.as_mut(),
                            module,
                            options,
                        )?;
                        any_changed |= res.changed;
                        on_pass(iter, res, module, timing, Some(preset_name));
                    }
                    continue;
                }
                let (res, timing) = Self::execute_single_pass(
                    &mut self.instrumentations,
                    self.verify_after_each_pass,
                    pass.as_mut(),
                    module,
                    options,
                )?;
                any_changed |= res.changed;
                on_pass(iter, res, module, timing, None);
            }
            if !any_changed {
                break;
            }
        }
        Ok(())
    }

    /// Execute the configured pipeline on `module` and return execution logs per pass.
    pub fn run(&mut self, module: &mut Module) -> Result<Vec<PassResult>> {
        let mut history = Vec::new();
        let limit = self.passes.len();
        self.execute_passes(
            module,
            limit,
            ExecutionOptions {
                run_hooks: true,
                collect_timing: false,
                expand_presets: false,
            },
            |_iter, res, _module, _timing, _preset| history.push(res),
        )?;
        Ok(history)
    }

    fn run_prefix_internal(
        &mut self,
        module: &Module,
        count: usize,
        run_hooks: bool,
    ) -> Result<(Module, Vec<PassResult>)> {
        let mut cloned = module.clone();
        let limit = count.min(self.passes.len());
        let mut history = Vec::with_capacity(limit);
        if limit == 0 {
            return Ok((cloned, history));
        }
        self.execute_passes(
            &mut cloned,
            limit,
            ExecutionOptions {
                run_hooks,
                collect_timing: false,
                expand_presets: false,
            },
            |_iter, res, _module, _timing, _preset| history.push(res),
        )?;
        Ok((cloned, history))
    }

    /// Execute only the first `count` passes on a single cloned [`Module`] without retaining
    /// intermediate `O(N)` snapshots.
    pub fn run_prefix(
        &mut self,
        module: &Module,
        count: usize,
    ) -> Result<(Module, Vec<PassResult>)> {
        self.run_prefix_internal(module, count, true)
    }

    /// Binary-searches pass prefix lengths `1..=N` using [`PassManager::run_prefix`] to locate
    /// the first failing pass in at most `ceil(log2(N)) + 2` evaluations.
    ///
    /// Pass execution errors and strict IR verifier errors (when `verify_after_each_pass` is
    /// enabled) are treated as failures automatically; `check_module` is invoked on each
    /// succeeding prefix module to check numeric drift, shape rules, or external predicates.
    ///
    /// Intermediate binary-search probes run without triggering registered instrumentations; once
    /// the decisive prefix is determined (`k = N` on pass, or `k = lo` on failure), registered
    /// instrumentations are invoked once on that prefix.
    pub fn bisect_prefix<F>(
        &mut self,
        module: &Module,
        mut check_module: F,
    ) -> Result<(Option<PrefixRunOutput>, BinaryBisectReport)>
    where
        F: FnMut(usize, &Module) -> Result<PrefixCheckResult>,
    {
        let n = self.passes.len();
        if n == 0 {
            return Ok((
                Some((module.clone(), Vec::new())),
                BinaryBisectReport {
                    total_passes: 0,
                    evaluations: 0,
                    first_failing_pass: None,
                    baseline_failed: false,
                },
            ));
        }

        let mut evaluations = 0usize;
        let mut fail_reasons = std::collections::HashMap::<usize, String>::new();

        // 1. Evaluate the full pipeline (k = N) quietly first.
        evaluations += 1;
        let full_eval = match self.run_prefix_internal(module, n, false) {
            Ok((cand, results)) => match check_module(n, &cand)? {
                PrefixCheckResult::Passed => Ok((cand, results)),
                PrefixCheckResult::Failed { reason } => Err(reason),
            },
            Err(err) => Err(format!("{err:#}")),
        };

        match full_eval {
            Ok((final_mod, results)) => {
                let output = if self.instrumentations.is_empty() {
                    (final_mod, results)
                } else {
                    self.run_prefix_internal(module, n, true)?
                };
                return Ok((
                    Some(output),
                    BinaryBisectReport {
                        total_passes: n,
                        evaluations,
                        first_failing_pass: None,
                        baseline_failed: false,
                    },
                ));
            }
            Err(reason) => {
                fail_reasons.insert(n, reason);
            }
        }

        // 2. Binary search over 1..=N quietly for the smallest failing prefix.
        let mut lo = 1usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            evaluations += 1;
            let check = match self.run_prefix_internal(module, mid, false) {
                Ok((cand, _)) => check_module(mid, &cand)?,
                Err(err) => PrefixCheckResult::Failed {
                    reason: format!("{err:#}"),
                },
            };
            match check {
                PrefixCheckResult::Passed => {
                    lo = mid + 1;
                }
                PrefixCheckResult::Failed { reason } => {
                    fail_reasons.insert(mid, reason);
                    hi = mid;
                }
            }
        }

        // 3. When pass #1 appears to fail, confirm baseline (k = 0) itself passes.
        if lo == 1 {
            evaluations += 1;
            if let PrefixCheckResult::Failed { reason: _ } = check_module(0, module)? {
                return Ok((
                    None,
                    BinaryBisectReport {
                        total_passes: n,
                        evaluations,
                        first_failing_pass: None,
                        baseline_failed: true,
                    },
                ));
            }
        }

        // 4. Replay the isolated failing prefix once with registered instrumentations enabled.
        if !self.instrumentations.is_empty() {
            let _ = self.run_prefix_internal(module, lo, true);
        }

        let pass_name = self.passes[lo - 1].name().to_string();
        let reason = fail_reasons
            .remove(&lo)
            .unwrap_or_else(|| "prefix check failed".to_string());
        Ok((
            None,
            BinaryBisectReport {
                total_passes: n,
                evaluations,
                first_failing_pass: Some((lo, pass_name, reason)),
                baseline_failed: false,
            },
        ))
    }

    /// Execute the pipeline and capture a full step-by-step IR trace
    /// for interactive visualization and pass diffing.
    pub fn run_with_trace(&mut self, module: &mut Module) -> Result<Vec<PassTraceStep>> {
        let mut last_snapshot = Arc::new(module.clone());
        let mut steps = Vec::new();
        steps.push(PassTraceStep {
            step_index: 0,
            label: "Initial IR".to_string(),
            preset_origin: None,
            result: None,
            module: Arc::clone(&last_snapshot),
        });

        let mut step_idx = 1usize;
        let limit = self.passes.len();
        self.execute_passes(
            module,
            limit,
            ExecutionOptions {
                run_hooks: true,
                collect_timing: false,
                expand_presets: true,
            },
            |_iter, res, module, _timing, preset| {
                let snapshot = if res.changed {
                    let next = Arc::new(module.clone());
                    last_snapshot = Arc::clone(&next);
                    next
                } else {
                    Arc::clone(&last_snapshot)
                };
                steps.push(PassTraceStep {
                    step_index: step_idx,
                    label: res.pass_name.clone(),
                    preset_origin: preset.map(str::to_string),
                    result: Some(res),
                    module: snapshot,
                });
                step_idx += 1;
            },
        )?;
        Ok(steps)
    }

    /// Execute the pipeline and capture structured [`PassTelemetry`] metrics (wall-clock timing,
    /// op counts before/after, and mutation counters) per pass invocation.
    pub fn run_with_telemetry(&mut self, module: &mut Module) -> Result<Vec<PassTelemetry>> {
        let mut telemetry = Vec::new();
        let limit = self.passes.len();
        self.execute_passes(
            module,
            limit,
            ExecutionOptions {
                run_hooks: true,
                collect_timing: true,
                expand_presets: false,
            },
            |iter, res, module, timing, _preset| {
                let timing = timing.unwrap_or_default();
                let live_ops_after = module.live_ops().len();
                let tier = pass_tier(&res.pass_name).to_string();
                telemetry.push(PassTelemetry {
                    iteration: iter,
                    pass_name: res.pass_name,
                    tier,
                    changed: res.changed,
                    elapsed_us: timing.elapsed_us,
                    live_ops_before: timing.live_ops_before,
                    live_ops_after,
                    ops_created: res.ops_created,
                    ops_modified: res.ops_modified,
                    ops_removed: res.ops_removed,
                    failed: false,
                });
            },
        )?;
        Ok(telemetry)
    }

    /// Serialize a slice of [`PassTelemetry`] records into pretty-printed JSON.
    pub fn telemetry_to_json(telemetry: &[PassTelemetry]) -> Result<String> {
        Ok(serde_json::to_string_pretty(telemetry)?)
    }
}

/// Splits a pipeline or translator-chain specification string on top-level `,` or `|` separators.
pub fn split_pipeline_spec(spec: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    for (i, c) in spec.char_indices() {
        match (quote, c) {
            (None, '"' | '\'') => quote = Some(c),
            (Some(q), ch) if q == ch => quote = None,
            (None, '(' | '{') => depth += 1,
            (None, ')' | '}') => depth = depth.saturating_sub(1),
            (None, ',' | '|') if depth == 0 => {
                out.push(&spec[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(&spec[start..]);
    out
}

/// Parses a single `name(k1=v1,k2=v2)` or `name{k1=v1,k2=v2}` stage specification into
/// `(name, options)`.
pub fn parse_pass_spec_item(item: &str) -> Result<(String, PassOptions)> {
    let mut opts = PassOptions::new();
    let item = item.trim();
    let delim = match (item.find('('), item.find('{')) {
        (Some(p), Some(b)) => {
            if p < b {
                Some((p, '(', ')'))
            } else {
                Some((b, '{', '}'))
            }
        }
        (Some(p), None) => Some((p, '(', ')')),
        (None, Some(b)) => Some((b, '{', '}')),
        (None, None) => None,
    };
    if let Some((open, open_ch, close_ch)) = delim {
        let close = item
            .rfind(close_ch)
            .ok_or_else(|| anyhow!("Unclosed `{open_ch}` in pass specification `{item}`"))?;
        if !item[close + 1..].trim().is_empty() {
            return Err(anyhow!(
                "Unexpected trailing characters after `{close_ch}` in pass specification `{item}`"
            ));
        }
        let name = item[..open].trim().to_string();
        let inner = &item[open + 1..close];
        let mut parts = Vec::new();
        let mut start = 0usize;
        let mut quote: Option<char> = None;
        for (idx, ch) in inner.char_indices() {
            match (quote, ch) {
                (None, '"' | '\'') => quote = Some(ch),
                (Some(q), c) if q == c => quote = None,
                (None, ',') => {
                    parts.push(&inner[start..idx]);
                    start = idx + 1;
                }
                _ => {}
            }
        }
        parts.push(&inner[start..]);
        for kv in parts {
            let kv = kv.trim();
            if kv.is_empty() {
                continue;
            }
            let (k, v) = kv
                .split_once('=')
                .ok_or_else(|| anyhow!("Expected `key=value` option in `{item}`"))?;
            let clean_val = v.trim().trim_matches('"').trim_matches('\'').to_string();
            opts.insert(k.trim().to_string(), clean_val);
        }
        Ok((name, opts))
    } else {
        Ok((item.to_string(), opts))
    }
}

/// Factory closure producing a boxed [`Pass`] from key-value [`PassOptions`].
pub type PassFactory = Box<dyn Fn(&PassOptions) -> Result<Box<dyn Pass>> + Send + Sync>;

/// Metadata and constructor for a registered [`Pass`].
pub struct PassDescriptor {
    pub name: &'static str,
    pub description: &'static str,
    pub factory: PassFactory,
}

/// Registry holding all available passes for dynamic lookup by CLI, command name, or config file.
pub struct PassRegistry {
    passes: IndexMap<&'static str, PassDescriptor>,
}

impl PassRegistry {
    /// Creates an empty [`PassRegistry`].
    pub fn new() -> Self {
        Self {
            passes: IndexMap::new(),
        }
    }

    /// Registers a pass factory under `name`. If `name` is present in `config/passes.toml`, its
    /// authoritative catalog description is used automatically.
    pub fn register<F>(&mut self, name: &'static str, description: &'static str, factory: F)
    where
        F: Fn(&PassOptions) -> Result<Box<dyn Pass>> + Send + Sync + 'static,
    {
        debug_assert!(
            !self.passes.contains_key(name),
            "Duplicate pass registration for `{name}`"
        );
        let resolved_desc = pass_catalog()
            .pass
            .iter()
            .find(|e| e.name == name)
            .map(|e| e.description.as_str())
            .unwrap_or(description);
        self.passes.insert(
            name,
            PassDescriptor {
                name,
                description: resolved_desc,
                factory: Box::new(factory),
            },
        );
    }

    /// Returns `true` if a pass named `name` is registered.
    pub fn contains(&self, name: &str) -> bool {
        self.has_pass(name)
    }

    /// Returns the registered description for `name`, if present.
    pub fn description(&self, name: &str) -> Option<&'static str> {
        self.passes.get(name).map(|d| d.description)
    }

    /// Looks up the declarative [`PassCatalogEntry`] for `name` from `config/passes.toml`.
    pub fn catalog_entry(&self, name: &str) -> Option<&'static PassCatalogEntry> {
        pass_catalog().pass.iter().find(|e| e.name == name)
    }

    /// Instantiates a registered pass by `name` with `opts`.
    pub fn create_pass(&self, name: &str, opts: &PassOptions) -> Result<Box<dyn Pass>> {
        let desc = self.passes.get(name).ok_or_else(|| {
            let suggestions = crate::suggest::closest_matches(name, self.passes.keys().copied(), 3);
            let hint = crate::suggest::format_did_you_mean(&suggestions);
            anyhow!(
                "Unknown pass `{name}`.{hint} Run `castforge list-passes` to see available passes."
            )
        })?;
        if !opts.is_empty()
            && let Some(cat) = self.catalog_entry(name)
        {
            if cat.options.is_empty() {
                let bad: Vec<&str> = opts.keys().map(String::as_str).collect();
                return Err(anyhow!(
                    "Pass `{name}` does not accept options (got `{}`)",
                    bad.join(", ")
                ));
            }
            let accepts_dim_bindings = matches!(name, "specialize-shapes" | "O3");
            for k in opts.keys() {
                let in_catalog = cat.options.iter().any(|o| o.name == *k);
                let is_dim_binding =
                    accepts_dim_bindings && k.strip_prefix("dim.").is_some_and(|d| !d.is_empty());
                if !in_catalog && !is_known_pass_option_alias(name, k) && !is_dim_binding {
                    let valid: Vec<&str> = cat.options.iter().map(|o| o.name.as_str()).collect();
                    let hint = if accepts_dim_bindings {
                        " or dim.<name>=<int>"
                    } else {
                        ""
                    };
                    return Err(anyhow!(
                        "Pass `{name}`: unrecognized option `{k}` \
                         (documented options: {}{hint})",
                        valid.join(", ")
                    ));
                }
            }
        }
        (desc.factory)(opts)
    }

    /// Returns `true` if a pass named `name` is registered in this registry.
    pub fn has_pass(&self, name: &str) -> bool {
        self.passes.contains_key(name)
    }

    /// Iterates over `(name, description)` pairs of all registered passes.
    pub fn list(&self) -> impl Iterator<Item = (&'static str, &'static str)> + '_ {
        self.passes.values().map(|d| (d.name, d.description))
    }
}

fn is_known_pass_option_alias(pass_name: &str, key: &str) -> bool {
    match pass_name {
        "cse" => key == "hoist",
        "fold-views" => key == "target",
        "simplify-algebraic" => matches!(key, "constants" | "mode"),
        "quantize" => matches!(
            key,
            "awq_salient"
                | "dtype"
                | "group"
                | "min_elements"
                | "mode"
                | "mxfp8"
                | "num_samples"
                | "samples"
                | "size"
        ),
        "fold-weights" => matches!(key, "inline" | "kind"),
        "prune-weights" => key == "kind",
        "fuse-elementwise" => matches!(key, "capacity_factor" | "kind"),
        "fuse-norm" | "fuse-softmax" => matches!(key, "chunk" | "mode"),
        "fuse-attention" => matches!(
            key,
            "block_size"
                | "chunk_size"
                | "depth"
                | "draft_tokens"
                | "format"
                | "kv_dtype"
                | "latent_rank"
                | "logit_softcap"
                | "max_blocks"
                | "mode"
                | "qk_norm"
                | "rank"
                | "rope_factor"
                | "rope_scaling"
                | "seq_len"
                | "share_every"
                | "sink_tokens"
                | "softcap"
                | "splits"
                | "ssm_chunk_size"
                | "state_dim"
                | "tokens"
                | "tree_depth"
                | "window_size"
        ),
        "canonicalize" | "topological-sort" => key == "schedule",
        "resize-batch" => key == "size",
        "prune-tokens" => key == "token_prune_ratio",
        "quantize-groupwise" => key == "group",
        "quantize-fp8" => key == "dtype",
        "quantize-fp4" | "lower-mixed-precision" => key == "format",
        "calibrate-quantize" | "smooth-quantize" => key == "num_samples",
        "rotate-hadamard" => key == "size",
        "fuse-activations" => key == "mode",
        "fuse-linear-cross-entropy" => key == "chunk",
        "fuse-mla" => matches!(key, "kv_lora_rank" | "rank"),
        "inject-kv-cache" => key == "seq_len",
        "lower-paged-attention" => matches!(key, "block_size" | "format"),
        "lower-flash-decoding" => key == "splits",
        "lower-tree-attention" => matches!(key, "depth" | "tokens"),
        "shard-spmd" | "shard-fsdp" | "shard-experts" => key == "num_devices",
        "shard-ring-attention" => key == "devices",
        "schedule-streams" => key == "num_streams",
        "pad-for-tiling" => key == "multiple",
        "tile-loops" => matches!(key, "l2_size" | "tile_size"),
        "unroll-loops" => key == "unroll",
        "lower-tensor-cores" => matches!(key, "mma_tile" | "tensor_cores" | "tile"),
        "tap-intermediates" => matches!(key, "tap" | "targets"),
        "compose-functions" => key == "name",
        "unroll-calls" => key == "count",
        "verify-equiv" => key == "tolerance",
        "bisect-passes" => key == "bisect",
        "sanitize-numerics" => matches!(key, "all" | "stride"),
        "specialize-shapes" => matches!(key, "?" | "prune_ratio" | "size"),
        "O3" => key == "?",
        "offload-activations" => key == "min_distance",
        "shard-distributed" => matches!(
            key,
            "coalesce"
                | "learning_rate"
                | "microbatches"
                | "num_devices"
                | "num_streams"
                | "schedule"
                | "streams"
        ),
        "autodiff" => matches!(key, "learning_rate" | "opt" | "wd"),
        "schedule-loops" => matches!(
            key,
            "align"
                | "arch"
                | "double_buffer"
                | "l2_tile"
                | "limit"
                | "lower_conv"
                | "max_n"
                | "mma_tile"
                | "multiple"
                | "tile"
                | "tile_size"
                | "tmem_columns"
                | "warp_specialized"
        ),
        "split-large-gemm" => key == "limit",
        "normalize-ir" => matches!(
            key,
            "args"
                | "count"
                | "dedup"
                | "entry"
                | "first"
                | "freeze"
                | "inline"
                | "inputs"
                | "keep_op"
                | "max_ops"
                | "min_elements"
                | "name"
                | "outline"
                | "output"
                | "parameterize"
                | "prefix"
                | "rename_op"
                | "repeat"
                | "second"
                | "set_attr"
                | "stop_at"
                | "tap"
                | "target"
                | "targets"
                | "unfreeze"
                | "value"
                | "values"
        ),
        "outline-subgraphs" => matches!(
            key,
            "count"
                | "first"
                | "inputs"
                | "keep_op"
                | "max_ops"
                | "name"
                | "output"
                | "second"
                | "target"
        ),
        "extract-subgraph" => matches!(key, "inputs" | "keep_op" | "max_ops" | "output"),
        "verify-ir" => matches!(
            key,
            "bisect"
                | "clamp_max"
                | "eps"
                | "filter"
                | "limit"
                | "ops"
                | "profile"
                | "ridge"
                | "stats"
                | "tolerance"
        ),
        "instrument-profiling" => key == "ops",
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_mlir;

    struct CustomTestPass;

    impl Pass for CustomTestPass {
        fn name(&self) -> &'static str {
            "custom-uncataloged-pass"
        }

        fn description(&self) -> &'static str {
            "Test pass not present in config/passes.toml"
        }

        fn run(&mut self, _module: &mut Module) -> Result<PassResult> {
            Ok(PassResult::unchanged(self.name()))
        }
    }

    #[test]
    fn test_run_with_telemetry_populates_pass_tiers() {
        let src = r#"
module @tier_tel {
  func.func @main(%x: tensor<2x2xf32>, %w: tensor<2x2xf32>) -> tensor<2x2xf32> {
    %y = stablehlo.dot %x, %w : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
    func.return %y : tensor<2x2xf32>
  }
}
"#;
        let mut module = parse_mlir(src).expect("parse mlir");
        let reg = PassRegistry::with_builtin_passes();
        let mut pm = PassManager::from_pipeline_str(&reg, "dce,lower-tensor-cores,quantize-fp8,O1")
            .expect("build pass manager");
        pm.push_boxed(Box::new(CustomTestPass));

        let telemetry = pm
            .run_with_telemetry(&mut module)
            .expect("run_with_telemetry");
        assert_eq!(telemetry.len(), 5);
        assert_eq!(telemetry[0].pass_name, "dce");
        assert_eq!(telemetry[0].tier, "rewrite");
        assert_eq!(telemetry[1].pass_name, "lower-tensor-cores");
        assert_eq!(telemetry[1].tier, "hint");
        assert_eq!(telemetry[2].pass_name, "quantize-fp8");
        assert_eq!(telemetry[2].tier, "simulation");
        assert_eq!(telemetry[3].pass_name, "O1");
        assert_eq!(telemetry[3].tier, "preset");
        assert_eq!(telemetry[4].pass_name, "custom-uncataloged-pass");
        assert_eq!(telemetry[4].tier, "rewrite");

        let json = PassManager::telemetry_to_json(&telemetry).expect("serialize telemetry");
        let parsed: Vec<serde_json::Value> =
            serde_json::from_str(&json).expect("parse telemetry json");
        let tiers: Vec<&str> = parsed
            .iter()
            .filter_map(|v| v.get("tier").and_then(|t| t.as_str()))
            .collect();
        assert_eq!(
            tiers,
            vec!["rewrite", "hint", "simulation", "preset", "rewrite"]
        );
    }

    struct FailingTestPass;

    impl Pass for FailingTestPass {
        fn name(&self) -> &'static str {
            "failing-test-pass"
        }

        fn description(&self) -> &'static str {
            "Synthetic pass that always returns an error"
        }

        fn run(&mut self, _module: &mut Module) -> Result<PassResult> {
            Err(anyhow!("synthetic pass error"))
        }
    }

    struct RecordingInst {
        tag: &'static str,
        events: Arc<Mutex<Vec<String>>>,
    }

    impl PassInstrumentation for RecordingInst {
        fn run_before_iteration(&mut self, iteration: usize) {
            if let Ok(mut guard) = self.events.lock() {
                guard.push(format!("{}:iter:{iteration}", self.tag));
            }
        }

        fn run_before_pass(&mut self, pass_name: &str, _module: &Module) {
            if let Ok(mut guard) = self.events.lock() {
                guard.push(format!("{}:before:{pass_name}", self.tag));
            }
        }

        fn run_after_pass(&mut self, pass_name: &str, _module: &Module, result: &PassResult) {
            if let Ok(mut guard) = self.events.lock() {
                guard.push(format!("{}:after:{pass_name}:{}", self.tag, result.changed));
            }
        }

        fn run_after_pass_failed(
            &mut self,
            pass_name: &str,
            _module: &Module,
            err: &anyhow::Error,
        ) {
            if let Ok(mut guard) = self.events.lock() {
                guard.push(format!("{}:failed:{pass_name}:{err}", self.tag));
            }
        }
    }

    struct DelayAfterPassInst {
        delay: std::time::Duration,
    }

    impl PassInstrumentation for DelayAfterPassInst {
        fn run_after_pass(&mut self, _pass_name: &str, _module: &Module, _result: &PassResult) {
            std::thread::sleep(self.delay);
        }
    }

    #[test]
    fn test_run_prefix_internal_quiet_and_public_runs_hooks() {
        let valid_src = r#"
module @prefix_hooks {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    func.return %x : tensor<2xf32>
  }
}
"#;
        let module = parse_mlir(valid_src).expect("parse valid mlir");
        let events = Arc::new(Mutex::new(Vec::new()));
        let mut pm = PassManager::new()
            .add_pass(CustomTestPass)
            .add_pass(FailingTestPass);
        pm.add_instrumentation(RecordingInst {
            tag: "inst",
            events: Arc::clone(&events),
        });

        let (_m0, h0) = pm.run_prefix_internal(&module, 0, false).expect("quiet(0)");
        assert!(h0.is_empty());
        let (_m1, h1) = pm.run_prefix_internal(&module, 1, false).expect("quiet(1)");
        assert_eq!(h1.len(), 1);
        assert_eq!(h1[0].pass_name, "custom-uncataloged-pass");
        assert!(pm.run_prefix_internal(&module, 2, false).is_err());

        let bad_src = r#"
module @prefix_bad {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    %y = func.call @missing(%x) : (tensor<2xf32>) -> tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
}
"#;
        let bad_mod = parse_mlir(bad_src).expect("parse bad mlir");
        assert!(pm.run_prefix_internal(&bad_mod, 1, false).is_err());
        assert!(
            events.lock().expect("lock events").is_empty(),
            "quiet prefix probes must not dispatch instrumentation hooks"
        );

        let (_m1_pub, h1_pub) = pm.run_prefix(&module, 1).expect("run_prefix(1)");
        assert_eq!(h1_pub.len(), 1);
        let recorded = events.lock().expect("lock events").clone();
        assert_eq!(
            recorded,
            vec![
                "inst:iter:0",
                "inst:before:custom-uncataloged-pass",
                "inst:after:custom-uncataloged-pass:false",
            ]
        );
    }

    #[test]
    fn test_run_with_telemetry_elapsed_us_excludes_verification_and_after_hooks() {
        let mut src = String::from(
            "module @tel_window {\n  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
        );
        let mut prev = "%x".to_string();
        for i in 0..256 {
            let next = format!("%v{i}");
            let _ = writeln!(src, "    {next} = stablehlo.add {prev}, %x : tensor<2xf32>");
            prev = next;
        }
        let _ = writeln!(src, "    func.return {prev} : tensor<2xf32>\n  }}\n}}");

        let mut module = parse_mlir(&src).expect("parse mlir");
        let timing_records = Arc::new(Mutex::new(Vec::new()));
        let mut pm = PassManager::new().add_pass(CustomTestPass);
        pm.add_instrumentation(PassTimingInstrumentation::new(Arc::clone(&timing_records)))
            .add_instrumentation(DelayAfterPassInst {
                delay: std::time::Duration::from_millis(15),
            });

        let telemetry = pm
            .run_with_telemetry(&mut module)
            .expect("run_with_telemetry");
        assert_eq!(telemetry.len(), 1);
        let inst_records = timing_records.lock().expect("lock timing records");
        assert_eq!(inst_records.len(), 1);
        assert!(
            telemetry[0].elapsed_us < 10_000,
            "telemetry elapsed_us should exclude verification/after-pass hooks, got {}us",
            telemetry[0].elapsed_us
        );
        assert!(
            inst_records[0].elapsed_us >= 15_000,
            "PassTimingInstrumentation should measure across verification/after-pass hooks, \
             got {}us",
            inst_records[0].elapsed_us
        );
        assert!(telemetry[0].elapsed_us < inst_records[0].elapsed_us);
    }

    #[test]
    fn test_print_after_failure_quiet_on_pass_and_prints_once_on_failure() {
        let ok_src = r#"
module @quiet_ok {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    func.return %x : tensor<2xf32>
  }
}
"#;
        let mut ok_mod = parse_mlir(ok_src).expect("parse ok mlir");
        let ok_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        struct SharedVecWriter(Arc<Mutex<Vec<u8>>>);
        impl Write for SharedVecWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if let Ok(mut guard) = self.0.lock() {
                    guard.extend_from_slice(buf);
                }
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let mut ok_pm = PassManager::new().add_pass(CustomTestPass);
        ok_pm.add_instrumentation(IrPrintingInstrumentation::new(
            SharedVecWriter(Arc::clone(&ok_buf)),
            IrPrintConfig {
                print_after_failure: true,
                ..IrPrintConfig::default()
            },
        ));
        ok_pm.run(&mut ok_mod).expect("passing pipeline");
        assert!(
            ok_buf.lock().expect("lock ok buf").is_empty(),
            "print_after_failure must stay silent on passing runs"
        );

        let mut fail_mod = parse_mlir(ok_src).expect("parse fail mlir");
        let fail_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let mut fail_pm = PassManager::new()
            .add_pass(CustomTestPass)
            .add_pass(FailingTestPass);
        fail_pm.add_instrumentation(IrPrintingInstrumentation::new(
            SharedVecWriter(Arc::clone(&fail_buf)),
            IrPrintConfig {
                print_after_failure: true,
                ..IrPrintConfig::default()
            },
        ));
        assert!(fail_pm.run(&mut fail_mod).is_err());
        let dumped =
            String::from_utf8(fail_buf.lock().expect("lock fail buf").clone()).expect("utf8 dump");
        assert_eq!(
            dumped
                .matches("// -----// IR Dump After failing-test-pass Failed //----- //")
                .count(),
            1
        );
        assert!(dumped.contains("module @quiet_ok"));
    }

    #[test]
    fn test_ir_tree_dump_instrumentation_writes_ordered_sanitized_files() {
        let src = r#"
module @tree_unit {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    func.return %x : tensor<2xf32>
  }
}
"#;
        let mut module = parse_mlir(src).expect("parse mlir");
        let dir = std::env::temp_dir().join(format!(
            "castforge_tree_unit_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let mut pm = PassManager::new()
            .add_pass(CustomTestPass)
            .add_pass(FailingTestPass);
        pm.add_instrumentation(IrTreeDumpInstrumentation::new(
            &dir,
            IrPrintConfig {
                print_before_all: true,
                print_after_all: true,
                ..IrPrintConfig::default()
            },
        ));
        assert!(pm.run(&mut module).is_err());

        let mut files: Vec<String> = fs::read_dir(&dir)
            .expect("read dump dir")
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        files.sort();
        assert_eq!(
            files,
            vec![
                "000_before_custom-uncataloged-pass.mlir",
                "001_after_custom-uncataloged-pass.mlir",
                "002_before_failing-test-pass.mlir",
                "003_failed_failing-test-pass.mlir",
            ]
        );
        for fname in &files {
            let text = fs::read_to_string(dir.join(fname)).expect("read dumped mlir");
            parse_mlir(&text).expect("dumped mlir must be parseable");
        }
        assert_eq!(sanitize_pass_filename_component("a/b:c d"), "a_b_c_d");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_crash_reproducer_instrumentation_global_and_local_modes() {
        let src = r#"
module @repro_unit {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    %dead = stablehlo.add %x, %x : tensor<2xf32>
    func.return %x : tensor<2xf32>
  }
}
"#;
        let reg = PassRegistry::with_builtin_passes();
        let dce_step = PassStepConfig {
            pass: "dce".to_string(),
            options: IndexMap::new(),
        };
        let fail_step = PassStepConfig {
            pass: "failing-test-pass".to_string(),
            options: IndexMap::new(),
        };

        // Global mode keeps initial module (including %dead) and full pipeline.
        let mut global_mod = parse_mlir(src).expect("parse mlir");
        let global_slot = Arc::new(Mutex::new(None));
        let mut global_pm = PassManager::from_pipeline_str(&reg, "dce").expect("build dce");
        global_pm.push_boxed_with_config(Box::new(FailingTestPass), fail_step.clone());
        global_pm.add_instrumentation(CrashReproducerInstrumentation::new(
            CrashReproducerMode::Global,
            vec![dce_step.clone(), fail_step.clone()],
            Arc::clone(&global_slot),
        ));
        assert!(global_pm.run(&mut global_mod).is_err());
        let global_art = global_slot
            .lock()
            .expect("lock global slot")
            .clone()
            .expect("global artifact captured");
        assert_eq!(global_art.failing_pass, "failing-test-pass");
        assert_eq!(global_art.replay_pipeline, "dce,failing-test-pass");
        let global_text = global_art.format_mlir(PrintOptions::default());
        assert!(global_text.contains("// Mode: global"));
        assert!(global_text.contains("// Pass pipeline: dce,failing-test-pass"));
        assert!(global_text.contains("stablehlo.add"));
        parse_mlir(&global_text).expect("global reproducer must be parseable");

        // Local mode captures post-dce module (no %dead) and single-pass pipeline.
        let mut local_mod = parse_mlir(src).expect("parse mlir");
        let local_slot = Arc::new(Mutex::new(None));
        let mut local_pm = PassManager::from_pipeline_str(&reg, "dce").expect("build dce");
        local_pm.push_boxed_with_config(Box::new(FailingTestPass), fail_step.clone());
        local_pm.add_instrumentation(CrashReproducerInstrumentation::new(
            CrashReproducerMode::Local,
            vec![dce_step, fail_step],
            Arc::clone(&local_slot),
        ));
        assert!(local_pm.run(&mut local_mod).is_err());
        let local_art = local_slot
            .lock()
            .expect("lock local slot")
            .clone()
            .expect("local artifact captured");
        assert_eq!(local_art.failing_pass, "failing-test-pass");
        assert_eq!(local_art.replay_pipeline, "failing-test-pass");
        let local_text = local_art.format_mlir(PrintOptions::default());
        assert!(local_text.contains("// Mode: local"));
        assert!(local_text.contains("// Pass pipeline: failing-test-pass"));
        assert!(!local_text.contains("stablehlo.add"));
        parse_mlir(&local_text).expect("local reproducer must be parseable");
    }

    #[test]
    fn test_canonical_pipeline_spec_and_format_pass_pipeline() {
        let reg = PassRegistry::with_builtin_passes();
        let pm = PassManager::from_pipeline_str(&reg, "O1 | quantize(bits=8) | dce")
            .expect("build pass manager");
        assert_eq!(pm.canonical_pipeline_spec(), "O1,quantize(bits=8),dce");
        let dump = pm.format_pass_pipeline(&reg);
        assert!(dump.contains("// Pass pipeline: O1,quantize(bits=8),dce"));
        assert!(dump.contains("//   1. O1"));
        assert!(dump.contains("-> inline-calls"));
        assert!(dump.contains("-> canonicalize"));
        assert!(dump.contains("-> fold-constants"));
        assert!(dump.contains("//   2. quantize(bits=8)"));
        assert!(dump.contains("//   3. dce"));

        let toml_cfg = r#"
[settings]
verify_after_each_pass = true

[[pipeline]]
pass = "quantize"
[pipeline.options]
bits = "8"

[[pipeline]]
pass = "dce"
"#;
        let cfg_pm = PassManager::from_toml_str(&reg, toml_cfg).expect("from_toml_str");
        assert_eq!(cfg_pm.canonical_pipeline_spec(), "quantize(bits=8),dce");
    }

    #[test]
    fn test_crash_reproducer_sanitizes_newlines_and_quotes() {
        let mut opts = IndexMap::new();
        opts.insert("note".to_string(), "a\"b'c\nd\re".to_string());
        let step = PassStepConfig {
            pass: "custom-pass".to_string(),
            options: opts,
        };
        let spec = format_pass_step_spec(&step);
        assert_eq!(spec, r#"custom-pass(note="a\"b'c\nd\re")"#);

        let module = Module::new(Some("repro_san".to_string()));
        let artifact = CrashReproducerArtifact {
            failing_pass: "bad\npass\rname".to_string(),
            error_summary: "line1\nline2".to_string(),
            replay_pipeline: "p(k=\"v\")\ninjected_op".to_string(),
            mode: CrashReproducerMode::Local,
            replay_context: CrashReplayContext::default(),
            module,
        };
        let mlir = artifact.format_mlir(PrintOptions::default());
        for line in mlir.lines().take(6) {
            assert!(
                line.starts_with("// "),
                "header line must stay commented: {line}"
            );
        }
        assert!(mlir.contains("// Failing pass: bad | pass | name"));
        assert!(mlir.contains(
            r#"// Replay: castforge opt <reproducer.mlir> -p "p(k=\"v\") | injected_op""#
        ));
    }

    #[test]
    fn test_crash_reproducer_replay_context_iterations_weights_and_post_pass_flags() {
        struct FailOnSecondIterPass {
            runs: usize,
        }

        impl Pass for FailOnSecondIterPass {
            fn name(&self) -> &'static str {
                "fail-second-iter"
            }

            fn description(&self) -> &'static str {
                "fails on iteration 1"
            }

            fn run(&mut self, _module: &mut Module) -> Result<PassResult> {
                self.runs += 1;
                if self.runs == 1 {
                    let mut res = PassResult::unchanged(self.name());
                    res.changed = true;
                    Ok(res)
                } else {
                    Err(anyhow!("boom on iteration 1"))
                }
            }
        }

        let src = r#"
module @iter_repro {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %w = stablehlo.constant dense_resource<w0> : tensor<4xf32>
    %y = stablehlo.add %x, %w : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
        let mut module = parse_mlir(src).expect("parse mlir");
        module.tensor_store.insert(crate::ir::TensorEntry::from_f32(
            "w0",
            crate::ir::TensorType::new(vec![crate::ir::Dim::Static(4)], crate::ir::DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        ));

        let step = PassStepConfig {
            pass: "fail-second-iter".to_string(),
            options: IndexMap::new(),
        };
        let slot = Arc::new(Mutex::new(None));
        let mut pm = PassManager::new();
        pm.verify_after_each_pass = false;
        pm.max_iterations = 3;
        pm.push_boxed_with_config(Box::new(FailOnSecondIterPass { runs: 0 }), step.clone());

        let replay_ctx = CrashReplayContext {
            verify_after_each_pass: pm.verify_after_each_pass,
            max_iterations: pm.max_iterations,
            failing_iteration: None,
            config_path: Some(PathBuf::from("cfg/custom.toml")),
            weights_path: Some(PathBuf::from("weights/model.safetensors")),
            verify_shapes: true,
            verify_numerics: true,
            atol: Some(1e-5),
            rtol: Some(1e-3),
            raw_inputs: Some("1,2,3,4".to_string()),
            input_files: vec![PathBuf::from("inputs/x.npy")],
        };
        pm.add_instrumentation(
            CrashReproducerInstrumentation::new(
                CrashReproducerMode::Global,
                vec![step],
                Arc::clone(&slot),
            )
            .with_replay_context(replay_ctx),
        );

        assert!(pm.run(&mut module).is_err());
        let artifact = slot
            .lock()
            .expect("lock slot")
            .clone()
            .expect("artifact captured");
        assert_eq!(artifact.replay_context.failing_iteration, Some(1));

        // With generous inline budget, weights are inlined and `-w` is omitted from Replay.
        let (inlined_mlir, inlined_report) = artifact.format_mlir_with_report(PrintOptions {
            emit_resources: crate::ir::ResourceEmitPolicy::Auto,
            max_inline_resource_bytes: 1024,
            ..PrintOptions::default()
        });
        assert!(inlined_report.omitted.is_empty());
        assert_eq!(inlined_report.emitted_count, 1);
        assert!(inlined_mlir.contains("// Iteration: 1 (max_iterations=3)"));
        assert!(inlined_mlir.contains("// Verify each pass: false"));
        assert!(
            inlined_mlir.contains("// Weights: weights/model.safetensors (inlined 1 resource(s))")
        );
        assert!(inlined_mlir.contains("--config \"cfg/custom.toml\""));
        assert!(inlined_mlir.contains("--verify-each=false"));
        assert!(!inlined_mlir.contains("-w \"weights/model.safetensors\""));
        assert!(inlined_mlir.contains("--verify-shapes"));
        assert!(inlined_mlir.contains("--verify-numerics"));
        assert!(inlined_mlir.contains("--atol 0.00001"));
        assert!(inlined_mlir.contains("--rtol 0.001"));
        assert!(inlined_mlir.contains("--inputs \"1,2,3,4\""));
        assert!(inlined_mlir.contains("--input-file \"inputs/x.npy\""));
        assert!(inlined_mlir.contains("dialect_resources"));
        parse_mlir(&inlined_mlir).expect("inlined reproducer must parse");

        // With 0-byte inline budget, weight is omitted and `-w` is included in Replay.
        let (omitted_mlir, omitted_report) = artifact.format_mlir_with_report(PrintOptions {
            emit_resources: crate::ir::ResourceEmitPolicy::Auto,
            max_inline_resource_bytes: 0,
            ..PrintOptions::default()
        });
        assert_eq!(omitted_report.omitted.len(), 1);
        assert!(omitted_mlir.contains(
            "// Weights: weights/model.safetensors (external; 1 resource(s) omitted from inline IR)"
        ));
        assert!(omitted_mlir.contains("-w \"weights/model.safetensors\""));
        parse_mlir(&omitted_mlir).expect("omitted-resource reproducer must parse");
    }

    #[test]
    fn test_pass_manager_inherits_global_quiet_and_allows_override() {
        use crate::diagnostics::Verbosity;
        use crate::diagnostics::test_support::ScopedVerbosityGuard;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct QuietProbePass {
            observed: Arc<AtomicBool>,
        }

        impl Pass for QuietProbePass {
            fn name(&self) -> &'static str {
                "quiet-probe"
            }

            fn description(&self) -> &'static str {
                "Records set_quiet calls for testing"
            }

            fn set_quiet(&mut self, quiet: bool) {
                self.observed.store(quiet, Ordering::SeqCst);
            }

            fn run(&mut self, _module: &mut Module) -> Result<PassResult> {
                Ok(PassResult::unchanged(self.name()))
            }
        }

        let observed = Arc::new(AtomicBool::new(false));
        let mut registry = PassRegistry::new();
        let probe_flag = Arc::clone(&observed);
        registry.register(
            "quiet-probe",
            "Records set_quiet calls for testing",
            move |_opts| {
                Ok(Box::new(QuietProbePass {
                    observed: Arc::clone(&probe_flag),
                }))
            },
        );

        let cfg = PipelineConfig {
            settings: PipelineSettings::default(),
            pipeline: vec![PassStepConfig {
                pass: "quiet-probe".to_string(),
                options: IndexMap::new(),
            }],
        };

        let _guard = ScopedVerbosityGuard::set(Verbosity::Normal);

        // Under Normal verbosity, constructed pipelines default to quiet = false.
        let mut pm =
            PassManager::from_pipeline_str(&registry, "quiet-probe").expect("from_pipeline_str");
        assert!(!observed.load(Ordering::SeqCst));
        pm.set_quiet(true);
        assert!(observed.load(Ordering::SeqCst));

        observed.store(true, Ordering::SeqCst);
        let _pm_cfg = PassManager::from_config(&registry, &cfg).expect("from_config");
        assert!(!observed.load(Ordering::SeqCst));

        // Under Quiet verbosity, constructed pipelines default to quiet = true,
        // and explicit set_quiet(false) still overrides the process default.
        crate::diagnostics::set_verbosity(Verbosity::Quiet);

        observed.store(false, Ordering::SeqCst);
        let mut pm_quiet = PassManager::from_pipeline_str(&registry, "quiet-probe")
            .expect("from_pipeline_str quiet");
        assert!(observed.load(Ordering::SeqCst));
        pm_quiet.set_quiet(false);
        assert!(!observed.load(Ordering::SeqCst));

        observed.store(false, Ordering::SeqCst);
        let mut pm_cfg_quiet =
            PassManager::from_config(&registry, &cfg).expect("from_config quiet");
        assert!(observed.load(Ordering::SeqCst));
        pm_cfg_quiet.set_quiet(false);
        assert!(!observed.load(Ordering::SeqCst));
    }
}
