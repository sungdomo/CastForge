//! Clap command-line argument definitions (`Cli` and `Commands`) for `castforge`.

use crate::codegen::{validate_thread_count, validate_workgroup_size};
use crate::ir::{
    DEFAULT_MAX_INLINE_RESOURCE_BYTES, DEFAULT_ONNX_EXTERNAL_DATA_THRESHOLD, MAX_BYTECODE_VERSION,
    MIN_BYTECODE_VERSION, OnnxExternalDataMode, ResourceEmitPolicy, VizDirection,
    parse_safetensors_shard_size,
};
use clap::{ArgAction, ArgGroup, Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

fn parse_bytecode_version_arg(raw: &str) -> Result<u64, String> {
    let parsed: u64 = raw.parse().map_err(|_| {
        format!(
            "Invalid bytecode version `{raw}`: expected an integer in \
             {MIN_BYTECODE_VERSION}..={MAX_BYTECODE_VERSION}"
        )
    })?;
    if !(MIN_BYTECODE_VERSION..=MAX_BYTECODE_VERSION).contains(&parsed) {
        return Err(format!(
            "Unsupported bytecode version `{parsed}`: expected \
             {MIN_BYTECODE_VERSION}..={MAX_BYTECODE_VERSION}"
        ));
    }
    Ok(parsed)
}

fn parse_non_empty_split_marker(raw: &str) -> Result<String, String> {
    if raw.is_empty() {
        Err("marker must not be empty".to_string())
    } else {
        Ok(raw.to_string())
    }
}

fn parse_workgroup_size_arg(raw: &str) -> Result<u32, String> {
    let parsed: u32 = raw
        .parse()
        .map_err(|_| format!("Invalid workgroup size `{raw}`: expected an integer in 1..=1024"))?;
    validate_workgroup_size(parsed).map_err(|e| e.to_string())
}

fn parse_threads_arg(raw: &str) -> Result<usize, String> {
    let parsed: usize = raw
        .parse()
        .map_err(|_| format!("Invalid thread count `{raw}`: expected an integer >= 1"))?;
    validate_thread_count(parsed).map_err(|e| e.to_string())
}

/// Default maximum HTTP request body size (`16 MiB`) for `castforge serve --max-body-bytes`.
const DEFAULT_SERVE_MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Default HTTP/1.1 keep-alive idle timeout in seconds for `castforge serve`.
const DEFAULT_SERVE_KEEP_ALIVE_TIMEOUT_SECS: u64 = 5;

/// Default maximum requests served per keep-alive connection for `castforge serve`.
const DEFAULT_SERVE_MAX_KEEP_ALIVE_REQUESTS: usize = 1000;

/// Default model repository polling interval in seconds for `castforge serve`.
#[cfg_attr(not(feature = "serving"), expect(dead_code))]
pub(crate) const DEFAULT_SERVE_REPOSITORY_POLL_SECS: u64 = 15;

#[cfg(feature = "serving")]
const _: () = {
    assert!(DEFAULT_SERVE_MAX_BODY_BYTES == castforge_serving::DEFAULT_MAX_BODY_BYTES);
    assert!(
        DEFAULT_SERVE_KEEP_ALIVE_TIMEOUT_SECS
            == castforge_serving::DEFAULT_KEEP_ALIVE_TIMEOUT.as_secs()
    );
    assert!(
        DEFAULT_SERVE_MAX_KEEP_ALIVE_REQUESTS == castforge_serving::DEFAULT_MAX_KEEP_ALIVE_REQUESTS
    );
};

pub(crate) fn parse_cors_allow_origin_arg(raw: &str) -> Result<String, String> {
    if raw.bytes().any(|b| b.is_ascii_control()) {
        return Err("CORS origin must not contain ASCII control characters".to_string());
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("CORS origin must not be empty or whitespace-only".to_string());
    }
    Ok(trimmed.to_string())
}

fn parse_positive_usize_arg(raw: &str) -> Result<usize, String> {
    let parsed: usize = raw
        .parse()
        .map_err(|_| format!("Invalid integer `{raw}`: expected an integer >= 1"))?;
    if parsed == 0 {
        return Err("value must be >= 1".to_string());
    }
    Ok(parsed)
}

fn parse_positive_u64_arg(raw: &str) -> Result<u64, String> {
    let parsed: u64 = raw
        .parse()
        .map_err(|_| format!("Invalid integer `{raw}`: expected an integer >= 1"))?;
    if parsed == 0 {
        return Err("value must be >= 1".to_string());
    }
    Ok(parsed)
}

/// CLI policy for emitting trailing MLIR 17+ `dialect_resources` blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EmitResourcesArg {
    /// Emit eligible in-memory resources up to `--max-inline-resource-bytes` (skipped when
    /// `--save-weights` is set).
    Auto,
    /// Emit all eligible in-memory resources regardless of `--max-inline-resource-bytes`.
    Always,
    /// Never emit `dialect_resources` blocks.
    Never,
}

impl From<EmitResourcesArg> for ResourceEmitPolicy {
    fn from(arg: EmitResourcesArg) -> Self {
        match arg {
            EmitResourcesArg::Auto => Self::Auto,
            EmitResourcesArg::Always => Self::Always,
            EmitResourcesArg::Never => Self::Never,
        }
    }
}

/// CLI policy for writing ONNX initializer tensors into an external-data sidecar file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OnnxExternalDataArg {
    /// Automatically spill tensors above `--external-data-threshold` when serialized protobuf
    /// would exceed 1.8 GiB.
    Auto,
    /// Always spill tensors above `--external-data-threshold` to a sibling external-data file.
    Always,
    /// Never write an external-data sidecar file; keep all tensors inline.
    Never,
}

impl From<OnnxExternalDataArg> for OnnxExternalDataMode {
    fn from(arg: OnnxExternalDataArg) -> Self {
        match arg {
            OnnxExternalDataArg::Auto => Self::Auto,
            OnnxExternalDataArg::Always => Self::Always,
            OnnxExternalDataArg::Never => Self::Never,
        }
    }
}

/// Shared CLI options for emitting binary MLIR bytecode (`.mlirbc`).
#[derive(Debug, Clone, Args)]
pub struct BytecodeEmitArgs {
    /// Emit binary MLIR bytecode (`.mlirbc`) instead of textual MLIR
    #[arg(long = "emit-bytecode")]
    pub emit_bytecode: bool,

    /// Target MLIR bytecode format version (0..=6, default: 6; requires --emit-bytecode)
    #[arg(
        long = "bytecode-version",
        requires = "emit_bytecode",
        value_parser = parse_bytecode_version_arg
    )]
    pub bytecode_version: Option<u64>,
}

/// Shared CLI options for emitting trailing MLIR 17+ `dialect_resources` blocks.
#[derive(Debug, Clone, Args)]
pub struct ResourceEmitArgs {
    /// Policy for emitting `dialect_resources` in emitted MLIR: auto, always, or never
    #[arg(
        long = "emit-resources",
        value_enum,
        default_value_t = EmitResourcesArg::Auto
    )]
    pub emit_resources: EmitResourcesArg,

    /// Maximum cumulative raw bytes emitted inline in `dialect_resources` under `auto` mode
    #[arg(
        long = "max-inline-resource-bytes",
        default_value_t = DEFAULT_MAX_INLINE_RESOURCE_BYTES
    )]
    pub max_inline_resource_bytes: usize,
}

/// Mode for `--verify-diagnostics` inline expectation verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum VerifyDiagnosticsArg {
    /// Fail on any unexpected diagnostic or unproduced expectation (default).
    All,
    /// Only fail on unproduced expectations; ignore unexpected diagnostics.
    #[value(name = "only-expected")]
    OnlyExpected,
}

/// Shared CLI options for splitting multi-module MLIR inputs and outputs.
#[derive(Debug, Clone, Args)]
pub struct SplitInputArgs {
    /// Split the input buffer into independent MLIR chunks on lines matching MARKER
    /// (defaults to `// -----`; use `--split-input-file=<MARKER>` for a custom delimiter)
    #[arg(
        long = "split-input-file",
        value_name = "MARKER",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "// -----",
        value_parser = parse_non_empty_split_marker
    )]
    pub split_input_file: Option<String>,

    /// Delimiter line emitted between split outputs when `--split-input-file` is enabled
    /// (default: `// -----`)
    #[arg(
        long = "output-split-marker",
        value_name = "MARKER",
        requires = "split_input_file",
        value_parser = parse_non_empty_split_marker
    )]
    pub output_split_marker: Option<String>,
}

/// Shared CLI options for formatting and emitting MLIR output.
#[derive(Debug, Clone, Args)]
pub struct MlirPrintArgs {
    /// Emit canonical MLIR Generic Form ("dialect.op"(...) : ...)
    #[arg(long)]
    pub generic: bool,

    #[command(flatten)]
    pub bytecode: BytecodeEmitArgs,

    /// Emit source location annotations (`loc(...)`) in printed MLIR
    #[arg(long = "locations")]
    pub locations: bool,

    #[command(flatten)]
    pub resources: ResourceEmitArgs,
}

/// CLI policy for controlling ANSI color escape codes in diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum ColorChoiceArg {
    /// Automatically detect color support from `NO_COLOR`, `CLICOLOR_FORCE`, `FORCE_COLOR`, and
    /// terminal status (default).
    #[default]
    Auto,
    /// Always emit ANSI color escape codes.
    Always,
    /// Never emit ANSI color escape codes.
    Never,
}

impl From<ColorChoiceArg> for crate::ir::ColorChoice {
    fn from(arg: ColorChoiceArg) -> Self {
        match arg {
            ColorChoiceArg::Auto => Self::Auto,
            ColorChoiceArg::Always => Self::Always,
            ColorChoiceArg::Never => Self::Never,
        }
    }
}

/// CLI `--direction` selector for `castforge viz`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum)]
pub enum VizDirectionArg {
    /// Top-to-bottom vertical layout (default).
    #[default]
    Td,
    /// Left-to-right horizontal layout.
    Lr,
}

impl From<VizDirectionArg> for VizDirection {
    fn from(arg: VizDirectionArg) -> Self {
        match arg {
            VizDirectionArg::Td => Self::Td,
            VizDirectionArg::Lr => Self::Lr,
        }
    }
}

/// Top-level `castforge` command-line parser.
#[derive(Parser)]
#[command(
    name = "castforge",
    version,
    about = "Zero-C++ MLIR & StableHLO compiler in pure Rust with standalone CPU/GPU codegen",
    group(
        ArgGroup::new("verbosity")
            .args(["quiet", "verbose"])
            .multiple(false)
    )
)]
pub struct Cli {
    /// Path to a project configuration TOML file (or legacy pipeline TOML for `opt`)
    #[arg(
        short = 'c',
        long = "config",
        global = true,
        value_name = "PATH",
        conflicts_with = "no_config"
    )]
    pub config: Option<PathBuf>,

    /// Disable automatic upward discovery of project configuration files
    #[arg(long = "no-config", global = true, conflicts_with = "config")]
    pub no_config: bool,

    /// Control ANSI color output in diagnostics: auto, always, or never
    #[arg(
        long = "color",
        value_name = "WHEN",
        value_enum,
        default_value_t = ColorChoiceArg::Auto,
        global = true
    )]
    pub color: ColorChoiceArg,

    /// Suppress non-fatal status and warning output on stderr
    #[arg(short = 'q', long = "quiet", global = true, conflicts_with = "verbose")]
    pub quiet: bool,

    /// Emit additional verbose execution details on stderr
    #[arg(short = 'v', long = "verbose", global = true, conflicts_with = "quiet")]
    pub verbose: bool,

    #[command(subcommand)]
    pub command: Commands,
}

/// Supported `castforge` subcommands.
/// Command-line arguments for `castforge opt`.
#[derive(Args, Debug)]
pub struct OptArgs {
    /// Input model or MLIR file (`.mlir`, `.mlirbc`, `.onnx`, `.onnx.json`, `.gguf`,
    /// `.safetensors`, `.st`, HuggingFace model directory, or `-` / stdin if omitted)
    pub input: Option<PathBuf>,

    /// Comma- or pipe-separated pass pipeline (e.g. "fold-views | cse | dce")
    #[arg(short = 'p', long = "passes")]
    pub passes: Option<String>,

    /// Output MLIR file path (defaults to stdout)
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,

    /// Optional input `.safetensors` file to load into TensorStore before passes
    #[arg(short = 'w', long = "weights")]
    pub weights: Option<PathBuf>,

    /// Optional output `.safetensors` or `.safetensors.index.json` path to save TensorStore weights
    /// after passes
    #[arg(long = "save-weights")]
    pub save_weights: Option<PathBuf>,

    #[command(flatten)]
    pub mlir_print: MlirPrintArgs,

    /// Verify StableHLO shape & type inference rules after passes
    /// (`--verify-shapes`, `--verify-shapes=true`, or `--verify-shapes=false`)
    #[arg(
        long = "verify-shapes",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true"
    )]
    pub verify_shapes: Option<bool>,

    /// Print pass execution statistics to stderr (--stats=false or -q to suppress)
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set
    )]
    pub stats: bool,

    /// Verify numerical equivalence before vs. after optimization passes
    #[arg(long = "verify-numerics")]
    pub verify_numerics: bool,

    /// Binary-search the pass pipeline to pinpoint pass, verifier, external, or numeric bugs
    #[arg(long = "bisect")]
    pub bisect: bool,

    /// Optional external command predicate for `--bisect` (exit 0 = pass, non-zero = fail).
    /// Candidate MLIR path replaces `{}`, is passed as `$1`/`${1}`, or is appended as a
    /// trailing argument.
    #[arg(long = "bisect-cmd", requires = "bisect")]
    pub bisect_cmd: Option<String>,

    /// Maximum allowed absolute difference when --verify-numerics or --bisect is enabled
    #[arg(
        long = "tolerance",
        allow_hyphen_values = true,
        requires = "numeric_check"
    )]
    pub tolerance: Option<f32>,

    /// Print IR to stderr before the specified pass(es) (comma-separated or repeatable)
    #[arg(long = "print-ir-before", value_name = "PASS", value_delimiter = ',')]
    pub print_ir_before: Vec<String>,

    /// Print IR to stderr before every executed pass
    #[arg(long = "print-ir-before-all")]
    pub print_ir_before_all: bool,

    /// Print IR to stderr after the specified pass(es) (comma-separated or repeatable)
    #[arg(long = "print-ir-after", value_name = "PASS", value_delimiter = ',')]
    pub print_ir_after: Vec<String>,

    /// Print IR to stderr after every executed pass
    #[arg(long = "print-ir-after-all")]
    pub print_ir_after_all: bool,

    /// Print IR to stderr only after passes that modify the IR
    #[arg(long = "print-ir-after-change")]
    pub print_ir_after_change: bool,

    /// Print IR to stderr (or `--print-ir-tree-dir`) when a pass or verifier fails
    #[arg(long = "print-ir-after-failure")]
    pub print_ir_after_failure: bool,

    /// Write ordered per-pass `.mlir` IR dumps into DIR instead of streaming to stderr
    #[arg(long = "print-ir-tree-dir", value_name = "DIR")]
    pub print_ir_tree_dir: Option<PathBuf>,

    /// Write a standalone `.mlir` crash reproducer when a pass or post-pass verifier fails
    #[arg(long = "crash-reproducer", value_name = "PATH")]
    pub crash_reproducer: Option<PathBuf>,

    /// Snapshot IR before each pass so `--crash-reproducer` emits the failing pass only
    #[arg(long = "local-reproducer", requires = "crash_reproducer")]
    pub local_reproducer: bool,

    /// Print the canonical expanded pass pipeline to stderr before execution
    #[arg(long = "dump-pass-pipeline")]
    pub dump_pass_pipeline: bool,

    /// Print a per-pass execution timing table to stderr
    #[arg(long = "pass-timing")]
    pub pass_timing: bool,

    /// Write structured per-pass PassTelemetry JSON to the specified file path
    #[arg(long = "telemetry-json", value_name = "PATH")]
    pub telemetry_json: Option<PathBuf>,

    /// Run strict IR verification after each pass (--verify-each=false to disable)
    #[arg(
        long = "verify-each",
        num_args = 0..=1,
        default_missing_value = "true"
    )]
    pub verify_each: Option<bool>,

    /// Fail before execution if any configured pass has tier `hint` or `simulation`
    #[arg(long = "strict-rewrites")]
    pub strict_rewrites: bool,

    /// Absolute tolerance when --verify-numerics or --bisect is enabled (defaults to
    /// --tolerance)
    #[arg(long = "atol", allow_hyphen_values = true, requires = "numeric_check")]
    pub atol: Option<f32>,

    /// Relative tolerance when --verify-numerics or --bisect is enabled (defaults to 0.0)
    #[arg(long = "rtol", allow_hyphen_values = true, requires = "numeric_check")]
    pub rtol: Option<f32>,

    /// Optional explicit input tensors (`"v1,v2;v3,v4"` or `"@a.npy;@b.safetensors"`),
    /// overriding synthetic inputs
    #[arg(
        long = "inputs",
        requires = "numeric_check",
        conflicts_with = "input_files"
    )]
    pub inputs: Option<String>,

    /// Repeatable input tensor file path (`.npy` or `.safetensors`), overriding synthetic
    /// inputs
    #[arg(
        long = "input-file",
        requires = "numeric_check",
        conflicts_with = "inputs"
    )]
    pub input_files: Vec<PathBuf>,

    /// Calibration dataset file (`.npy` or `.safetensors`) or directory of batch files
    /// (repeatable) for static PTQ and SmoothQuant activation observers
    #[arg(long = "calibration-data", value_name = "PATH")]
    pub calibration_data: Vec<PathBuf>,

    /// Node, tensor key, SSA name, or location glob pattern(s) to exclude from quantization
    /// (repeatable; `;`-separated lists supported)
    #[arg(long = "quantize-exclude-nodes", value_name = "PATTERN")]
    pub quantize_exclude_nodes: Vec<String>,

    /// Node, tensor key, SSA name, or location glob pattern(s) to include in quantization
    /// (repeatable; `;`-separated lists supported)
    #[arg(long = "quantize-include-nodes", value_name = "PATTERN")]
    pub quantize_include_nodes: Vec<String>,

    /// Qualified or unqualified operator type glob pattern(s) to quantize (e.g.,
    /// `stablehlo.dot_general`; repeatable; `;`-separated lists supported)
    #[arg(long = "quantize-op-types", value_name = "OP_TYPE")]
    pub quantize_op_types: Vec<String>,

    /// Verify emitted diagnostics against inline `expected-*` comments
    /// (`all` by default; `--verify-diagnostics=only-expected` ignores unexpected diagnostics)
    #[arg(
        long = "verify-diagnostics",
        value_enum,
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "all"
    )]
    pub verify_diagnostics: Option<VerifyDiagnosticsArg>,

    #[command(flatten)]
    pub split_input: SplitInputArgs,
}

/// Command-line arguments for `castforge run`.
#[derive(Args, Debug)]
pub struct RunArgs {
    /// Input model or MLIR file (`.mlir`, `.mlirbc`, `.onnx`, `.onnx.json`, `.gguf`,
    /// `.safetensors`, `.st`, HuggingFace model directory, or `-` / stdin if omitted)
    pub input: Option<PathBuf>,

    /// Optional pass pipeline to run and numerically verify against the unoptimized module
    #[arg(short = 'p', long = "passes")]
    pub passes: Option<String>,

    /// Optional input `.safetensors` file to load into TensorStore before execution
    #[arg(short = 'w', long = "weights")]
    pub weights: Option<PathBuf>,

    /// Optional target function name to evaluate (defaults to first `func.func`)
    #[arg(long = "func")]
    pub func: Option<String>,

    /// Precompiled native `.so` artifact (with `.castforge.json` sidecar) to execute without
    /// MLIR parsing or a host C compiler
    #[arg(long = "artifact")]
    pub artifact: Option<PathBuf>,

    /// Optional execution target (`wgsl` for portable wgpu GPU execution; defaults to CPU
    /// reference interpreter)
    #[arg(short = 't', long = "target")]
    pub target: Option<String>,

    /// Target `wgpu` device selector (`auto`, `vulkan://0`, `cpu://0`, `vulkan`, `cpu`, or
    /// adapter-name substring; falls back to `CASTFORGE_DEVICE`)
    #[arg(long = "device", value_name = "URI")]
    pub device: Option<String>,

    /// Reject software CPU adapters (e.g., Mesa Lavapipe) instead of falling back in `auto`
    /// mode
    #[arg(long = "no-cpu-fallback")]
    pub no_cpu_fallback: bool,

    /// Optional explicit input tensors (`"v1,v2;v3,v4"` or `"@a.npy;@b.safetensors"`),
    /// overriding synthetic inputs
    #[arg(long = "inputs")]
    pub inputs: Option<String>,

    /// Repeatable input tensor file path (`.npy` or `.safetensors`), overriding synthetic
    /// inputs
    #[arg(long = "input-file")]
    pub input_files: Vec<PathBuf>,

    /// Binary-search the pass pipeline to pinpoint pass, verifier, external, or numeric bugs
    #[arg(long = "bisect", requires = "passes")]
    pub bisect: bool,

    /// Optional external command predicate for `--bisect` (exit 0 = pass, non-zero = fail).
    /// Candidate MLIR path replaces `{}`, is passed as `$1`/`${1}`, or is appended as a
    /// trailing argument.
    #[arg(long = "bisect-cmd", requires = "bisect")]
    pub bisect_cmd: Option<String>,

    /// Numerical verification tolerance when -p/--passes or --bisect is used
    #[arg(long = "tolerance", allow_hyphen_values = true, requires = "passes")]
    pub tolerance: Option<f32>,

    /// Absolute tolerance when -p/--passes or --bisect is used (defaults to --tolerance)
    #[arg(long = "atol", allow_hyphen_values = true, requires = "passes")]
    pub atol: Option<f32>,

    /// Relative tolerance when -p/--passes or --bisect is used (defaults to 0.0)
    #[arg(long = "rtol", allow_hyphen_values = true, requires = "passes")]
    pub rtol: Option<f32>,

    /// Emit evaluation outputs and verification metrics as JSON
    #[arg(long = "json")]
    pub json: bool,

    /// Record per-operator runtime latency table during interpreter execution
    #[arg(long = "profile-ops")]
    pub profile_ops: bool,

    /// Write Perfetto / Chrome Trace Event Format JSON (automatically enables --profile-ops)
    #[arg(long = "trace-out")]
    pub trace_out: Option<PathBuf>,

    /// Optional output file path (defaults to stdout)
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,

    /// Runtime intra-op OpenMP worker thread override for ABI v3 `--artifact` libraries
    /// (must be >= 1; unsupported without `--artifact`)
    #[arg(long = "threads", value_name = "N", value_parser = parse_threads_arg)]
    pub threads: Option<usize>,

    #[command(flatten)]
    pub split_input: SplitInputArgs,
}

/// Command-line arguments for `castforge codegen`.
#[derive(Args, Debug)]
pub struct CodegenArgs {
    /// Input model or MLIR file (`.mlir`, `.mlirbc`, `.onnx`, `.onnx.json`, `.gguf`,
    /// `.safetensors`, `.st`, HuggingFace model directory, or `-` / stdin if omitted)
    pub input: Option<PathBuf>,

    /// Codegen target: rust, c, wgsl, cuda, msl, hip, opencl, header, loop-ir, or lib
    #[arg(short = 't', long = "target", default_value = "rust")]
    pub target: String,

    /// Optional pass pipeline to run before code generation
    #[arg(short = 'p', long = "passes")]
    pub passes: Option<String>,

    /// Optional input `.safetensors` file to load into TensorStore before passes/codegen
    #[arg(short = 'w', long = "weights")]
    pub weights: Option<PathBuf>,

    /// Optional output file path
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,

    /// Optional path to emit a companion C/C++ `.h` FFI header alongside codegen
    #[arg(long = "emit-header")]
    pub emit_header: Option<PathBuf>,

    /// Automatically search and apply the Roofline-optimal loop schedule before codegen
    #[arg(long = "autotune")]
    pub autotune: bool,

    /// Optional JSONL tuning database path to load the best verified schedule for this module
    #[arg(long = "tuning-records")]
    pub tuning_records: Option<PathBuf>,

    /// Optional cache/register tile size for GEMM loops (0 = untiled)
    #[arg(long = "tile-size")]
    pub tile_size: Option<usize>,

    /// WebGPU/GPU workgroup thread count per block (1..=1024, default: 64)
    #[arg(long = "workgroup-size", value_parser = parse_workgroup_size_arg)]
    pub workgroup_size: Option<u32>,

    /// GEMM loop permutation order: mnk, mkn (Broadcast-A), or nkm
    #[arg(long = "loop-order")]
    pub loop_order: Option<String>,

    /// Inner-loop unroll factor (1 = disabled, 2/4/8 = unrolled with tail peeling)
    #[arg(long = "unroll")]
    pub unroll: Option<usize>,

    /// Emit explicit SIMD vectorization pragmas/annotations (--vectorize or --vectorize=false)
    #[arg(long = "vectorize", num_args = 0..=1, default_missing_value = "true")]
    pub vectorize: Option<bool>,

    /// Register micro-kernel Unroll-and-Jam tile size (0 = disabled, N for NxN, or MxN)
    #[arg(long = "reg-tile")]
    pub reg_tile: Option<String>,

    /// Collapse/coalesce nested 2D loops into 1D loops
    #[arg(long = "collapse-loops", num_args = 0..=1, default_missing_value = "true")]
    pub collapse_loops: Option<bool>,

    /// Emit multicore parallel outer-loop work-sharing (--parallel or --parallel=false)
    #[arg(long = "parallel", num_args = 0..=1, default_missing_value = "true")]
    pub parallel: Option<bool>,

    /// Maximum intra-op OpenMP worker threads (must be >= 1; > 1 enables --parallel unless
    /// --parallel=false)
    #[arg(long = "threads", value_name = "N", value_parser = parse_threads_arg)]
    pub threads: Option<usize>,

    /// Outer L2 cache tile size (0 = disabled)
    #[arg(long = "l2-tile-size")]
    pub l2_tile_size: Option<usize>,

    /// Software pipelining / prefetch distance in iterations (0 = disabled)
    #[arg(long = "prefetch")]
    pub prefetch: Option<usize>,

    /// Split-K reduction partitioning factor (1 = disabled)
    #[arg(long = "split-k")]
    pub split_k: Option<usize>,

    /// Enable polyhedral wavefront loop skewing (w = m + n)
    #[arg(long = "loop-skew", num_args = 0..=1, default_missing_value = "true")]
    pub loop_skew: Option<bool>,

    /// Enable 2-stage software-pipelined ping-pong tile double-buffering
    #[arg(long = "double-buffer", num_args = 0..=1, default_missing_value = "true")]
    pub double_buffer: Option<bool>,

    /// Hardware SIMD ISA: scalar, avx2, avx512, neon, sve, rvv, or wasm
    #[arg(long = "simd-isa")]
    pub simd_isa: Option<String>,

    /// Optional hardware architecture profile (e.g. x86_64-avx2, apple-m-series, cuda-sm80)
    #[arg(long = "arch")]
    pub arch: Option<String>,

    /// Target triple for `-t lib` cross-compilation (e.g. aarch64-linux-gnu)
    #[arg(long = "target-triple")]
    pub target_triple: Option<String>,

    /// Target CPU model for `-t lib` compilation (e.g. skylake, cortex-a76)
    #[arg(long = "target-cpu")]
    pub target_cpu: Option<String>,

    /// Comma-separated target features for `-t lib` (e.g. +avx2,+fma,-avx512f)
    #[arg(long = "target-features")]
    pub target_features: Option<String>,

    /// C compiler executable override for `-t lib` (default: cc)
    #[arg(long = "cc")]
    pub cc: Option<String>,

    /// Archiver executable override for `-t lib --emit-format static` (default: ar)
    #[arg(long = "ar")]
    pub ar: Option<String>,

    /// Target sysroot directory for `-t lib` cross-compilation (passed as `--sysroot=<path>`)
    #[arg(long = "sysroot", value_name = "PATH")]
    pub sysroot: Option<String>,

    /// Linker name or executable path for `-t lib` shared libraries (names use `-fuse-ld=<name>`;
    /// paths use `--ld-path=<path>` on Clang or a temporary `-B` directory on GCC)
    #[arg(long = "linker", value_name = "NAME_OR_PATH")]
    pub linker: Option<String>,

    /// Extra compiler flag for `-t lib` (repeatable; placed before the generated C source)
    #[arg(long = "cflag", value_name = "ARG", allow_hyphen_values = true)]
    pub cflag: Vec<String>,

    /// Extra linker flag for `-t lib` shared libraries (repeatable; placed after the C source)
    #[arg(long = "ldflag", value_name = "ARG", allow_hyphen_values = true)]
    pub ldflag: Vec<String>,

    /// Native binary format for `-t lib`: shared, object, or static (default: shared)
    #[arg(long = "emit-format")]
    pub emit_format: Option<String>,

    /// Skip emitting `<output>.castforge.json` runtime metadata sidecar for `-t lib`
    #[arg(long = "no-sidecar")]
    pub no_sidecar: bool,

    /// Persistent disk cache directory for `-t lib` artifacts (overrides `CASTFORGE_CACHE_DIR`
    /// and platform default)
    #[arg(long = "cache-dir")]
    pub cache_dir: Option<PathBuf>,

    /// Disable persistent disk caching for `-t lib` (overrides `CASTFORGE_CACHE_DIR` and
    /// platform default)
    #[arg(long = "no-cache", conflicts_with = "cache_dir")]
    pub no_cache: bool,

    /// Bind symbolic dimension names to positive integer extents before codegen
    /// (e.g. `--free-dim-override batch=4 --free-dim-override seq=128` or `batch=4,seq=128`)
    #[arg(long = "free-dim-override", alias = "dim", value_name = "NAME=VALUE")]
    pub free_dim_override: Vec<String>,

    /// Fail before execution if any configured pass has tier `hint` or `simulation`
    #[arg(long = "strict-rewrites")]
    pub strict_rewrites: bool,
}

/// Latency metric used for `--max-regression` gating in `castforge bench`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BenchCompareMetric {
    /// Median (50th percentile) latency (`p50_latency_ns`).
    P50,
    /// Arithmetic mean latency (`avg_latency_ns`).
    Mean,
    /// 95th percentile latency (`p95_latency_ns`).
    P95,
    /// 99th percentile latency (`p99_latency_ns`).
    P99,
}

impl BenchCompareMetric {
    /// Canonical lowercase CLI name (`p50`, `mean`, `p95`, or `p99`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::P50 => "p50",
            Self::Mean => "mean",
            Self::P95 => "p95",
            Self::P99 => "p99",
        }
    }

    /// Corresponding `JitBenchmarkResult` field name.
    pub const fn result_field(self) -> &'static str {
        match self {
            Self::P50 => "p50_latency_ns",
            Self::Mean => "avg_latency_ns",
            Self::P95 => "p95_latency_ns",
            Self::P99 => "p99_latency_ns",
        }
    }
}

/// Command-line arguments for `castforge bench`.
#[derive(Args, Debug)]
pub struct BenchArgs {
    /// Input model or MLIR file (`.mlir`, `.mlirbc`, `.onnx`, `.onnx.json`, `.gguf`,
    /// `.safetensors`, `.st`, HuggingFace model directory, or `-` / stdin if omitted)
    pub input: Option<PathBuf>,

    /// Native JIT target to benchmark: rust, c, or wgsl (defaults to rust in JIT mode)
    #[arg(short = 't', long = "target")]
    pub target: Option<String>,

    /// Optional pass pipeline to run before codegen & benchmarking
    #[arg(short = 'p', long = "passes")]
    pub passes: Option<String>,

    /// Optional input `.safetensors` file to load into TensorStore
    #[arg(short = 'w', long = "weights")]
    pub weights: Option<PathBuf>,

    /// Optional target function name to benchmark (defaults to first `func.func`)
    #[arg(long = "func")]
    pub func: Option<String>,

    /// Optional explicit input tensors (`"v1,v2;v3,v4"` or `"@a.npy;@b.safetensors"`),
    /// overriding synthetic inputs
    #[arg(long = "inputs")]
    pub inputs: Option<String>,

    /// Repeatable input tensor file path (`.npy` or `.safetensors`), overriding synthetic
    /// inputs
    #[arg(long = "input-file")]
    pub input_files: Vec<PathBuf>,

    /// Optional hardware architecture profile (e.g. x86_64-avx2, aarch64-neon)
    #[arg(long = "arch")]
    pub arch: Option<String>,

    /// Maximum intra-op OpenMP worker threads for native JIT benchmarking or runtime override
    /// on ABI v3 `--artifact` libraries (must be >= 1)
    #[arg(long = "threads", value_name = "N", value_parser = parse_threads_arg)]
    pub threads: Option<usize>,

    /// Automatically search and apply the Roofline-optimal loop schedule before benchmarking
    #[arg(long = "autotune")]
    pub autotune: bool,

    /// Optional JSONL tuning database path to load the best verified schedule before
    /// benchmarking
    #[arg(long = "tuning-records")]
    pub tuning_records: Option<PathBuf>,

    /// Number of warmup iterations before timing
    #[arg(long = "warmup", default_value_t = 3)]
    pub warmup: usize,

    /// Minimum (or fixed, when --min-time is omitted) timed benchmark iterations (must be >= 1)
    #[arg(
        long = "iters",
        default_value_t = 20,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub iters: usize,

    /// Minimum wall-clock duration in seconds for each timed repetition
    #[arg(long = "min-time", allow_hyphen_values = true)]
    pub min_time: Option<f64>,

    /// Number of independent benchmark repetitions (must be >= 1)
    #[arg(
        long = "repetitions",
        default_value_t = 1,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..)
    )]
    pub repetitions: usize,

    /// Skip reference IR interpreter evaluation and numerical verification
    #[arg(long = "skip-verify")]
    pub skip_verify: bool,

    /// Numerical verification tolerance (defaults to 1e-3)
    #[arg(long = "tolerance", default_value_t = 1e-3, allow_hyphen_values = true)]
    pub tolerance: f32,

    /// Absolute numerical verification tolerance (defaults to --tolerance)
    #[arg(long = "atol", allow_hyphen_values = true)]
    pub atol: Option<f32>,

    /// Relative numerical verification tolerance (defaults to 0.0)
    #[arg(long = "rtol", allow_hyphen_values = true)]
    pub rtol: Option<f32>,

    /// Emit benchmark report as JSON
    #[arg(long = "json")]
    pub json: bool,

    /// Emit benchmark report as CSV
    #[arg(long = "csv")]
    pub csv: bool,

    /// Instrument generated code to collect per-operator runtime latency table
    #[arg(long = "profile-ops")]
    pub profile_ops: bool,

    /// Write Perfetto / Chrome Trace Event Format JSON (automatically enables --profile-ops)
    #[arg(long = "trace-out")]
    pub trace_out: Option<PathBuf>,

    /// Optional output file path (defaults to stdout)
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,

    /// Persistent disk cache directory for compiled benchmark binaries (overrides
    /// `CASTFORGE_CACHE_DIR` and platform default)
    #[arg(long = "cache-dir")]
    pub cache_dir: Option<PathBuf>,

    /// Disable persistent disk caching for this run (overrides `CASTFORGE_CACHE_DIR` and
    /// platform default)
    #[arg(long = "no-cache", conflicts_with = "cache_dir")]
    pub no_cache: bool,

    /// Precompiled native `.so` artifact (with `.castforge.json` sidecar) to benchmark
    /// without MLIR parsing or a host compiler
    #[arg(long = "artifact")]
    pub artifact: Option<PathBuf>,

    /// Target `wgpu` device selector for `-t wgsl` (`auto`, `vulkan://0`, `cpu://0`, `vulkan`,
    /// `cpu`, or adapter-name substring; falls back to `CASTFORGE_DEVICE`)
    #[arg(long = "device", value_name = "URI")]
    pub device: Option<String>,

    /// Reject software CPU adapters (e.g., Mesa Lavapipe) when benchmarking `-t wgsl`
    #[arg(long = "no-cpu-fallback")]
    pub no_cpu_fallback: bool,

    /// Saved `JitBenchmarkResult` JSON file to compare the current benchmark run against
    #[arg(long = "baseline", value_name = "PATH")]
    pub baseline: Option<PathBuf>,

    /// Benchmark both the unoptimized module and the `-p/--passes` optimized module and report
    /// before-versus-after latency deltas
    #[arg(long = "compare-passes")]
    pub compare_passes: bool,

    /// Latency metric used for regression gating: p50, mean, p95, or p99 (default: p50)
    #[arg(
        long = "compare-metric",
        value_enum,
        default_value_t = BenchCompareMetric::P50
    )]
    pub compare_metric: BenchCompareMetric,

    /// Maximum allowed latency regression percentage before exiting non-zero (requires
    /// `--baseline` or `--compare-passes`)
    #[arg(
        long = "max-regression",
        value_name = "PCT",
        allow_hyphen_values = true
    )]
    pub max_regression: Option<f64>,
}

/// Command-line arguments for `castforge autotune`.
#[derive(Args, Debug)]
pub struct AutotuneArgs {
    /// Input model or MLIR file (`.mlir`, `.mlirbc`, `.onnx`, `.onnx.json`, `.gguf`,
    /// `.safetensors`, `.st`, HuggingFace model directory, or `-` / stdin if omitted)
    pub input: Option<PathBuf>,

    /// Optional pass pipeline to run before schedule auto-tuning
    #[arg(short = 'p', long = "passes")]
    pub passes: Option<String>,

    /// Optional input `.safetensors` file to load into TensorStore before passes
    #[arg(short = 'w', long = "weights")]
    pub weights: Option<PathBuf>,

    /// Peak hardware compute throughput in GFLOP/s (default: 1000.0 or --arch preset)
    #[arg(long = "peak-gflops", allow_hyphen_values = true)]
    pub peak_gflops: Option<f64>,

    /// Peak hardware memory bandwidth in GB/s (default: 100.0 or --arch preset)
    #[arg(long = "peak-bw-gbps", allow_hyphen_values = true)]
    pub peak_bw_gbps: Option<f64>,

    /// Number of top-ranked schedule candidates to display
    #[arg(long = "top-k", default_value_t = 5)]
    pub top_k: usize,

    /// Compile and empirically benchmark top schedules via native JIT
    #[arg(long = "bench-jit")]
    pub bench_jit: bool,

    /// Native JIT target for --bench-jit: rust, c, or wgsl (default: rust)
    #[arg(short = 't', long = "target", requires = "bench_jit")]
    pub target: Option<String>,

    /// Target `wgpu` device selector for `--bench-jit -t wgsl` (`auto`, `vulkan://0`,
    /// `cpu://0`, `vulkan`, `cpu`, or adapter-name substring; falls back to `CASTFORGE_DEVICE`)
    #[arg(long = "device", value_name = "URI", requires = "bench_jit")]
    pub device: Option<String>,

    /// Reject software CPU adapters (e.g., Mesa Lavapipe) during `--bench-jit -t wgsl`
    #[arg(long = "no-cpu-fallback", requires = "bench_jit")]
    pub no_cpu_fallback: bool,

    /// Optional JSONL tuning database path for caching and resuming --bench-jit measurements
    #[arg(long = "tuning-db", requires = "bench_jit")]
    pub tuning_db: Option<PathBuf>,

    /// Reuse cached JitCompileFailed tuning database entries instead of retrying them
    #[arg(long = "cache-compile-failures")]
    pub cache_compile_failures: bool,

    /// Fall back to the analytical Roofline winner if all --bench-jit candidates fail
    #[arg(long = "allow-analytical-fallback", requires = "bench_jit")]
    pub allow_analytical_fallback: bool,

    /// Number of parallel worker threads for compiling uncached --bench-jit candidates (>= 1)
    #[arg(short = 'j', long = "jobs")]
    pub jobs: Option<usize>,

    /// Comma-separated L1 cache tile sizes to search (e.g. 16,64 or 0,8,16,32)
    #[arg(long = "tile-sizes")]
    pub tile_sizes: Option<String>,

    /// Comma-separated L2 cache tile sizes to search (e.g. 0,64,128)
    #[arg(long = "l2-tile-sizes")]
    pub l2_tile_sizes: Option<String>,

    /// Comma-separated inner-loop unroll factors to search (each >= 1, e.g. 1,2,4)
    #[arg(long = "unrolls")]
    pub unrolls: Option<String>,

    /// Comma-separated Split-K factors to search (each >= 1, e.g. 1,2,4)
    #[arg(long = "split-k-values")]
    pub split_k_values: Option<String>,

    /// Override target SIMD ISA (scalar, avx2, avx512, neon, sve, rvv, wasm)
    #[arg(long = "simd-isa")]
    pub simd_isa: Option<String>,

    /// Maximum number of top-ranked schedule candidates retained in the report (>= 1)
    #[arg(long = "max-candidates")]
    pub max_candidates: Option<usize>,

    /// Optional hardware architecture Roofline preset (e.g. x86_64-avx512, nvidia-hopper)
    #[arg(long = "arch")]
    pub arch: Option<String>,

    /// Emit auto-tuning report as JSON instead of an ASCII table
    #[arg(long = "json")]
    pub json: bool,

    /// Optional output file path for the schedule-stamped MLIR module (always MLIR, even
    /// with --json; use --report-out to write the ASCII or JSON report to a file)
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,

    /// Optional output file path for the ASCII table or JSON report (defaults to stdout)
    #[arg(long = "report-out")]
    pub report_out: Option<PathBuf>,

    /// Persistent disk cache directory for `--bench-jit` binaries (overrides `CASTFORGE_CACHE_DIR`
    /// and platform default)
    #[arg(long = "cache-dir", requires = "bench_jit")]
    pub cache_dir: Option<PathBuf>,

    /// Disable persistent disk caching for `--bench-jit` (overrides `CASTFORGE_CACHE_DIR` and
    /// platform default)
    #[arg(
        long = "no-cache",
        conflicts_with = "cache_dir",
        requires = "bench_jit"
    )]
    pub no_cache: bool,
}

/// Command-line arguments for `castforge export`.
#[derive(Args, Debug)]
pub struct ExportArgs {
    /// Input MLIR file path (reads from stdin if omitted or "-")
    pub input: Option<PathBuf>,

    /// Output model file path (.mlirbc, .onnx, .onnx.json, .gguf, .safetensors, or
    /// .safetensors.index.json)
    #[arg(short = 'o', long = "output")]
    pub output: PathBuf,

    /// Export format: mlirbc, onnx, onnx-json, gguf, or safetensors (auto-detected from -o)
    #[arg(short = 'f', long = "format")]
    pub format: Option<String>,

    /// Optional pass pipeline to run before exporting
    #[arg(short = 'p', long = "passes")]
    pub passes: Option<String>,

    /// Optional input `.safetensors` file to load into TensorStore before passes/export
    #[arg(short = 'w', long = "weights")]
    pub weights: Option<PathBuf>,

    /// Optional output `.safetensors` or `.safetensors.index.json` path to save TensorStore weights
    #[arg(long = "save-weights")]
    pub save_weights: Option<PathBuf>,

    /// Target MLIR bytecode format version (0..=6, default: 6; applies to `mlirbc` export)
    #[arg(long = "bytecode-version", value_parser = parse_bytecode_version_arg)]
    pub bytecode_version: Option<u64>,

    #[command(flatten)]
    pub resources: ResourceEmitArgs,

    /// ONNX external-data sidecar mode: auto, always, or never
    /// (bare `--external-data` selects `always`)
    #[arg(
        long = "external-data",
        value_enum,
        default_value_t = OnnxExternalDataArg::Auto,
        num_args = 0..=1,
        default_missing_value = "always"
    )]
    pub external_data: OnnxExternalDataArg,

    /// Minimum tensor byte size eligible to spill into the ONNX external-data sidecar
    #[arg(
        long = "external-data-threshold",
        default_value_t = DEFAULT_ONNX_EXTERNAL_DATA_THRESHOLD
    )]
    pub external_data_threshold: u64,

    /// Relative path inside the output directory for the ONNX external-data sidecar file
    /// (defaults to `<output_filename>.data`)
    #[arg(long = "external-data-location")]
    pub external_data_location: Option<String>,

    /// Target GGML type or llama.cpp mixed-precision preset for GGUF export (case-insensitive:
    /// f32, f16, bf16, q4_0, q8_0, q4_k, q4_k_s, q4_k_m, q5_k, q5_k_s, q5_k_m, q6_k, q8_k);
    /// re-quantizes differing blocks and keeps 1D/unaligned tensors in F32/F16 unless
    /// `--gguf-pure` is set
    #[arg(long = "gguf-type", alias = "gguf-quant")]
    pub gguf_type: Option<String>,

    /// Force uniform GGUF quantization without 1D or unaligned-row fallbacks (fails if any
    /// tensor's inner dimension is not divisible by the target block size, or if combined with a
    /// mixed-precision preset such as Q4_K_M)
    #[arg(
        long = "gguf-pure",
        requires = "gguf_type",
        conflicts_with_all = [
            "gguf_leave_output_tensor",
            "gguf_output_tensor_type",
            "gguf_token_embedding_type",
            "gguf_tensor_type",
        ]
    )]
    pub gguf_pure: bool,

    /// Keep the output/head tensor (`output.weight` / `lm_head.weight`) unquantized in GGUF
    #[arg(
        long = "gguf-leave-output-tensor",
        requires = "gguf_type",
        conflicts_with = "gguf_output_tensor_type"
    )]
    pub gguf_leave_output_tensor: bool,

    /// Explicit GGML type override for the output/head tensor when exporting to GGUF
    #[arg(long = "gguf-output-tensor-type")]
    pub gguf_output_tensor_type: Option<String>,

    /// Path to a `llama.cpp` `.gguf`, legacy `.dat`, or JSON importance-matrix file for
    /// importance-weighted GGUF K-quant encoding (`Q4_K`, `Q5_K`, `Q6_K`)
    #[arg(long = "imatrix", value_name = "PATH")]
    pub imatrix: Option<PathBuf>,

    /// Explicit GGML type override for token embedding tensors (`token_embd.weight` /
    /// `embed_tokens.weight`) when exporting to GGUF
    #[arg(long = "gguf-token-embedding-type", value_name = "TYPE")]
    pub gguf_token_embedding_type: Option<String>,

    /// Repeatable regex-based per-tensor GGML type override (`<regex=type>`) evaluated in
    /// declaration order (first match wins; takes precedence over all other GGUF overrides)
    #[arg(long = "gguf-tensor-type", value_name = "REGEX=TYPE")]
    pub gguf_tensor_type: Vec<String>,

    /// Maximum tensor payload size per SafeTensors shard (e.g. `5GB`, `2GiB`, `500MB`, or byte
    /// count; defaults to `5GB` when `-o` ends with `.safetensors.index.json`)
    #[arg(
        long = "max-shard-size",
        value_name = "SIZE",
        value_parser = parse_safetensors_shard_size
    )]
    pub max_shard_size: Option<u64>,
}

/// Command-line arguments for `castforge diff`.
#[derive(Args, Debug)]
pub struct DiffArgs {
    /// First (baseline) model or MLIR file path (reads from stdin if omitted or "-")
    pub input: Option<PathBuf>,

    /// Optional second model or MLIR file path to compare against `input`
    pub second: Option<PathBuf>,

    /// Optional pass pipeline to run on `input` when `second` is omitted
    #[arg(short = 'p', long = "passes", conflicts_with = "second")]
    pub passes: Option<String>,

    /// Optional input `.safetensors` file to load into TensorStore for `input` (and `second`
    /// unless `--weights-second` is provided)
    #[arg(short = 'w', long = "weights")]
    pub weights: Option<PathBuf>,

    /// Optional input `.safetensors` file to load into TensorStore for `second`
    #[arg(long = "weights-second", requires = "second")]
    pub weights_second: Option<PathBuf>,

    /// Evaluate both modules on shared inputs and compare outputs numerically
    #[arg(long = "numeric")]
    pub numeric: bool,

    /// Optional target function name to evaluate in `--numeric` mode (defaults to first
    /// `func.func`)
    #[arg(long = "func", requires = "numeric")]
    pub func: Option<String>,

    /// Optional explicit input tensors (`"v1,v2;v3,v4"` or `"@a.npy;@b.safetensors"`),
    /// overriding synthetic inputs
    #[arg(long = "inputs", requires = "numeric", conflicts_with = "input_files")]
    pub inputs: Option<String>,

    /// Repeatable input tensor file path (`.npy` or `.safetensors`), overriding synthetic
    /// inputs
    #[arg(long = "input-file", requires = "numeric", conflicts_with = "inputs")]
    pub input_files: Vec<PathBuf>,

    /// Absolute tolerance for `--numeric` comparison (defaults to 1e-4)
    #[arg(long = "atol", allow_hyphen_values = true, requires = "numeric")]
    pub atol: Option<f32>,

    /// Relative tolerance for `--numeric` comparison (defaults to 0.0)
    #[arg(long = "rtol", allow_hyphen_values = true, requires = "numeric")]
    pub rtol: Option<f32>,

    /// Minimum cosine similarity threshold for `--numeric` comparison (in [-1.0, 1.0])
    #[arg(long = "min-cosine", allow_hyphen_values = true, requires = "numeric")]
    pub min_cosine: Option<f64>,

    /// Maximum RMSE threshold for `--numeric` comparison (>= 0.0)
    #[arg(long = "max-rmse", allow_hyphen_values = true, requires = "numeric")]
    pub max_rmse: Option<f64>,

    /// Emit numeric diff metrics as JSON (requires `--numeric`)
    #[arg(long = "json", requires = "numeric")]
    pub json: bool,

    /// Compare all intermediate SSA tensors in topological execution order (requires `--numeric`)
    #[arg(long = "all-tensors", requires = "numeric")]
    pub all_tensors: bool,

    /// Stop comparing intermediate tensors on the first mismatch (requires `--numeric` and
    /// `--all-tensors`)
    #[arg(
        long = "stop-on-first-mismatch",
        requires_all = ["numeric", "all_tensors"]
    )]
    pub stop_on_first_mismatch: bool,

    /// Print only failing intermediate tensors in `--all-tensors` output (requires `--numeric`
    /// and `--all-tensors`)
    #[arg(
        long = "mismatches-only",
        requires_all = ["numeric", "all_tensors"]
    )]
    pub mismatches_only: bool,

    /// Maximum number of matched and unmatched intermediate tensor rows to print (requires
    /// `--numeric` and `--all-tensors`)
    #[arg(
        long = "max-tensors",
        value_name = "N",
        requires_all = ["numeric", "all_tensors"]
    )]
    pub max_tensors: Option<usize>,

    /// Optional output file path (defaults to stdout)
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,
}

/// Command-line arguments for `castforge reduce`.
#[derive(Args, Debug)]
pub struct ReduceArgs {
    /// Input MLIR file path (reads from stdin if omitted or "-")
    pub input: Option<PathBuf>,

    /// External interestingness command (exit 0 = reproduces failure, non-zero = does not).
    /// Candidate MLIR path replaces `{}`, is passed as `$1`/`${1}`, or is appended as a
    /// trailing argument; `-w/--weights` is exposed via `CASTFORGE_WEIGHTS` and `{weights}`.
    #[arg(long = "test")]
    pub test: String,

    /// Output MLIR file path (defaults to stdout)
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,

    /// Optional `.safetensors` weights path validated on disk and forwarded to `--test` via
    /// `CASTFORGE_WEIGHTS` and `{weights}` (not loaded into memory during reduction)
    #[arg(short = 'w', long = "weights")]
    pub weights: Option<PathBuf>,

    /// Per-invocation timeout in seconds for `--test` (must be >= 1)
    #[arg(
        long = "timeout",
        default_value_t = 30,
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub timeout: u64,

    /// Maximum number of candidate evaluations during reduction
    #[arg(long = "max-steps", default_value_t = 500)]
    pub max_steps: usize,

    /// Verify StableHLO shape & type inference rules on every candidate
    /// (`--verify-shapes`, `--verify-shapes=true`, or `--verify-shapes=false`)
    #[arg(
        long = "verify-shapes",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true"
    )]
    pub verify_shapes: Option<bool>,

    #[command(flatten)]
    pub resources: ResourceEmitArgs,

    #[command(flatten)]
    pub bytecode: BytecodeEmitArgs,
}

/// Command-line arguments for `castforge cache`.
#[derive(Args, Debug)]
pub struct CacheArgs {
    /// Persistent disk cache directory (overrides `CASTFORGE_CACHE_DIR` and platform default)
    #[arg(long = "cache-dir", global = true)]
    pub cache_dir: Option<PathBuf>,

    /// Emit cache report as formatted JSON
    #[arg(long = "json", global = true)]
    pub json: bool,

    /// Cache management action (`dir`, `status`, `prune`, or `clear`)
    #[command(subcommand)]
    pub command: CacheCommand,
}

/// Subcommands for `castforge cache`.
#[derive(Subcommand, Debug)]
pub enum CacheCommand {
    /// Print the resolved persistent disk cache directory path
    Dir,
    /// Show disk cache entry count, total bytes, and corrupt or orphan files
    Status {
        /// Verify full SHA-256 integrity digests for every cached artifact
        #[arg(long = "verify")]
        verify: bool,
    },
    /// Remove all regular cached artifacts and integrity sidecars
    Clear,
    /// Prune corrupt/orphan files and evict entries exceeding age or byte limits
    Prune {
        /// Remove entries older than this duration (e.g. `7d`, `24h`, `30m`, `60s`)
        #[arg(long = "max-age", value_name = "DURATION")]
        max_age: Option<String>,

        /// Evict oldest entries until total size is at or below this byte limit
        /// (e.g. `512M`, `2G`, `1048576`)
        #[arg(long = "max-bytes", value_name = "BYTES")]
        max_bytes: Option<String>,

        /// Verify full SHA-256 integrity digests for surviving cached artifacts
        #[arg(long = "verify")]
        verify: bool,
    },
}

#[derive(Subcommand)]
pub enum Commands {
    /// Run a configurable pipeline of IR transformation passes (via -p or --config)
    #[command(group(
        ArgGroup::new("numeric_check")
            .args(["verify_numerics", "bisect"])
            .multiple(true)
    ))]
    Opt(Box<OptArgs>),

    /// Execute an MLIR module directly in the reference interpreter and verify/print outputs
    Run(Box<RunArgs>),

    /// Parse and round-trip an MLIR file (pretty or --generic form)
    Parse {
        /// Input MLIR file path (reads from stdin if omitted or "-")
        input: Option<PathBuf>,

        /// Output MLIR file path (defaults to stdout)
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,

        #[command(flatten)]
        mlir_print: MlirPrintArgs,

        /// Verify StableHLO shape & type inference rules in addition to SSA dominance
        /// (`--verify-shapes`, `--verify-shapes=true`, or `--verify-shapes=false`)
        #[arg(
            long = "verify-shapes",
            num_args = 0..=1,
            require_equals = true,
            default_missing_value = "true"
        )]
        verify_shapes: Option<bool>,

        /// Verify emitted diagnostics against inline `expected-*` comments
        /// (`all` by default; `--verify-diagnostics=only-expected` ignores unexpected diagnostics)
        #[arg(
            long = "verify-diagnostics",
            value_enum,
            num_args = 0..=1,
            require_equals = true,
            default_missing_value = "all"
        )]
        verify_diagnostics: Option<VerifyDiagnosticsArg>,

        #[command(flatten)]
        split_input: SplitInputArgs,
    },

    /// Export the IR computation graph or interactive Pass Timeline Debugger
    Viz {
        /// Input model or MLIR file (`.mlir`, `.onnx`, `.onnx.json`, `.gguf`,
        /// `.safetensors`, HuggingFace model directory, or `-` / stdin if omitted)
        input: Option<PathBuf>,

        /// Visualization format: mermaid, dot, json, or html
        #[arg(short = 'f', long = "format", default_value = "mermaid")]
        format: String,

        /// Optional pass pipeline to run and trace before visualizing
        #[arg(short = 'p', long = "passes")]
        passes: Option<String>,

        /// Optional input `.safetensors` file to load into TensorStore before passes
        #[arg(short = 'w', long = "weights")]
        weights: Option<PathBuf>,

        /// Optional output file path (e.g., trace.html)
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,

        /// Graph layout direction: td (top-to-bottom, default) or lr (left-to-right)
        #[arg(long = "direction", value_enum)]
        direction: Option<VizDirectionArg>,
    },

    /// Generate executable source code (rust, c, wgsl, cuda, msl, hip, opencl, header, loop-ir)
    Codegen(Box<CodegenArgs>),

    /// Compile and benchmark generated Rust/C99 code natively on the host CPU with numeric check
    Bench(Box<BenchArgs>),

    /// Analyze FLOPs, memory bandwidth traffic, arithmetic intensity, and Roofline bottlenecks
    Profile {
        /// Input model or MLIR file (`.mlir`, `.mlirbc`, `.onnx`, `.onnx.json`, `.gguf`,
        /// `.safetensors`, `.st`, HuggingFace model directory, or `-` / stdin if omitted)
        input: Option<PathBuf>,

        /// Optional pass pipeline to compare before vs. after Roofline metrics
        #[arg(short = 'p', long = "passes")]
        passes: Option<String>,

        /// Optional input `.safetensors` file to load into TensorStore before passes
        #[arg(short = 'w', long = "weights")]
        weights: Option<PathBuf>,

        /// Peak hardware compute throughput in GFLOP/s (default: 1000.0 or --arch preset)
        #[arg(long = "peak-gflops", allow_hyphen_values = true)]
        peak_gflops: Option<f64>,

        /// Peak hardware memory bandwidth in GB/s (default: 100.0 or --arch preset)
        #[arg(long = "peak-bw-gbps", allow_hyphen_values = true)]
        peak_bw_gbps: Option<f64>,

        /// Optional hardware architecture Roofline preset (e.g. nvidia-hopper, apple-m-series)
        #[arg(long = "arch")]
        arch: Option<String>,

        /// Emit Roofline cost report as formatted JSON instead of an ASCII table
        #[arg(long = "json")]
        json: bool,

        /// Optional output file path (defaults to stdout)
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
    },

    /// Auto-tune polyhedral/HPC loop schedules using the Roofline & cache model
    Autotune(Box<AutotuneArgs>),

    /// Compute a unified MLIR diff or numeric comparison between two models or before vs. after a
    /// pass pipeline
    Diff(Box<DiffArgs>),

    /// Inspect a model, MLIR module, `.safetensors` weights, or precompiled `.so` /
    /// `.castforge.json` artifact
    #[command(visible_alias = "info")]
    Inspect {
        /// Input path (.mlir, .mlirbc, .gguf, .onnx, .onnx.json, config.json, .safetensors, .so,
        /// or .castforge.json)
        input: Option<PathBuf>,

        /// Optional `.safetensors` weights file to include in inspection
        #[arg(short = 'w', long = "weights")]
        weights: Option<PathBuf>,

        /// Optional pass pipeline to run before inspecting the module
        #[arg(short = 'p', long = "passes")]
        passes: Option<String>,

        /// Emit inspection report as formatted JSON
        #[arg(long = "json")]
        json: bool,

        /// Optional output file path (defaults to stdout)
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
    },

    /// Import an external model (MLIRBC, GGUF, SafeTensors, ONNX/.onnx.json, or HF config.json)
    Import {
        /// Input model path (.mlirbc, .gguf, .safetensors, .onnx, .onnx.json, config.json, HF dir)
        input: PathBuf,

        /// Frontend format: mlirbc, gguf, safetensors, onnx, or hf (auto-detected by default)
        #[arg(short = 'f', long = "format")]
        format: Option<String>,

        /// Optional pass pipeline to run after importing
        #[arg(short = 'p', long = "passes")]
        passes: Option<String>,

        /// Optional output MLIR file path
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,

        /// Optional output `.safetensors` or `.safetensors.index.json` path to save imported
        /// TensorStore weights
        #[arg(long = "save-weights")]
        save_weights: Option<PathBuf>,

        /// Generate deterministic synthetic weights when HuggingFace safetensors are absent
        #[arg(long = "synthetic-weights")]
        synthetic_weights: bool,

        #[command(flatten)]
        bytecode: BytecodeEmitArgs,

        #[command(flatten)]
        resources: ResourceEmitArgs,
    },

    /// Export a CastForge MLIR module to an external format (MLIRBC, ONNX, GGUF v3, SafeTensors)
    Export(Box<ExportArgs>),

    /// Execute a concatenated sequence of modular A-to-B translators (Frontend -> IR -> Backend)
    #[command(visible_alias = "pipe")]
    Chain {
        /// Input file path (reads from stdin if omitted or "-")
        input: Option<PathBuf>,

        /// Concatenated A-to-B translator stages separated by `|` or `,`
        /// (e.g. "fuse-attention | schedule-loops(size=16,isa=avx2) | codegen-rust")
        #[arg(short = 's', long = "stages")]
        stages: String,

        /// Optional input `.safetensors` file to preload into TensorStore when starting from IR
        #[arg(short = 'w', long = "weights")]
        weights: Option<PathBuf>,

        /// Optional output file path (defaults to stdout)
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
    },

    /// Link two or more MLIR modules into a single module and optionally compose entry functions
    Link {
        /// Input MLIR file paths to link in order
        #[arg(required = true)]
        inputs: Vec<PathBuf>,

        /// Optional pair of functions `first,second` (or `first,second:entry`) to compose
        #[arg(long = "compose")]
        compose: Option<String>,

        /// Optional pass pipeline to run after linking
        #[arg(short = 'p', long = "passes")]
        passes: Option<String>,

        /// Optional input `.safetensors` file to load into TensorStore before passes
        #[arg(short = 'w', long = "weights")]
        weights: Option<PathBuf>,

        /// Optional output MLIR file path (defaults to stdout)
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,

        #[command(flatten)]
        bytecode: BytecodeEmitArgs,
    },

    /// List all registered transformation and optimization passes (from `config/passes.toml`)
    ListPasses {
        /// Optional substring filter to match pass names, families, tiers, options, or descriptions
        filter: Option<String>,

        /// Filter passes by execution tier: rewrite, hint, simulation, or preset
        #[arg(long = "tier")]
        tier: Option<String>,

        /// Display composite pass hierarchy (`child_passes`) as a tree
        #[arg(short = 't', long = "tree")]
        tree: bool,

        /// Display accepted `key=val` command-line options and defaults for each pass
        #[arg(short = 'a', long = "options", visible_alias = "args")]
        options: bool,

        /// Emit registered passes (including family, hierarchy, and options) as formatted JSON
        #[arg(long = "json")]
        json: bool,

        /// Optional output file path (defaults to stdout)
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
    },

    /// List all codegen targets, hardware `--arch` profiles, and composable translator stages
    #[command(visible_alias = "targets")]
    ListTargets {
        /// Optional substring filter to match target, arch profile, or translator names
        filter: Option<String>,

        /// Emit targets, arch profiles, and translators as formatted JSON
        #[arg(long = "json")]
        json: bool,

        /// Optional output file path (defaults to stdout)
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
    },

    /// List available `wgpu` GPU and software compute adapters with canonical device URIs
    #[command(visible_alias = "devices")]
    ListDevices {
        /// Optional substring filter to match device URI, adapter name, backend, or device type
        filter: Option<String>,

        /// Emit discovered adapters and compute limits as formatted JSON
        #[arg(long = "json")]
        json: bool,

        /// Optional output file path (defaults to stdout)
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
    },

    /// Delta-reduce an MLIR module to a minimal valid reproducer using `ddmin`
    Reduce(Box<ReduceArgs>),

    /// Inspect, prune, or clear the persistent disk artifact cache
    Cache(CacheArgs),

    /// Probe host compilers, archivers, OpenMP, Vulkan adapters, features, and cache paths
    Doctor {
        /// Emit diagnostic report as formatted JSON
        #[arg(long = "json")]
        json: bool,

        /// Optional output file path (defaults to stdout)
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,

        /// Exit non-zero if any host environment probe reports a missing/failed prerequisite
        #[arg(long = "strict")]
        strict: bool,

        /// Override C compiler executable to probe (default: `cc`)
        #[arg(long = "cc")]
        cc: Option<String>,

        /// Override static archiver executable to probe (default: `ar`)
        #[arg(long = "ar")]
        ar: Option<String>,
    },

    /// Generate shell completion scripts for bash, zsh, fish, elvish, or PowerShell
    #[command(visible_alias = "completions")]
    GenerateShellCompletion {
        /// Target shell to generate completions for
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },

    /// Serve a precompiled `.so` model artifact over HTTP using KServe Open Inference Protocol v2
    Serve(Box<ServeArgs>),

    /// Dynamically invoke a single pass or preset directly by subcommand name
    /// (e.g., `castforge canonicalize model.mlir -o out.mlir`)
    #[command(external_subcommand)]
    DirectPass(Vec<String>),
}

/// Model control mode for `castforge serve --model-repository`.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelControlModeArg {
    /// Load models at startup and reject runtime load/unload endpoints.
    #[default]
    None,
    /// Enable runtime `POST /v2/repository/models/<model>/load` and `/unload` endpoints.
    Explicit,
    /// Periodically poll `--model-repository` to load, reload, and unload changes automatically.
    Poll,
}

/// Access log output format for `castforge serve`.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogFormatArg {
    /// Human-readable single-line `key=value` access logs.
    #[default]
    Text,
    /// Structured single-line JSON access logs.
    Json,
}

/// Model version loading policy for `castforge serve --model-repository`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelVersionPolicyArg {
    /// Load only the highest `num_versions` numeric version directories (default: `1`).
    Latest {
        /// Number of highest versions to keep loaded (must be `>= 1`).
        num_versions: usize,
    },
    /// Load every numeric version directory present on disk.
    All,
    /// Load only the listed positive integer version numbers.
    Specific(Vec<u64>),
}

impl Default for ModelVersionPolicyArg {
    fn default() -> Self {
        Self::Latest { num_versions: 1 }
    }
}

pub(crate) fn parse_model_version_policy_arg(raw: &str) -> Result<ModelVersionPolicyArg, String> {
    if raw == "all" {
        return Ok(ModelVersionPolicyArg::All);
    }
    if raw == "latest" {
        return Ok(ModelVersionPolicyArg::Latest { num_versions: 1 });
    }
    if let Some(rest) = raw.strip_prefix("latest:") {
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!(
                "Invalid model version policy `{raw}`: expected `latest:<N>` with integer N >= 1"
            ));
        }
        let num_versions = rest.parse::<usize>().map_err(|_| {
            format!(
                "Invalid model version policy `{raw}`: expected `latest:<N>` with integer N >= 1"
            )
        })?;
        if num_versions == 0 {
            return Err(format!(
                "Invalid model version policy `{raw}`: `latest:<N>` requires N >= 1"
            ));
        }
        return Ok(ModelVersionPolicyArg::Latest { num_versions });
    }
    if let Some(rest) = raw.strip_prefix("specific:") {
        if rest.is_empty() {
            return Err(format!(
                "Invalid model version policy `{raw}`: expected `specific:<v1,v2,...>` \
                 with positive integer version numbers"
            ));
        }
        let mut versions = Vec::new();
        for part in rest.split(',') {
            if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!(
                    "Invalid model version policy `{raw}`: `{part}` is not a positive integer \
                     version"
                ));
            }
            let ver = part.parse::<u64>().map_err(|_| {
                format!(
                    "Invalid model version policy `{raw}`: `{part}` is not a valid positive \
                     integer version"
                )
            })?;
            if ver == 0 {
                return Err(format!(
                    "Invalid model version policy `{raw}`: version numbers must be >= 1"
                ));
            }
            versions.push(ver);
        }
        versions.sort_unstable();
        versions.dedup();
        return Ok(ModelVersionPolicyArg::Specific(versions));
    }
    Err(format!(
        "Invalid model version policy `{raw}`: expected `latest`, `latest:<N>`, `all`, \
         or `specific:<v1,v2,...>`"
    ))
}

/// CLI arguments for `castforge serve`.
#[derive(clap::Args, Debug, Clone)]
pub struct ServeArgs {
    /// Path to the precompiled `.so` shared library artifact
    #[arg(short = 'm', long = "model", conflicts_with = "model_repository")]
    pub model: Option<PathBuf>,

    /// Path to a multi-model repository directory (`<dir>/<model>/<version>/*.so`)
    #[arg(
        long = "model-repository",
        value_name = "DIR",
        conflicts_with = "model"
    )]
    pub model_repository: Option<PathBuf>,

    /// Optional path to the `.castforge.json` metadata sidecar (defaults to
    /// `<model>.castforge.json`; only valid with `--model`)
    #[arg(long = "metadata", conflicts_with = "model_repository")]
    pub metadata: Option<PathBuf>,

    /// Model repository lifecycle control mode (`none`, `explicit`, or `poll`; only valid with
    /// `--model-repository`)
    #[arg(
        long = "model-control-mode",
        value_enum,
        default_value_t = ModelControlModeArg::None,
        conflicts_with = "model"
    )]
    pub model_control_mode: ModelControlModeArg,

    /// Model repository polling interval in seconds when `--model-control-mode poll` is active
    /// (defaults to 15; must be >= 1; only valid with `--model-repository`)
    #[arg(
        long = "repository-poll-secs",
        value_parser = parse_positive_u64_arg,
        conflicts_with = "model"
    )]
    pub repository_poll_secs: Option<u64>,

    /// Model version loading policy for `--model-repository`: `latest`, `latest:<N>` (`N >= 1`),
    /// `all`, or `specific:<v1,v2,...>` (defaults to `latest:1`)
    #[arg(
        long = "model-version-policy",
        value_name = "POLICY",
        default_value = "latest:1",
        value_parser = parse_model_version_policy_arg,
        conflicts_with = "model"
    )]
    pub model_version_policy: ModelVersionPolicyArg,

    /// Exit immediately at startup if any model in `--model-repository` fails to load
    #[arg(
        long = "exit-on-error",
        default_value_t = false,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set,
        conflicts_with = "model"
    )]
    pub exit_on_error: bool,

    /// Host address to bind the HTTP listener on
    #[arg(long = "host", default_value = "127.0.0.1")]
    pub host: String,

    /// TCP port to bind the HTTP listener on (`0` selects an ephemeral OS port)
    #[arg(long = "port", default_value_t = 8080)]
    pub port: u16,

    /// Number of HTTP worker threads (defaults to host available parallelism; must be >= 1)
    #[arg(long = "workers", value_parser = parse_positive_usize_arg)]
    pub workers: Option<usize>,

    /// Maximum accepted HTTP request body size in bytes (must be >= 1)
    #[arg(
        long = "max-body-bytes",
        default_value_t = DEFAULT_SERVE_MAX_BODY_BYTES,
        value_parser = parse_positive_usize_arg
    )]
    pub max_body_bytes: usize,

    /// HTTP/1.1 keep-alive idle timeout in seconds (`0` disables keep-alive)
    #[arg(
        long = "keep-alive-timeout-secs",
        default_value_t = DEFAULT_SERVE_KEEP_ALIVE_TIMEOUT_SECS
    )]
    pub keep_alive_timeout_secs: u64,

    /// Maximum requests served per keep-alive HTTP/1.1 connection (`0` disables keep-alive)
    #[arg(
        long = "max-keep-alive-requests",
        default_value_t = DEFAULT_SERVE_MAX_KEEP_ALIVE_REQUESTS
    )]
    pub max_keep_alive_requests: usize,

    /// Optional `Access-Control-Allow-Origin` header value (disabled by default)
    #[arg(long = "cors-allow-origin", value_parser = parse_cors_allow_origin_arg)]
    pub cors_allow_origin: Option<String>,

    /// Accepted API key for `/v2/models/*` routes (repeatable for key rotation; prefer
    /// `--api-key-file` or `CASTFORGE_API_KEY` in production)
    #[arg(long = "api-key", value_name = "KEY")]
    pub api_keys: Vec<String>,

    /// Path to a newline-delimited file of accepted API keys for `/v2/models/*` routes
    #[arg(long = "api-key-file", value_name = "PATH")]
    pub api_key_file: Option<PathBuf>,

    /// Expose Prometheus `/metrics` and KServe v2 model statistics (`--metrics=false` to disable)
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set
    )]
    pub metrics: bool,

    /// Dedicated TCP port for Prometheus `/metrics` scraping (`0` selects an ephemeral OS port;
    /// when omitted, `/metrics` is served on the primary `--port`)
    #[arg(long = "metrics-port")]
    pub metrics_port: Option<u16>,

    /// Host address to bind the dedicated Prometheus `/metrics` listener on (defaults to `--host`;
    /// requires `--metrics-port` or `[serve].metrics_port`)
    #[arg(long = "metrics-address")]
    pub metrics_address: Option<String>,

    /// Maximum combined batch size for opt-in dynamic request batching (disabled when omitted;
    /// only valid with `--model`)
    #[arg(
        long = "max-batch-size",
        value_parser = parse_positive_usize_arg,
        conflicts_with = "model_repository"
    )]
    pub max_batch_size: Option<usize>,

    /// Maximum delay window in microseconds before dispatching a partial dynamic batch
    #[arg(long = "max-batch-delay-us")]
    pub max_batch_delay_us: Option<u64>,

    /// Preferred batch size that triggers immediate dispatch when reached (repeatable,
    /// `1..=max-batch-size`)
    #[arg(
        long = "preferred-batch-size",
        value_parser = parse_positive_usize_arg
    )]
    pub preferred_batch_sizes: Vec<usize>,

    /// Emit per-request HTTP access logs to stderr (`--access-log=false` to disable)
    #[arg(
        long = "access-log",
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set
    )]
    pub access_log: bool,

    /// Format for HTTP access logs (`text` or `json`; defaults to `text`)
    #[arg(long = "log-format", value_enum)]
    pub log_format: Option<LogFormatArg>,

    /// Include `/v2/health/*`, `/health`, and `/metrics` probe requests in access logs
    #[arg(
        long = "access-log-health",
        default_value_t = false,
        num_args = 0..=1,
        default_missing_value = "true",
        action = ArgAction::Set
    )]
    pub access_log_health: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn test_cli_command_debug_assert_passes() {
        Cli::command().debug_assert();
    }

    #[test]
    fn test_flattened_bytecode_version_requires_emit_bytecode() {
        let cases: &[&[&str]] = &[
            &["castforge", "opt", "--bytecode-version", "4"],
            &["castforge", "parse", "--bytecode-version", "4"],
            &[
                "castforge",
                "import",
                "model.gguf",
                "--bytecode-version",
                "4",
            ],
            &["castforge", "link", "a.mlir", "--bytecode-version", "4"],
            &[
                "castforge",
                "reduce",
                "--test",
                "true",
                "--bytecode-version",
                "4",
            ],
        ];
        for argv in cases {
            let err = Cli::try_parse_from(*argv)
                .err()
                .expect("--bytecode-version without --emit-bytecode must fail");
            let msg = err.to_string();
            assert!(
                msg.contains("--emit-bytecode"),
                "expected missing --emit-bytecode error for {argv:?}, got: {msg}"
            );
        }

        let parsed = Cli::try_parse_from([
            "castforge",
            "link",
            "a.mlir",
            "--emit-bytecode",
            "--bytecode-version",
            "4",
        ])
        .expect("link with --emit-bytecode --bytecode-version 4 should parse");
        match parsed.command {
            Commands::Link { bytecode, .. } => {
                assert!(bytecode.emit_bytecode);
                assert_eq!(bytecode.bytecode_version, Some(4));
            }
            _ => panic!("expected Commands::Link"),
        }
    }

    #[test]
    fn test_flattened_output_split_marker_requires_split_input_file() {
        for subcmd in ["opt", "run", "parse"] {
            let err = Cli::try_parse_from(["castforge", subcmd, "--output-split-marker", "###"])
                .err()
                .expect("--output-split-marker without --split-input-file must fail");
            let msg = err.to_string();
            assert!(
                msg.contains("--split-input-file"),
                "expected missing --split-input-file error for {subcmd}, got: {msg}"
            );
        }

        let parsed = Cli::try_parse_from([
            "castforge",
            "parse",
            "--split-input-file",
            "--output-split-marker=---",
        ])
        .expect("parse with split-input flags should parse");
        match parsed.command {
            Commands::Parse { split_input, .. } => {
                assert_eq!(split_input.split_input_file.as_deref(), Some("// -----"));
                assert_eq!(split_input.output_split_marker.as_deref(), Some("---"));
            }
            _ => panic!("expected Commands::Parse"),
        }
    }

    #[test]
    fn test_flattened_mlir_print_and_resource_args_defaults_and_overrides() {
        let opt_cli = Cli::try_parse_from([
            "castforge",
            "opt",
            "--generic",
            "--locations",
            "--emit-bytecode",
            "--bytecode-version",
            "5",
            "--emit-resources=always",
            "--max-inline-resource-bytes",
            "1024",
        ])
        .expect("opt with flattened MlirPrintArgs flags should parse");
        match opt_cli.command {
            Commands::Opt(args) => {
                let mlir_print = &args.mlir_print;
                assert!(mlir_print.generic);
                assert!(mlir_print.locations);
                assert!(mlir_print.bytecode.emit_bytecode);
                assert_eq!(mlir_print.bytecode.bytecode_version, Some(5));
                assert_eq!(
                    mlir_print.resources.emit_resources,
                    EmitResourcesArg::Always
                );
                assert_eq!(mlir_print.resources.max_inline_resource_bytes, 1024);
            }
            _ => panic!("expected Commands::Opt"),
        }

        let reduce_cli = Cli::try_parse_from(["castforge", "reduce", "--test", "true"])
            .expect("reduce with default resource and bytecode args should parse");
        match reduce_cli.command {
            Commands::Reduce(args) => {
                let resources = &args.resources;
                let bytecode = &args.bytecode;
                assert_eq!(resources.emit_resources, EmitResourcesArg::Auto);
                assert_eq!(
                    resources.max_inline_resource_bytes,
                    DEFAULT_MAX_INLINE_RESOURCE_BYTES
                );
                assert!(!bytecode.emit_bytecode);
                assert_eq!(bytecode.bytecode_version, None);
            }
            _ => panic!("expected Commands::Reduce"),
        }
    }

    #[test]
    fn test_serve_subcommand_defaults_and_validation() {
        let parsed = Cli::try_parse_from(["castforge", "serve", "--model", "model.so"])
            .expect("serve with required --model should parse");
        match parsed.command {
            Commands::Serve(args) => {
                assert_eq!(args.model, Some(PathBuf::from("model.so")));
                assert_eq!(args.model_repository, None);
                assert_eq!(args.metadata, None);
                assert_eq!(args.model_control_mode, ModelControlModeArg::None);
                assert!(!args.exit_on_error);
                assert_eq!(args.host, "127.0.0.1");
                assert_eq!(args.port, 8080);
                assert_eq!(args.workers, None);
                assert_eq!(args.max_body_bytes, DEFAULT_SERVE_MAX_BODY_BYTES);
                assert_eq!(
                    args.keep_alive_timeout_secs,
                    DEFAULT_SERVE_KEEP_ALIVE_TIMEOUT_SECS
                );
                assert_eq!(
                    args.max_keep_alive_requests,
                    DEFAULT_SERVE_MAX_KEEP_ALIVE_REQUESTS
                );
                assert_eq!(args.cors_allow_origin, None);
                assert!(args.api_keys.is_empty());
                assert_eq!(args.api_key_file, None);
                #[cfg(feature = "serving")]
                assert_eq!(
                    args.max_body_bytes,
                    castforge_serving::DEFAULT_MAX_BODY_BYTES
                );
            }
            _ => panic!("expected Commands::Serve"),
        }

        let custom = Cli::try_parse_from([
            "castforge",
            "serve",
            "--model",
            "m.so",
            "--metadata",
            "m.json",
            "--host",
            "0.0.0.0",
            "--port",
            "9090",
            "--workers",
            "4",
            "--max-body-bytes",
            "2048",
            "--keep-alive-timeout-secs",
            "0",
            "--max-keep-alive-requests",
            "50",
            "--cors-allow-origin",
            "https://app.example.com",
            "--api-key",
            "sk-1",
            "--api-key",
            "sk-2",
            "--api-key-file",
            "keys.txt",
        ])
        .expect("serve with explicit options should parse");
        match custom.command {
            Commands::Serve(args) => {
                assert_eq!(args.model, Some(PathBuf::from("m.so")));
                assert_eq!(args.model_repository, None);
                assert_eq!(args.metadata, Some(PathBuf::from("m.json")));
                assert_eq!(args.model_control_mode, ModelControlModeArg::None);
                assert_eq!(args.host, "0.0.0.0");
                assert_eq!(args.port, 9090);
                assert_eq!(args.workers, Some(4));
                assert_eq!(args.max_body_bytes, 2048);
                assert_eq!(args.keep_alive_timeout_secs, 0);
                assert_eq!(args.max_keep_alive_requests, 50);
                assert_eq!(
                    args.cors_allow_origin.as_deref(),
                    Some("https://app.example.com")
                );
                assert_eq!(args.api_keys, vec!["sk-1".to_string(), "sk-2".to_string()]);
                assert_eq!(args.api_key_file, Some(PathBuf::from("keys.txt")));
            }
            _ => panic!("expected Commands::Serve"),
        }

        assert!(
            Cli::try_parse_from(["castforge", "serve", "--model", "m.so", "--workers", "0"])
                .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--max-body-bytes",
                "0"
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--cors-allow-origin",
                "https://bad.example\r\nX-Injected: 1"
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--cors-allow-origin",
                "   "
            ])
            .is_err()
        );

        // Model repository mode + explicit control mode + --exit-on-error
        let repo = Cli::try_parse_from([
            "castforge",
            "serve",
            "--model-repository",
            "/srv/models",
            "--model-control-mode",
            "explicit",
            "--exit-on-error",
        ])
        .expect("serve with --model-repository should parse");
        match repo.command {
            Commands::Serve(args) => {
                assert_eq!(args.model, None);
                assert_eq!(args.model_repository, Some(PathBuf::from("/srv/models")));
                assert_eq!(args.metadata, None);
                assert_eq!(args.model_control_mode, ModelControlModeArg::Explicit);
                assert_eq!(
                    args.model_version_policy,
                    ModelVersionPolicyArg::Latest { num_versions: 1 }
                );
                assert!(args.exit_on_error);
            }
            _ => panic!("expected Commands::Serve"),
        }

        // --model-version-policy variants parse cleanly with --model-repository
        for (raw, expected) in [
            ("latest", ModelVersionPolicyArg::Latest { num_versions: 1 }),
            (
                "latest:3",
                ModelVersionPolicyArg::Latest { num_versions: 3 },
            ),
            ("all", ModelVersionPolicyArg::All),
            (
                "specific:3,1,3",
                ModelVersionPolicyArg::Specific(vec![1, 3]),
            ),
        ] {
            let parsed = Cli::try_parse_from([
                "castforge",
                "serve",
                "--model-repository",
                "/srv/models",
                "--model-version-policy",
                raw,
            ])
            .expect("valid --model-version-policy should parse");
            match parsed.command {
                Commands::Serve(args) => assert_eq!(args.model_version_policy, expected),
                _ => panic!("expected Commands::Serve"),
            }
        }

        // Invalid --model-version-policy values -> error
        for bad in [
            "",
            "latest:",
            "latest:0",
            "latest:-1",
            "specific:",
            "specific:0",
            "specific:1,,2",
            "unknown",
        ] {
            assert!(
                Cli::try_parse_from([
                    "castforge",
                    "serve",
                    "--model-repository",
                    "/srv/models",
                    "--model-version-policy",
                    bad,
                ])
                .is_err(),
                "expected `{bad}` to be rejected"
            );
        }

        // --model-version-policy with --model -> error
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--model-version-policy",
                "all",
            ])
            .is_err()
        );

        // --exit-on-error without --model-repository -> error
        assert!(
            Cli::try_parse_from(["castforge", "serve", "--model", "m.so", "--exit-on-error"])
                .is_err()
        );

        // Poll control mode leaves --repository-poll-secs unset (resolved to default 15s) and
        // accepts custom positive --repository-poll-secs
        let poll_default = Cli::try_parse_from([
            "castforge",
            "serve",
            "--model-repository",
            "/srv/models",
            "--model-control-mode",
            "poll",
        ])
        .expect("serve with poll mode should parse");
        match poll_default.command {
            Commands::Serve(args) => {
                assert_eq!(args.model_control_mode, ModelControlModeArg::Poll);
                assert_eq!(args.repository_poll_secs, None);
            }
            _ => panic!("expected Commands::Serve"),
        }

        let poll_custom = Cli::try_parse_from([
            "castforge",
            "serve",
            "--model-repository",
            "/srv/models",
            "--model-control-mode",
            "poll",
            "--repository-poll-secs",
            "3",
        ])
        .expect("serve with custom --repository-poll-secs should parse");
        match poll_custom.command {
            Commands::Serve(args) => {
                assert_eq!(args.model_control_mode, ModelControlModeArg::Poll);
                assert_eq!(args.repository_poll_secs, Some(3));
            }
            _ => panic!("expected Commands::Serve"),
        }

        // --model-control-mode with --model -> error
        for mode in ["none", "explicit", "poll"] {
            assert!(
                Cli::try_parse_from([
                    "castforge",
                    "serve",
                    "--model",
                    "m.so",
                    "--model-control-mode",
                    mode,
                ])
                .is_err(),
                "--model-control-mode {mode} with --model must fail"
            );
        }

        // --max-batch-size with --model-repository -> error
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model-repository",
                "/srv/models",
                "--max-batch-size",
                "4",
            ])
            .is_err(),
            "--max-batch-size with --model-repository must fail"
        );

        // --repository-poll-secs 0 -> error
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model-repository",
                "/srv/models",
                "--model-control-mode",
                "poll",
                "--repository-poll-secs",
                "0",
            ])
            .is_err()
        );

        // --repository-poll-secs with --model -> error
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--repository-poll-secs",
                "5",
            ])
            .is_err()
        );

        let batched = Cli::try_parse_from([
            "castforge",
            "serve",
            "--model",
            "m.so",
            "--max-batch-size",
            "16",
            "--max-batch-delay-us",
            "2000",
            "--preferred-batch-size",
            "4",
            "--preferred-batch-size",
            "8",
        ])
        .expect("serve with dynamic batching flags should parse");
        match batched.command {
            Commands::Serve(args) => {
                assert_eq!(args.max_batch_size, Some(16));
                assert_eq!(args.max_batch_delay_us, Some(2000));
                assert_eq!(args.preferred_batch_sizes, vec![4, 8]);
            }
            _ => panic!("expected Commands::Serve"),
        }

        // Neither --model nor --model-repository parses at clap level (validated post-merge with
        // castforge.toml [serve]).
        assert!(Cli::try_parse_from(["castforge", "serve"]).is_ok());

        // Both --model and --model-repository -> error
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--model-repository",
                "/srv/models"
            ])
            .is_err()
        );

        // Invalid batching CLI flag combinations must fail parsing.
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--max-batch-size",
                "0"
            ])
            .is_err()
        );

        // --metadata with --model-repository -> error
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model-repository",
                "/srv/models",
                "--metadata",
                "m.json"
            ])
            .is_err()
        );
        // Cross-field batching flags without --max-batch-size parse at clap level so
        // [serve].max_batch_size can satisfy them (validated post-merge).
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--max-batch-delay-us",
                "1000"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--preferred-batch-size",
                "4"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--max-batch-size",
                "8",
                "--preferred-batch-size",
                "0"
            ])
            .is_err()
        );
    }

    #[test]
    fn test_codegen_sysroot_linker_and_passthrough_flags_parse() {
        let parsed = Cli::try_parse_from([
            "castforge",
            "codegen",
            "model.mlir",
            "-t",
            "lib",
            "--cc",
            "clang",
            "--target-triple",
            "aarch64-unknown-linux-gnu",
            "--sysroot",
            "/opt/arm64-sysroot",
            "--linker",
            "lld",
            "--cflag",
            "--gcc-toolchain=/opt/gcc-arm",
            "--cflag",
            "-fno-omit-frame-pointer",
            "--ldflag",
            "-Wl,-rpath,$ORIGIN",
            "--ldflag",
            "-L/opt/libs",
            "-o",
            "libmodel.so",
        ])
        .expect("codegen with sysroot, linker, repeated cflag and ldflag should parse");

        match parsed.command {
            Commands::Codegen(args) => {
                assert_eq!(args.target, "lib");
                assert_eq!(args.cc.as_deref(), Some("clang"));
                assert_eq!(
                    args.target_triple.as_deref(),
                    Some("aarch64-unknown-linux-gnu")
                );
                assert_eq!(args.sysroot.as_deref(), Some("/opt/arm64-sysroot"));
                assert_eq!(args.linker.as_deref(), Some("lld"));
                assert_eq!(
                    args.cflag,
                    vec![
                        "--gcc-toolchain=/opt/gcc-arm".to_string(),
                        "-fno-omit-frame-pointer".to_string(),
                    ]
                );
                assert_eq!(
                    args.ldflag,
                    vec!["-Wl,-rpath,$ORIGIN".to_string(), "-L/opt/libs".to_string()]
                );
                assert_eq!(args.output, Some(PathBuf::from("libmodel.so")));
            }
            _ => panic!("expected Commands::Codegen"),
        }

        // Verify `=` syntax with hyphen-prefixed flag values as well
        let eq_parsed = Cli::try_parse_from([
            "castforge",
            "codegen",
            "model.mlir",
            "-t",
            "lib",
            "--sysroot=/opt/sysroot",
            "--linker=/usr/bin/ld.lld",
            "--cflag=-DFOO=1",
            "--ldflag=-Wl,-rpath,/usr/lib",
        ])
        .expect("codegen with equals syntax should parse");
        match eq_parsed.command {
            Commands::Codegen(args) => {
                assert_eq!(args.sysroot.as_deref(), Some("/opt/sysroot"));
                assert_eq!(args.linker.as_deref(), Some("/usr/bin/ld.lld"));
                assert_eq!(args.cflag, vec!["-DFOO=1".to_string()]);
                assert_eq!(args.ldflag, vec!["-Wl,-rpath,/usr/lib".to_string()]);
            }
            _ => panic!("expected Commands::Codegen"),
        }
    }

    #[test]
    fn test_codegen_linker_help_text_describes_clang_and_gcc_behavior() {
        use clap::CommandFactory;
        let mut cmd = Cli::command();
        let codegen = cmd
            .find_subcommand_mut("codegen")
            .expect("codegen subcommand");
        let help = codegen.render_long_help().to_string();
        assert!(
            help.contains("--linker <NAME_OR_PATH>"),
            "expected NAME_OR_PATH in help:\n{help}"
        );
        assert!(
            help.contains("-fuse-ld=<name>")
                && help.contains("--ld-path=<path>")
                && help.contains("-B"),
            "expected Clang and GCC linker behavior in help:\n{help}"
        );
    }

    #[test]
    fn test_serve_metrics_flag_defaults_and_overrides() {
        let default_cli =
            Cli::try_parse_from(["castforge", "serve", "--model", "m.so"]).expect("default serve");
        match default_cli.command {
            Commands::Serve(args) => assert!(args.metrics),
            _ => panic!("expected Commands::Serve"),
        }

        let explicit_true =
            Cli::try_parse_from(["castforge", "serve", "--model", "m.so", "--metrics"])
                .expect("serve --metrics");
        match explicit_true.command {
            Commands::Serve(args) => assert!(args.metrics),
            _ => panic!("expected Commands::Serve"),
        }

        let explicit_false =
            Cli::try_parse_from(["castforge", "serve", "--model", "m.so", "--metrics=false"])
                .expect("serve --metrics=false");
        match explicit_false.command {
            Commands::Serve(args) => assert!(!args.metrics),
            _ => panic!("expected Commands::Serve"),
        }

        let dedicated_port = Cli::try_parse_from([
            "castforge",
            "serve",
            "--model",
            "m.so",
            "--metrics-port",
            "8002",
        ])
        .expect("serve --metrics-port");
        match dedicated_port.command {
            Commands::Serve(args) => {
                assert!(args.metrics);
                assert_eq!(args.metrics_port, Some(8002));
                assert_eq!(args.metrics_address, None);
            }
            _ => panic!("expected Commands::Serve"),
        }

        let dedicated_addr = Cli::try_parse_from([
            "castforge",
            "serve",
            "--model",
            "m.so",
            "--metrics-port",
            "0",
            "--metrics-address",
            "127.0.0.1",
        ])
        .expect("serve --metrics-port --metrics-address");
        match dedicated_addr.command {
            Commands::Serve(args) => {
                assert_eq!(args.metrics_port, Some(0));
                assert_eq!(args.metrics_address.as_deref(), Some("127.0.0.1"));
            }
            _ => panic!("expected Commands::Serve"),
        }

        // --metrics-address without --metrics-port parses at clap level so
        // [serve].metrics_port can satisfy it (validated post-merge).
        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--metrics-address",
                "127.0.0.1",
            ])
            .is_ok(),
            "--metrics-address without --metrics-port is validated post-merge"
        );
    }

    #[test]
    fn test_serve_access_log_flags_defaults_overrides_and_validation() {
        let default_cli =
            Cli::try_parse_from(["castforge", "serve", "--model", "m.so"]).expect("default serve");
        match default_cli.command {
            Commands::Serve(args) => {
                assert!(args.access_log);
                assert_eq!(args.log_format, None);
                assert!(!args.access_log_health);
            }
            _ => panic!("expected Commands::Serve"),
        }

        let overridden = Cli::try_parse_from([
            "castforge",
            "serve",
            "--model",
            "m.so",
            "--log-format",
            "json",
            "--access-log-health",
        ])
        .expect("serve access log overrides");
        match overridden.command {
            Commands::Serve(args) => {
                assert!(args.access_log);
                assert_eq!(args.log_format, Some(LogFormatArg::Json));
                assert!(args.access_log_health);
            }
            _ => panic!("expected Commands::Serve"),
        }

        let disabled = Cli::try_parse_from([
            "castforge",
            "serve",
            "--model",
            "m.so",
            "--access-log=false",
            "--access-log-health=false",
        ])
        .expect("serve with disabled access log and explicit health=false");
        match disabled.command {
            Commands::Serve(args) => {
                assert!(!args.access_log);
                assert_eq!(args.log_format, None);
                assert!(!args.access_log_health);
            }
            _ => panic!("expected Commands::Serve"),
        }

        assert!(
            Cli::try_parse_from([
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--log-format",
                "xml",
            ])
            .is_err(),
            "invalid --log-format value must be rejected"
        );
    }

    #[test]
    fn test_global_config_and_no_config_flags() {
        let before = Cli::try_parse_from([
            "castforge",
            "--config",
            "proj.toml",
            "codegen",
            "model.mlir",
        ])
        .expect("--config before subcommand");
        assert_eq!(before.config, Some(PathBuf::from("proj.toml")));
        assert!(!before.no_config);

        let after = Cli::try_parse_from(["castforge", "bench", "model.mlir", "-c", "proj.toml"])
            .expect("-c after subcommand");
        assert_eq!(after.config, Some(PathBuf::from("proj.toml")));
        assert!(!after.no_config);

        let no_cfg = Cli::try_parse_from(["castforge", "profile", "model.mlir", "--no-config"])
            .expect("--no-config after subcommand");
        assert_eq!(no_cfg.config, None);
        assert!(no_cfg.no_config);

        assert!(
            Cli::try_parse_from([
                "castforge",
                "--config",
                "proj.toml",
                "--no-config",
                "opt",
                "model.mlir",
            ])
            .is_err(),
            "--config and --no-config before subcommand must conflict"
        );
        assert!(
            Cli::try_parse_from([
                "castforge",
                "opt",
                "model.mlir",
                "--config",
                "proj.toml",
                "--no-config",
            ])
            .is_err(),
            "--config and --no-config after subcommand must conflict"
        );
    }
}
