//! Builder for composable A-to-B [`TranslatorChain`] pipelines (`castforge chain` / `pipe`).

use crate::codegen::{
    AutotuneScheduleTranslator, CHeaderTranslator, CodegenTarget, CodegenTranslator, GemmLoopOrder,
    HardwareRoofline, MemoryPlanTranslator, NativeCompileOptions, NativeEmitFormat,
    OptimizeLoopIrPass, OptimizeLoopIrTranslator, RooflineReportTranslator, SharedLibTranslator,
    SimdIsa, TargetConfig, TensorToLoopTranslator, validate_workgroup_size,
};
use crate::ir::viz::{IrDiffTranslator, SnapshotIrTranslator, VizFormat, VizTranslator};
use crate::ir::{
    BytecodeWriteOptions, DEFAULT_BYTECODE_VERSION, GgmlType, GgufExportOptions, GgufExportPreset,
    GgufExportTranslator, GgufImportTranslator, GgufTensorTypeOverride, HfConfigImportTranslator,
    MAX_BYTECODE_VERSION, MIN_BYTECODE_VERSION, MlirBytecodeParseTranslator,
    MlirBytecodeWriteTranslator, MlirParseTranslator, MlirPrintTranslator,
    OnnxBinaryExportTranslator, OnnxBinaryImportTranslator, OnnxExportTranslator,
    OnnxImportTranslator, Payload, PrintOptions, SafetensorsExportTranslator,
    SafetensorsImportTranslator, Translator, TranslatorChain,
};
use crate::passes::{OptionParser, PassRegistry, parse_pass_spec_item, split_pipeline_spec};
use anyhow::{Context, Result};
use std::path::PathBuf;

/// Translator stage that loads a `.safetensors` file or sharded `.safetensors.index.json`
/// manifest into `Module::tensor_store` (`Ir -> Ir`).
pub struct LoadWeightsTranslator {
    pub path: PathBuf,
}

impl Translator for LoadWeightsTranslator {
    fn name(&self) -> &str {
        "load-weights"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "ir"
    }

    fn translate(&mut self, input: Payload) -> Result<Payload> {
        let mut module = input.into_ir()?;
        module
            .tensor_store
            .load_safetensors_path(&self.path)
            .with_context(|| format!("Failed to load weights {}", self.path.display()))?;
        Ok(Payload::from_ir(module))
    }
}

/// CLI wrapper around [`GgufExportTranslator`] that surfaces GGUF export fallback notes and
/// `[castforge:warn]` diagnostics (unmatched overrides, zero-K-quant imatrix) during `chain`.
struct ChainGgufExportTranslator {
    inner: GgufExportTranslator,
}

impl Translator for ChainGgufExportTranslator {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn input_kind(&self) -> &'static str {
        self.inner.input_kind()
    }

    fn output_kind(&self) -> &'static str {
        self.inner.output_kind()
    }

    fn translate(&mut self, input: Payload) -> Result<Payload> {
        let (payload, report) = self.inner.translate_with_report(input)?;
        crate::cli::commands::warn_gguf_export_fallbacks(&report);
        Ok(payload)
    }
}

/// Strictly validates and parses a [`CodegenTarget`] name, returning an error on unknown targets.
pub(crate) fn parse_codegen_target_strict(s: &str) -> Result<CodegenTarget> {
    CodegenTarget::try_parse(s)
}

/// Strictly validates and parses a [`VizFormat`] name, returning an error on unknown formats.
pub(crate) fn parse_viz_format_strict(s: &str) -> Result<VizFormat> {
    match s.trim().to_ascii_lowercase().as_str() {
        "mermaid" | "mmd" => Ok(VizFormat::Mermaid),
        "dot" | "graphviz" => Ok(VizFormat::Dot),
        "json" => Ok(VizFormat::Json),
        "html" | "timeline" => Ok(VizFormat::Html),
        other => {
            let suggestions =
                crate::suggest::closest_matches(other, ["mermaid", "dot", "json", "html"], 3);
            let hint = crate::suggest::format_did_you_mean(&suggestions);
            anyhow::bail!(
                "Unknown visualization format `{other}` \
                 (expected: mermaid, dot, json, or html).{hint}"
            );
        }
    }
}

/// Strictly validates a hardware architecture profile name.
pub(crate) fn validate_arch_profile(arch: &str) -> Result<()> {
    TargetConfig::try_for_arch(arch).map(|_| ()).map_err(|e| {
        anyhow::anyhow!("{e} Run `castforge list-targets` to see valid `--arch` profiles.")
    })
}

/// Strictly validates and parses a [`GemmLoopOrder`] string.
pub(crate) fn parse_loop_order_strict(s: &str) -> Result<GemmLoopOrder> {
    GemmLoopOrder::try_parse(s)
}

/// Strictly validates and parses a register tile specification (`N` for `NxN`, or `MxN`).
pub(crate) fn parse_reg_tile_strict(s: &str) -> Result<(usize, usize)> {
    let trimmed = s.trim();
    if let Some((m_str, n_str)) = trimmed.split_once(['x', 'X']) {
        let mr = m_str.trim().parse::<usize>().map_err(|_| {
            anyhow::anyhow!(
                "Invalid register tile `{s}` (expected `N` for square NxN or `MxN`, e.g. `2` or \
                 `2x4`)"
            )
        })?;
        let nr = n_str.trim().parse::<usize>().map_err(|_| {
            anyhow::anyhow!(
                "Invalid register tile `{s}` (expected `N` for square NxN or `MxN`, e.g. `2` or \
                 `2x4`)"
            )
        })?;
        Ok((mr, nr))
    } else {
        let n = trimmed.parse::<usize>().map_err(|_| {
            anyhow::anyhow!(
                "Invalid register tile `{s}` (expected `N` for square NxN or `MxN`, e.g. `2` or \
                 `2x4`)"
            )
        })?;
        Ok((n, n))
    }
}

/// Strictly validates and parses a [`SimdIsa`] string.
pub(crate) fn parse_simd_isa_strict(s: &str) -> Result<SimdIsa> {
    SimdIsa::try_parse(s)
}

fn parse_chain_flag_list(raw: Option<String>) -> Vec<String> {
    let Some(raw) = raw else {
        return Vec::new();
    };
    if raw.contains(';') {
        raw.split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect()
    } else {
        raw.split_whitespace().map(str::to_string).collect()
    }
}

/// Parses a `|`- or `,`-delimited translator chain specification into a validated
/// [`TranslatorChain`], returning `(chain, initial_input_kind, final_output_kind)`.
pub fn build_translator_chain(
    registry: &PassRegistry,
    spec: &str,
) -> Result<(TranslatorChain, &'static str, &'static str)> {
    build_translator_chain_with_weights(registry, spec, None)
}

/// Parses a translator chain specification and optionally injects a [`LoadWeightsTranslator`]
/// right after the initial frontend import/parse stage.
pub fn build_translator_chain_with_weights(
    registry: &PassRegistry,
    spec: &str,
    weights: Option<PathBuf>,
) -> Result<(TranslatorChain, &'static str, &'static str)> {
    build_translator_chain_with_input(registry, spec, weights, None)
}

/// Parses a translator chain specification, optionally injects a [`LoadWeightsTranslator`] right
/// after the initial frontend import/parse stage, and attaches `input_path` to index-0 binary
/// import stages when `input_path` points to a real file on disk (neither `None` nor `"-"`).
pub fn build_translator_chain_with_input(
    registry: &PassRegistry,
    spec: &str,
    weights: Option<PathBuf>,
    input_path: Option<PathBuf>,
) -> Result<(TranslatorChain, &'static str, &'static str)> {
    let mut chain = TranslatorChain::new();
    let items: Vec<&str> = split_pipeline_spec(spec)
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if items.is_empty() {
        anyhow::bail!("Empty translator chain specification");
    }

    let disk_input_path = input_path.filter(|p| p.as_os_str() != "-");

    let (first_name, _) = parse_pass_spec_item(items[0])?;
    let starts_with_frontend = matches!(
        first_name.as_str(),
        "parse-mlir"
            | "parse"
            | "parse-mlirbc"
            | "import-mlirbc"
            | "import-onnx"
            | "import-onnx-bytes"
            | "import-gguf"
            | "import-safetensors"
            | "import-hf-config"
    );
    let mut first_in = "text";
    if !starts_with_frontend {
        chain.push(Box::new(MlirParseTranslator));
        if let Some(w_path) = weights.clone() {
            chain.push(Box::new(LoadWeightsTranslator { path: w_path }));
        }
    }

    let mut last_out = "ir";
    for (idx, item) in items.iter().enumerate() {
        let (name, opts) = parse_pass_spec_item(item)?;
        match name.as_str() {
            "parse-mlir" | "parse" => {
                OptionParser::new(&name, &opts).finish()?;
                if idx == 0 {
                    first_in = "text";
                }
                chain.push(Box::new(MlirParseTranslator));
                if idx == 0
                    && let Some(w_path) = weights.clone()
                {
                    chain.push(Box::new(LoadWeightsTranslator { path: w_path }));
                }
                last_out = "ir";
            }
            "parse-mlirbc" | "import-mlirbc" => {
                OptionParser::new(&name, &opts).finish()?;
                if idx == 0 {
                    first_in = "bytes";
                }
                chain.push(Box::new(MlirBytecodeParseTranslator));
                if idx == 0
                    && let Some(w_path) = weights.clone()
                {
                    chain.push(Box::new(LoadWeightsTranslator { path: w_path }));
                }
                last_out = "ir";
            }
            "import-onnx" => {
                OptionParser::new(&name, &opts).finish()?;
                if idx == 0 {
                    first_in = "text";
                }
                chain.push(Box::new(OnnxImportTranslator));
                if idx == 0
                    && let Some(w_path) = weights.clone()
                {
                    chain.push(Box::new(LoadWeightsTranslator { path: w_path }));
                }
                last_out = "ir";
            }
            "import-onnx-bytes" => {
                OptionParser::new(&name, &opts).finish()?;
                let source_path = if idx == 0 {
                    first_in = "bytes";
                    disk_input_path.clone()
                } else {
                    None
                };
                chain.push(Box::new(OnnxBinaryImportTranslator { source_path }));
                if idx == 0
                    && let Some(w_path) = weights.clone()
                {
                    chain.push(Box::new(LoadWeightsTranslator { path: w_path }));
                }
                last_out = "ir";
            }
            "import-hf-config" => {
                OptionParser::new(&name, &opts).finish()?;
                if idx == 0 {
                    first_in = "text";
                }
                chain.push(Box::new(HfConfigImportTranslator));
                if idx == 0
                    && let Some(w_path) = weights.clone()
                {
                    chain.push(Box::new(LoadWeightsTranslator { path: w_path }));
                }
                last_out = "ir";
            }
            "import-gguf" => {
                OptionParser::new(&name, &opts).finish()?;
                let source_path = if idx == 0 {
                    first_in = "bytes";
                    disk_input_path.clone()
                } else {
                    None
                };
                chain.push(Box::new(GgufImportTranslator { source_path }));
                if idx == 0
                    && let Some(w_path) = weights.clone()
                {
                    chain.push(Box::new(LoadWeightsTranslator { path: w_path }));
                }
                last_out = "ir";
            }
            "import-safetensors" => {
                OptionParser::new(&name, &opts).finish()?;
                let source_path = if idx == 0 {
                    first_in = "bytes";
                    disk_input_path.clone()
                } else {
                    None
                };
                chain.push(Box::new(SafetensorsImportTranslator { source_path }));
                if idx == 0
                    && let Some(w_path) = weights.clone()
                {
                    chain.push(Box::new(LoadWeightsTranslator { path: w_path }));
                }
                last_out = "ir";
            }
            "load-weights" => {
                let mut p = OptionParser::new(&name, &opts);
                let path_str = p.required_string(&["path", "file"])?;
                p.finish()?;
                chain.push(Box::new(LoadWeightsTranslator {
                    path: PathBuf::from(path_str),
                }));
                last_out = "ir";
            }
            "export-onnx" => {
                OptionParser::new(&name, &opts).finish()?;
                chain.push(Box::new(OnnxExportTranslator));
                last_out = "text";
            }
            "export-onnx-bytes" => {
                OptionParser::new(&name, &opts).finish()?;
                chain.push(Box::new(OnnxBinaryExportTranslator));
                last_out = "bytes";
            }
            "export-gguf" => {
                let mut p = OptionParser::new(&name, &opts);
                let preset = p.parse_opt(&["type", "preset"], GgufExportPreset::parse)?;
                let pure = p.bool_or(&["pure"], false)?;
                let leave_output_tensor = p.bool_or(&["leave_output_tensor"], false)?;
                let output_tensor_type =
                    p.parse_opt(&["output_tensor_type"], GgmlType::parse_export_target)?;
                let token_embedding_type =
                    p.parse_opt(&["token_embedding_type"], GgmlType::parse_export_target)?;
                let tensor_type_overrides = p
                    .string_opt(&["tensor_type", "tensor_types", "tensor_type_overrides"])
                    .map(|raw| {
                        raw.split(';')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(GgufTensorTypeOverride::parse)
                            .collect::<Result<Vec<_>>>()
                    })
                    .transpose()?
                    .unwrap_or_default();
                let imatrix = p
                    .string_opt(&["imatrix"])
                    .map(|raw| {
                        let trimmed = raw.trim();
                        if trimmed.is_empty() {
                            anyhow::bail!("Option `imatrix` for `export-gguf` cannot be empty");
                        }
                        Ok(PathBuf::from(trimmed))
                    })
                    .transpose()?;
                p.finish()?;
                let options = GgufExportOptions {
                    target_type: None,
                    preset,
                    pure,
                    leave_output_tensor,
                    output_tensor_type,
                    token_embedding_type,
                    tensor_type_overrides,
                    imatrix,
                };
                options.validate()?;
                chain.push(Box::new(ChainGgufExportTranslator {
                    inner: GgufExportTranslator { options },
                }));
                last_out = "bytes";
            }
            "export-safetensors" => {
                OptionParser::new(&name, &opts).finish()?;
                chain.push(Box::new(SafetensorsExportTranslator));
                last_out = "bytes";
            }
            "print-mlir" | "print" => {
                let mut p = OptionParser::new(&name, &opts);
                let generic = p.bool_or(&["generic"], false)?;
                let locations = p.bool_or(&["locations", "print_locations"], false)?;
                p.finish()?;
                chain.push(Box::new(MlirPrintTranslator {
                    options: PrintOptions {
                        generic_form: generic,
                        print_locations: locations,
                        ..PrintOptions::default()
                    },
                }));
                last_out = "text";
            }
            "emit-mlirbc" | "export-mlirbc" => {
                let mut p = OptionParser::new(&name, &opts);
                let version = p
                    .usize_opt(&["version", "bytecode_version"])?
                    .map(|v| v as u64)
                    .unwrap_or(DEFAULT_BYTECODE_VERSION);
                p.finish()?;
                if !(MIN_BYTECODE_VERSION..=MAX_BYTECODE_VERSION).contains(&version) {
                    anyhow::bail!(
                        "Unsupported bytecode version `{version}` in `{name}` \
                         (expected {MIN_BYTECODE_VERSION}..={MAX_BYTECODE_VERSION})"
                    );
                }
                chain.push(Box::new(MlirBytecodeWriteTranslator {
                    options: BytecodeWriteOptions {
                        version,
                        ..BytecodeWriteOptions::default()
                    },
                }));
                last_out = "bytes";
            }
            "lower-to-loops" => {
                let mut p = OptionParser::new(&name, &opts);
                let config = parse_target_config_opts(&mut p)?;
                p.finish()?;
                chain.push(Box::new(TensorToLoopTranslator { config }));
                last_out = "text";
            }
            "optimize-loop-ir" => {
                let mut p = OptionParser::new(&name, &opts);
                let config = parse_target_config_opts(&mut p)?;
                let mut pass = OptimizeLoopIrPass::default();
                if let Some(v) = p.bool_opt(&["fuse", "fuse_loops"])? {
                    pass.fuse_loops = v;
                }
                if let Some(v) = p.bool_opt(&["vectorize"])? {
                    pass.vectorize = v;
                }
                if let Some(n) = p.usize_opt(&["unroll", "unroll_factor"])? {
                    pass.unroll_factor = n.max(1);
                }
                if let Some(v) = p.bool_opt(&["parallel"])? {
                    pass.parallel = v;
                }
                if let Some(v) = p.bool_opt(&["interchange"])? {
                    pass.interchange = v;
                }
                p.finish()?;
                chain.push(Box::new(OptimizeLoopIrTranslator { config, pass }));
                last_out = "text";
            }
            "codegen-header" | "c-header" | "emit-header" => {
                OptionParser::new(&name, &opts).finish()?;
                chain.push(Box::new(CHeaderTranslator));
                last_out = "text";
            }
            "compile-lib" | "shared-lib" => {
                let mut p = OptionParser::new(&name, &opts);
                let (config, arch) = parse_target_config_and_arch_opts(&mut p)?;
                let target_triple = p.string_opt(&["target_triple", "triple"]);
                let target_cpu = p.string_opt(&["target_cpu", "cpu"]);
                let target_features = p.string_opt(&["target_features", "features"]);
                let cc = p.string_opt(&["cc", "compiler"]);
                let ar = p.string_opt(&["ar", "archiver"]);
                let sysroot = p.string_opt(&["sysroot"]);
                let linker = p.string_opt(&["linker"]);
                let cflags_raw = p.string_opt(&["cflags", "cflag"]);
                let ldflags_raw = p.string_opt(&["ldflags", "ldflag"]);
                let emit_format = p
                    .parse_opt(&["emit_format", "format"], NativeEmitFormat::try_parse)?
                    .unwrap_or_default();
                let cache_dir = p.string_opt(&["cache_dir", "cache-dir"]).map(PathBuf::from);
                let no_cache = p.bool_opt(&["no_cache", "no-cache"])?.unwrap_or(false);
                p.finish()?;
                if no_cache && cache_dir.is_some() {
                    anyhow::bail!(
                        "Stage `{name}`: options `no_cache` and `cache_dir` cannot both be set"
                    );
                }
                if ar.is_some() && emit_format != NativeEmitFormat::Static {
                    anyhow::bail!(
                        "Option `ar` applies only to `emit_format=static` \
                         (got `emit_format={}`)",
                        emit_format.as_str()
                    );
                }
                if let Some(ref raw) = sysroot
                    && raw.trim().is_empty()
                {
                    anyhow::bail!("Option `sysroot` must not be empty or whitespace-only");
                }
                if linker.is_some() && emit_format != NativeEmitFormat::Shared {
                    anyhow::bail!(
                        "Option `linker` applies only to `emit_format=shared` \
                         (got `emit_format={}`)",
                        emit_format.as_str()
                    );
                }
                if let Some(ref raw) = linker
                    && raw.trim().is_empty()
                {
                    anyhow::bail!("Option `linker` must not be empty or whitespace-only");
                }
                if ldflags_raw.is_some() && emit_format != NativeEmitFormat::Shared {
                    anyhow::bail!(
                        "Option `ldflags` applies only to `emit_format=shared` \
                         (got `emit_format={}`)",
                        emit_format.as_str()
                    );
                }
                let cflags = parse_chain_flag_list(cflags_raw);
                let ldflags = parse_chain_flag_list(ldflags_raw);
                let options = NativeCompileOptions {
                    arch,
                    target_triple,
                    target_cpu,
                    target_features,
                    cc,
                    ar,
                    sysroot,
                    linker,
                    cflags,
                    ldflags,
                    emit_format,
                    cache_dir,
                    no_cache,
                };
                chain.push(Box::new(SharedLibTranslator { config, options }));
                last_out = "bytes";
            }
            "autotune-schedule" => {
                let mut p = OptionParser::new(&name, &opts);
                let roofline = parse_roofline_opts(&mut p)?;
                let tuning_records = p
                    .string_opt(&["tuning_records", "tuning-records", "records"])
                    .map(PathBuf::from);
                let explicit_target = p.parse_opt(&["target"], parse_codegen_target_strict)?;
                p.finish()?;
                let target = match (&tuning_records, explicit_target) {
                    (None, Some(_)) => {
                        anyhow::bail!(
                            "Stage `autotune-schedule`: option `target` is only valid when \
                             `tuning_records` is set"
                        );
                    }
                    (None, None) => None,
                    (Some(_), Some(t)) => Some(t),
                    (Some(_), None) => match infer_downstream_codegen_target(&items[idx + 1..])? {
                        Some(inferred) => Some(inferred),
                        None => anyhow::bail!(
                            "Stage `autotune-schedule` with `tuning_records` requires an explicit \
                             `target=` option when no downstream `codegen-*` stage is present"
                        ),
                    },
                };
                chain.push(Box::new(AutotuneScheduleTranslator {
                    roofline,
                    tuning_records,
                    target,
                }));
                last_out = "ir";
            }
            "roofline-report" => {
                let mut p = OptionParser::new(&name, &opts);
                let roofline = parse_roofline_opts(&mut p)?;
                p.finish()?;
                chain.push(Box::new(RooflineReportTranslator { roofline }));
                last_out = "text";
            }
            "memory-plan" => {
                OptionParser::new(&name, &opts).finish()?;
                chain.push(Box::new(MemoryPlanTranslator));
                last_out = "text";
            }
            "snapshot-ir" => {
                OptionParser::new(&name, &opts).finish()?;
                chain.push(Box::new(SnapshotIrTranslator));
                last_out = "ir";
            }
            "ir-diff" => {
                OptionParser::new(&name, &opts).finish()?;
                chain.push(Box::new(IrDiffTranslator::default()));
                last_out = "text";
            }
            "codegen" | "codegen-rust" | "codegen-c" | "codegen-wgsl" | "codegen-cuda"
            | "codegen-msl" | "codegen-metal" | "codegen-hip" | "codegen-rocm"
            | "codegen-opencl" | "codegen-cl" => {
                let mut p = OptionParser::new(&name, &opts);
                let default_tgt = codegen_stage_default_target(&name).unwrap_or("rust");
                let tgt_str = p.string_or(&["target"], default_tgt);
                let tgt = parse_codegen_target_strict(&tgt_str)?;
                let cfg = parse_target_config_opts(&mut p)?;
                p.finish()?;
                chain.push(Box::new(CodegenTranslator::with_config(tgt, cfg)));
                last_out = "text";
            }
            "viz" | "viz-mermaid" | "viz-dot" | "viz-json" | "viz-html" => {
                let mut p = OptionParser::new(&name, &opts);
                let default_fmt = match name.as_str() {
                    "viz-dot" => "dot",
                    "viz-json" => "json",
                    "viz-html" => "html",
                    _ => "mermaid",
                };
                let fmt_str = p.string_or(&["format"], default_fmt);
                let fmt = parse_viz_format_strict(&fmt_str)?;
                p.finish()?;
                chain.push(Box::new(VizTranslator { format: fmt }));
                last_out = "text";
            }
            pass_name => {
                let pass = registry.create_pass(pass_name, &opts)?;
                chain.push(Box::new(pass));
                last_out = "ir";
            }
        }
    }

    if last_out == "ir" {
        chain.push(Box::new(MlirPrintTranslator::default()));
        last_out = "text";
    }

    Ok((chain, first_in, last_out))
}

fn codegen_stage_default_target(stage_name: &str) -> Option<&'static str> {
    match stage_name {
        "codegen" | "codegen-rust" => Some("rust"),
        "codegen-c" => Some("c"),
        "codegen-wgsl" => Some("wgsl"),
        "codegen-cuda" => Some("cuda"),
        "codegen-msl" | "codegen-metal" => Some("msl"),
        "codegen-hip" | "codegen-rocm" => Some("hip"),
        "codegen-opencl" | "codegen-cl" => Some("opencl"),
        _ => None,
    }
}

fn infer_downstream_codegen_target(downstream_items: &[&str]) -> Result<Option<CodegenTarget>> {
    for item in downstream_items {
        let (stage_name, stage_opts) = parse_pass_spec_item(item)?;
        if let Some(default_tgt) = codegen_stage_default_target(&stage_name) {
            let tgt_str = stage_opts
                .iter()
                .rev()
                .find(|(k, _)| *k == "target")
                .map(|(_, v)| v.as_str())
                .unwrap_or(default_tgt);
            return Ok(Some(parse_codegen_target_strict(tgt_str)?));
        }
    }
    Ok(None)
}

/// Builds a [`TargetConfig`] from translator stage options (`arch`, `tile_size`, `unroll`, etc.).
fn parse_target_config_opts(p: &mut OptionParser<'_>) -> Result<TargetConfig> {
    Ok(parse_target_config_and_arch_opts(p)?.0)
}

/// Builds a [`TargetConfig`] and preserves the optional raw `arch` profile string.
fn parse_target_config_and_arch_opts(
    p: &mut OptionParser<'_>,
) -> Result<(TargetConfig, Option<String>)> {
    let arch = p.string_opt(&["arch"]);
    let mut cfg = match arch.as_deref() {
        Some(arch_name) => {
            validate_arch_profile(arch_name)?;
            TargetConfig::for_arch(arch_name)
        }
        None => TargetConfig::default(),
    };
    if let Some(n) = p.usize_opt(&["tile_size", "size"])? {
        cfg.tile_m = n;
        cfg.tile_n = n;
        cfg.tile_k = n;
    }
    if let Some(n) = p.u32_opt(&["workgroup_size"])? {
        cfg.wgsl_workgroup_size = validate_workgroup_size(n)?;
    }
    if let Some(order) = p.parse_opt(&["loop_order", "order"], parse_loop_order_strict)? {
        cfg.loop_order = order;
    }
    if let Some(n) = p.usize_opt(&["unroll", "unroll_factor"])? {
        cfg.unroll_factor = n.max(1);
    }
    if let Some(v) = p.bool_opt(&["vectorize"])? {
        cfg.vectorize = v;
    }
    if let Some(v) = p.string_opt(&["reg_tile"]) {
        let (mr, nr) = parse_reg_tile_strict(&v)?;
        cfg.reg_tile_m = mr;
        cfg.reg_tile_n = nr;
    }
    if let Some(v) = p.bool_opt(&["collapse_loops"])? {
        cfg.collapse_loops = v;
    }
    if let Some(v) = p.bool_opt(&["parallel"])? {
        cfg.parallel = v;
        cfg.parallel_explicit = v;
    }
    if let Some(n) = p.usize_opt(&["l2_tile_size"])? {
        cfg.l2_tile_size = n;
    }
    if let Some(n) = p.usize_opt(&["prefetch"])? {
        cfg.prefetch_distance = n;
    }
    if let Some(n) = p.usize_opt(&["split_k"])? {
        cfg.split_k = n.max(1);
    }
    if let Some(v) = p.bool_opt(&["loop_skew"])? {
        cfg.loop_skew = v;
    }
    if let Some(v) = p.bool_opt(&["double_buffer"])? {
        cfg.double_buffer = v;
    }
    if let Some(parsed) = p.parse_opt(&["simd_isa", "isa"], parse_simd_isa_strict)? {
        cfg.simd_isa = parsed;
        cfg.simd_width = parsed.default_lanes().max(1);
    }
    Ok((cfg, arch))
}

/// Builds a [`HardwareRoofline`] from translator stage options (`arch`, `peak_gflops`, etc.).
fn parse_roofline_opts(p: &mut OptionParser<'_>) -> Result<HardwareRoofline> {
    let mut roofline = match p.string_opt(&["arch"]) {
        Some(arch) => {
            validate_arch_profile(&arch)?;
            HardwareRoofline::for_arch(&arch)
        }
        None => HardwareRoofline::default(),
    };
    if let Some(g) = p.f64_opt(&["peak_gflops"])? {
        if !g.is_finite() || g <= 0.0 {
            anyhow::bail!("Invalid peak_gflops `{g}`: must be finite and > 0");
        }
        roofline.peak_gflops = g;
    }
    if let Some(bw) = p.f64_opt(&["peak_bw_gbps", "peak_bandwidth_gbps"])? {
        if !bw.is_finite() || bw <= 0.0 {
            anyhow::bail!("Invalid peak_bw_gbps `{bw}`: must be finite and > 0");
        }
        roofline.peak_bandwidth_gbps = bw;
    }
    Ok(roofline)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::args::{Cli, Commands};
    use clap::Parser;

    #[test]
    fn test_cli_arg_parsing_and_chain_options() {
        let cli = Cli::try_parse_from([
            "castforge",
            "opt",
            "model.mlir",
            "-p",
            "canonicalize",
            "--stats=false",
            "--bisect",
        ])
        .expect("opt flags parse cleanly");
        if let Commands::Opt(args) = cli.command {
            assert!(!args.stats);
            assert!(args.bisect);
        } else {
            panic!("expected Commands::Opt");
        }

        let cli_cg = Cli::try_parse_from([
            "castforge",
            "codegen",
            "model.mlir",
            "--arch",
            "x86_64-avx512",
            "--tile-size",
            "128",
            "--vectorize=false",
            "--autotune",
        ])
        .expect("codegen flags parse cleanly");
        if let Commands::Codegen(args) = cli_cg.command {
            assert_eq!(args.arch.as_deref(), Some("x86_64-avx512"));
            assert_eq!(args.tile_size, Some(128));
            assert_eq!(args.vectorize, Some(false));
            assert!(args.autotune);
        } else {
            panic!("expected Commands::Codegen");
        }

        let reg = PassRegistry::with_builtin_passes();
        let (chain, first_in, last_out) = build_translator_chain(
            &reg,
            "autotune-schedule(arch=nvidia-hopper,peak_gflops=80000) | \
             codegen-c(arch=x86_64-avx512,tile_size=64,unroll=4)",
        )
        .expect("chain builds");
        assert_eq!(first_in, "text");
        assert_eq!(last_out, "text");
        assert_eq!(chain.describe_stages().len(), 3);

        assert!(build_translator_chain(&reg, "codegen(target=invalid_target)").is_err());
        assert!(build_translator_chain(&reg, "viz(format=invalid_format)").is_err());
        assert!(build_translator_chain(&reg, "codegen-c(arch=unknown_arch)").is_err());
        assert!(build_translator_chain(&reg, "codegen-c(loop_order=bad_order)").is_err());
        assert!(build_translator_chain(&reg, "codegen-c(simd_isa=bad_isa)").is_err());
        assert!(build_translator_chain(&reg, "fold-constants(bad_opt=1)").is_err());
        assert!(build_translator_chain(&reg, "codegen-rust(tile_size=abc)").is_err());
        assert!(build_translator_chain(&reg, "codegen-rust(parallel=invalid)").is_err());
        assert!(build_translator_chain(&reg, "codegen-rust(unknown_key=99)").is_err());
        assert!(build_translator_chain(&reg, "print-mlir(generic=flase)").is_err());
        assert!(build_translator_chain(&reg, "print-mlir(extra=1)").is_err());
        assert!(build_translator_chain(&reg, "autotune-schedule(peak_gflops=abc)").is_err());
        assert!(build_translator_chain(&reg, "autotune-schedule(bad=1)").is_err());
        assert!(build_translator_chain(&reg, "optimize-loop-ir(unroll=abc)").is_err());
        assert!(build_translator_chain(&reg, "optimize-loop-ir(fuse=maybe)").is_err());
        assert!(build_translator_chain(&reg, "export-onnx(foo=bar)").is_err());
        assert!(build_translator_chain(&reg, "export-onnx-bytes(foo=bar)").is_err());
        assert!(build_translator_chain(&reg, "import-onnx-bytes(bogus=1)").is_err());

        let (bin_in_chain, bin_first_in, bin_last_out) =
            build_translator_chain(&reg, "import-onnx-bytes | print-mlir")
                .expect("import-onnx-bytes chain builds");
        assert_eq!(bin_first_in, "bytes");
        assert_eq!(bin_last_out, "text");
        assert_eq!(bin_in_chain.describe_stages().len(), 2);

        let (bin_out_chain, exp_first_in, exp_last_out) =
            build_translator_chain(&reg, "export-onnx-bytes")
                .expect("export-onnx-bytes chain builds");
        assert_eq!(exp_first_in, "text");
        assert_eq!(exp_last_out, "bytes");
        assert_eq!(bin_out_chain.describe_stages().len(), 2);
        let cli_opt_cfg = Cli::try_parse_from([
            "castforge",
            "--config",
            "castforge.toml",
            "opt",
            "model.mlir",
            "-p",
            "dce",
        ])
        .expect("opt accepts global --config alongside -p/--passes");
        assert_eq!(cli_opt_cfg.config, Some(PathBuf::from("castforge.toml")));
        match cli_opt_cfg.command {
            Commands::Opt(args) => assert_eq!(args.passes.as_deref(), Some("dce")),
            _ => panic!("expected Commands::Opt"),
        }

        let cli_bench = Cli::try_parse_from([
            "castforge",
            "bench",
            "model.mlir",
            "-t",
            "c",
            "--autotune",
            "--iters",
            "10",
            "--json",
        ])
        .expect("bench parses");
        assert!(matches!(cli_bench.command, Commands::Bench(_)));

        let cli_diff =
            Cli::try_parse_from(["castforge", "diff", "a.mlir", "b.mlir"]).expect("diff parses");
        assert!(matches!(cli_diff.command, Commands::Diff(_)));

        let cli_inspect = Cli::try_parse_from(["castforge", "inspect", "model.mlir", "--json"])
            .expect("inspect parses");
        assert!(matches!(cli_inspect.command, Commands::Inspect { .. }));

        let cli_targets = Cli::try_parse_from(["castforge", "targets", "hopper", "--json"])
            .expect("targets parses");
        assert!(matches!(cli_targets.command, Commands::ListTargets { .. }));

        let cli_passes = Cli::try_parse_from([
            "castforge",
            "list-passes",
            "quantize",
            "-t",
            "-a",
            "-o",
            "passes.txt",
        ])
        .expect("list-passes parses");
        assert!(matches!(cli_passes.command, Commands::ListPasses { .. }));

        let mod_ir = crate::ir::parse_mlir(
            r#"
            module @demo {
              func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {
                %0 = stablehlo.add %x, %x : tensor<2x2xf32>
                func.return %0 : tensor<2x2xf32>
              }
            }
            "#,
        )
        .expect("parse demo mlir");
        let rep = crate::cli::inspect_module(&mod_ir);
        assert_eq!(rep.name, "demo");
        assert_eq!(rep.functions.len(), 1);
        assert_eq!(rep.total_ops, 1);
        assert_eq!(rep.op_histogram.get("stablehlo.add"), Some(&1));

        let pcat = crate::passes::pass_catalog();
        let passes_doc = include_str!("../../docs/PASSES.md");
        assert_eq!(pcat.pass.len(), reg.list().count());
        for (name, desc) in reg.list() {
            let entry = reg
                .catalog_entry(name)
                .unwrap_or_else(|| panic!("missing pass `{name}` in config/passes.toml"));
            assert_eq!(entry.description, desc);
            assert!(
                passes_doc.contains(&format!("`{name}`")),
                "pass `{name}` is missing from docs/PASSES.md"
            );
            let instance = reg
                .create_pass(name, &Default::default())
                .unwrap_or_else(|e| panic!("failed to instantiate `{name}`: {e}"));
            let expected_children: Vec<String> = instance
                .child_passes()
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            assert_eq!(
                entry.child_passes, expected_children,
                "child_passes mismatch for `{name}` in config/passes.toml"
            );
        }

        // PipelineConfig with deny_unknown_fields must reject unknown TOML keys
        assert!(
            crate::passes::PassManager::from_toml_str(&reg, "[settings]\nunknown_setting = true\n")
                .is_err()
        );
        assert!(
            crate::passes::PassManager::from_toml_str(
                &reg,
                "[[pipeline]]\npass = \"cse\"\ntypo_key = 1\n"
            )
            .is_err()
        );

        let tcat = crate::cli::target_catalog();
        assert_eq!(tcat.target.len(), 10);
        assert_eq!(tcat.arch_profile.len(), 11);
        assert_eq!(tcat.translator.len(), 25);
    }

    #[test]
    fn test_phase4_ffi_safetensors_inliner_and_pass_options() {
        use crate::ffi::{castforge_free_string, castforge_optimize_mlir};
        use crate::ir::TensorStore;
        use crate::passes::PassManager;
        use std::ffi::CString;

        let reg = PassRegistry::with_builtin_passes();
        // 1. Unrecognized option on a pass with documented options must return Err
        assert!(PassManager::from_pipeline_str(&reg, "quantize(unknown_opt_xyz=1)").is_err());

        // 2. SafeTensors duplicate key and unaligned F32/F16 byte length rejection
        let make_st = |hdr: &str, body_len: usize| -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            out.extend_from_slice(hdr.as_bytes());
            out.resize(8 + hdr.len() + body_len, 0u8);
            out
        };
        let dup_hdr = concat!(
            r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"#,
            r#""w":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#,
        );
        assert!(TensorStore::from_safetensors_bytes(&make_st(dup_hdr, 8)).is_err());

        let overlap_hdr = concat!(
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"#,
            r#""b":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}"#,
        );
        assert!(TensorStore::from_safetensors_bytes(&make_st(overlap_hdr, 8)).is_err());

        let unaligned_f32_hdr = r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,5]}}"#;
        assert!(TensorStore::from_safetensors_bytes(&make_st(unaligned_f32_hdr, 8)).is_err());

        let unaligned_f16_hdr = r#"{"w":{"dtype":"F16","shape":[1],"data_offsets":[0,3]}}"#;
        assert!(TensorStore::from_safetensors_bytes(&make_st(unaligned_f16_hdr, 4)).is_err());

        // 3. Mutual recursion cycle is safely skipped by inline-calls
        let mut_rec_src = concat!(
            "module @mut_rec {\n",
            "  func.func @a(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
            "    %y = func.call @b(%x) : (tensor<2xf32>) -> tensor<2xf32>\n",
            "    func.return %y : tensor<2xf32>\n",
            "  }\n",
            "  func.func @b(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
            "    %y = func.call @a(%x) : (tensor<2xf32>) -> tensor<2xf32>\n",
            "    func.return %y : tensor<2xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut rec_mod = crate::ir::parse_mlir(mut_rec_src).expect("parse mut_rec");
        let mut pm = PassManager::from_pipeline_str(&reg, "inline-calls").expect("pipeline");
        pm.max_iterations = 8;
        let res = pm.run(&mut rec_mod).expect("run inline-calls");
        assert!(!res[0].changed);

        // 4. FFI zero-initializes output pointers even on error
        let bad_cstr = CString::new("invalid mlir").expect("bad_cstr");
        let spec_cstr = CString::new("cse").expect("spec_cstr");
        let mut out_mlir: *mut std::ffi::c_char = std::ptr::dangling_mut();
        let mut out_tel: *mut std::ffi::c_char = std::ptr::dangling_mut();
        let mut out_err: *mut std::ffi::c_char = std::ptr::null_mut();
        let rc = unsafe {
            castforge_optimize_mlir(
                bad_cstr.as_ptr(),
                spec_cstr.as_ptr(),
                &raw mut out_mlir,
                &raw mut out_tel,
                &raw mut out_err,
            )
        };
        assert_ne!(rc, 0);
        assert!(out_mlir.is_null());
        assert!(out_tel.is_null());
        assert!(!out_err.is_null());
        unsafe {
            castforge_free_string(out_err);
        }

        // 5. FFI ABI version & aliasing output pointer rejection
        assert_eq!(crate::ffi::castforge_abi_version(), 1);
        let good_cstr = CString::new("module {}").expect("good_cstr");
        let mut aliased: *mut std::ffi::c_char = std::ptr::null_mut();
        let alias_rc = unsafe {
            castforge_optimize_mlir(
                good_cstr.as_ptr(),
                spec_cstr.as_ptr(),
                &raw mut aliased,
                std::ptr::null_mut(),
                &raw mut aliased,
            )
        };
        assert_eq!(
            alias_rc,
            crate::ffi::CastForgeStatus::InvalidArgument.as_i32()
        );
        assert!(!aliased.is_null());
        unsafe {
            castforge_free_string(aliased);
        }
    }

    #[test]
    fn test_parse_reg_tile_strict_and_autotune_flags_roundtrip() {
        use crate::cli::args::{Cli, Commands};
        use clap::Parser;

        assert_eq!(parse_reg_tile_strict("0").expect("0"), (0, 0));
        assert_eq!(parse_reg_tile_strict("2").expect("2"), (2, 2));
        assert_eq!(parse_reg_tile_strict("2x4").expect("2x4"), (2, 4));
        assert_eq!(parse_reg_tile_strict("4X2").expect("4X2"), (4, 2));
        assert!(parse_reg_tile_strict("abc").is_err());
        assert!(parse_reg_tile_strict("2x").is_err());
        assert!(parse_reg_tile_strict("2x4x4").is_err());

        let mlir = concat!(
            "module @m {\n",
            "  func.func @f(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {\n",
            "    %c = stablehlo.dot_general %a, %b : ",
            "(tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>\n",
            "    func.return %c : tensor<4x4xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = crate::ir::parse_mlir(mlir).expect("parse mlir");
        let rep = crate::codegen::autotune_module(&module, &HardwareRoofline::default());
        for cand in &rep.candidates {
            let flags = cand.cli_flags();
            let mut argv = vec!["castforge".to_string(), "codegen".to_string()];
            argv.extend(flags.split_whitespace().map(str::to_string));
            let cli = Cli::try_parse_from(&argv).expect("codegen parses autotune flags");
            let Commands::Codegen(args) = cli.command else {
                panic!("expected Commands::Codegen");
            };
            let crate::cli::CodegenArgs {
                tile_size,
                loop_order,
                unroll,
                vectorize,
                reg_tile,
                collapse_loops,
                parallel,
                l2_tile_size,
                prefetch,
                split_k,
                loop_skew,
                double_buffer,
                ..
            } = *args;
            let mut parsed_cfg = TargetConfig::default();
            if let Some(ts) = tile_size {
                parsed_cfg.tile_m = ts;
                parsed_cfg.tile_n = ts;
                parsed_cfg.tile_k = ts;
            }
            if let Some(order) = loop_order {
                parsed_cfg.loop_order = parse_loop_order_strict(&order).expect("loop order");
            }
            if let Some(uf) = unroll {
                parsed_cfg.unroll_factor = uf.max(1);
            }
            if let Some(v) = vectorize {
                parsed_cfg.vectorize = v;
            }
            if let Some(rt) = reg_tile {
                let (mr, nr) = parse_reg_tile_strict(&rt).expect("reg tile");
                parsed_cfg.reg_tile_m = mr;
                parsed_cfg.reg_tile_n = nr;
            }
            if let Some(c) = collapse_loops {
                parsed_cfg.collapse_loops = c;
            }
            if let Some(p) = parallel {
                parsed_cfg.parallel = p;
            }
            if let Some(l2) = l2_tile_size {
                parsed_cfg.l2_tile_size = l2;
            }
            if let Some(pf) = prefetch {
                parsed_cfg.prefetch_distance = pf;
            }
            if let Some(sk) = split_k {
                parsed_cfg.split_k = sk.max(1);
            }
            if let Some(s) = loop_skew {
                parsed_cfg.loop_skew = s;
            }
            if let Some(db) = double_buffer {
                parsed_cfg.double_buffer = db;
            }
            assert_eq!(parsed_cfg, cand.config, "mismatch for flags `{flags}`");
        }
    }

    #[test]
    fn test_load_weights_translator_supports_sharded_safetensors_index() {
        let dir =
            std::env::temp_dir().join(format!("castforge_chain_sharded_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let ty = crate::ir::TensorType::static_shape(&[2], crate::ir::DType::F32);
        let mut s0 = crate::ir::TensorStore::new();
        s0.insert(crate::ir::TensorEntry::from_f32(
            "layer0.weight",
            ty.clone(),
            vec![1.5, 2.5],
        ));
        s0.save_safetensors_file(dir.join("model-00001-of-00002.safetensors"))
            .expect("save shard0");

        let mut s1 = crate::ir::TensorStore::new();
        s1.insert(crate::ir::TensorEntry::from_f32(
            "layer1.weight",
            ty,
            vec![3.5, 4.5],
        ));
        s1.save_safetensors_file(dir.join("model-00002-of-00002.safetensors"))
            .expect("save shard1");

        let index_path = dir.join("model.safetensors.index.json");
        std::fs::write(
            &index_path,
            concat!(
                r#"{"metadata":{},"weight_map":{"#,
                r#""layer0.weight":"model-00001-of-00002.safetensors","#,
                r#""layer1.weight":"model-00002-of-00002.safetensors"}}"#,
            ),
        )
        .expect("write index");

        let module = crate::ir::parse_mlir("module @m {}").expect("parse empty module");
        let mut loader = LoadWeightsTranslator { path: index_path };
        let out = loader
            .translate(Payload::from_ir(module))
            .expect("load sharded weights")
            .into_ir()
            .expect("ir payload");

        assert_eq!(
            out.tensor_store
                .get("layer0.weight")
                .expect("layer0")
                .to_f32_vec()
                .expect("layer0 f32"),
            vec![1.5, 2.5]
        );
        assert_eq!(
            out.tensor_store
                .get("layer1.weight")
                .expect("layer1")
                .to_f32_vec()
                .expect("layer1 f32"),
            vec![3.5, 4.5]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tuning_db_cli_flags_and_autotune_schedule_chain_opts() {
        let cli_auto = Cli::try_parse_from([
            "castforge",
            "autotune",
            "model.mlir",
            "--bench-jit",
            "--target",
            "c",
            "--tuning-db",
            "records.jsonl",
        ])
        .expect("autotune tuning-db flags parse");
        if let Commands::Autotune(args) = cli_auto.command {
            assert!(args.bench_jit);
            assert_eq!(args.target.as_deref(), Some("c"));
            assert_eq!(args.tuning_db, Some(PathBuf::from("records.jsonl")));
        } else {
            panic!("expected Commands::Autotune");
        }

        let cli_cg = Cli::try_parse_from([
            "castforge",
            "codegen",
            "model.mlir",
            "--target",
            "rust",
            "--tuning-records",
            "records.jsonl",
            "--loop-order",
            "nkm",
        ])
        .expect("codegen tuning-records flags parse");
        if let Commands::Codegen(args) = cli_cg.command {
            assert_eq!(args.tuning_records, Some(PathBuf::from("records.jsonl")));
            assert_eq!(args.loop_order.as_deref(), Some("nkm"));
        } else {
            panic!("expected Commands::Codegen");
        }

        let cli_bench = Cli::try_parse_from([
            "castforge",
            "bench",
            "model.mlir",
            "--target",
            "c",
            "--tuning-records",
            "records.jsonl",
        ])
        .expect("bench tuning-records flags parse");
        if let Commands::Bench(args) = cli_bench.command {
            assert_eq!(args.target.as_deref(), Some("c"));
            assert_eq!(args.tuning_records, Some(PathBuf::from("records.jsonl")));
        } else {
            panic!("expected Commands::Bench");
        }

        let cli_auto_cache = Cli::try_parse_from([
            "castforge",
            "autotune",
            "model.mlir",
            "--bench-jit",
            "--tuning-db",
            "records.jsonl",
            "--cache-compile-failures",
        ])
        .expect("autotune --cache-compile-failures parses");
        if let Commands::Autotune(args) = cli_auto_cache.command {
            assert!(args.cache_compile_failures);
        } else {
            panic!("expected Commands::Autotune");
        }

        let reg = PassRegistry::with_builtin_passes();
        assert!(
            build_translator_chain(
                &reg,
                "autotune-schedule(tuning_records=records.jsonl,target=rust) | codegen-rust",
            )
            .is_ok()
        );
        assert!(
            build_translator_chain(
                &reg,
                "autotune-schedule(tuning_records=records.jsonl,target=bogus) | codegen-rust",
            )
            .is_err()
        );

        // target= without tuning_records= is rejected with a clear error.
        let Err(err_no_rec) = build_translator_chain(&reg, "autotune-schedule(target=c)") else {
            panic!("target= without tuning_records= must fail");
        };
        assert!(
            err_no_rec.to_string().contains("tuning_records"),
            "{err_no_rec}"
        );

        // tuning_records= without target= and without downstream codegen-* stage is rejected.
        let Err(err_no_tgt) = build_translator_chain(
            &reg,
            "autotune-schedule(tuning_records=records.jsonl) | print-mlir",
        ) else {
            panic!("tuning_records= without target= or downstream codegen must fail");
        };
        assert!(err_no_tgt.to_string().contains("target="), "{err_no_tgt}");

        // tuning_records= without target= infers CodegenTarget::C from downstream codegen-c.
        let dir =
            std::env::temp_dir().join(format!("castforge_chain_infer_c_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let db_path = dir.join("records.jsonl");
        let sample_mlir = concat!(
            "module @m {\n",
            "  func.func @forward(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {\n",
            "    %c = stablehlo.dot_general %a, %b : ",
            "(tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>\n",
            "    func.return %c : tensor<4x4xf32>\n",
            "  }\n",
            "}\n",
        );
        let parsed = crate::ir::parse_mlir(sample_mlir).expect("parse sample");
        let hash = crate::codegen::compute_workload_hash(&parsed);
        let c_rec = crate::codegen::TuningRecord {
            schema_version: crate::codegen::TUNING_RECORD_SCHEMA_VERSION,
            workload_hash: hash,
            target: CodegenTarget::C,
            roofline: HardwareRoofline::default(),
            config: TargetConfig {
                loop_order: GemmLoopOrder::Nkm,
                ..TargetConfig::default()
            },
            min_latency_ns: Some(9.0),
            avg_latency_ns: Some(10.0),
            status: crate::codegen::AutotuneCandidateStatus::JitVerified,
            recorded_at_unix_s: 1_700_000_000,
        };
        crate::codegen::TuningDatabase::append_record_to_path(&db_path, &c_rec)
            .expect("append c record");

        let spec = format!(
            "autotune-schedule(tuning_records={}) | codegen-c",
            db_path.display()
        );
        let (mut chain, _, _) =
            build_translator_chain(&reg, &spec).expect("infer target=c from codegen-c");
        let out = chain
            .execute(Payload::Text(sample_mlir.to_string()))
            .expect("run chain with inferred C target");
        let c_code = out.into_text().expect("text output");
        assert!(c_code.contains("void forward("), "{c_code}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_weights_translator_single_safetensors_is_lazy() {
        use crate::ir::{DType, Dim, Module, TensorBacking, TensorEntry, TensorStore, TensorType};

        let dir = std::env::temp_dir().join(format!(
            "castforge_chain_lazy_weights_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let st_path = dir.join("weights.safetensors");

        let mut src = TensorStore::new();
        src.insert(TensorEntry::from_f32(
            "w",
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        ));
        src.save_safetensors_file(&st_path)
            .expect("save safetensors");

        let mut translator = LoadWeightsTranslator { path: st_path };
        let out = translator
            .translate(Payload::from_ir(Module::new(Some(
                "chain_test".to_string(),
            ))))
            .expect("translate load-weights");
        let module = out.into_ir().expect("extract module");
        assert_eq!(module.tensor_store.materialized_bytes(), 0);
        assert!(matches!(
            module.tensor_store.get("w").map(|e| &e.backing),
            Some(TensorBacking::ExternalFile { length: 16, .. })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_codegen_cross_compile_cli_and_chain_options() {
        let cli = Cli::try_parse_from([
            "castforge",
            "codegen",
            "model.mlir",
            "-t",
            "lib",
            "--arch",
            "aarch64-neon",
            "--target-triple",
            "aarch64-linux-gnu",
            "--target-cpu",
            "cortex-a76",
            "--target-features",
            "+neon,-fp16",
            "--cc",
            "clang",
            "--ar",
            "llvm-ar",
            "--emit-format",
            "static",
        ])
        .expect("codegen cross-compile flags parse cleanly");
        if let Commands::Codegen(args) = cli.command {
            assert_eq!(args.target, "lib");
            assert_eq!(args.arch.as_deref(), Some("aarch64-neon"));
            assert_eq!(args.target_triple.as_deref(), Some("aarch64-linux-gnu"));
            assert_eq!(args.target_cpu.as_deref(), Some("cortex-a76"));
            assert_eq!(args.target_features.as_deref(), Some("+neon,-fp16"));
            assert_eq!(args.cc.as_deref(), Some("clang"));
            assert_eq!(args.ar.as_deref(), Some("llvm-ar"));
            assert_eq!(args.emit_format.as_deref(), Some("static"));
        } else {
            panic!("expected Commands::Codegen");
        }

        let reg = PassRegistry::with_builtin_passes();
        let (chain, first_in, last_out) = build_translator_chain(
            &reg,
            "compile-lib(arch=x86_64-avx2,target_triple=x86_64-unknown-linux-gnu,\
             target_cpu=skylake,target_features=\"+avx2,+fma\",cc=clang,ar=llvm-ar,\
             emit_format=static)",
        )
        .expect("compile-lib chain options parse cleanly");
        assert_eq!(first_in, "text");
        assert_eq!(last_out, "bytes");
        assert_eq!(chain.describe_stages().len(), 2);

        assert!(build_translator_chain(&reg, "compile-lib(emit_format=bogus)").is_err());
        assert!(build_translator_chain(&reg, "compile-lib(unknown_key=1)").is_err());
        assert!(
            build_translator_chain(&reg, "compile-lib(emit_format=shared,ar=llvm-ar)").is_err()
        );
        assert!(
            build_translator_chain(&reg, "compile-lib(emit_format=object,ar=llvm-ar)").is_err()
        );
        assert!(build_translator_chain(&reg, "compile-lib(cache_dir=/tmp/cf_cache)").is_ok());
        assert!(build_translator_chain(&reg, "compile-lib(no_cache=true)").is_ok());
        assert!(
            build_translator_chain(&reg, "compile-lib(cache_dir=/tmp/cf_cache,no_cache=true)")
                .is_err()
        );
    }

    #[test]
    fn test_compile_lib_and_shared_lib_sysroot_linker_and_passthrough_flags() {
        let reg = PassRegistry::with_builtin_passes();

        for stage in ["compile-lib", "shared-lib"] {
            let spec = format!(
                "{stage}(cc=clang,target_triple=aarch64-unknown-linux-gnu,\
                 sysroot=/opt/arm64-sysroot,linker=lld,\
                 cflags=\"--gcc-toolchain=/opt/gcc-arm -fno-omit-frame-pointer\",\
                 ldflags=\"-Wl,-rpath,$ORIGIN;-L/opt/libs\")"
            );
            let (chain, first_in, last_out) =
                build_translator_chain(&reg, &spec).expect("stage cross flags parse cleanly");
            assert_eq!(first_in, "text");
            assert_eq!(last_out, "bytes");
            assert_eq!(chain.describe_stages().len(), 2);

            // Reject linker and ldflags for emit_format=object and emit_format=static
            for fmt in ["object", "static"] {
                let err_linker =
                    build_translator_chain(&reg, &format!("{stage}(emit_format={fmt},linker=lld)"))
                        .err()
                        .expect("linker must fail for non-shared emit_format");
                let msg_linker = err_linker.to_string();
                assert!(
                    msg_linker.contains("linker") && msg_linker.contains("emit_format=shared"),
                    "unexpected linker error for {stage} ({fmt}): {msg_linker}"
                );

                let err_ldflags = build_translator_chain(
                    &reg,
                    &format!("{stage}(emit_format={fmt},ldflags=\"-L/opt/libs\")"),
                )
                .err()
                .expect("ldflags must fail for non-shared emit_format");
                let msg_ldflags = err_ldflags.to_string();
                assert!(
                    msg_ldflags.contains("ldflags") && msg_ldflags.contains("emit_format=shared"),
                    "unexpected ldflags error for {stage} ({fmt}): {msg_ldflags}"
                );

                // sysroot and cflags are allowed for object and static formats
                build_translator_chain(
                    &reg,
                    &format!(
                        "{stage}(emit_format={fmt},sysroot=/opt/arm64-sysroot,\
                         cflags=\"--gcc-toolchain=/opt/gcc-arm\")"
                    ),
                )
                .expect("sysroot and cflags should be accepted for object and static");
            }

            // Reject empty/whitespace-only sysroot and linker
            for bad in ["\"\"", "\"   \""] {
                let err_sysroot = build_translator_chain(&reg, &format!("{stage}(sysroot={bad})"))
                    .err()
                    .expect("empty sysroot must fail");
                assert!(
                    err_sysroot.to_string().contains("sysroot"),
                    "unexpected sysroot error: {err_sysroot}"
                );

                let err_linker = build_translator_chain(&reg, &format!("{stage}(linker={bad})"))
                    .err()
                    .expect("empty linker must fail");
                assert!(
                    err_linker.to_string().contains("linker"),
                    "unexpected linker error: {err_linker}"
                );
            }
        }

        // Verify flag-list helper splits both semicolon- and whitespace-delimited flags cleanly
        assert_eq!(
            parse_chain_flag_list(Some(
                "--gcc-toolchain=/opt/gcc-arm -fno-omit-frame-pointer".to_string()
            )),
            vec!["--gcc-toolchain=/opt/gcc-arm", "-fno-omit-frame-pointer"]
        );
        assert_eq!(
            parse_chain_flag_list(Some(" -Wl,-rpath,$ORIGIN ; ; -L/opt/libs ".to_string())),
            vec!["-Wl,-rpath,$ORIGIN", "-L/opt/libs"]
        );
        assert!(parse_chain_flag_list(Some("   ".to_string())).is_empty());
    }

    #[test]
    fn test_clap_declarative_constraints_and_roofline_bounds() {
        // Standalone --output-split-marker and empty markers rejected on opt, run, parse
        for subcmd in ["opt", "run", "parse"] {
            let err = Cli::try_parse_from(["castforge", subcmd, "--output-split-marker", "###"])
                .err()
                .expect("standalone --output-split-marker must fail");
            assert!(err.to_string().contains("--split-input-file"));

            let empty_err = Cli::try_parse_from([
                "castforge",
                subcmd,
                "--split-input-file",
                "--output-split-marker",
                "",
            ])
            .err()
            .expect("empty --output-split-marker must fail");
            assert!(empty_err.to_string().contains("must not be empty"));
        }

        // Autotune JIT-only flags require --bench-jit
        for extra in [
            vec!["--tuning-db", "db.jsonl"],
            vec!["--allow-analytical-fallback"],
            vec!["-t", "wgsl"],
        ] {
            let mut argv = vec!["castforge", "autotune", "model.mlir"];
            argv.extend(extra);
            let err = Cli::try_parse_from(&argv)
                .err()
                .expect("autotune JIT-only flag without --bench-jit must fail");
            assert!(err.to_string().contains("--bench-jit"));
        }

        // Bench --iters 0 and --repetitions 0 rejected at parse time
        for flag in ["--iters", "--repetitions"] {
            let err = Cli::try_parse_from(["castforge", "bench", "model.mlir", flag, "0"])
                .err()
                .expect("bench zero count must fail");
            assert!(err.to_string().contains(flag));
        }

        // Negative --peak-gflops / --peak-bw-gbps parse as f64 (allow_hyphen_values)
        for subcmd in ["profile", "autotune"] {
            let parsed = Cli::try_parse_from([
                "castforge",
                subcmd,
                "model.mlir",
                "--peak-gflops",
                "-1",
                "--peak-bw-gbps",
                "-2.5",
            ])
            .expect("negative roofline values should parse into f64");
            match parsed.command {
                Commands::Profile {
                    peak_gflops,
                    peak_bw_gbps,
                    ..
                } => {
                    assert_eq!(peak_gflops, Some(-1.0));
                    assert_eq!(peak_bw_gbps, Some(-2.5));
                }
                Commands::Autotune(args) => {
                    assert_eq!(args.peak_gflops, Some(-1.0));
                    assert_eq!(args.peak_bw_gbps, Some(-2.5));
                }
                _ => panic!("expected Profile or Autotune"),
            }
        }

        // Chain roofline options reject 0, negative, NaN, and inf
        let reg = PassRegistry::with_builtin_passes();
        for stage in ["roofline-report", "autotune-schedule"] {
            for key in ["peak_gflops", "peak_bw_gbps"] {
                for bad in ["0", "-1", "NaN", "inf", "-inf"] {
                    let spec = format!("{stage}({key}={bad})");
                    let err = build_translator_chain(&reg, &spec)
                        .err()
                        .expect("invalid roofline option must fail");
                    let msg = err.to_string();
                    assert!(
                        msg.contains(key) && msg.contains("finite"),
                        "unexpected error for `{spec}`: {msg}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_build_translator_chain_with_input_source_path_attachment() {
        use crate::ir::TensorBacking;
        use std::fs;

        fn pb_varint(buf: &mut Vec<u8>, mut val: u64) {
            loop {
                let mut b = (val & 0x7f) as u8;
                val >>= 7;
                if val != 0 {
                    b |= 0x80;
                }
                buf.push(b);
                if val == 0 {
                    break;
                }
            }
        }
        fn pb_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
            pb_varint(buf, u64::from((field << 3) | 2));
            pb_varint(buf, data.len() as u64);
            buf.extend_from_slice(data);
        }
        fn pb_i64(buf: &mut Vec<u8>, field: u32, v: i64) {
            pb_varint(buf, u64::from(field << 3));
            pb_varint(buf, v as u64);
        }

        let dir =
            std::env::temp_dir().join(format!("castforge_chain_input_path_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let mut raw = Vec::new();
        for v in [1.0_f32, 2.0, 3.0, 4.0] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(dir.join("weights.onnx_data"), &raw).expect("write sidecar");

        let enc_vi = |name: &str| {
            let mut shape = Vec::new();
            for d in [2_i64, 2_i64] {
                let mut dim = Vec::new();
                pb_i64(&mut dim, 1, d);
                pb_bytes(&mut shape, 1, &dim);
            }
            let mut tty = Vec::new();
            pb_i64(&mut tty, 1, 1);
            pb_bytes(&mut tty, 2, &shape);
            let mut ty = Vec::new();
            pb_bytes(&mut ty, 1, &tty);
            let mut vi = Vec::new();
            pb_bytes(&mut vi, 1, name.as_bytes());
            pb_bytes(&mut vi, 2, &ty);
            vi
        };
        let mut init = Vec::new();
        pb_i64(&mut init, 1, 2);
        pb_i64(&mut init, 1, 2);
        pb_i64(&mut init, 2, 1);
        pb_bytes(&mut init, 8, b"ext_weight");
        let mut kv_loc = Vec::new();
        pb_bytes(&mut kv_loc, 1, b"location");
        pb_bytes(&mut kv_loc, 2, b"weights.onnx_data");
        pb_bytes(&mut init, 13, &kv_loc);
        pb_i64(&mut init, 14, 1);
        let mut node = Vec::new();
        pb_bytes(&mut node, 1, b"x");
        pb_bytes(&mut node, 1, b"ext_weight");
        pb_bytes(&mut node, 2, b"y");
        pb_bytes(&mut node, 3, b"mm0");
        pb_bytes(&mut node, 4, b"MatMul");
        let mut graph = Vec::new();
        pb_bytes(&mut graph, 1, &node);
        pb_bytes(&mut graph, 2, b"chain_ext");
        pb_bytes(&mut graph, 5, &init);
        pb_bytes(&mut graph, 11, &enc_vi("x"));
        pb_bytes(&mut graph, 12, &enc_vi("y"));
        let mut model_bytes = Vec::new();
        pb_i64(&mut model_bytes, 1, 9);
        pb_bytes(&mut model_bytes, 7, &graph);

        let model_path = dir.join("model.onnx");
        fs::write(&model_path, &model_bytes).expect("write model.onnx");

        let reg = PassRegistry::with_builtin_passes();

        // 1. Disk path attaches to index-0 import-onnx-bytes and loads lazily.
        let (mut chain, first_in, last_out) = build_translator_chain_with_input(
            &reg,
            "import-onnx-bytes",
            None,
            Some(model_path.clone()),
        )
        .expect("build file-backed chain");
        assert_eq!(first_in, "bytes");
        assert_eq!(last_out, "text");
        let printed = chain
            .execute(Payload::Bytes(Vec::new()))
            .expect("execute file-backed chain")
            .into_text()
            .expect("MLIR text payload");
        assert!(
            printed.contains("ext_weight") && printed.contains("stablehlo.dot_general"),
            "expected external weight and MatMul in printed MLIR: {printed}"
        );

        // Also confirm zero materialized bytes directly via OnnxBinaryImportTranslator.
        let mut tr = OnnxBinaryImportTranslator {
            source_path: Some(model_path.clone()),
        };
        let module = tr
            .translate(Payload::Bytes(Vec::new()))
            .expect("file-backed translator")
            .into_ir()
            .expect("IR payload");
        assert_eq!(module.tensor_store.materialized_bytes(), 0);
        let entry = module
            .tensor_store
            .get("ext_weight")
            .expect("ext_weight present");
        assert!(matches!(entry.backing, TensorBacking::ExternalFile { .. }));

        // 2. "-" and None do not attach a disk path, so external-data bytes fail cleanly.
        for stdin_path in [None, Some(PathBuf::from("-"))] {
            let (mut stdin_chain, stdin_first, _) =
                build_translator_chain_with_input(&reg, "import-onnx-bytes", None, stdin_path)
                    .expect("build stdin chain");
            assert_eq!(stdin_first, "bytes");
            let err = stdin_chain
                .execute(Payload::Bytes(model_bytes.clone()))
                .expect_err("external-data bytes must fail without disk path");
            let msg = err.to_string();
            assert!(msg.contains("on-disk file path"), "unexpected: {msg}");
            assert!(!msg.contains("import_onnx_file"), "unexpected: {msg}");
        }

        // 3. Mid-chain import-onnx-bytes does NOT attach source_path (imports piped bytes).
        let mlir = concat!(
            "module @mid_chain {\n",
            "  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {\n",
            "    %y = stablehlo.add %x, %x : tensor<2x2xf32>\n",
            "    func.return %y : tensor<2x2xf32>\n",
            "  }\n",
            "}\n",
        );
        let (mut mid_chain, mid_first, mid_last) = build_translator_chain_with_input(
            &reg,
            "export-onnx-bytes | import-onnx-bytes",
            None,
            Some(model_path),
        )
        .expect("build mid-chain");
        assert_eq!(mid_first, "text");
        assert_eq!(mid_last, "text");
        let mid_printed = mid_chain
            .execute(Payload::Text(mlir.to_string()))
            .expect("execute mid-chain")
            .into_text()
            .expect("mid-chain MLIR text");
        assert!(
            !mid_printed.contains("ext_weight") && mid_printed.contains("stablehlo.add"),
            "mid-chain import-onnx-bytes must not load disk source_path: {mid_printed}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_export_gguf_chain_stage_imatrix_option_and_validation() {
        let reg = PassRegistry::with_builtin_passes();

        // Valid K-quant preset with imatrix parses cleanly.
        let (chain, first_in, last_out) =
            build_translator_chain(&reg, "export-gguf(type=q4_k_m,imatrix=calib.gguf)")
                .expect("export-gguf with q4_k_m and imatrix should build");
        assert_eq!(first_in, "text");
        assert_eq!(last_out, "bytes");
        assert!(
            chain
                .describe_stages()
                .iter()
                .any(|s| s.starts_with("export-gguf ")),
            "expected export-gguf stage: {:?}",
            chain.describe_stages()
        );

        // Non-K-quant base preset with K-quant tensor_type override also passes validation.
        build_translator_chain(
            &reg,
            "export-gguf(type=q4_0,tensor_type=.*attn_v.*=q6_k,imatrix=calib.gguf)",
        )
        .expect("export-gguf with Q6_K override and imatrix should build");

        // Incompatible non-K-quant preset or omitted preset fails fast during chain construction.
        let Err(err_q4_0) =
            build_translator_chain(&reg, "export-gguf(type=q4_0,imatrix=calib.gguf)")
        else {
            panic!("export-gguf with q4_0 and imatrix must fail validation");
        };
        assert!(
            err_q4_0.to_string().contains("--imatrix") && err_q4_0.to_string().contains("Q4_K"),
            "unexpected error: {err_q4_0}"
        );

        let Err(err_no_type) = build_translator_chain(&reg, "export-gguf(imatrix=calib.gguf)")
        else {
            panic!("export-gguf without type and with imatrix must fail validation");
        };
        assert!(
            err_no_type.to_string().contains("Q4_K"),
            "unexpected error: {err_no_type}"
        );

        let Err(err_empty) = build_translator_chain(&reg, "export-gguf(type=q4_k_m,imatrix=)")
        else {
            panic!("empty imatrix option must fail");
        };
        assert!(
            err_empty.to_string().contains("imatrix"),
            "unexpected error: {err_empty}"
        );
    }
}
