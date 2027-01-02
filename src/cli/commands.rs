//! Command execution handlers (`run`) for all `castforge` CLI subcommands.

use crate::cli::args::{
    AutotuneArgs, BenchArgs, BytecodeEmitArgs, CacheArgs, CacheCommand, Cli, CodegenArgs, Commands,
    DiffArgs, ExportArgs, MlirPrintArgs, OptArgs, ReduceArgs, ResourceEmitArgs, RunArgs,
    SplitInputArgs,
};
use crate::cli::bench_compare::{
    BenchComparisonMode, build_bench_comparison, emit_metadata_warnings, enforce_regression_gate,
    format_bench_comparison_csv_rows, format_bench_comparison_human, format_bench_comparison_json,
    load_bench_baseline,
};
use crate::cli::chain::{
    build_translator_chain_with_input, parse_codegen_target_strict, parse_loop_order_strict,
    parse_reg_tile_strict, parse_simd_isa_strict, parse_viz_format_strict, validate_arch_profile,
};
use crate::cli::config::{
    ConfigSource, LoadedConfig, ProjectConfig, load_cli_config, resolve_config_cache_dir,
    resolve_config_codegen_threads, resolve_config_device, resolve_config_passes,
    resolve_config_verify_shapes, resolve_config_weights,
};
use crate::cli::doctor::{DoctorOptions, run_doctor};
use crate::cli::inspect::{run_inspect, run_list_devices, run_list_targets};
use crate::cli::output::{CliOutputConfig, set_output_config, status_eprintln, verbose_eprintln};
use crate::cli::{
    InputChunk, ObservedDiagnostic, atomic_write_bytes, diagnostic_from_parse_error,
    diagnostics_from_anyhow_error, diagnostics_from_shape_errors, diagnostics_from_verify_error,
    is_external_model_path, is_safetensors_path, load_any_module, load_mlir_module,
    parse_mlir_bytes_with_diagnostics, parse_mlir_with_diagnostics_at_offset, read_input_bytes,
    source_label, split_input_chunks, verify_chunk_diagnostics, write_text_output,
};
use crate::codegen::config::target_catalog;
use crate::codegen::{
    AutotuneSearchSpace, CACHE_DIR_ENV, CodegenTarget, DiskArtifactCache, GemmLoopOrder,
    HardwareRoofline, IntermediateDiffSummary, IntermediateTensorDiff, JitAutotuneOptions,
    JitBenchmarkOptions, JitBenchmarkResult, ModuleCostReport, NO_CACHE_ENV, NativeCompileOptions,
    NativeEmitFormat, NumericDiffReport, OmittedSubgraphCounts, OpProfiler, OptimizeLoopIrPass,
    TargetConfig, TuningDatabase, VerificationSkipReason, analyze_module_cost_with_roofline,
    apply_schedule_to_module, autotune_module, autotune_module_jit_with_options,
    autotune_module_with_search_space, build_memory_plan, compare_intermediate_tensors,
    compare_output_tensors_with_metrics, compare_output_tensors_with_tol,
    compile_native_artifact_detailed, compute_workload_hash, emit_c_header_with_config,
    evaluate_function, evaluate_function_profiled, evaluate_function_with_trace, evaluate_module,
    format_byte_size, format_op_profile_table, format_tensor_type_label, generate_code_with_config,
    generate_synthetic_inputs, is_cache_disabled_by_env, jit_execute_and_benchmark_with_options,
    parse_byte_size, plan_native_compile, resolve_cache_dir, resolve_cache_max_bytes, tensor_len,
    trace_spans_from_records, validate_thread_count, validate_workgroup_size, write_chrome_trace,
};
use crate::ir::viz::{
    SharedTimelineFrame, TimelineSnapshot, VizDirection, VizFormat, build_graph_json, diff_modules,
    render_module_with_direction, render_shared_timeline_html_with_direction,
};
use crate::ir::{
    BytecodeWriteOptions, ColorChoice, DEFAULT_BYTECODE_VERSION, DEFAULT_MAX_INLINE_RESOURCE_BYTES,
    DEFAULT_SAFETENSORS_MAX_SHARD_SIZE, Dim, ExportTensorView, GgmlType, GgufExportOptions,
    GgufExportPreset, GgufExportReport, GgufOutputTensorDisposition, GgufTensorTypeOverride,
    LoadedTypedTensor, MAX_BYTECODE_VERSION, MIN_BYTECODE_VERSION, Module, OmittedResourceReason,
    OnnxExportOptions, OpId, Payload, PrintOptions, ResourceEmitPolicy, ResourcePrintReport,
    SafetensorsSaveReport, SafetensorsShardOptions, TensorStore, TensorType, detect_export_format,
    detect_import_format, export_gguf_file, export_gguf_file_with_report,
    export_onnx_binary_file_with_options, export_onnx_file, format_shape_verify_errors,
    import_gguf_file, import_hf_model_dir_with_options, import_onnx_file, import_safetensors_file,
    is_mlir_bytecode, load_npy_typed_file, load_safetensors_typed_file, parse_mlir_bytecode,
    parse_mlir_with_source_locations, print_mlir, print_mlir_with_report,
    verify_module_stablehlo_shapes, write_mlir_bytecode_with_report,
};
use crate::passes::{
    ComposeFunctionsPass, CrashReplayContext, CrashReproducerArtifact,
    CrashReproducerInstrumentation, CrashReproducerMode, ExternalCmdStatus, InterestingnessResult,
    IrPrintConfig, IrPrintingInstrumentation, IrTreeDumpInstrumentation, Pass, PassManager,
    PassRegistry, PassResult, PassTimingInstrumentation, PrefixCheckResult, ReduceConfig,
    ddmin_reduce_module_with_diagnostics, format_pass_timing_table, link_modules,
    run_external_command_on_mlir, run_external_command_on_mlir_with_options,
};
use anyhow::{Context, Result};
use clap::parser::ValueSource;
use clap::{ArgMatches, CommandFactory, FromArgMatches};
use std::fs;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn is_explicit_cli_arg(sub_matches: Option<&ArgMatches>, arg_id: &str) -> bool {
    sub_matches.is_some_and(|m| m.value_source(arg_id) == Some(ValueSource::CommandLine))
}

fn is_jit_bench_target(target: &str) -> bool {
    let trimmed = target.trim();
    trimmed.eq_ignore_ascii_case("rust")
        || trimmed.eq_ignore_ascii_case("c")
        || trimmed.eq_ignore_ascii_case("wgsl")
}

fn inspect_input_disallows_ir_flags(input: Option<&PathBuf>) -> bool {
    input.is_some_and(|p| {
        let lower = p.to_string_lossy().to_ascii_lowercase();
        lower.ends_with(".so") || lower.ends_with(".castforge.json") || is_safetensors_path(p)
    })
}

/// Parses CLI arguments and executes the requested `castforge` subcommand.
pub fn run() -> Result<()> {
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches)?;
    let sub_matches = matches.subcommand().map(|(_, sub)| sub);
    let cwd = std::env::current_dir().context("Failed to determine current working directory")?;
    run_cli_with_matches(cli, sub_matches, &cwd)
}

#[cfg(test)]
fn run_cli(cli: Cli) -> Result<()> {
    let cwd = std::env::current_dir().context("Failed to determine current working directory")?;
    run_cli_with_matches(cli, None, &cwd)
}

fn run_cli_with_matches(cli: Cli, sub_matches: Option<&ArgMatches>, cwd: &Path) -> Result<()> {
    if cli.quiet && cli.verbose {
        anyhow::bail!("the argument '--quiet' cannot be used with '--verbose'");
    }
    let output_cfg = CliOutputConfig::new(cli.color.into(), cli.quiet, cli.verbose);
    set_output_config(output_cfg);

    if let Commands::DirectPass(args) = cli.command {
        let registry = PassRegistry::with_builtin_passes();
        return run_direct_pass(
            &registry,
            &args,
            cli.config.as_deref(),
            cli.no_config,
            cwd,
            output_cfg,
        );
    }

    let allow_legacy_pipeline = matches!(cli.command, Commands::Opt(_));
    let loaded_config = match load_cli_config(
        cli.config.as_deref(),
        cli.no_config,
        cwd,
        allow_legacy_pipeline,
    ) {
        Ok(cfg) => cfg,
        Err(err) => {
            if let Commands::Opt(ref args) = cli.command
                && let Some(ref repro_path) = args.crash_reproducer
            {
                note_no_crash_reproducer(repro_path);
            }
            return Err(err);
        }
    };
    let loaded_project = loaded_config.loaded_project();
    let project_cfg: Option<&ProjectConfig> = loaded_config.project();

    match cli.command {
        Commands::Opt(args) => {
            let OptArgs {
                input,
                passes,
                output,
                weights,
                save_weights,
                mlir_print:
                    MlirPrintArgs {
                        generic,
                        bytecode:
                            BytecodeEmitArgs {
                                emit_bytecode,
                                bytecode_version,
                            },
                        locations,
                        resources:
                            ResourceEmitArgs {
                                emit_resources,
                                max_inline_resource_bytes,
                            },
                    },
                verify_shapes,
                stats,
                verify_numerics,
                bisect,
                bisect_cmd,
                tolerance,
                print_ir_before,
                print_ir_before_all,
                print_ir_after,
                print_ir_after_all,
                print_ir_after_change,
                print_ir_after_failure,
                print_ir_tree_dir,
                crash_reproducer,
                local_reproducer,
                dump_pass_pipeline,
                pass_timing,
                telemetry_json,
                verify_each,
                strict_rewrites,
                atol,
                rtol,
                inputs: raw_inputs,
                input_files,
                calibration_data,
                quantize_exclude_nodes,
                quantize_include_nodes,
                quantize_op_types,
                verify_diagnostics,
                split_input:
                    SplitInputArgs {
                        split_input_file,
                        output_split_marker,
                    },
            } = *args;
            let legacy_pipeline = match &loaded_config {
                LoadedConfig::LegacyPipeline { path, toml_str } => {
                    Some((path.clone(), toml_str.clone()))
                }
                _ => None,
            };
            if legacy_pipeline.is_some() && passes.is_some() {
                anyhow::bail!(
                    "the argument '--config <PATH>' cannot be used with '--passes <PASSES>' \
                     when loading a legacy pipeline configuration"
                );
            }
            let passes = resolve_config_passes(
                passes,
                project_cfg.and_then(|cfg| cfg.opt.passes.as_ref()),
                project_cfg.and_then(|cfg| cfg.passes.as_ref()),
            );
            let weights = resolve_config_weights(
                weights,
                project_cfg.and_then(|cfg| cfg.opt.weights.as_ref()),
                project_cfg.and_then(|cfg| cfg.weights.as_ref()),
            );
            let verify_shapes = resolve_config_verify_shapes(
                verify_shapes,
                project_cfg.and_then(|cfg| cfg.opt.verify_shapes),
                project_cfg.and_then(|cfg| cfg.verify_shapes),
            );
            let tolerance = if let Some(cfg) = project_cfg {
                tolerance.or_else(|| {
                    (verify_numerics || bisect)
                        .then(|| cfg.opt.tolerance.or(cfg.tolerance))
                        .flatten()
                })
            } else {
                tolerance
            };
            let show_stats = stats && !cli.quiet;
            verbose_eprintln!(
                "[castforge:verbose] opt: input={}, passes={}, color={:?}",
                source_label(input.as_ref()),
                passes.as_deref().unwrap_or("<default>"),
                output_cfg.color,
            );
            let inferred_mlirbc = !emit_bytecode && output_path_is_mlirbc(output.as_ref());
            let emit_bytecode = emit_bytecode || inferred_mlirbc;
            validate_emit_bytecode_flags(
                emit_bytecode,
                inferred_mlirbc,
                generic,
                split_input_file.is_some(),
            )?;
            if verify_diagnostics.is_some() {
                if emit_bytecode {
                    anyhow::bail!("--emit-bytecode is not supported with --verify-diagnostics");
                }
                if output.is_some() {
                    anyhow::bail!("-o/--output is not supported with --verify-diagnostics");
                }
                if save_weights.is_some() {
                    anyhow::bail!("--save-weights is not supported with --verify-diagnostics");
                }
                if verify_numerics {
                    anyhow::bail!("--verify-numerics is not supported with --verify-diagnostics");
                }
                if bisect {
                    anyhow::bail!("--bisect is not supported with --verify-diagnostics");
                }
            }
            let (atol_val, rtol_val) = resolve_tolerances(tolerance, atol, rtol)?;
            if raw_inputs.is_some() && !input_files.is_empty() {
                anyhow::bail!(
                    "Conflicting flags: specify either --inputs or --input-file, not both"
                );
            }
            let registry = PassRegistry::with_builtin_passes();
            let split_src: Option<String> =
                if split_input_file.is_some() || verify_diagnostics.is_some() {
                    if let Some(path) = input.as_ref()
                        && is_external_model_path(path)
                    {
                        let flag = if verify_diagnostics.is_some() {
                            "--verify-diagnostics"
                        } else {
                            "--split-input-file"
                        };
                        anyhow::bail!(
                            "{flag} is only supported for UTF-8 MLIR text inputs, not external \
                             model path `{}`",
                            path.display()
                        );
                    }
                    let raw_bytes = read_input_bytes(input.as_ref())?;
                    if verify_diagnostics.is_some() && is_mlir_bytecode(&raw_bytes) {
                        anyhow::bail!(
                            "--verify-diagnostics is not supported for binary MLIR bytecode \
                             (.mlirbc) inputs"
                        );
                    }
                    if split_input_file.is_some() && is_mlir_bytecode(&raw_bytes) {
                        anyhow::bail!(
                            "--split-input-file is not supported for binary MLIR bytecode \
                             (.mlirbc) inputs"
                        );
                    }
                    let text = String::from_utf8(raw_bytes).map_err(|err| {
                        anyhow::anyhow!("Failed to read input as UTF-8 MLIR text: {err}")
                    })?;
                    Some(text)
                } else {
                    None
                };
            let split_chunks = match (split_input_file.as_deref(), split_src.as_deref()) {
                (Some(marker), Some(src)) => {
                    let chunks = split_input_chunks(src, marker)?;
                    if chunks.len() > 1 {
                        if save_weights.is_some() {
                            anyhow::bail!(
                                "--save-weights is not supported with --split-input-file when the \
                                 input contains multiple chunks"
                            );
                        }
                        if telemetry_json.is_some() {
                            anyhow::bail!(
                                "--telemetry-json is not supported with --split-input-file when \
                                 the input contains multiple chunks"
                            );
                        }
                        if bisect {
                            anyhow::bail!(
                                "--bisect is not supported with --split-input-file when the input \
                                 contains multiple chunks"
                            );
                        }
                        if crash_reproducer.is_some() {
                            anyhow::bail!(
                                "--crash-reproducer is not supported with --split-input-file when \
                                 the input contains multiple chunks"
                            );
                        }
                        if print_ir_tree_dir.is_some() {
                            anyhow::bail!(
                                "--print-ir-tree-dir is not supported with --split-input-file \
                                 when the input contains multiple chunks"
                            );
                        }
                    }
                    Some(chunks)
                }
                _ => None,
            };

            let pm_result = if let Some((ref cfg_path, ref toml_str)) = legacy_pipeline {
                PassManager::from_toml_str(&registry, toml_str)
                    .with_context(|| format!("Failed to parse config {}", cfg_path.display()))
            } else if let Some(ref spec) = passes {
                PassManager::from_pipeline_str(&registry, spec)
            } else {
                PassManager::from_pipeline_str(&registry, "canonicalize")
            };
            let mut pm = match pm_result {
                Ok(pm) => pm,
                Err(err) => {
                    if let Some(ref repro_path) = crash_reproducer {
                        note_no_crash_reproducer(repro_path);
                    }
                    return Err(err);
                }
            };

            pm.set_quiet(crate::cli::output::is_quiet());
            apply_cli_calibration_data(&mut pm, &calibration_data)?;
            apply_cli_quantize_filter(
                &mut pm,
                &quantize_exclude_nodes,
                &quantize_include_nodes,
                &quantize_op_types,
            )?;

            if let Some(verify) = verify_each {
                pm.verify_after_each_pass = verify;
            }

            let scheduled_with_children = pm.scheduled_pass_children();
            let validated_before = validate_ir_print_pass_names(
                &registry,
                &scheduled_with_children,
                "--print-ir-before",
                &print_ir_before,
            )?;
            let validated_after = validate_ir_print_pass_names(
                &registry,
                &scheduled_with_children,
                "--print-ir-after",
                &print_ir_after,
            )?;

            if strict_rewrites {
                validate_strict_rewrites(&registry, &pm, passes.as_deref())?;
            }

            if dump_pass_pipeline {
                eprint!("{}", pm.format_pass_pipeline(&registry));
            }

            let print_opts = PrintOptions {
                generic_form: generic,
                print_locations: locations,
                emit_resources: effective_resource_policy(
                    emit_resources.into(),
                    save_weights.is_some(),
                ),
                max_inline_resource_bytes,
            };
            let repro_print_opts = PrintOptions {
                generic_form: generic,
                print_locations: locations,
                emit_resources: emit_resources.into(),
                max_inline_resource_bytes,
            };
            let has_explicit_ir_print = print_ir_before_all
                || print_ir_after_all
                || print_ir_after_change
                || !validated_before.is_empty()
                || !validated_after.is_empty();
            if let Some(tree_dir) = print_ir_tree_dir {
                fs::create_dir_all(&tree_dir).with_context(|| {
                    format!("Failed to create IR dump directory {}", tree_dir.display())
                })?;
                let effective_after_all = if has_explicit_ir_print {
                    print_ir_after_all
                } else {
                    !print_ir_after_failure
                };
                pm.add_instrumentation(IrTreeDumpInstrumentation::new(
                    tree_dir,
                    IrPrintConfig {
                        print_before_all: print_ir_before_all,
                        print_after_all: effective_after_all,
                        print_after_change: print_ir_after_change,
                        print_after_failure: print_ir_after_failure,
                        print_before: validated_before,
                        print_after: validated_after,
                        print_options: print_opts,
                    },
                ));
            } else if has_explicit_ir_print || print_ir_after_failure {
                pm.add_instrumentation(IrPrintingInstrumentation::to_stderr(IrPrintConfig {
                    print_before_all: print_ir_before_all,
                    print_after_all: print_ir_after_all,
                    print_after_change: print_ir_after_change,
                    print_after_failure: print_ir_after_failure,
                    print_before: validated_before,
                    print_after: validated_after,
                    print_options: print_opts,
                }));
            }

            let crash_replay_context = CrashReplayContext {
                verify_after_each_pass: pm.verify_after_each_pass,
                max_iterations: pm.max_iterations.max(1),
                failing_iteration: None,
                config_path: legacy_pipeline.map(|(path, _)| path),
                weights_path: weights.clone(),
                verify_shapes,
                verify_numerics,
                atol: (verify_numerics && (atol.is_some() || tolerance.is_some()))
                    .then_some(atol_val),
                rtol: (verify_numerics && rtol.is_some()).then_some(rtol_val),
                raw_inputs: verify_numerics.then(|| raw_inputs.clone()).flatten(),
                input_files: if verify_numerics {
                    input_files.clone()
                } else {
                    Vec::new()
                },
            };
            let crash_repro_slot = crash_reproducer
                .as_ref()
                .filter(|_| verify_diagnostics.is_none())
                .map(|_| {
                    let slot = Arc::new(Mutex::new(None));
                    let mode = if local_reproducer {
                        CrashReproducerMode::Local
                    } else {
                        CrashReproducerMode::Global
                    };
                    pm.add_instrumentation(
                        CrashReproducerInstrumentation::new(
                            mode,
                            pm.step_configs().to_vec(),
                            Arc::clone(&slot),
                        )
                        .with_replay_context(crash_replay_context.clone()),
                    );
                    slot
                });

            let telemetry_records = (pass_timing || telemetry_json.is_some()).then(|| {
                let records = Arc::new(Mutex::new(Vec::new()));
                pm.add_instrumentation(PassTimingInstrumentation::new(Arc::clone(&records)));
                records
            });

            let opt_cfg = OptExecConfig {
                weights: weights.as_ref(),
                save_weights: save_weights.as_ref(),
                print_opts,
                emit_bytecode,
                bytecode_version,
                verify_shapes,
                show_stats,
                verify_numerics,
                bisect,
                bisect_cmd: bisect_cmd.as_deref(),
                atol_val,
                rtol_val,
                raw_inputs: raw_inputs.as_deref(),
                input_files: &input_files,
                crash_repro_slot: crash_repro_slot.as_ref(),
                crash_replay_context: &crash_replay_context,
            };

            let exec_result: Result<Option<OptOutput>> = (|| -> Result<Option<OptOutput>> {
                if let Some(diag_mode) = verify_diagnostics {
                    let label = source_label(input.as_ref());
                    let chunks: Vec<InputChunk<'_>> = match split_chunks {
                        Some(chunks) => chunks,
                        None => vec![InputChunk {
                            text: split_src.as_deref().unwrap_or(""),
                            line_offset: 0,
                        }],
                    };
                    let mut all_failures = Vec::new();
                    for chunk in chunks {
                        let observed = collect_opt_chunk_diagnostics(
                            chunk,
                            &label,
                            &mut pm,
                            weights.as_ref(),
                            verify_shapes,
                            show_stats,
                        );
                        all_failures.extend(verify_chunk_diagnostics(
                            chunk, &label, diag_mode, &observed,
                        ));
                    }
                    if !all_failures.is_empty() {
                        anyhow::bail!("{}", all_failures.join("\n"));
                    }
                    return Ok(None);
                }
                if let Some(chunks) = split_chunks {
                    let mut formatted_chunks = Vec::with_capacity(chunks.len());
                    for chunk in chunks {
                        let mut module = parse_mlir_with_diagnostics_at_offset(
                            chunk.text,
                            input.as_ref(),
                            chunk.line_offset,
                        )?;
                        match execute_opt_module(&registry, &mut pm, &mut module, &opt_cfg)? {
                            OptOutput::Text(s) => formatted_chunks.push(s),
                            OptOutput::Bytes(_) => {
                                anyhow::bail!(
                                    "--emit-bytecode is not supported with --split-input-file"
                                );
                            }
                        }
                    }
                    let out_marker = output_split_marker.as_deref().unwrap_or("// -----");
                    Ok(Some(OptOutput::Text(
                        formatted_chunks.join(&format!("{out_marker}\n")),
                    )))
                } else {
                    let mut module = load_any_module(input.as_ref())?;
                    execute_opt_module(&registry, &mut pm, &mut module, &opt_cfg).map(Some)
                }
            })();

            let flush_result: Result<()> = if let Some(records_lock) = telemetry_records {
                (|| -> Result<()> {
                    let records = records_lock
                        .lock()
                        .map_err(|_| anyhow::anyhow!("Failed to lock pass telemetry buffer"))?
                        .clone();
                    if pass_timing {
                        eprint!("{}", format_pass_timing_table(&records));
                    }
                    if let Some(json_path) = telemetry_json {
                        let json = PassManager::telemetry_to_json(&records)?;
                        atomic_write_bytes(&json_path, json.as_bytes())?;
                    }
                    Ok(())
                })()
            } else {
                Ok(())
            };

            let output_payload = match exec_result {
                Ok(payload) => {
                    flush_result?;
                    payload
                }
                Err(exec_err) => {
                    if let Err(flush_err) = flush_result {
                        status_eprintln!(
                            "[castforge:warn] Failed to flush pass telemetry: {flush_err}"
                        );
                    }
                    if let (Some(repro_path), Some(slot)) = (crash_reproducer, crash_repro_slot) {
                        match slot
                            .lock()
                            .map_err(|_| anyhow::anyhow!("Failed to lock crash reproducer buffer"))
                        {
                            Ok(mut guard) => {
                                if let Some(artifact) = guard.take() {
                                    let (repro_text, repro_report) =
                                        artifact.format_mlir_with_report(repro_print_opts);
                                    warn_omitted_resources(
                                        "reproducer",
                                        &repro_report,
                                        false,
                                        ResourceWarningMode::Reproducer(weights.as_deref()),
                                        false,
                                    );
                                    match atomic_write_bytes(&repro_path, repro_text.as_bytes()) {
                                        Ok(()) => status_eprintln!(
                                            "[castforge:reproducer] Saved crash reproducer to {}",
                                            repro_path.display()
                                        ),
                                        Err(repro_err) => status_eprintln!(
                                            "[castforge:warn] Failed to write crash reproducer \
                                             {}: {repro_err}",
                                            repro_path.display()
                                        ),
                                    }
                                } else {
                                    note_no_crash_reproducer(&repro_path);
                                }
                            }
                            Err(lock_err) => status_eprintln!(
                                "[castforge:warn] Failed to write crash reproducer: {lock_err}"
                            ),
                        }
                    }
                    return Err(exec_err);
                }
            };

            match output_payload {
                Some(OptOutput::Text(text)) => write_text_output(output.as_ref(), &text)?,
                Some(OptOutput::Bytes(bytes)) => write_bytecode_output(output.as_ref(), &bytes)?,
                None => {}
            }
        }

        Commands::Run(args) => {
            let RunArgs {
                input,
                passes,
                weights,
                func,
                artifact,
                target,
                device,
                no_cpu_fallback,
                inputs: raw_inputs,
                input_files,
                bisect,
                bisect_cmd,
                tolerance,
                atol,
                rtol,
                json,
                profile_ops,
                trace_out,
                output,
                threads,
                split_input:
                    SplitInputArgs {
                        split_input_file,
                        output_split_marker,
                    },
            } = *args;
            let (passes, weights, target, device, tolerance, threads) = if artifact.is_some() {
                let threads = if let Some(cfg) = project_cfg {
                    threads.or(cfg.run.threads).or(cfg.threads)
                } else {
                    threads
                };
                (passes, weights, target, device, tolerance, threads)
            } else {
                let passes = resolve_config_passes(
                    passes,
                    project_cfg.and_then(|cfg| cfg.run.passes.as_ref()),
                    project_cfg.and_then(|cfg| cfg.passes.as_ref()),
                );
                let weights = resolve_config_weights(
                    weights,
                    project_cfg.and_then(|cfg| cfg.run.weights.as_ref()),
                    project_cfg.and_then(|cfg| cfg.weights.as_ref()),
                );
                if let Some(cfg) = project_cfg {
                    let target = target.or_else(|| {
                        cfg.run.target.clone().or_else(|| {
                            cfg.target
                                .as_ref()
                                .filter(|t| t.trim().eq_ignore_ascii_case("wgsl"))
                                .cloned()
                        })
                    });
                    let is_wgsl = target
                        .as_deref()
                        .is_some_and(|t| t.trim().eq_ignore_ascii_case("wgsl"));
                    let device = resolve_config_device(
                        device,
                        is_wgsl,
                        cfg.run.device.as_ref(),
                        cfg.device.as_ref(),
                    );
                    let tolerance = tolerance.or_else(|| {
                        (passes.is_some() || bisect)
                            .then(|| cfg.run.tolerance.or(cfg.tolerance))
                            .flatten()
                    });
                    (passes, weights, target, device, tolerance, threads)
                } else {
                    (passes, weights, target, device, tolerance, threads)
                }
            };
            let validated_threads = threads.map(validate_thread_count).transpose()?;
            if artifact.is_none()
                && let Some(valid) = validated_threads
            {
                anyhow::bail!(
                    "`--threads {valid}` is not supported with `castforge run`: the reference \
                     interpreter is single-threaded. Use `castforge run --artifact <lib> \
                     --threads {valid}`, `castforge codegen --threads {valid}`, or \
                     `castforge bench --threads {valid}` in JIT mode."
                );
            }
            let run_target = match target.as_deref() {
                None => None,
                Some(raw) => match parse_codegen_target_strict(raw)? {
                    CodegenTarget::Wgsl => Some(CodegenTarget::Wgsl),
                    other @ (CodegenTarget::Cuda
                    | CodegenTarget::Msl
                    | CodegenTarget::Hip
                    | CodegenTarget::OpenCl) => {
                        return Err(crate::codegen::emit_only_gpu_target_error(other.as_str()));
                    }
                    other @ (CodegenTarget::Rust | CodegenTarget::C) => {
                        anyhow::bail!(
                            "`castforge run --target` supports `wgsl` for GPU execution; \
                             use `castforge bench -t {}` to run compiled CPU targets",
                            other.as_str()
                        );
                    }
                },
            };
            let enable_profile = profile_ops || trace_out.is_some();
            if let Some(artifact_path) = artifact.as_ref() {
                if input.is_some()
                    || func.is_some()
                    || passes.is_some()
                    || bisect
                    || weights.is_some()
                    || split_input_file.is_some()
                    || enable_profile
                    || run_target.is_some()
                    || device.is_some()
                    || no_cpu_fallback
                {
                    anyhow::bail!(
                        "--artifact cannot be combined with input MLIR, --func, --passes, \
                         --bisect, --weights, --target, --device, --no-cpu-fallback, \
                         --split-input-file, --profile-ops, or --trace-out"
                    );
                }
                let session = crate::ffi::CastForgeSession::from_precompiled_lib_with_threads(
                    artifact_path,
                    None,
                    validated_threads,
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?;
                let resolved_inputs =
                    resolve_aot_inputs(&session, raw_inputs.as_deref(), &input_files)?;
                let out_tensors = session
                    .run_typed(&resolved_inputs)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let text = if json {
                    let payload = format_session_outputs_json(&out_tensors)?;
                    format!("{}\n", serde_json::to_string_pretty(&payload)?)
                } else {
                    format_session_outputs_text(&out_tensors)?
                };
                write_text_output(output.as_ref(), &text)?;
                return Ok(());
            }
            if run_target != Some(CodegenTarget::Wgsl) && (device.is_some() || no_cpu_fallback) {
                anyhow::bail!(
                    "--device and --no-cpu-fallback are only supported with `-t wgsl` in \
                     `castforge run`"
                );
            }
            let (atol_val, rtol_val) = resolve_tolerances(tolerance, atol, rtol)?;
            let wgpu_device = crate::codegen::WgpuDeviceOptions::from_arg_or_env(
                device.as_deref(),
                !no_cpu_fallback,
            );
            let run_cfg = RunExecConfig {
                passes: passes.as_deref(),
                weights: weights.as_ref(),
                func: func.as_deref(),
                target: run_target,
                wgpu_device,
                raw_inputs: raw_inputs.as_deref(),
                input_files: &input_files,
                bisect,
                bisect_cmd: bisect_cmd.as_deref(),
                atol_val,
                rtol_val,
                json,
                enable_profile,
                trace_out: trace_out.as_ref(),
            };

            if let Some(marker) = split_input_file.as_deref() {
                if let Some(path) = input.as_ref()
                    && is_external_model_path(path)
                {
                    anyhow::bail!(
                        "--split-input-file is only supported for UTF-8 MLIR text inputs, not \
                         external model path `{}`",
                        path.display()
                    );
                }
                let raw_bytes = read_input_bytes(input.as_ref())?;
                if is_mlir_bytecode(&raw_bytes) {
                    anyhow::bail!(
                        "--split-input-file is not supported for binary MLIR bytecode (.mlirbc) \
                         inputs"
                    );
                }
                let src = String::from_utf8(raw_bytes).map_err(|err| {
                    anyhow::anyhow!("Failed to read input as UTF-8 MLIR text: {err}")
                })?;
                let chunks = split_input_chunks(&src, marker)?;
                if chunks.len() > 1 {
                    if bisect {
                        anyhow::bail!(
                            "--bisect is not supported with --split-input-file when the input \
                             contains multiple chunks"
                        );
                    }
                    if trace_out.is_some() {
                        anyhow::bail!(
                            "--trace-out is not supported with --split-input-file when the input \
                             contains multiple chunks because --trace-out writes a single trace \
                             file; run each chunk individually with --trace-out, or use \
                             --profile-ops with --json for multi-chunk profiling"
                        );
                    }
                }
                let mut text_outputs = Vec::with_capacity(chunks.len());
                let mut json_outputs = Vec::with_capacity(chunks.len());
                let mut first_failure: Option<String> = None;

                for chunk in chunks {
                    let mut module = parse_mlir_with_diagnostics_at_offset(
                        chunk.text,
                        input.as_ref(),
                        chunk.line_offset,
                    )?;
                    let (chunk_out, failure) = execute_run_module(&mut module, &run_cfg)?;
                    match chunk_out {
                        RunChunkOutput::Text(t) => text_outputs.push(t),
                        RunChunkOutput::Json(v) => json_outputs.push(v),
                    }
                    if first_failure.is_none() {
                        first_failure = failure;
                    }
                }

                let final_text = if json {
                    format!("{}\n", serde_json::to_string_pretty(&json_outputs)?)
                } else {
                    let out_marker = output_split_marker.as_deref().unwrap_or("// -----");
                    text_outputs.join(&format!("{out_marker}\n"))
                };
                write_text_output(output.as_ref(), &final_text)?;
                if let Some(detail) = first_failure {
                    anyhow::bail!("{detail}");
                }
            } else {
                let mut module = load_any_module(input.as_ref())?;
                let (chunk_out, failure) = execute_run_module(&mut module, &run_cfg)?;
                let text = match chunk_out {
                    RunChunkOutput::Text(t) => t,
                    RunChunkOutput::Json(v) => {
                        format!("{}\n", serde_json::to_string_pretty(&v)?)
                    }
                };
                write_text_output(output.as_ref(), &text)?;
                if let Some(detail) = failure {
                    anyhow::bail!("{detail}");
                }
            }
        }

        Commands::Parse {
            input,
            output,
            mlir_print:
                MlirPrintArgs {
                    generic,
                    bytecode:
                        BytecodeEmitArgs {
                            emit_bytecode,
                            bytecode_version,
                        },
                    locations,
                    resources:
                        ResourceEmitArgs {
                            emit_resources,
                            max_inline_resource_bytes,
                        },
                },
            verify_shapes,
            verify_diagnostics,
            split_input:
                SplitInputArgs {
                    split_input_file,
                    output_split_marker,
                },
        } => {
            let verify_shapes = resolve_config_verify_shapes(
                verify_shapes,
                project_cfg.and_then(|cfg| cfg.parse.verify_shapes),
                project_cfg.and_then(|cfg| cfg.verify_shapes),
            );
            let inferred_mlirbc = !emit_bytecode && output_path_is_mlirbc(output.as_ref());
            let emit_bytecode = emit_bytecode || inferred_mlirbc;
            validate_emit_bytecode_flags(
                emit_bytecode,
                inferred_mlirbc,
                generic,
                split_input_file.is_some(),
            )?;
            if verify_diagnostics.is_some() {
                if emit_bytecode {
                    anyhow::bail!("--emit-bytecode is not supported with --verify-diagnostics");
                }
                if output.is_some() {
                    anyhow::bail!("-o/--output is not supported with --verify-diagnostics");
                }
            }
            let raw_bytes = read_input_bytes(input.as_ref())?;
            if let Some(diag_mode) = verify_diagnostics {
                if is_mlir_bytecode(&raw_bytes) {
                    anyhow::bail!(
                        "--verify-diagnostics is not supported for binary MLIR bytecode (.mlirbc) \
                         inputs"
                    );
                }
                let src = String::from_utf8(raw_bytes).map_err(|err| {
                    anyhow::anyhow!("Failed to read input as UTF-8 MLIR text: {err}")
                })?;
                let label = source_label(input.as_ref());
                let chunks = match split_input_file.as_deref() {
                    Some(marker) => split_input_chunks(&src, marker)?,
                    None => vec![InputChunk {
                        text: &src,
                        line_offset: 0,
                    }],
                };
                let mut all_failures = Vec::new();
                for chunk in chunks {
                    let observed = collect_parse_chunk_diagnostics(chunk, &label, verify_shapes);
                    all_failures.extend(verify_chunk_diagnostics(
                        chunk, &label, diag_mode, &observed,
                    ));
                }
                if !all_failures.is_empty() {
                    anyhow::bail!("{}", all_failures.join("\n"));
                }
                return Ok(());
            }
            let print_opts = PrintOptions {
                generic_form: generic,
                print_locations: locations,
                emit_resources: emit_resources.into(),
                max_inline_resource_bytes,
            };
            if let Some(marker) = split_input_file.as_deref() {
                if is_mlir_bytecode(&raw_bytes) {
                    anyhow::bail!(
                        "--split-input-file is not supported for binary MLIR bytecode (.mlirbc) \
                         inputs"
                    );
                }
                let src = String::from_utf8(raw_bytes).map_err(|err| {
                    anyhow::anyhow!("Failed to read input as UTF-8 MLIR text: {err}")
                })?;
                let chunks = split_input_chunks(&src, marker)?;
                let mut formatted_chunks = Vec::with_capacity(chunks.len());
                for chunk in chunks {
                    let module = parse_mlir_with_diagnostics_at_offset(
                        chunk.text,
                        input.as_ref(),
                        chunk.line_offset,
                    )?;
                    module.verify()?;
                    if verify_shapes {
                        verify_all_stablehlo_shapes(&module)?;
                    }
                    let (formatted, report) = print_mlir_with_report(&module, print_opts);
                    warn_omitted_resources(
                        "parse",
                        &report,
                        false,
                        ResourceWarningMode::InlineOnly,
                        false,
                    );
                    formatted_chunks.push(formatted);
                }
                let out_marker = output_split_marker.as_deref().unwrap_or("// -----");
                let joined = formatted_chunks.join(&format!("{out_marker}\n"));
                write_text_output(output.as_ref(), &joined)?;
            } else {
                let module = parse_mlir_bytes_with_diagnostics(&raw_bytes, input.as_ref())?;
                module.verify()?;
                if verify_shapes {
                    verify_all_stablehlo_shapes(&module)?;
                }
                emit_module_output(
                    "parse",
                    &module,
                    output.as_ref(),
                    print_opts,
                    emit_bytecode,
                    bytecode_version,
                    false,
                    false,
                )?;
            }
        }

        Commands::Viz {
            input,
            format,
            passes,
            weights,
            output,
            direction,
        } => {
            let passes = resolve_config_passes(
                passes,
                project_cfg.and_then(|cfg| cfg.viz.passes.as_ref()),
                project_cfg.and_then(|cfg| cfg.passes.as_ref()),
            );
            let weights = resolve_config_weights(
                weights,
                project_cfg.and_then(|cfg| cfg.viz.weights.as_ref()),
                project_cfg.and_then(|cfg| cfg.weights.as_ref()),
            );
            let fmt = parse_viz_format_strict(&format)?;
            let viz_direction = direction.map(VizDirection::from);
            let mut module = load_any_module(input.as_ref())?;
            load_optional_weights(&mut module, weights.as_ref(), false)?;

            let rendered = if fmt == VizFormat::Html {
                let trace_steps = if let Some(spec) = passes {
                    let registry = PassRegistry::with_builtin_passes();
                    let mut pm = crate::cli::output::build_cli_pass_manager(&registry, &spec)?;
                    pm.run_with_trace(&mut module)?
                } else {
                    let mut pm = PassManager::new();
                    pm.run_with_trace(&mut module)?
                };

                let mut frames: Vec<SharedTimelineFrame> = Vec::with_capacity(trace_steps.len());
                let mut prev_module: Option<Arc<Module>> = None;
                for step in trace_steps {
                    let (changed, rem, modif, creat) = match &step.result {
                        Some(r) => (r.changed, r.ops_removed, r.ops_modified, r.ops_created),
                        None => (false, 0, 0, 0),
                    };
                    let reuse_prev = prev_module
                        .as_ref()
                        .is_some_and(|prev| !changed || Arc::ptr_eq(prev, &step.module));
                    let snapshot = if reuse_prev && let Some(prev_frame) = frames.last() {
                        Arc::clone(&prev_frame.snapshot)
                    } else {
                        Arc::new(TimelineSnapshot {
                            mlir_text: print_mlir(&step.module),
                            graph: build_graph_json(&step.module),
                            memory_plan: build_memory_plan(&step.module),
                        })
                    };
                    prev_module = Some(step.module);
                    frames.push(SharedTimelineFrame {
                        step_index: step.step_index,
                        pass_name: step.label,
                        preset: step.preset_origin,
                        changed,
                        ops_removed: rem,
                        ops_modified: modif,
                        ops_created: creat,
                        snapshot,
                    });
                }
                render_shared_timeline_html_with_direction(&frames, viz_direction)
            } else {
                if let Some(spec) = passes {
                    let registry = PassRegistry::with_builtin_passes();
                    let mut pm = crate::cli::output::build_cli_pass_manager(&registry, &spec)?;
                    pm.run(&mut module)?;
                }
                render_module_with_direction(&module, fmt, viz_direction.unwrap_or_default())
            };

            write_text_output(output.as_ref(), &rendered)?;
            if let Some(out_path) = &output {
                status_eprintln!(
                    "[castforge:viz] Wrote {} visualization to {}",
                    format,
                    out_path.display()
                );
            }
        }

        Commands::Codegen(args) => {
            let CodegenArgs {
                input,
                target,
                passes,
                weights,
                output,
                emit_header,
                autotune,
                tuning_records,
                tile_size,
                workgroup_size,
                loop_order,
                unroll,
                vectorize,
                reg_tile,
                collapse_loops,
                parallel,
                threads,
                l2_tile_size,
                prefetch,
                split_k,
                loop_skew,
                double_buffer,
                simd_isa,
                arch,
                target_triple,
                target_cpu,
                target_features,
                cc,
                ar,
                sysroot,
                linker,
                cflag,
                ldflag,
                emit_format,
                no_sidecar,
                cache_dir,
                no_cache,
                free_dim_override,
                strict_rewrites,
            } = *args;
            let cli_threads_explicit = is_explicit_cli_arg(sub_matches, "threads")
                || (sub_matches.is_none() && threads.is_some());
            let passes = resolve_config_passes(
                passes,
                project_cfg.and_then(|cfg| cfg.codegen.passes.as_ref()),
                project_cfg.and_then(|cfg| cfg.passes.as_ref()),
            );
            let weights = resolve_config_weights(
                weights,
                project_cfg.and_then(|cfg| cfg.codegen.weights.as_ref()),
                project_cfg.and_then(|cfg| cfg.weights.as_ref()),
            );
            let threads = resolve_config_codegen_threads(
                threads,
                cli_threads_explicit,
                parallel,
                project_cfg.and_then(|cfg| cfg.codegen.threads),
                project_cfg.and_then(|cfg| cfg.threads),
            );
            let (target, arch) = if let Some(cfg) = project_cfg {
                let target = if is_explicit_cli_arg(sub_matches, "target") {
                    target
                } else {
                    cfg.codegen
                        .target
                        .clone()
                        .or_else(|| cfg.target.clone())
                        .unwrap_or(target)
                };
                let arch = arch.or_else(|| cfg.codegen.arch.clone().or_else(|| cfg.arch.clone()));
                (target, arch)
            } else {
                (target, arch)
            };
            let target_lower = target.trim().to_ascii_lowercase();
            let is_lib_target =
                matches!(target_lower.as_str(), "lib" | "shared-lib" | "so" | "dylib");
            let cache_dir = if let Some(loaded) = loaded_project
                && is_lib_target
            {
                resolve_config_cache_dir(
                    cache_dir,
                    no_cache,
                    loaded.source,
                    loaded.config.codegen.cache_dir.as_ref(),
                    loaded.config.cache_dir.as_ref(),
                )
            } else {
                cache_dir
            };
            let native_emit_format = if is_lib_target {
                let parsed_format = match emit_format.as_deref() {
                    Some(fmt) => NativeEmitFormat::try_parse(fmt)?,
                    None => NativeEmitFormat::Shared,
                };
                if ar.is_some() && parsed_format != NativeEmitFormat::Static {
                    anyhow::bail!(
                        "Flag `--ar` applies only to `--emit-format static` \
                         (got `--emit-format {}`)",
                        parsed_format.as_str()
                    );
                }
                if let Some(ref raw) = sysroot
                    && raw.trim().is_empty()
                {
                    anyhow::bail!("Flag `--sysroot` must not be empty or whitespace-only");
                }
                if linker.is_some() && parsed_format != NativeEmitFormat::Shared {
                    anyhow::bail!(
                        "Flag `--linker` applies only to `--emit-format shared` \
                         (got `--emit-format {}`)",
                        parsed_format.as_str()
                    );
                }
                if let Some(ref raw) = linker
                    && raw.trim().is_empty()
                {
                    anyhow::bail!("Flag `--linker` must not be empty or whitespace-only");
                }
                if !ldflag.is_empty() && parsed_format != NativeEmitFormat::Shared {
                    anyhow::bail!(
                        "Flag `--ldflag` applies only to `--emit-format shared` \
                         (got `--emit-format {}`)",
                        parsed_format.as_str()
                    );
                }
                Some(parsed_format)
            } else {
                let native_flags = [
                    ("--target-triple", target_triple.is_some()),
                    ("--target-cpu", target_cpu.is_some()),
                    ("--target-features", target_features.is_some()),
                    ("--cc", cc.is_some()),
                    ("--ar", ar.is_some()),
                    ("--sysroot", sysroot.is_some()),
                    ("--linker", linker.is_some()),
                    ("--cflag", !cflag.is_empty()),
                    ("--ldflag", !ldflag.is_empty()),
                    ("--emit-format", emit_format.is_some()),
                    ("--cache-dir", cache_dir.is_some()),
                    ("--no-cache", no_cache),
                    ("--no-sidecar", no_sidecar),
                ];
                let bad_flags: Vec<&str> = native_flags
                    .into_iter()
                    .filter_map(|(flag, present)| present.then_some(flag))
                    .collect();
                if !bad_flags.is_empty() {
                    anyhow::bail!(
                        "Native library flag(s) {} require `-t lib` (or `shared-lib`, `so`, \
                         `dylib`), got `-t {target}`",
                        bad_flags.join(", ")
                    );
                }
                None
            };

            let mut module = load_any_module(input.as_ref())?;
            load_optional_weights(&mut module, weights.as_ref(), false)?;

            let free_dim_overrides = parse_cli_free_dim_overrides(&free_dim_override)?;
            if !free_dim_overrides.is_empty() {
                let mut spec_pass = crate::passes::SpecializeShapesPass {
                    bindings: free_dim_overrides,
                    preserve_unbound: true,
                    ..Default::default()
                };
                spec_pass.run(&mut module)?;
            }

            if let Some(spec) = passes {
                let registry = PassRegistry::with_builtin_passes();
                let mut pm = crate::cli::output::build_cli_pass_manager(&registry, &spec)?;
                if strict_rewrites {
                    validate_strict_rewrites(&registry, &pm, Some(&spec))?;
                }
                let results = pm.run(&mut module)?;
                warn_non_rewrite_tiers(&registry, &results);
            }

            let mut cfg = match &arch {
                Some(arch_name) => {
                    validate_arch_profile(arch_name)?;
                    TargetConfig::for_arch(arch_name)
                }
                None => TargetConfig::default(),
            };
            if let Some(records_path) = tuning_records.as_ref() {
                let lookup_target = match target_lower.as_str() {
                    "lib" | "shared-lib" | "so" | "dylib" | "header" | "c-header" => {
                        CodegenTarget::C
                    }
                    "loop-ir" | "loops" => CodegenTarget::Rust,
                    _ => parse_codegen_target_strict(&target)?,
                };
                resolve_schedule_from_records_or_autotune(
                    &module,
                    &mut cfg,
                    records_path,
                    lookup_target,
                    autotune,
                    arch.as_deref(),
                )?;
            } else if autotune {
                let roofline = build_roofline(arch.as_deref(), None, None)?;
                let report = autotune_module(&module, &roofline);
                apply_schedule_to_module(&mut module, &report.best.config);
                apply_tuned_config_preserving_arch(&mut cfg, report.best.config, arch.is_some());
            }
            if let Some(ts) = tile_size {
                cfg.tile_m = ts;
                cfg.tile_n = ts;
                cfg.tile_k = ts;
            }
            if let Some(wg) = workgroup_size {
                cfg.wgsl_workgroup_size = validate_workgroup_size(wg)?;
            }
            if let Some(order) = loop_order {
                cfg.loop_order = parse_loop_order_strict(&order)?;
            }
            if let Some(uf) = unroll {
                cfg.unroll_factor = uf.max(1);
            }
            if let Some(vec_flag) = vectorize {
                cfg.vectorize = vec_flag;
            }
            if let Some(rt) = reg_tile {
                let (mr, nr) = parse_reg_tile_strict(&rt)?;
                cfg.reg_tile_m = mr;
                cfg.reg_tile_n = nr;
            }
            if let Some(col_flag) = collapse_loops {
                cfg.collapse_loops = col_flag;
            }
            if let Some(par_flag) = parallel {
                cfg.parallel = par_flag;
                cfg.parallel_explicit = par_flag;
            }
            if let Some(n) = threads {
                let valid = validate_thread_count(n)?;
                if parallel == Some(false) && valid > 1 {
                    anyhow::bail!(
                        "Conflicting flags: `--parallel=false` cannot be combined with \
                         `--threads {valid}` (expected 1 or `--parallel=true`)"
                    );
                }
                cfg.intra_op_num_threads = Some(valid);
                if valid == 1 {
                    cfg.parallel = false;
                    cfg.parallel_explicit = false;
                } else {
                    if parallel.is_none() {
                        cfg.parallel = true;
                    }
                    cfg.parallel_explicit = true;
                }
            }
            if let Some(l2) = l2_tile_size {
                cfg.l2_tile_size = l2;
            }
            if let Some(pf) = prefetch {
                cfg.prefetch_distance = pf;
            }
            if let Some(sk) = split_k {
                cfg.split_k = sk.max(1);
            }
            if let Some(skew_flag) = loop_skew {
                cfg.loop_skew = skew_flag;
            }
            if let Some(db_flag) = double_buffer {
                cfg.double_buffer = db_flag;
            }
            if let Some(isa_str) = simd_isa {
                let parsed = parse_simd_isa_strict(&isa_str)?;
                cfg.simd_isa = parsed;
                cfg.simd_width = parsed.default_lanes().max(1);
            }

            if let Some(hdr_path) = emit_header {
                let hdr = emit_c_header_with_config(&module, &cfg)?;
                fs::write(&hdr_path, hdr)
                    .with_context(|| format!("Failed to write header {}", hdr_path.display()))?;
            }

            let plan = build_memory_plan(&module);
            match target_lower.as_str() {
                "header" | "c-header" => {
                    let hdr = emit_c_header_with_config(&module, &cfg)?;
                    write_text_output(output.as_ref(), &hdr)?;
                }
                "loop-ir" | "loops" => {
                    let mut loop_mod =
                        crate::passes::loops::try_lower_to_loop_ir_nonstrict(&module, &cfg)?;
                    let mut loop_pass = OptimizeLoopIrPass {
                        fuse_loops: true,
                        vectorize: cfg.vectorize,
                        unroll_factor: cfg.unroll_factor.max(1),
                        parallel: cfg.uses_openmp_parallel(),
                        interchange: cfg.loop_order == GemmLoopOrder::Mkn,
                    };
                    use crate::codegen::LoopPass;
                    let _ = loop_pass.run(&mut loop_mod);
                    write_text_output(output.as_ref(), &loop_mod.to_string())?;
                }
                "lib" | "shared-lib" | "so" | "dylib" => {
                    let parsed_format = native_emit_format.unwrap_or(NativeEmitFormat::Shared);
                    let native_opts = NativeCompileOptions {
                        arch,
                        target_triple,
                        target_cpu,
                        target_features,
                        cc,
                        ar,
                        sysroot,
                        linker,
                        cflags: cflag,
                        ldflags: ldflag,
                        emit_format: parsed_format,
                        cache_dir,
                        no_cache,
                    };
                    let compile_plan =
                        plan_native_compile(&cfg, &native_opts, std::env::consts::ARCH)?;
                    let pending_sidecar = if parsed_format == NativeEmitFormat::Shared
                        && !no_sidecar
                        && let Some(out_path) = output.as_ref()
                    {
                        let sidecar_path = crate::codegen::sidecar_path_for_lib(out_path);
                        let meta = crate::ffi::build_artifact_metadata_with_config(
                            &module,
                            None,
                            compile_plan.target_triple.as_deref(),
                            &cfg,
                        )
                        .map_err(|err| {
                            anyhow::anyhow!(
                                "Failed to emit artifact metadata sidecar `{}`: {err}. \
                                 Pass `--no-sidecar` to emit the shared library without a \
                                 runtime metadata sidecar.",
                                sidecar_path.display()
                            )
                        })?;
                        Some((sidecar_path, meta))
                    } else {
                        None
                    };
                    let compiled = compile_native_artifact_detailed(&module, &cfg, &native_opts)?;
                    write_binary_output(output.as_ref(), &compiled.bytes)?;
                    if let Some((sidecar_path, mut meta)) = pending_sidecar {
                        meta.lib_sha256 = crate::codegen::sha256_hex(&compiled.bytes);
                        meta.openmp_enabled = compiled.openmp_enabled;
                        meta.intra_op_num_threads = if compiled.openmp_enabled {
                            cfg.intra_op_num_threads
                        } else {
                            Some(1)
                        };
                        let meta_json = format!("{}\n", serde_json::to_string_pretty(&meta)?);
                        fs::write(&sidecar_path, meta_json)?;
                    }
                }
                _ => {
                    let Ok(tgt) = parse_codegen_target_strict(&target) else {
                        let all_targets = [
                            "rust", "c", "wgsl", "cuda", "msl", "hip", "opencl", "header",
                            "loop-ir", "lib",
                        ];
                        let suggestions =
                            crate::suggest::closest_matches(&target_lower, all_targets, 3);
                        let hint = crate::suggest::format_did_you_mean(&suggestions);
                        anyhow::bail!(
                            "Unknown codegen target `{target}` (expected: rust, c, wgsl, \
                             cuda, msl, hip, opencl, header, loop-ir, or lib).{hint}"
                        );
                    };
                    verbose_eprintln!(
                        "[castforge:verbose] codegen: target={:?}, input={}",
                        tgt,
                        source_label(input.as_ref()),
                    );
                    status_eprintln!(
                        "[castforge:codegen] Target: {:?} | Constant Weights: {} B | \
                         Activation Workspace: {} B (Naive: {} B, Saved: {} B across {} slots)",
                        tgt,
                        plan.total_constant_bytes,
                        plan.total_activation_bytes,
                        plan.naive_activation_bytes,
                        plan.saved_activation_bytes(),
                        plan.reusable_slot_count
                    );
                    let code = generate_code_with_config(&module, tgt, &cfg)?;
                    write_text_output(output.as_ref(), &code)?;
                }
            }
        }

        Commands::Bench(args) => {
            let BenchArgs {
                input,
                target,
                passes,
                weights,
                func,
                inputs: raw_inputs,
                input_files,
                arch,
                threads,
                autotune,
                tuning_records,
                warmup,
                iters,
                min_time,
                repetitions,
                skip_verify,
                tolerance,
                atol,
                rtol,
                json,
                csv,
                profile_ops,
                trace_out,
                output,
                cache_dir,
                no_cache,
                artifact,
                device,
                no_cpu_fallback,
                baseline,
                compare_passes,
                compare_metric,
                max_regression,
            } = *args;
            let (target, passes, weights, arch, threads, tolerance, cache_dir, device) = if artifact
                .is_some()
            {
                let (tolerance, threads) = if let Some(cfg) = project_cfg {
                    let tolerance = if is_explicit_cli_arg(sub_matches, "tolerance") {
                        tolerance
                    } else {
                        cfg.bench.tolerance.or(cfg.tolerance).unwrap_or(tolerance)
                    };
                    let threads = threads.or(cfg.bench.threads).or(cfg.threads);
                    (tolerance, threads)
                } else {
                    (tolerance, threads)
                };
                (
                    target, passes, weights, arch, threads, tolerance, cache_dir, device,
                )
            } else {
                let passes = resolve_config_passes(
                    passes,
                    project_cfg.and_then(|cfg| cfg.bench.passes.as_ref()),
                    project_cfg.and_then(|cfg| cfg.passes.as_ref()),
                );
                let weights = resolve_config_weights(
                    weights,
                    project_cfg.and_then(|cfg| cfg.bench.weights.as_ref()),
                    project_cfg.and_then(|cfg| cfg.weights.as_ref()),
                );
                if let Some(cfg) = project_cfg {
                    let tolerance = if is_explicit_cli_arg(sub_matches, "tolerance") {
                        tolerance
                    } else {
                        cfg.bench.tolerance.or(cfg.tolerance).unwrap_or(tolerance)
                    };
                    let threads = threads.or(cfg.bench.threads).or(cfg.threads);
                    let target = target.or_else(|| {
                        cfg.bench.target.clone().or_else(|| {
                            cfg.target
                                .as_ref()
                                .filter(|t| is_jit_bench_target(t))
                                .cloned()
                        })
                    });
                    let arch = arch.or_else(|| cfg.bench.arch.clone().or_else(|| cfg.arch.clone()));
                    let cache_dir = resolve_config_cache_dir(
                        cache_dir,
                        no_cache,
                        loaded_config.source().unwrap_or(ConfigSource::Discovered),
                        cfg.bench.cache_dir.as_ref(),
                        cfg.cache_dir.as_ref(),
                    );
                    let is_wgsl = target
                        .as_deref()
                        .is_some_and(|t| t.trim().eq_ignore_ascii_case("wgsl"));
                    let device = resolve_config_device(
                        device,
                        is_wgsl,
                        cfg.bench.device.as_ref(),
                        cfg.device.as_ref(),
                    );
                    (
                        target, passes, weights, arch, threads, tolerance, cache_dir, device,
                    )
                } else {
                    (
                        target, passes, weights, arch, threads, tolerance, cache_dir, device,
                    )
                }
            };
            if json && csv {
                anyhow::bail!("Conflicting flags: specify either --json or --csv, not both");
            }
            if csv && profile_ops {
                anyhow::bail!(
                    "Conflicting flags: --profile-ops cannot be combined with --csv because CSV \
                     output omits per-operator profiling tables; use --json or default text \
                     output with --profile-ops, or use --trace-out to write a Chrome Trace file"
                );
            }
            if baseline.is_some() && compare_passes {
                anyhow::bail!(
                    "Conflicting flags: --baseline and --compare-passes cannot be combined"
                );
            }
            if let Some(pct) = max_regression {
                if !pct.is_finite() || pct < 0.0 {
                    anyhow::bail!("Invalid --max-regression `{pct}`: must be finite and >= 0.0");
                }
                if baseline.is_none() && !compare_passes {
                    anyhow::bail!(
                        "--max-regression requires either --baseline <PATH> or --compare-passes"
                    );
                }
            }
            if compare_passes && artifact.is_some() {
                anyhow::bail!("--compare-passes cannot be combined with --artifact");
            }
            if compare_passes && passes.is_none() {
                anyhow::bail!("--compare-passes requires -p/--passes <PIPELINE>");
            }
            if repetitions == 0 {
                anyhow::bail!("Invalid --repetitions `0`: must be >= 1");
            }
            const MAX_BENCH_MIN_TIME_SECS: f64 = 3600.0;
            const MAX_BENCH_TOTAL_SECS: f64 = 86_400.0;
            if let Some(t) = min_time {
                if !t.is_finite() || t <= 0.0 || t > MAX_BENCH_MIN_TIME_SECS {
                    anyhow::bail!(
                        "Invalid --min-time `{t}`: must be finite, > 0, and <= \
                         {MAX_BENCH_MIN_TIME_SECS}"
                    );
                }
                let total = t * (repetitions as f64);
                if !total.is_finite() || total > MAX_BENCH_TOTAL_SECS {
                    anyhow::bail!(
                        "Invalid --min-time `{t}` with --repetitions `{repetitions}`: \
                         total duration exceeds {MAX_BENCH_TOTAL_SECS}s"
                    );
                }
            }
            let enable_profile = profile_ops || trace_out.is_some();
            let (atol_val, rtol_val) = resolve_tolerances(Some(tolerance), atol, rtol)?;
            if let Some(artifact_path) = artifact.as_ref() {
                if input.is_some()
                    || func.is_some()
                    || passes.is_some()
                    || weights.is_some()
                    || arch.is_some()
                    || autotune
                    || tuning_records.is_some()
                    || enable_profile
                    || cache_dir.is_some()
                    || no_cache
                    || device.is_some()
                    || no_cpu_fallback
                {
                    anyhow::bail!(
                        "--artifact cannot be combined with input MLIR, --func, --passes, \
                         --weights, --arch, --autotune, --tuning-records, --profile-ops, \
                         --trace-out, --cache-dir, --no-cache, --device, or --no-cpu-fallback"
                    );
                }
                if let Some(t) = target.as_deref() {
                    anyhow::bail!(
                        "`-t/--target {t}` is not supported with `castforge bench --artifact`: \
                         precompiled artifacts already contain compiled native code. \
                         Omit `-t/--target`, or remove `--artifact` to benchmark in JIT mode."
                    );
                }
                let validated_threads = threads.map(validate_thread_count).transpose()?;
                let loaded_baseline = baseline.as_deref().map(load_bench_baseline).transpose()?;
                let bench = benchmark_precompiled_artifact(
                    artifact_path,
                    raw_inputs.as_deref(),
                    &input_files,
                    validated_threads,
                    warmup,
                    iters,
                    min_time,
                    repetitions,
                    atol_val,
                    rtol_val,
                )?;
                let comparison = loaded_baseline.as_ref().map(|base| {
                    build_bench_comparison(
                        base,
                        &bench,
                        BenchComparisonMode::Baseline,
                        baseline.as_ref().map(|p| p.display().to_string()),
                        None,
                        compare_metric,
                        max_regression,
                    )
                });
                if let Some(cmp) = comparison.as_ref() {
                    emit_metadata_warnings(cmp);
                }
                let text = if let (Some(base), Some(cmp)) =
                    (loaded_baseline.as_ref(), comparison.as_ref())
                {
                    if json {
                        format_bench_comparison_json(base, &bench, cmp)?
                    } else if csv {
                        format!(
                            "{}{}",
                            format_bench_csv(&bench),
                            format_bench_comparison_csv_rows(base, &bench, cmp)
                        )
                    } else {
                        format!(
                            "{}\n{}",
                            format_bench_human(&bench, warmup),
                            format_bench_comparison_human(cmp)
                        )
                    }
                } else if json {
                    format!("{}\n", serde_json::to_string_pretty(&bench)?)
                } else if csv {
                    format_bench_csv(&bench)
                } else {
                    format_bench_human(&bench, warmup)
                };
                write_text_output(output.as_ref(), &text)?;
                if let Some(cmp) = comparison.as_ref() {
                    enforce_regression_gate(cmp)?;
                }
                return Ok(());
            }
            let loaded_baseline = baseline.as_deref().map(load_bench_baseline).transpose()?;
            let mut module = load_any_module(input.as_ref())?;
            load_optional_weights(&mut module, weights.as_ref(), false)?;
            let unopt_module = compare_passes.then(|| module.clone());
            let passes_spec = passes.clone();
            if let Some(spec) = passes {
                let registry = PassRegistry::with_builtin_passes();
                let mut pm = crate::cli::output::build_cli_pass_manager(&registry, &spec)?;
                pm.run(&mut module)?;
            }
            let fn_id = resolve_target_func(&module, func.as_deref())?;
            let resolved_inputs =
                resolve_eval_inputs(&module, Some(fn_id), raw_inputs.as_deref(), &input_files)?;
            let target_name = target.as_deref().unwrap_or("rust");
            let tgt = match parse_codegen_target_strict(target_name)? {
                CodegenTarget::Rust => CodegenTarget::Rust,
                CodegenTarget::C => CodegenTarget::C,
                CodegenTarget::Wgsl => CodegenTarget::Wgsl,
                other => {
                    return Err(crate::codegen::emit_only_gpu_target_error(other.as_str()));
                }
            };
            if tgt != CodegenTarget::Wgsl && (device.is_some() || no_cpu_fallback) {
                anyhow::bail!(
                    "--device and --no-cpu-fallback are only supported with `-t wgsl` in \
                     `castforge bench`"
                );
            }
            let mut base_cfg = match &arch {
                Some(a) => {
                    validate_arch_profile(a)?;
                    TargetConfig::for_arch(a)
                }
                None => TargetConfig::default(),
            };
            let valid_threads = threads.map(validate_thread_count).transpose()?;
            base_cfg.profile_ops = enable_profile;
            if let Some(valid) = valid_threads {
                base_cfg.intra_op_num_threads = Some(valid);
                base_cfg.parallel = valid > 1;
                base_cfg.parallel_explicit = valid > 1;
            }
            let mut cfg = base_cfg;
            if let Some(records_path) = tuning_records.as_ref() {
                resolve_schedule_from_records_or_autotune(
                    &module,
                    &mut cfg,
                    records_path,
                    tgt,
                    autotune,
                    arch.as_deref(),
                )?;
            } else if autotune {
                let rf = build_roofline(arch.as_deref(), None, None)?;
                let rep = autotune_module(&module, &rf);
                apply_schedule_to_module(&mut module, &rep.best.config);
                apply_tuned_config_preserving_arch(&mut cfg, rep.best.config, arch.is_some());
            }
            cfg.profile_ops = enable_profile;
            if let Some(valid) = valid_threads {
                cfg.intra_op_num_threads = Some(valid);
                cfg.parallel = valid > 1;
                cfg.parallel_explicit = valid > 1;
            }
            let wgpu_device = crate::codegen::WgpuDeviceOptions::from_arg_or_env(
                device.as_deref(),
                !no_cpu_fallback,
            );
            let bench_opts = JitBenchmarkOptions {
                func: Some(fn_id),
                inputs: Some(resolved_inputs),
                warmup,
                iterations: iters,
                min_time_secs: min_time,
                repetitions,
                skip_verify,
                atol: atol_val,
                rtol: rtol_val,
                cache_dir,
                no_cache,
                wgpu_device,
            };
            let baseline_result = if let Some(base_mod) = unopt_module {
                let base_fn_id = resolve_target_func(&base_mod, func.as_deref())?;
                let base_opts = JitBenchmarkOptions {
                    func: Some(base_fn_id),
                    ..bench_opts.clone()
                };
                Some(jit_execute_and_benchmark_with_options(
                    &base_mod, tgt, &base_cfg, &base_opts,
                )?)
            } else {
                loaded_baseline
            };
            let bench = jit_execute_and_benchmark_with_options(&module, tgt, &cfg, &bench_opts)?;
            let comparison = baseline_result.as_ref().map(|base| {
                let (mode, source, pass_label) = if compare_passes {
                    (
                        BenchComparisonMode::ComparePasses,
                        Some("unoptimized".to_string()),
                        passes_spec,
                    )
                } else {
                    (
                        BenchComparisonMode::Baseline,
                        baseline.as_ref().map(|p| p.display().to_string()),
                        None,
                    )
                };
                build_bench_comparison(
                    base,
                    &bench,
                    mode,
                    source,
                    pass_label,
                    compare_metric,
                    max_regression,
                )
            });
            if let Some(cmp) = comparison.as_ref() {
                emit_metadata_warnings(cmp);
            }
            let mut written_trace: Option<&PathBuf> = None;
            if let Some(trace_path) = trace_out.as_ref() {
                if let Some(records) = bench.op_profiles.as_deref() {
                    let spans = trace_spans_from_records(records, tgt.as_str());
                    write_chrome_trace(trace_path, &spans, tgt.as_str())?;
                    written_trace = Some(trace_path);
                } else {
                    anyhow::bail!(
                        "--trace-out was requested, but target `{}` produced no operator profile \
                         records",
                        tgt.as_str()
                    );
                }
            }
            let text = if json {
                if let (Some(base), Some(cmp)) = (baseline_result.as_ref(), comparison.as_ref()) {
                    format_bench_comparison_json(base, &bench, cmp)?
                } else {
                    format!("{}\n", serde_json::to_string_pretty(&bench)?)
                }
            } else if csv {
                if let Some(trace_path) = written_trace {
                    status_eprintln!("Chrome Trace written to: {}", trace_path.display());
                }
                let mut s = format_bench_csv(&bench);
                if let (Some(base), Some(cmp)) = (baseline_result.as_ref(), comparison.as_ref()) {
                    s.push_str(&format_bench_comparison_csv_rows(base, &bench, cmp));
                }
                s
            } else {
                let mut s = format_bench_human(&bench, warmup);
                if let Some(records) = bench.op_profiles.as_deref() {
                    s.push('\n');
                    s.push_str(&format_op_profile_table(
                        records,
                        Some(bench.avg_latency_ns),
                    ));
                }
                if let Some(trace_path) = written_trace {
                    use std::fmt::Write as _;
                    let _ = writeln!(s, "Chrome Trace written to: {}", trace_path.display());
                }
                if let Some(cmp) = comparison.as_ref() {
                    s.push('\n');
                    s.push_str(&format_bench_comparison_human(cmp));
                }
                s
            };
            write_text_output(output.as_ref(), &text)?;
            if !bench.verification_skipped && !bench.numerics_verified {
                anyhow::bail!("JIT benchmark {}", bench.format_failure());
            }
            if compare_passes
                && let Some(base) = baseline_result.as_ref()
                && !base.verification_skipped
                && !base.numerics_verified
            {
                anyhow::bail!("JIT baseline benchmark {}", base.format_failure());
            }
            if let Some(cmp) = comparison.as_ref() {
                enforce_regression_gate(cmp)?;
            }
        }

        Commands::Profile {
            input,
            passes,
            weights,
            peak_gflops,
            peak_bw_gbps,
            arch,
            json,
            output,
        } => {
            let passes = resolve_config_passes(
                passes,
                project_cfg.and_then(|cfg| cfg.profile.passes.as_ref()),
                project_cfg.and_then(|cfg| cfg.passes.as_ref()),
            );
            let weights = resolve_config_weights(
                weights,
                project_cfg.and_then(|cfg| cfg.profile.weights.as_ref()),
                project_cfg.and_then(|cfg| cfg.weights.as_ref()),
            );
            let arch = if let Some(cfg) = project_cfg {
                arch.or_else(|| cfg.profile.arch.clone().or_else(|| cfg.arch.clone()))
            } else {
                arch
            };
            let roofline = build_roofline(arch.as_deref(), peak_gflops, peak_bw_gbps)?;
            let mut module = load_any_module(input.as_ref())?;
            load_optional_weights(&mut module, weights.as_ref(), false)?;
            let before = analyze_module_cost_with_roofline(&module, &roofline);
            if let Some(spec) = passes {
                let registry = PassRegistry::with_builtin_passes();
                let mut pm = crate::cli::output::build_cli_pass_manager(&registry, &spec)?;
                pm.run(&mut module)?;
                let after = analyze_module_cost_with_roofline(&module, &roofline);
                if json {
                    let payload = serde_json::json!({
                        "baseline": before,
                        "optimized": after,
                    });
                    let formatted = serde_json::to_string_pretty(&payload)?;
                    write_text_output(output.as_ref(), &format!("{formatted}\n"))?;
                } else {
                    use std::fmt::Write as _;
                    let mut report = String::new();
                    let _ = writeln!(report, "=== Baseline Cost Profile ===");
                    report.push_str(&before.summary_table());
                    let _ = writeln!(report, "\n=== Optimized Cost Profile ({spec}) ===");
                    report.push_str(&after.summary_table());
                    let _ = writeln!(report, "\n{}", format_profile_comparison(&before, &after));
                    write_text_output(output.as_ref(), &report)?;
                }
            } else if json {
                let formatted = serde_json::to_string_pretty(&before)?;
                write_text_output(output.as_ref(), &format!("{formatted}\n"))?;
            } else {
                write_text_output(output.as_ref(), &before.summary_table())?;
            }
        }

        Commands::Autotune(args) => {
            let AutotuneArgs {
                input,
                passes,
                weights,
                peak_gflops,
                peak_bw_gbps,
                top_k,
                bench_jit,
                target,
                device,
                no_cpu_fallback,
                tuning_db,
                cache_compile_failures,
                allow_analytical_fallback,
                jobs,
                tile_sizes,
                l2_tile_sizes,
                unrolls,
                split_k_values,
                simd_isa,
                max_candidates,
                arch,
                json,
                output,
                report_out,
                cache_dir,
                no_cache,
            } = *args;
            let passes = resolve_config_passes(
                passes,
                project_cfg.and_then(|cfg| cfg.autotune.passes.as_ref()),
                project_cfg.and_then(|cfg| cfg.passes.as_ref()),
            );
            let weights = resolve_config_weights(
                weights,
                project_cfg.and_then(|cfg| cfg.autotune.weights.as_ref()),
                project_cfg.and_then(|cfg| cfg.weights.as_ref()),
            );
            let (arch, target, cache_dir, device) = if let Some(cfg) = project_cfg {
                let arch = arch.or_else(|| cfg.autotune.arch.clone().or_else(|| cfg.arch.clone()));
                if bench_jit {
                    let target = target.or_else(|| {
                        cfg.autotune.target.clone().or_else(|| {
                            cfg.target
                                .as_ref()
                                .filter(|t| is_jit_bench_target(t))
                                .cloned()
                        })
                    });
                    let cache_dir = resolve_config_cache_dir(
                        cache_dir,
                        no_cache,
                        loaded_config.source().unwrap_or(ConfigSource::Discovered),
                        cfg.autotune.cache_dir.as_ref(),
                        cfg.cache_dir.as_ref(),
                    );
                    let is_wgsl = target
                        .as_deref()
                        .is_some_and(|t| t.trim().eq_ignore_ascii_case("wgsl"));
                    let device = resolve_config_device(
                        device,
                        is_wgsl,
                        cfg.autotune.device.as_ref(),
                        cfg.device.as_ref(),
                    );
                    (arch, target, cache_dir, device)
                } else {
                    (arch, target, cache_dir, device)
                }
            } else {
                (arch, target, cache_dir, device)
            };
            let roofline = build_roofline(arch.as_deref(), peak_gflops, peak_bw_gbps)?;
            let worker_jobs = match jobs {
                Some(0) => anyhow::bail!("Invalid --jobs `0`: worker count must be >= 1"),
                Some(n) => n,
                None => 1,
            };
            let search_space = build_autotune_search_space(
                arch.as_deref(),
                tile_sizes.as_deref(),
                l2_tile_sizes.as_deref(),
                unrolls.as_deref(),
                split_k_values.as_deref(),
                simd_isa.as_deref(),
                max_candidates,
            )?;
            let jit_target = if bench_jit {
                let raw_target = target.as_deref().unwrap_or("rust");
                match parse_codegen_target_strict(raw_target)? {
                    CodegenTarget::Rust => Some(CodegenTarget::Rust),
                    CodegenTarget::C => Some(CodegenTarget::C),
                    CodegenTarget::Wgsl => Some(CodegenTarget::Wgsl),
                    other => {
                        return Err(crate::codegen::emit_only_gpu_target_error(other.as_str()));
                    }
                }
            } else {
                None
            };
            if jit_target != Some(CodegenTarget::Wgsl) && (device.is_some() || no_cpu_fallback) {
                anyhow::bail!(
                    "--device and --no-cpu-fallback are only supported with `--bench-jit -t wgsl` \
                     in `castforge autotune`"
                );
            }
            let mut module = load_any_module(input.as_ref())?;
            load_optional_weights(&mut module, weights.as_ref(), false)?;
            if let Some(spec) = passes {
                let registry = PassRegistry::with_builtin_passes();
                let mut pm = crate::cli::output::build_cli_pass_manager(&registry, &spec)?;
                pm.run(&mut module)?;
            }
            let wgpu_device = crate::codegen::WgpuDeviceOptions::from_arg_or_env(
                device.as_deref(),
                !no_cpu_fallback,
            );
            let report = if let Some(jit_target) = jit_target {
                autotune_module_jit_with_options(
                    &module,
                    &roofline,
                    &JitAutotuneOptions {
                        top_k_empirically: top_k,
                        allow_analytical_fallback,
                        target: jit_target,
                        tuning_db_path: tuning_db.as_deref(),
                        cache_compile_failures,
                        jobs: worker_jobs,
                        search_space: Some(&search_space),
                        cache_dir,
                        no_cache,
                        wgpu_device,
                    },
                )?
            } else {
                autotune_module_with_search_space(&module, &roofline, &search_space)
            };
            if let Some(out_path) = output {
                let mut best_cfg = TargetConfig {
                    simd_isa: search_space.simd_isa,
                    simd_width: search_space.simd_width,
                    ..TargetConfig::default()
                };
                apply_tuned_config_preserving_arch(
                    &mut best_cfg,
                    report.best.config,
                    arch.is_some() || simd_isa.is_some(),
                );
                apply_schedule_to_module(&mut module, &best_cfg);
                let mlir_out = print_mlir(&module);
                write_text_output(Some(&out_path), &mlir_out)?;
            }
            let report_text = if json {
                format!("{}\n", serde_json::to_string_pretty(&report)?)
            } else {
                report.summary_table(top_k)
            };
            write_text_output(report_out.as_ref(), &report_text)?;
        }

        Commands::Diff(args) => {
            let DiffArgs {
                input,
                second,
                passes,
                weights,
                weights_second,
                numeric,
                func,
                inputs: raw_inputs,
                input_files,
                atol,
                rtol,
                min_cosine,
                max_rmse,
                json,
                all_tensors,
                stop_on_first_mismatch,
                mismatches_only,
                max_tensors,
                output,
            } = *args;
            let passes = if second.is_none() {
                resolve_config_passes(
                    passes,
                    project_cfg.and_then(|cfg| cfg.diff.passes.as_ref()),
                    project_cfg.and_then(|cfg| cfg.passes.as_ref()),
                )
            } else {
                passes
            };
            let weights = resolve_config_weights(
                weights,
                project_cfg.and_then(|cfg| cfg.diff.weights.as_ref()),
                project_cfg.and_then(|cfg| cfg.weights.as_ref()),
            );
            let mut mod_a = load_any_module(input.as_ref())?;
            load_optional_weights(&mut mod_a, weights.as_ref(), false)?;
            let mod_b = if let Some(sec_path) = second {
                let mut parsed_b = load_any_module(Some(&sec_path))?;
                let second_weights = weights_second.as_ref().or(weights.as_ref());
                load_optional_weights(&mut parsed_b, second_weights, false)?;
                parsed_b
            } else {
                let mut cloned = mod_a.clone();
                let spec = passes.as_deref().unwrap_or("canonicalize");
                let registry = PassRegistry::with_builtin_passes();
                let mut pm = crate::cli::output::build_cli_pass_manager(&registry, spec)?;
                pm.run(&mut cloned)?;
                cloned
            };

            if !numeric {
                let diff_txt = diff_modules(&mod_a, &mod_b);
                write_text_output(output.as_ref(), &diff_txt)?;
            } else {
                let (atol_val, rtol_val) = resolve_tolerances(None, atol, rtol)?;
                let fn_a = resolve_target_func(&mod_a, func.as_deref())?;
                let fn_b = resolve_target_func(&mod_b, func.as_deref())?;
                let eval_inputs =
                    resolve_eval_inputs(&mod_a, Some(fn_a), raw_inputs.as_deref(), &input_files)?;
                if !all_tensors {
                    let out_a = evaluate_function(&mod_a, fn_a, &eval_inputs)?;
                    let out_b = evaluate_function(&mod_b, fn_b, &eval_inputs)?;
                    let rep = compare_output_tensors_with_metrics(
                        &out_a, &out_b, atol_val, rtol_val, min_cosine, max_rmse,
                    )?;
                    let text = format_numeric_diff_output(&rep, json)?;
                    write_text_output(output.as_ref(), &text)?;
                    if !rep.passed {
                        anyhow::bail!("{}", rep.format_failure());
                    }
                } else {
                    let trace_a = evaluate_function_with_trace(&mod_a, fn_a, &eval_inputs)?;
                    let trace_b = evaluate_function_with_trace(&mod_b, fn_b, &eval_inputs)?;
                    let rep = compare_output_tensors_with_metrics(
                        &trace_a.outputs,
                        &trace_b.outputs,
                        atol_val,
                        rtol_val,
                        min_cosine,
                        max_rmse,
                    )?;
                    let inter = compare_intermediate_tensors(
                        &trace_a.intermediates,
                        &trace_b.intermediates,
                        atol_val,
                        rtol_val,
                        min_cosine,
                        max_rmse,
                        stop_on_first_mismatch,
                    )?;
                    let fmt_opts = AllTensorsDiffFormatOptions {
                        json,
                        mismatches_only,
                        max_tensors,
                        baseline_omitted_subgraphs: trace_a.omitted_subgraphs,
                        candidate_omitted_subgraphs: trace_b.omitted_subgraphs,
                    };
                    let text = format_all_tensors_numeric_diff_output(&rep, &inter, &fmt_opts)?;
                    write_text_output(output.as_ref(), &text)?;
                    if let Some(first) = &inter.first_mismatch {
                        anyhow::bail!("{}", first.format_failure());
                    }
                    if let Some(reason) = &inter.alignment_failure {
                        anyhow::bail!("{reason}");
                    }
                    if !rep.passed {
                        anyhow::bail!("{}", rep.format_failure());
                    }
                }
            }
        }

        Commands::Inspect {
            input,
            weights,
            passes,
            json,
            output,
        } => {
            let allow_ir_cfg = !inspect_input_disallows_ir_flags(input.as_ref());
            let weights = resolve_config_weights(
                weights,
                project_cfg
                    .filter(|_| allow_ir_cfg)
                    .and_then(|cfg| cfg.inspect.weights.as_ref()),
                project_cfg
                    .filter(|_| allow_ir_cfg)
                    .and_then(|cfg| cfg.weights.as_ref()),
            );
            let passes = resolve_config_passes(
                passes,
                project_cfg
                    .filter(|_| allow_ir_cfg)
                    .and_then(|cfg| cfg.inspect.passes.as_ref()),
                project_cfg
                    .filter(|_| allow_ir_cfg)
                    .and_then(|cfg| cfg.passes.as_ref()),
            );
            run_inspect(
                input.as_ref(),
                weights.as_ref(),
                passes.as_deref(),
                json,
                output.as_ref(),
            )?;
        }

        Commands::Import {
            input,
            format,
            passes,
            output,
            save_weights,
            synthetic_weights,
            bytecode:
                BytecodeEmitArgs {
                    emit_bytecode,
                    bytecode_version,
                },
            resources:
                ResourceEmitArgs {
                    emit_resources,
                    max_inline_resource_bytes,
                },
        } => {
            let passes = resolve_config_passes(
                passes,
                project_cfg.and_then(|cfg| cfg.import.passes.as_ref()),
                project_cfg.and_then(|cfg| cfg.passes.as_ref()),
            );
            let fmt = match format {
                Some(f) => f,
                None => detect_import_format(&input)?.to_string(),
            };
            let mut module = match fmt.trim().to_ascii_lowercase().as_str() {
                "mlirbc" => {
                    let bytes = fs::read(&input)
                        .with_context(|| format!("Failed to read {}", input.display()))?;
                    parse_mlir_bytecode(&bytes).with_context(|| {
                        format!("Failed to decode MLIR bytecode {}", input.display())
                    })?
                }
                "gguf" => import_gguf_file(&input)?,
                "safetensors" | "st" => import_safetensors_file(&input)?,
                "hf" | "huggingface" | "config.json" => {
                    if synthetic_weights {
                        status_eprintln!(
                            "Notice: --synthetic-weights enabled; generating deterministic \
                             synthetic weights for missing HuggingFace tensors."
                        );
                    }
                    import_hf_model_dir_with_options(&input, synthetic_weights)?
                }
                "onnx" | "onnx.json" | "json" => import_onnx_file(&input)?,
                other => {
                    anyhow::bail!(
                        "Unknown import format `{other}` \
                         (expected: mlirbc, gguf, safetensors, onnx, or hf)"
                    )
                }
            };
            if let Some(spec) = passes {
                let registry = PassRegistry::with_builtin_passes();
                let mut pm = crate::cli::output::build_cli_pass_manager(&registry, &spec)?;
                pm.run(&mut module)?;
            }
            let saved_weights = save_weights.is_some();
            if let Some(sw_path) = save_weights {
                save_weights_to_path(&module.tensor_store, &sw_path, true)?;
            }
            let print_opts = PrintOptions {
                emit_resources: effective_resource_policy(emit_resources.into(), saved_weights),
                max_inline_resource_bytes,
                ..PrintOptions::default()
            };
            emit_module_output(
                "import",
                &module,
                output.as_ref(),
                print_opts,
                emit_bytecode,
                bytecode_version,
                saved_weights,
                true,
            )?;
        }

        Commands::Export(args) => {
            let ExportArgs {
                input,
                output,
                format,
                passes,
                weights,
                save_weights,
                bytecode_version,
                resources:
                    ResourceEmitArgs {
                        emit_resources,
                        max_inline_resource_bytes,
                    },
                external_data,
                external_data_threshold,
                external_data_location,
                gguf_type,
                gguf_pure,
                gguf_leave_output_tensor,
                gguf_output_tensor_type,
                imatrix,
                gguf_token_embedding_type,
                gguf_tensor_type,
                max_shard_size,
            } = *args;
            let passes = resolve_config_passes(
                passes,
                project_cfg.and_then(|cfg| cfg.export.passes.as_ref()),
                project_cfg.and_then(|cfg| cfg.passes.as_ref()),
            );
            let weights = resolve_config_weights(
                weights,
                project_cfg.and_then(|cfg| cfg.export.weights.as_ref()),
                project_cfg.and_then(|cfg| cfg.weights.as_ref()),
            );
            let fmt = match format {
                Some(f) => f,
                None => detect_export_format(&output)?.to_string(),
            };
            let normalized_fmt = fmt.trim().to_ascii_lowercase();
            if !matches!(
                normalized_fmt.as_str(),
                "mlirbc"
                    | "gguf"
                    | "safetensors"
                    | "st"
                    | "onnx"
                    | "onnx-bytes"
                    | "onnx-json"
                    | "onnx.json"
                    | "json"
            ) {
                anyhow::bail!(
                    "Unknown export format `{normalized_fmt}` \
                     (expected: mlirbc, onnx, onnx-json, gguf, or safetensors)"
                );
            }
            let has_gguf_opts = gguf_type.is_some()
                || gguf_pure
                || gguf_leave_output_tensor
                || gguf_output_tensor_type.is_some()
                || imatrix.is_some()
                || gguf_token_embedding_type.is_some()
                || !gguf_tensor_type.is_empty();
            if normalized_fmt != "gguf" && has_gguf_opts {
                anyhow::bail!(
                    "GGUF quantization flags (`--gguf-type`, `--gguf-pure`, \
                     `--gguf-leave-output-tensor`, `--gguf-output-tensor-type`, `--imatrix`, \
                     `--gguf-token-embedding-type`, `--gguf-tensor-type`) are only \
                     supported when exporting to `gguf` format \
                     (resolved format: `{normalized_fmt}`)"
                );
            }
            if bytecode_version.is_some() && normalized_fmt != "mlirbc" {
                anyhow::bail!(
                    "`--bytecode-version` is only supported when exporting to `mlirbc` format \
                     (resolved format: `{normalized_fmt}`)"
                );
            }
            if max_shard_size.is_some() && !matches!(normalized_fmt.as_str(), "safetensors" | "st")
            {
                anyhow::bail!(
                    "`--max-shard-size` is only supported when exporting to `safetensors` format \
                     (resolved format: `{normalized_fmt}`)"
                );
            }
            let gguf_opts = if normalized_fmt == "gguf" && has_gguf_opts {
                let parsed_preset = gguf_type
                    .as_deref()
                    .map(GgufExportPreset::parse)
                    .transpose()?;
                let parsed_output_ty = gguf_output_tensor_type
                    .as_deref()
                    .map(GgmlType::parse_export_target)
                    .transpose()?;
                let parsed_token_embd_ty = gguf_token_embedding_type
                    .as_deref()
                    .map(GgmlType::parse_export_target)
                    .transpose()?;
                let parsed_tensor_overrides = gguf_tensor_type
                    .iter()
                    .map(|spec| GgufTensorTypeOverride::parse(spec))
                    .collect::<Result<Vec<_>>>()?;
                let opts = GgufExportOptions {
                    target_type: None,
                    preset: parsed_preset,
                    pure: gguf_pure,
                    leave_output_tensor: gguf_leave_output_tensor,
                    output_tensor_type: parsed_output_ty,
                    token_embedding_type: parsed_token_embd_ty,
                    tensor_type_overrides: parsed_tensor_overrides,
                    imatrix,
                };
                opts.validate()?;
                Some(opts)
            } else {
                None
            };
            let mut module = load_any_module(input.as_ref())?;
            load_optional_weights(&mut module, weights.as_ref(), false)?;
            if let Some(spec) = passes {
                let registry = PassRegistry::with_builtin_passes();
                let mut pm = crate::cli::output::build_cli_pass_manager(&registry, &spec)?;
                pm.run(&mut module)?;
            }
            let saved_weights = save_weights.is_some();
            match normalized_fmt.as_str() {
                "mlirbc" => {
                    let bc_opts = BytecodeWriteOptions {
                        version: bytecode_version.unwrap_or(DEFAULT_BYTECODE_VERSION),
                        emit_resources: effective_resource_policy(
                            emit_resources.into(),
                            saved_weights,
                        ),
                        max_inline_resource_bytes,
                        ..BytecodeWriteOptions::default()
                    };
                    let (bytes, report) = write_mlir_bytecode_with_report(&module, bc_opts)?;
                    warn_omitted_resources(
                        "export",
                        &report,
                        saved_weights,
                        ResourceWarningMode::SaveWeights,
                        true,
                    );
                    atomic_write_bytes(&output, &bytes)?;
                }
                "gguf" => {
                    if let Some(opts) = gguf_opts {
                        let report = export_gguf_file_with_report(&module, &output, &opts)?;
                        warn_gguf_export_fallbacks(&report);
                    } else {
                        export_gguf_file(&module, &output)?;
                    }
                }
                "safetensors" | "st" => {
                    let view = ExportTensorView::from_module(&module);
                    if TensorStore::is_safetensors_index_path(&output) || max_shard_size.is_some() {
                        let opts = SafetensorsShardOptions {
                            max_shard_size: max_shard_size
                                .unwrap_or(DEFAULT_SAFETENSORS_MAX_SHARD_SIZE),
                        };
                        let report = view.save_safetensors_sharded(&output, opts)?;
                        report_safetensors_save("[castforge:export]", &output, &report, true);
                    } else {
                        view.save_safetensors_file(&output)?;
                    }
                }
                "onnx" | "onnx-bytes" => {
                    let opts = OnnxExportOptions {
                        external_data_mode: external_data.into(),
                        size_threshold_bytes: external_data_threshold,
                        external_data_location,
                        ..OnnxExportOptions::default()
                    };
                    export_onnx_binary_file_with_options(&module, &output, &opts)?;
                }
                "onnx-json" | "onnx.json" | "json" => export_onnx_file(&module, &output)?,
                other => anyhow::bail!(
                    "Unknown export format `{other}` \
                     (expected: mlirbc, onnx, onnx-json, gguf, or safetensors)"
                ),
            }
            if let Some(sw_path) = save_weights {
                save_weights_to_path(&module.tensor_store, &sw_path, true)?;
            }
        }

        Commands::Chain {
            input,
            stages,
            weights,
            output,
        } => {
            let weights = resolve_config_weights(
                weights,
                project_cfg.and_then(|cfg| cfg.chain.weights.as_ref()),
                project_cfg.and_then(|cfg| cfg.weights.as_ref()),
            );
            let registry = PassRegistry::with_builtin_passes();
            let (mut chain, first_in, last_out) = build_translator_chain_with_input(
                &registry,
                &stages,
                weights.clone(),
                input.clone(),
            )?;
            let disk_input = input.as_ref().is_some_and(|p| p.as_os_str() != "-");
            let first_stage_is_mlirbc = chain
                .describe_stages()
                .first()
                .is_some_and(|d| d.starts_with("parse-mlirbc "));
            let first_stage_is_mlir_text = chain
                .describe_stages()
                .first()
                .is_some_and(|d| d.starts_with("parse-mlir "));

            let initial = if first_in == "bytes" {
                if disk_input && !first_stage_is_mlirbc {
                    Payload::Bytes(Vec::new())
                } else {
                    Payload::Bytes(read_input_bytes(input.as_ref())?)
                }
            } else {
                let raw = read_input_bytes(input.as_ref())?;
                if is_mlir_bytecode(&raw) && first_stage_is_mlir_text {
                    let rewritten = format!("parse-mlirbc | {stages}");
                    let (bc_chain, _, _) =
                        build_translator_chain_with_input(&registry, &rewritten, weights, input)?;
                    chain = bc_chain;
                    Payload::Bytes(raw)
                } else {
                    let text = String::from_utf8(raw).map_err(|err| {
                        anyhow::anyhow!("Failed to read chain input as UTF-8 text: {err}")
                    })?;
                    Payload::Text(text)
                }
            };
            let stage_descs = chain.describe_stages();
            verbose_eprintln!(
                "[castforge:verbose] chain: executing {} stage(s)",
                stage_descs.len(),
            );
            for (idx, desc) in stage_descs.iter().enumerate() {
                status_eprintln!("[castforge:chain] stage #{}: {desc}", idx + 1);
            }
            let result = chain.execute(initial)?;
            match result {
                Payload::Bytes(b) => {
                    if is_mlir_bytecode(&b) {
                        write_bytecode_output(output.as_ref(), &b)?;
                    } else {
                        write_binary_output(output.as_ref(), &b)?;
                    }
                }
                Payload::Text(s) => {
                    write_text_output(output.as_ref(), &s)?;
                }
                Payload::Ir(m) => {
                    let _ = last_out;
                    let text = print_mlir(&m);
                    write_text_output(output.as_ref(), &text)?;
                }
            }
        }

        Commands::Link {
            inputs,
            compose,
            passes,
            weights,
            output,
            bytecode:
                BytecodeEmitArgs {
                    emit_bytecode,
                    bytecode_version,
                },
        } => {
            let passes = resolve_config_passes(
                passes,
                project_cfg.and_then(|cfg| cfg.link.passes.as_ref()),
                project_cfg.and_then(|cfg| cfg.passes.as_ref()),
            );
            let weights = resolve_config_weights(
                weights,
                project_cfg.and_then(|cfg| cfg.link.weights.as_ref()),
                project_cfg.and_then(|cfg| cfg.weights.as_ref()),
            );
            let mut base = load_mlir_module(inputs.first())?;
            for path in inputs.iter().skip(1) {
                let other = load_mlir_module(Some(path))?;
                link_modules(&mut base, &other)?;
            }
            load_optional_weights(&mut base, weights.as_ref(), false)?;
            if let Some(pair) = compose {
                let Some((f1, rest)) = pair.split_once(',') else {
                    anyhow::bail!(
                        "Invalid --compose `{pair}`: expected `first_fn,second_fn` \
                         or `first_fn,second_fn:entry_name`"
                    );
                };
                let (f2, entry_name) = match rest.split_once(':') {
                    Some((second, entry)) => (second.trim(), entry.trim()),
                    None => (rest.trim(), "composed_main"),
                };
                if f1.trim().is_empty() || f2.is_empty() || entry_name.is_empty() {
                    anyhow::bail!("Invalid --compose `{pair}`: function names must be non-empty");
                }
                let mut comp = ComposeFunctionsPass {
                    first: f1.trim().to_string(),
                    second: f2.to_string(),
                    entry_name: entry_name.to_string(),
                    strict: true,
                };
                let res = comp.run(&mut base)?;
                if !res.changed {
                    anyhow::bail!(
                        "Failed to compose `{}` and `{}` into `{entry_name}`: \
                         composition produced no changes",
                        f1.trim(),
                        f2
                    );
                }
            }
            if let Some(spec) = passes {
                let registry = PassRegistry::with_builtin_passes();
                let mut pm = crate::cli::output::build_cli_pass_manager(&registry, &spec)?;
                pm.run(&mut base)?;
            }
            let mut seen_syms = std::collections::HashSet::new();
            for fn_id in base.functions() {
                if let Some(sym) = base.ops[fn_id]
                    .attributes
                    .get("sym_name")
                    .and_then(|a| a.as_str())
                    && !seen_syms.insert(sym.to_string())
                {
                    anyhow::bail!("Linked module contains duplicate function symbol `@{sym}`");
                }
            }
            emit_module_output(
                "link",
                &base,
                output.as_ref(),
                PrintOptions::default(),
                emit_bytecode,
                bytecode_version,
                false,
                false,
            )?;
        }

        Commands::ListPasses {
            filter,
            tier,
            tree,
            options,
            json,
            output,
        } => {
            use std::fmt::Write as _;
            let registry = PassRegistry::with_builtin_passes();
            let tier_filter = tier.as_deref().map(parse_pass_tier_strict).transpose()?;
            let q = filter.as_deref().unwrap_or("").to_ascii_lowercase();
            let entries: Vec<(&str, &str)> = registry
                .list()
                .filter(|(n, d)| {
                    let cat = registry.catalog_entry(n);
                    let entry_tier = cat.map(|c| c.tier.as_str()).unwrap_or("rewrite");
                    if let Some(req_tier) = tier_filter
                        && entry_tier != req_tier
                    {
                        return false;
                    }
                    if q.is_empty() {
                        return true;
                    }
                    let in_meta = cat.is_some_and(|c| {
                        c.family.to_ascii_lowercase().contains(&q)
                            || c.tier.to_ascii_lowercase().contains(&q)
                            || c.options
                                .iter()
                                .any(|o| o.name.to_ascii_lowercase().contains(&q))
                    });
                    n.to_ascii_lowercase().contains(&q)
                        || d.to_ascii_lowercase().contains(&q)
                        || entry_tier.to_ascii_lowercase().contains(&q)
                        || in_meta
                })
                .collect();

            let text = if json {
                let items: Vec<serde_json::Value> = entries
                    .iter()
                    .map(|&(name, desc)| {
                        let cat = registry.catalog_entry(name);
                        let children: Vec<String> =
                            cat.map(|c| c.child_passes.clone()).unwrap_or_else(|| {
                                registry
                                    .create_pass(name, &Default::default())
                                    .ok()
                                    .map(|p| {
                                        p.child_passes().iter().map(|s| (*s).to_string()).collect()
                                    })
                                    .unwrap_or_default()
                            });
                        let family = cat.map(|c| c.family.as_str()).unwrap_or("custom");
                        let tier = cat.map(|c| c.tier.as_str()).unwrap_or("rewrite");
                        let pass_opts = cat.map(|c| c.options.as_slice()).unwrap_or(&[]);
                        serde_json::json!({
                            "name": name,
                            "family": family,
                            "tier": tier,
                            "description": desc,
                            "is_composite": !children.is_empty(),
                            "child_passes": children,
                            "options": pass_opts,
                        })
                    })
                    .collect();
                format!("{}\n", serde_json::to_string_pretty(&items)?)
            } else {
                let mut out = String::new();
                let _ = writeln!(
                    out,
                    "Available CastForge Passes ({} matched):",
                    entries.len()
                );
                let _ = writeln!(
                    out,
                    "{:<26} {:<15} {:<11} DESCRIPTION",
                    "PASS NAME", "FAMILY", "TIER"
                );
                let _ = writeln!(out, "{}", "-".repeat(96));
                for (name, desc) in entries {
                    let cat = registry.catalog_entry(name);
                    let family = cat.map(|c| c.family.as_str()).unwrap_or("custom");
                    let tier = cat.map(|c| c.tier.as_str()).unwrap_or("rewrite");
                    let _ = writeln!(out, "{name:<26} {family:<15} {tier:<11} {desc}");
                    if tree {
                        let children: Vec<String> =
                            cat.map(|c| c.child_passes.clone()).unwrap_or_else(|| {
                                registry
                                    .create_pass(name, &Default::default())
                                    .ok()
                                    .map(|p| {
                                        p.child_passes().iter().map(|s| (*s).to_string()).collect()
                                    })
                                    .unwrap_or_default()
                            });
                        for (idx, child) in children.iter().enumerate() {
                            let branch = if idx + 1 == children.len() {
                                "└─"
                            } else {
                                "├─"
                            };
                            let _ = writeln!(out, "  {branch} {child}");
                        }
                    }
                    if options
                        && let Some(cat_entry) = cat
                        && !cat_entry.options.is_empty()
                    {
                        for opt in &cat_entry.options {
                            let def = if opt.default.is_empty() {
                                "\"\"".to_string()
                            } else {
                                opt.default.clone()
                            };
                            let _ = writeln!(
                                out,
                                "      arg: {}=<val> (default: {}) — {}",
                                opt.name, def, opt.desc
                            );
                        }
                    }
                }
                let _ = writeln!(out);
                let _ = writeln!(out, "Tier Legend:");
                let _ = writeln!(
                    out,
                    "  rewrite    - Transforms IR structure or weights into executable operations"
                );
                let _ = writeln!(
                    out,
                    "  hint       - Stamps metadata attributes only (not lowered by src/codegen/)"
                );
                let _ = writeln!(
                    out,
                    "  simulation - Emulates fake quantization without packed hardware types"
                );
                let _ = writeln!(
                    out,
                    "  preset     - Composite optimization pipeline bundling multiple passes"
                );
                out
            };
            write_text_output(output.as_ref(), &text)?;
        }

        Commands::ListTargets {
            filter,
            json,
            output,
        } => {
            run_list_targets(filter.as_deref(), json, output.as_ref())?;
        }

        Commands::Cache(mut args) => {
            if let Some(loaded) = loaded_project {
                args.cache_dir = resolve_config_cache_dir(
                    args.cache_dir,
                    false,
                    loaded.source,
                    None,
                    loaded.config.cache_dir.as_ref(),
                );
            }
            run_cache_command(args)?;
        }

        Commands::Doctor {
            json,
            output,
            strict,
            cc,
            ar,
        } => {
            let options = DoctorOptions {
                cc,
                ar,
                ..DoctorOptions::default()
            };
            let (text, report) = run_doctor(&options, json)?;
            write_text_output(output.as_ref(), &text)?;
            if strict && report.has_failures() {
                anyhow::bail!(
                    "Host environment check failed ({} missing prerequisite(s))",
                    report.summary.missing
                );
            }
        }

        Commands::ListDevices {
            filter,
            json,
            output,
        } => {
            run_list_devices(filter.as_deref(), json, output.as_ref())?;
        }

        Commands::Reduce(args) => {
            let ReduceArgs {
                input,
                test,
                output,
                weights,
                timeout,
                max_steps,
                verify_shapes,
                resources:
                    ResourceEmitArgs {
                        emit_resources,
                        max_inline_resource_bytes,
                    },
                bytecode:
                    BytecodeEmitArgs {
                        emit_bytecode,
                        bytecode_version,
                    },
            } = *args;
            let weights = resolve_config_weights(
                weights,
                project_cfg.and_then(|cfg| cfg.reduce.weights.as_ref()),
                project_cfg.and_then(|cfg| cfg.weights.as_ref()),
            );
            let verify_shapes = resolve_config_verify_shapes(
                verify_shapes,
                project_cfg.and_then(|cfg| cfg.reduce.verify_shapes),
                project_cfg.and_then(|cfg| cfg.verify_shapes),
            );
            let module = load_mlir_module(input.as_ref())?;
            if let Some(ref weights_path) = weights {
                if !weights_path.exists() {
                    anyhow::bail!("Weights file not found: {}", weights_path.display());
                }
                if !weights_path.is_file() {
                    anyhow::bail!(
                        "Weights path is not a regular file: {}",
                        weights_path.display()
                    );
                }
            }
            let print_opts = PrintOptions {
                emit_resources: emit_resources.into(),
                max_inline_resource_bytes,
                ..PrintOptions::default()
            };
            let timeout_dur = Duration::from_secs(timeout);
            let cfg = ReduceConfig {
                max_steps,
                verify_shapes,
                log_progress: !crate::cli::output::is_quiet(),
            };
            let (reduced, _report) =
                ddmin_reduce_module_with_diagnostics(&module, &cfg, |cand, is_baseline| {
                    let cmd_out = run_external_command_on_mlir_with_options(
                        &test,
                        cand,
                        timeout_dur,
                        weights.as_deref(),
                        print_opts,
                    )?;
                    if cmd_out.is_success() {
                        return Ok(InterestingnessResult::Interesting);
                    }
                    if !is_baseline && cmd_out.status == ExternalCmdStatus::TimedOut {
                        status_eprintln!(
                            "[castforge:reduce] warning: test command timed out after {}s",
                            timeout_dur.as_secs()
                        );
                    }
                    let detail =
                        is_baseline.then(|| cmd_out.format_failure_details(&test, timeout_dur));
                    Ok(InterestingnessResult::NotInteresting(detail))
                })?;
            emit_module_output(
                "reduce",
                &reduced,
                output.as_ref(),
                print_opts,
                emit_bytecode,
                bytecode_version,
                false,
                false,
            )?;
        }

        Commands::GenerateShellCompletion { shell } => {
            let script = generate_shell_completion_script(shell)?;
            write_text_output(None, &script)?;
        }

        Commands::DirectPass(_) => unreachable!("DirectPass handled before config loading"),

        Commands::Serve(args) => {
            #[cfg(feature = "serving")]
            {
                let env_api_key_set = std::env::var(crate::cli::serve::API_KEY_ENV_VAR)
                    .ok()
                    .is_some_and(|v| !v.trim().is_empty());
                let resolved =
                    resolve_serve_config(&args, sub_matches, loaded_project, env_api_key_set)?;
                let model_control_mode = match resolved.model_control_mode {
                    crate::cli::args::ModelControlModeArg::None => {
                        castforge_serving::ModelControlMode::None
                    }
                    crate::cli::args::ModelControlModeArg::Explicit => {
                        castforge_serving::ModelControlMode::Explicit
                    }
                    crate::cli::args::ModelControlModeArg::Poll => {
                        castforge_serving::ModelControlMode::Poll
                    }
                };
                let log_format = resolved.log_format.map(|fmt| match fmt {
                    crate::cli::args::LogFormatArg::Text => {
                        castforge_serving::AccessLogFormat::Text
                    }
                    crate::cli::args::LogFormatArg::Json => {
                        castforge_serving::AccessLogFormat::Json
                    }
                });
                let model_version_policy = match resolved.model_version_policy {
                    crate::cli::args::ModelVersionPolicyArg::Latest { num_versions } => {
                        castforge_serving::ModelVersionPolicy::Latest { num_versions }
                    }
                    crate::cli::args::ModelVersionPolicyArg::All => {
                        castforge_serving::ModelVersionPolicy::All
                    }
                    crate::cli::args::ModelVersionPolicyArg::Specific(versions) => {
                        castforge_serving::ModelVersionPolicy::Specific(versions)
                    }
                };
                crate::cli::serve::run_serve(&crate::cli::serve::ServeOptions {
                    model: resolved.model.as_deref(),
                    model_repository: resolved.model_repository.as_deref(),
                    metadata: resolved.metadata.as_deref(),
                    model_control_mode,
                    repository_poll_secs: resolved.repository_poll_secs,
                    model_version_policy,
                    exit_on_error: resolved.exit_on_error,
                    host: &resolved.host,
                    port: resolved.port,
                    workers: resolved.workers,
                    max_body_bytes: resolved.max_body_bytes,
                    keep_alive_timeout_secs: resolved.keep_alive_timeout_secs,
                    max_keep_alive_requests: resolved.max_keep_alive_requests,
                    cors_allow_origin: resolved.cors_allow_origin.as_deref(),
                    api_keys: &args.api_keys,
                    api_key_file: resolved.api_key_file.as_deref(),
                    metrics_enabled: resolved.metrics,
                    metrics_port: resolved.metrics_port,
                    metrics_address: resolved.metrics_address.as_deref(),
                    max_batch_size: resolved.max_batch_size,
                    max_batch_delay_us: resolved.max_batch_delay_us,
                    preferred_batch_sizes: &resolved.preferred_batch_sizes,
                    access_log: resolved.access_log,
                    log_format,
                    access_log_health: resolved.access_log_health,
                })?;
            }
            #[cfg(not(feature = "serving"))]
            {
                let _ = args;
                anyhow::bail!(
                    "HTTP model serving (`castforge serve`) requires the `serving` Cargo feature; \
                     rebuild CastForge with `--features serving` \
                     (e.g. `cargo build --features serving`)"
                );
            }
        }
    }

    Ok(())
}

#[cfg(any(feature = "serving", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedServeConfig {
    model: Option<PathBuf>,
    model_repository: Option<PathBuf>,
    metadata: Option<PathBuf>,
    model_control_mode: crate::cli::args::ModelControlModeArg,
    repository_poll_secs: Option<u64>,
    model_version_policy: crate::cli::args::ModelVersionPolicyArg,
    exit_on_error: bool,
    host: String,
    port: u16,
    workers: Option<usize>,
    max_body_bytes: usize,
    keep_alive_timeout_secs: u64,
    max_keep_alive_requests: usize,
    cors_allow_origin: Option<String>,
    api_key_file: Option<PathBuf>,
    metrics: bool,
    metrics_port: Option<u16>,
    metrics_address: Option<String>,
    max_batch_size: Option<usize>,
    max_batch_delay_us: Option<u64>,
    preferred_batch_sizes: Vec<usize>,
    access_log: bool,
    log_format: Option<crate::cli::args::LogFormatArg>,
    access_log_health: bool,
}

#[cfg(any(feature = "serving", test))]
fn resolve_serve_config(
    args: &crate::cli::args::ServeArgs,
    sub_matches: Option<&ArgMatches>,
    loaded_project: Option<&crate::cli::config::LoadedProjectConfig>,
    env_api_key_set: bool,
) -> Result<ResolvedServeConfig> {
    use crate::cli::args::{
        LogFormatArg, ModelControlModeArg, parse_cors_allow_origin_arg,
        parse_model_version_policy_arg,
    };
    use clap::ValueEnum;

    if let Some(loaded) = loaded_project
        && loaded.source != ConfigSource::Explicit
        && !loaded.config.serve.is_empty()
    {
        anyhow::bail!(
            "Refusing to load `[serve]` settings from auto-discovered project config `{}`: \
             `[serve]` is disallowed in auto-discovered configs for security \
             (pass `--config {}` explicitly to trust it, or pass `--no-config` to ignore it)",
            loaded.path.display(),
            loaded.path.display(),
        );
    }

    let project_cfg = loaded_project.map(|loaded| &loaded.config);
    let serve_cfg = loaded_project
        .filter(|loaded| loaded.source == ConfigSource::Explicit)
        .map(|loaded| &loaded.config.serve);

    let cli_model_explicit = is_explicit_cli_arg(sub_matches, "model") || args.model.is_some();
    let cli_repo_explicit =
        is_explicit_cli_arg(sub_matches, "model_repository") || args.model_repository.is_some();
    let cli_metadata_explicit =
        is_explicit_cli_arg(sub_matches, "metadata") || args.metadata.is_some();

    if cli_model_explicit && cli_repo_explicit {
        anyhow::bail!("--model and --model-repository cannot be used together");
    }

    let model = if cli_model_explicit {
        args.model.clone()
    } else if cli_repo_explicit {
        None
    } else {
        serve_cfg.and_then(|s| s.model.clone())
    };
    let model_repository = if cli_repo_explicit {
        args.model_repository.clone()
    } else if cli_model_explicit {
        None
    } else {
        serve_cfg.and_then(|s| s.model_repository.clone())
    };
    let metadata = if cli_metadata_explicit {
        args.metadata.clone()
    } else if cli_repo_explicit || cli_model_explicit {
        None
    } else {
        serve_cfg.and_then(|s| s.metadata.clone())
    };

    // Explicit CLI `--model` supersedes config `serve.model_repository` and ignores config-only
    // repository lifecycle fields.
    let ignore_cfg_repo_fields = cli_model_explicit;

    let cli_model_control_mode_explicit = is_explicit_cli_arg(sub_matches, "model_control_mode");
    let (model_control_mode, model_control_mode_set) = if cli_model_control_mode_explicit {
        (args.model_control_mode, true)
    } else if !ignore_cfg_repo_fields
        && let Some(raw) = serve_cfg.and_then(|s| s.model_control_mode.as_deref())
    {
        let parsed = ModelControlModeArg::from_str(raw, false).map_err(|_| {
            anyhow::anyhow!(
                "Invalid `[serve].model_control_mode` value `{raw}`: expected `none`, \
                 `explicit`, or `poll`"
            )
        })?;
        (parsed, true)
    } else {
        (args.model_control_mode, false)
    };

    let cli_poll_secs_explicit = is_explicit_cli_arg(sub_matches, "repository_poll_secs")
        || args.repository_poll_secs.is_some();
    let suppress_cfg_poll_secs = ignore_cfg_repo_fields
        || (cli_model_control_mode_explicit
            && args.model_control_mode != ModelControlModeArg::Poll);
    let repository_poll_secs = if cli_poll_secs_explicit {
        args.repository_poll_secs
    } else if suppress_cfg_poll_secs {
        None
    } else {
        serve_cfg.and_then(|s| s.repository_poll_secs)
    };
    if repository_poll_secs == Some(0) {
        anyhow::bail!("--repository-poll-secs must be >= 1");
    }

    let (model_version_policy, model_version_policy_set) =
        if is_explicit_cli_arg(sub_matches, "model_version_policy") {
            (args.model_version_policy.clone(), true)
        } else if !ignore_cfg_repo_fields
            && let Some(raw) = serve_cfg.and_then(|s| s.model_version_policy.as_deref())
        {
            let parsed = parse_model_version_policy_arg(raw)
                .map_err(|e| anyhow::anyhow!("Invalid `[serve].model_version_policy`: {e}"))?;
            (parsed, true)
        } else {
            (args.model_version_policy.clone(), false)
        };

    let exit_on_error = if is_explicit_cli_arg(sub_matches, "exit_on_error") {
        args.exit_on_error
    } else if !ignore_cfg_repo_fields {
        serve_cfg
            .and_then(|s| s.exit_on_error)
            .unwrap_or(args.exit_on_error)
    } else {
        false
    };

    let host = if is_explicit_cli_arg(sub_matches, "host") {
        args.host.clone()
    } else {
        serve_cfg
            .and_then(|s| s.host.clone())
            .unwrap_or_else(|| args.host.clone())
    };
    if host.trim().is_empty() {
        anyhow::bail!("--host must not be empty");
    }

    let port = if is_explicit_cli_arg(sub_matches, "port") {
        args.port
    } else {
        serve_cfg.and_then(|s| s.port).unwrap_or(args.port)
    };

    let workers = if is_explicit_cli_arg(sub_matches, "workers") || args.workers.is_some() {
        args.workers
    } else {
        serve_cfg
            .and_then(|s| s.workers)
            .or_else(|| project_cfg.and_then(|p| p.threads))
    };
    if workers == Some(0) {
        anyhow::bail!("--workers must be >= 1");
    }

    let max_body_bytes = if is_explicit_cli_arg(sub_matches, "max_body_bytes") {
        args.max_body_bytes
    } else {
        serve_cfg
            .and_then(|s| s.max_body_bytes)
            .unwrap_or(args.max_body_bytes)
    };
    if max_body_bytes == 0 {
        anyhow::bail!("--max-body-bytes must be >= 1");
    }

    let keep_alive_timeout_secs = if is_explicit_cli_arg(sub_matches, "keep_alive_timeout_secs") {
        args.keep_alive_timeout_secs
    } else {
        serve_cfg
            .and_then(|s| s.keep_alive_timeout_secs)
            .unwrap_or(args.keep_alive_timeout_secs)
    };

    let max_keep_alive_requests = if is_explicit_cli_arg(sub_matches, "max_keep_alive_requests") {
        args.max_keep_alive_requests
    } else {
        serve_cfg
            .and_then(|s| s.max_keep_alive_requests)
            .unwrap_or(args.max_keep_alive_requests)
    };

    let cors_allow_origin = if is_explicit_cli_arg(sub_matches, "cors_allow_origin")
        || args.cors_allow_origin.is_some()
    {
        args.cors_allow_origin.clone()
    } else if let Some(raw) = serve_cfg.and_then(|s| s.cors_allow_origin.as_deref()) {
        Some(
            parse_cors_allow_origin_arg(raw)
                .map_err(|e| anyhow::anyhow!("Invalid `[serve].cors_allow_origin`: {e}"))?,
        )
    } else {
        None
    };

    let cli_api_key_file_explicit =
        is_explicit_cli_arg(sub_matches, "api_key_file") || args.api_key_file.is_some();
    let cli_api_keys_explicit =
        is_explicit_cli_arg(sub_matches, "api_keys") || !args.api_keys.is_empty();
    let api_key_file = if cli_api_key_file_explicit {
        args.api_key_file.clone()
    } else if cli_api_keys_explicit || env_api_key_set {
        None
    } else {
        serve_cfg.and_then(|s| s.api_key_file.clone())
    };

    let cli_metrics_explicit = is_explicit_cli_arg(sub_matches, "metrics");
    let metrics = if cli_metrics_explicit {
        args.metrics
    } else {
        serve_cfg.and_then(|s| s.metrics).unwrap_or(args.metrics)
    };
    let cli_metrics_disabled = cli_metrics_explicit && !args.metrics;
    let cli_metrics_port_explicit =
        is_explicit_cli_arg(sub_matches, "metrics_port") || args.metrics_port.is_some();
    let cli_metrics_addr_explicit =
        is_explicit_cli_arg(sub_matches, "metrics_address") || args.metrics_address.is_some();
    let metrics_port = if cli_metrics_port_explicit {
        args.metrics_port
    } else if cli_metrics_disabled {
        None
    } else {
        serve_cfg.and_then(|s| s.metrics_port)
    };
    let metrics_address = if cli_metrics_addr_explicit {
        args.metrics_address.clone()
    } else if cli_metrics_disabled {
        None
    } else {
        serve_cfg.and_then(|s| s.metrics_address.clone())
    };

    // When explicit CLI `--model-repository` switches away from a single-model config, suppress
    // config-only dynamic batching settings (which are only supported in single-model mode).
    let ignore_cfg_batch_fields = cli_repo_explicit
        && serve_cfg.is_some_and(|s| s.model.is_some() && s.model_repository.is_none());

    let max_batch_size =
        if is_explicit_cli_arg(sub_matches, "max_batch_size") || args.max_batch_size.is_some() {
            args.max_batch_size
        } else if ignore_cfg_batch_fields {
            None
        } else {
            serve_cfg.and_then(|s| s.max_batch_size)
        };
    let max_batch_delay_us = if is_explicit_cli_arg(sub_matches, "max_batch_delay_us")
        || args.max_batch_delay_us.is_some()
    {
        args.max_batch_delay_us
    } else if ignore_cfg_batch_fields {
        None
    } else {
        serve_cfg.and_then(|s| s.max_batch_delay_us)
    };
    let preferred_batch_sizes = if is_explicit_cli_arg(sub_matches, "preferred_batch_sizes")
        || !args.preferred_batch_sizes.is_empty()
    {
        args.preferred_batch_sizes.clone()
    } else if ignore_cfg_batch_fields {
        Vec::new()
    } else {
        serve_cfg
            .and_then(|s| s.preferred_batch_sizes.clone())
            .unwrap_or_default()
    };

    let cli_access_log_explicit = is_explicit_cli_arg(sub_matches, "access_log");
    let access_log = if cli_access_log_explicit {
        args.access_log
    } else {
        serve_cfg
            .and_then(|s| s.access_log)
            .unwrap_or(args.access_log)
    };
    let cli_access_log_disabled = cli_access_log_explicit && !args.access_log;

    let cli_log_format_explicit =
        is_explicit_cli_arg(sub_matches, "log_format") || args.log_format.is_some();
    let log_format = if cli_log_format_explicit {
        args.log_format
    } else if cli_access_log_disabled {
        None
    } else if let Some(raw) = serve_cfg.and_then(|s| s.log_format.as_deref()) {
        Some(LogFormatArg::from_str(raw, false).map_err(|_| {
            anyhow::anyhow!("Invalid `[serve].log_format` value `{raw}`: expected `text` or `json`")
        })?)
    } else {
        None
    };

    let access_log_health = if is_explicit_cli_arg(sub_matches, "access_log_health") {
        args.access_log_health
    } else if cli_access_log_disabled {
        false
    } else {
        serve_cfg
            .and_then(|s| s.access_log_health)
            .unwrap_or(args.access_log_health)
    };

    // Post-merge validation across model source, repository, access log, metrics, and batching
    // fields.
    match (&model, &model_repository) {
        (Some(_), Some(_)) => {
            anyhow::bail!("--model and --model-repository cannot be used together");
        }
        (None, None) => {
            anyhow::bail!("either --model or --model-repository must be specified");
        }
        (None, Some(_)) if metadata.is_some() => {
            anyhow::bail!("--metadata cannot be used with --model-repository");
        }
        (Some(_), None) if model_control_mode_set => {
            let mode_str = match model_control_mode {
                ModelControlModeArg::None => "none",
                ModelControlModeArg::Explicit => "explicit",
                ModelControlModeArg::Poll => "poll",
            };
            anyhow::bail!("--model-control-mode {mode_str} requires --model-repository");
        }
        (Some(_), None) if exit_on_error => {
            anyhow::bail!("--exit-on-error requires --model-repository");
        }
        (Some(_), None) if model_version_policy_set => {
            anyhow::bail!("--model-version-policy requires --model-repository");
        }
        (Some(_), None) if repository_poll_secs.is_some() => {
            anyhow::bail!(
                "--repository-poll-secs requires --model-repository and --model-control-mode poll"
            );
        }
        (None, Some(_))
            if model_control_mode != ModelControlModeArg::Poll
                && repository_poll_secs.is_some() =>
        {
            anyhow::bail!("--repository-poll-secs requires --model-control-mode poll");
        }
        _ => {}
    }

    if !access_log {
        if log_format.is_some() {
            anyhow::bail!("--log-format cannot be used with --access-log=false");
        }
        if access_log_health {
            anyhow::bail!("--access-log-health cannot be used with --access-log=false");
        }
    }

    if !metrics && (metrics_port.is_some() || metrics_address.is_some()) {
        anyhow::bail!("--metrics-port and --metrics-address cannot be used when --metrics=false");
    }
    if metrics_address.is_some() && metrics_port.is_none() {
        anyhow::bail!("--metrics-address requires --metrics-port");
    }
    if metrics_address
        .as_deref()
        .is_some_and(|addr| addr.trim().is_empty())
    {
        anyhow::bail!("--metrics-address must not be empty");
    }

    if max_batch_size == Some(0) {
        anyhow::bail!("--max-batch-size must be >= 1");
    }
    if preferred_batch_sizes.contains(&0) {
        anyhow::bail!("--preferred-batch-size values must be >= 1");
    }
    match max_batch_size {
        None => {
            if max_batch_delay_us.is_some() {
                anyhow::bail!("--max-batch-delay-us requires --max-batch-size");
            }
            if !preferred_batch_sizes.is_empty() {
                anyhow::bail!("--preferred-batch-size requires --max-batch-size");
            }
        }
        Some(max_batch) => {
            if model_repository.is_some() {
                anyhow::bail!(
                    "--max-batch-size is not supported with --model-repository; use \
                     single-model --model mode for dynamic batching"
                );
            }
            for &size in &preferred_batch_sizes {
                if size > max_batch {
                    anyhow::bail!(
                        "--preferred-batch-size {size} must be <= --max-batch-size {max_batch}"
                    );
                }
            }
        }
    }

    Ok(ResolvedServeConfig {
        model,
        model_repository,
        metadata,
        model_control_mode,
        repository_poll_secs,
        model_version_policy,
        exit_on_error,
        host,
        port,
        workers,
        max_body_bytes,
        keep_alive_timeout_secs,
        max_keep_alive_requests,
        cors_allow_origin,
        api_key_file,
        metrics,
        metrics_port,
        metrics_address,
        max_batch_size,
        max_batch_delay_us,
        preferred_batch_sizes,
        access_log,
        log_format,
        access_log_health,
    })
}

type NumericBaseline<'a> = (&'a [Vec<f32>], &'a [Vec<f32>]);

#[expect(clippy::too_many_arguments)]
fn run_pipeline_with_bisect_func(
    registry: &PassRegistry,
    pm: &mut PassManager,
    module: &mut Module,
    func_name: Option<&str>,
    numeric_baseline: Option<NumericBaseline<'_>>,
    atol: f32,
    rtol: f32,
    verify_shapes: bool,
    bisect_cmd: Option<&str>,
    show_stats: bool,
) -> Result<()> {
    let (final_out, report) = pm.bisect_prefix(module, |k, cand| {
        if let Err(err) = cand.verify_strict() {
            return Ok(PrefixCheckResult::Failed {
                reason: format!("IR verification failed: {err}"),
            });
        }
        if verify_shapes && let Err(err) = verify_all_stablehlo_shapes(cand) {
            return Ok(PrefixCheckResult::Failed {
                reason: format!("Shape verification failed: {err}"),
            });
        }
        if let Some(cmd) = bisect_cmd {
            let bisect_timeout = Duration::from_secs(30);
            let cmd_out = run_external_command_on_mlir(cmd, cand, bisect_timeout)?;
            if cmd_out.is_success() {
                return Ok(PrefixCheckResult::Passed);
            }
            let mut reason = format!(
                "external command `{cmd}` {}",
                cmd_out.format_status(bisect_timeout)
            );
            if let Some(stderr) = cmd_out.stderr_excerpt() {
                reason.push_str("; stderr: ");
                reason.push_str(&stderr);
            }
            return Ok(PrefixCheckResult::Failed { reason });
        }
        if k > 0
            && let Some((inputs, out_before)) = numeric_baseline
        {
            let step_fn_id = match resolve_target_func(cand, func_name) {
                Ok(id) => id,
                Err(err) => {
                    return Ok(PrefixCheckResult::Failed {
                        reason: format!("target function resolution failed: {err}"),
                    });
                }
            };
            let out_step = match evaluate_function(cand, step_fn_id, inputs) {
                Ok(out) => out,
                Err(err) => {
                    return Ok(PrefixCheckResult::Failed {
                        reason: format!("interpreter evaluation failed: {err}"),
                    });
                }
            };
            let rep = match compare_output_tensors_with_tol(out_before, &out_step, atol, rtol) {
                Ok(r) => r,
                Err(err) => {
                    return Ok(PrefixCheckResult::Failed {
                        reason: format!("output comparison failed: {err}"),
                    });
                }
            };
            if !rep.passed {
                return Ok(PrefixCheckResult::Failed {
                    reason: rep.format_failure(),
                });
            }
        }
        Ok(PrefixCheckResult::Passed)
    })?;

    if report.baseline_failed {
        anyhow::bail!("Pass bisection aborted: baseline module (0 passes) already failed");
    }
    if let Some((idx, name, reason)) = report.first_failing_pass {
        anyhow::bail!(
            "Pass bisection identified failure at step #{idx} (`{name}`) \
             after {} evaluation(s): {reason}",
            report.evaluations
        );
    }
    if let Some((final_mod, results)) = final_out {
        if show_stats {
            log_pass_results(registry, &results);
            warn_non_rewrite_tiers(registry, &results);
        }
        *module = final_mod;
    }
    Ok(())
}

/// Prints usage, pass metadata, documented pass options, and direct-pass flags for a valid pass.
fn print_direct_pass_help(registry: &PassRegistry, pass_name: &str) -> Result<()> {
    use std::fmt::Write as _;

    let cat = registry.catalog_entry(pass_name);
    let desc = cat
        .map(|c| c.description.as_str())
        .or_else(|| registry.description(pass_name))
        .unwrap_or("Direct IR transformation pass");
    let mut out = String::new();
    let _ = writeln!(out, "castforge {pass_name} — {desc}");
    if let Some(entry) = cat {
        let _ = writeln!(out, "Family: {} | Tier: {}", entry.family, entry.tier);
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "Usage:");
    let _ = writeln!(
        out,
        "  castforge {pass_name} [key=val ...] [INPUT] [OPTIONS]"
    );
    let _ = writeln!(
        out,
        "  castforge \"{pass_name}(key=val,...)\" [INPUT] [OPTIONS]"
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "Pass Options (key=val):");
    if let Some(entry) = cat
        && !entry.options.is_empty()
    {
        for opt in &entry.options {
            let def = if opt.default.is_empty() {
                "\"\""
            } else {
                opt.default.as_str()
            };
            let _ = writeln!(
                out,
                "  {}=<val> (default: {}) — {}",
                opt.name, def, opt.desc
            );
        }
    } else {
        let _ = writeln!(out, "  (none)");
    }
    if let Some(entry) = cat
        && !entry.child_passes.is_empty()
    {
        let _ = writeln!(out);
        let _ = writeln!(out, "Child Passes: {}", entry.child_passes.join(", "));
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "Direct-Pass Flags:");
    let _ = writeln!(
        out,
        "  -c, --config <PATH>        Path to a project configuration TOML file"
    );
    let _ = writeln!(
        out,
        "      --no-config            Disable automatic upward discovery of project configs"
    );
    let _ = writeln!(
        out,
        "  -o, --output <PATH>        Output MLIR file path (defaults to stdout)"
    );
    let _ = writeln!(
        out,
        "  -w, --weights <PATH>       Input `.safetensors` file to load into TensorStore"
    );
    let _ = writeln!(
        out,
        "      --save-weights <PATH>  Output `.safetensors` or `.safetensors.index.json` path"
    );
    let _ = writeln!(
        out,
        "      --calibration-data <PATH>  Calibration dataset file or directory (repeatable)"
    );
    let _ = writeln!(
        out,
        "      --quantize-exclude-nodes <PATTERN>  Glob pattern(s) to exclude from quantization \
         (repeatable)"
    );
    let _ = writeln!(
        out,
        "      --quantize-include-nodes <PATTERN>  Glob pattern(s) to include in quantization \
         (repeatable)"
    );
    let _ = writeln!(
        out,
        "      --quantize-op-types <OP_TYPE>  Operator type glob pattern(s) to quantize \
         (repeatable)"
    );
    let _ = writeln!(
        out,
        "      --generic              Emit canonical MLIR Generic Form"
    );
    let _ = writeln!(
        out,
        "      --locations            Emit source location annotations (`loc(...)`)"
    );
    let _ = writeln!(
        out,
        "      --emit-resources <P>   `dialect_resources` policy: auto, always, or never"
    );
    let _ = writeln!(
        out,
        "      --max-inline-resource-bytes <N>  Max inline resource bytes in `auto` mode \
         (default: {DEFAULT_MAX_INLINE_RESOURCE_BYTES})"
    );
    let _ = writeln!(
        out,
        "      --verify-shapes[=BOOL] Verify StableHLO shape & type inference rules"
    );
    let _ = writeln!(
        out,
        "      --verify-numerics      Verify numerical equivalence before vs. after pass"
    );
    let _ = writeln!(
        out,
        "      --bisect               Bisect pipeline to pinpoint numerical drift"
    );
    let _ = writeln!(
        out,
        "      --tolerance <FLOAT>    Max abs diff for numeric check (default: 1e-4)"
    );
    let _ = writeln!(
        out,
        "      --stats[=true|false]   Print pass statistics to stderr"
    );
    let _ = writeln!(
        out,
        "      --color <WHEN>         Control ANSI color output: auto, always, or never"
    );
    let _ = writeln!(
        out,
        "  -q, --quiet                Suppress non-fatal status and warning output on stderr"
    );
    let _ = writeln!(
        out,
        "  -v, --verbose              Emit additional verbose execution details on stderr"
    );
    let _ = writeln!(out, "  -h, --help                 Print help for this pass");
    write_text_output(None, &out)
}

fn apply_cli_calibration_data(pm: &mut PassManager, calibration_data: &[PathBuf]) -> Result<()> {
    if calibration_data.is_empty() {
        return Ok(());
    }
    if pm.set_calibration_data(calibration_data) == 0 {
        let scheduled = pm.canonical_pipeline_spec();
        anyhow::bail!(
            "`--calibration-data` was supplied, but no scheduled pass in `{scheduled}` \
             consumes calibration data. Use `calibrate-quantize`, `smooth-quantize`, or \
             `quantize` with a calibrating scheme (`w8a8`, `calibrate`, `static`, \
             `smoothquant`, or `smooth`)."
        );
    }
    crate::passes::expand_calibration_paths(calibration_data)?;
    Ok(())
}

fn validate_cli_quantize_filter_values(flag: &str, values: &[String]) -> Result<()> {
    for raw in values {
        if crate::passes::parse_filter_list_option(raw).is_empty() {
            anyhow::bail!(
                "Empty or whitespace-only pattern `{raw}` for `{flag}` \
                 (provide at least one non-empty glob pattern)"
            );
        }
    }
    Ok(())
}

fn apply_cli_quantize_filter(
    pm: &mut PassManager,
    exclude_nodes: &[String],
    include_nodes: &[String],
    op_types: &[String],
) -> Result<()> {
    validate_cli_quantize_filter_values("--quantize-exclude-nodes", exclude_nodes)?;
    validate_cli_quantize_filter_values("--quantize-include-nodes", include_nodes)?;
    validate_cli_quantize_filter_values("--quantize-op-types", op_types)?;
    let filter =
        crate::passes::QuantizeFilter::from_cli_args(exclude_nodes, include_nodes, op_types);
    if filter.is_empty() {
        return Ok(());
    }
    if pm.set_quantize_filter(&filter) == 0 {
        let scheduled = pm.canonical_pipeline_spec();
        let mut supplied = Vec::new();
        if !exclude_nodes.is_empty() {
            supplied.push("`--quantize-exclude-nodes`");
        }
        if !include_nodes.is_empty() {
            supplied.push("`--quantize-include-nodes`");
        }
        if !op_types.is_empty() {
            supplied.push("`--quantize-op-types`");
        }
        let flags = supplied.join(", ");
        anyhow::bail!(
            "Quantization filter flag(s) {flags} supplied, but no scheduled pass in \
             `{scheduled}` consumes quantization filters. Schedule a quantization pass \
             such as `quantize`, `quantize-weights`, `quantize-groupwise`, `quantize-fp8`, \
             `quantize-fp4`, `calibrate-quantize`, `smooth-quantize`, `rotate-hadamard`, \
             `lower-mixed-precision`, or `insert-qat-ste`."
        );
    }
    Ok(())
}

fn parse_direct_pass_color_arg(raw: &str) -> Result<ColorChoice> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(ColorChoice::Auto),
        "always" => Ok(ColorChoice::Always),
        "never" => Ok(ColorChoice::Never),
        other => {
            anyhow::bail!("Invalid `--color` value `{other}` (expected: auto, always, or never)")
        }
    }
}

/// Executes a pass invoked directly as a top-level subcommand
/// (`castforge <pass-spec> [key=val ...] [input] [-o <output>] [-w <weights>]`).
fn run_direct_pass(
    registry: &PassRegistry,
    args: &[String],
    cli_config: Option<&Path>,
    cli_no_config: bool,
    cwd: &Path,
    initial_output: CliOutputConfig,
) -> Result<()> {
    let Some(pass_name) = args.first() else {
        anyhow::bail!("Missing pass name for direct pass invocation");
    };
    let is_bare_single =
        !pass_name.contains(',') && !pass_name.contains('|') && !pass_name.contains('(');
    let items: Vec<&str> = crate::passes::split_pipeline_spec(pass_name)
        .into_iter()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if items.is_empty() {
        anyhow::bail!("Missing pass name for direct pass invocation");
    }
    let mut base_name = String::new();
    if is_bare_single {
        let single = pass_name.trim();
        if !registry.contains(single) {
            let cmd = Cli::command();
            let mut candidates: Vec<String> = Vec::new();
            for sub in cmd.get_subcommands() {
                candidates.push(sub.get_name().to_string());
                for alias in sub.get_visible_aliases() {
                    candidates.push(alias.to_string());
                }
            }
            for (name, _) in registry.list() {
                candidates.push(name.to_string());
            }
            let cand_refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
            let suggestions = crate::suggest::closest_matches(single, cand_refs, 3);
            let hint = crate::suggest::format_did_you_mean(&suggestions);
            anyhow::bail!(
                "Unknown subcommand or pass `{single}`.{hint} \
                 Run `castforge --help` or `castforge list-passes` to see available commands \
                 and passes."
            );
        }
        base_name = single.to_string();
    } else {
        for item in &items {
            let (name, _) = crate::passes::parse_pass_spec_item(item)?;
            if !registry.contains(&name) {
                let pass_cands: Vec<&str> = registry.list().map(|(n, _)| n).collect();
                let suggestions = crate::suggest::closest_matches(&name, pass_cands, 3);
                let hint = crate::suggest::format_did_you_mean(&suggestions);
                anyhow::bail!(
                    "Unknown pass `{name}`.{hint} \
                     Run `castforge list-passes` to see available passes."
                );
            }
            if base_name.is_empty() {
                base_name = name;
            }
        }
    }
    let base_name = base_name.as_str();

    if args[1..].iter().any(|a| a == "-h" || a == "--help") {
        return print_direct_pass_help(registry, base_name);
    }

    let mut explicit_config: Option<PathBuf> = cli_config.map(Path::to_path_buf);
    let mut no_config = cli_no_config;
    let mut explicit_tolerance = false;
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut weights_path: Option<PathBuf> = None;
    let mut save_weights_path: Option<PathBuf> = None;
    let mut extra_opts: Vec<String> = Vec::new();
    let mut generic = false;
    let mut emit_bytecode = false;
    let mut bytecode_version: Option<u64> = None;
    let mut locations = false;
    let mut emit_resources = ResourceEmitPolicy::Auto;
    let mut max_inline_resource_bytes = DEFAULT_MAX_INLINE_RESOURCE_BYTES;
    let mut color = initial_output.color;
    let mut quiet = initial_output.verbosity.is_quiet();
    let mut verbose = initial_output.verbosity.is_verbose();
    let mut stats_enabled = true;
    let mut verify_shapes: Option<bool> = None;
    let mut verify_numerics = false;
    let mut bisect = false;
    let mut bisect_cmd: Option<String> = None;
    let mut tolerance = 1e-4_f32;
    let mut atol: Option<f32> = None;
    let mut rtol: Option<f32> = None;
    let mut raw_inputs: Option<String> = None;
    let mut input_files: Vec<PathBuf> = Vec::new();
    let mut calibration_data: Vec<PathBuf> = Vec::new();
    let mut quantize_exclude_nodes: Vec<String> = Vec::new();
    let mut quantize_include_nodes: Vec<String> = Vec::new();
    let mut quantize_op_types: Vec<String> = Vec::new();

    let mut idx = 1usize;
    while idx < args.len() {
        match args[idx].as_str() {
            "-c" | "--config" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| anyhow::anyhow!("Missing file path after `-c`/`--config`"))?;
                explicit_config = Some(PathBuf::from(val));
            }
            arg if arg.starts_with("--config=") => {
                let val = arg.strip_prefix("--config=").unwrap_or("");
                if val.is_empty() {
                    anyhow::bail!("Missing file path after `--config=`");
                }
                explicit_config = Some(PathBuf::from(val));
            }
            "--no-config" => {
                no_config = true;
            }
            "-o" | "--output" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| anyhow::anyhow!("Missing file path after `-o`/`--output`"))?;
                output_path = Some(PathBuf::from(val));
            }
            arg if arg.starts_with("--output=") => {
                let val = arg.strip_prefix("--output=").unwrap_or("");
                if val.is_empty() {
                    anyhow::bail!("Missing file path after `--output=`");
                }
                output_path = Some(PathBuf::from(val));
            }
            "-w" | "--weights" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| anyhow::anyhow!("Missing file path after `-w`/`--weights`"))?;
                weights_path = Some(PathBuf::from(val));
            }
            arg if arg.starts_with("--weights=") => {
                let val = arg.strip_prefix("--weights=").unwrap_or("");
                if val.is_empty() {
                    anyhow::bail!("Missing file path after `--weights=`");
                }
                weights_path = Some(PathBuf::from(val));
            }
            "--save-weights" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| anyhow::anyhow!("Missing file path after `--save-weights`"))?;
                save_weights_path = Some(PathBuf::from(val));
            }
            arg if arg.starts_with("--save-weights=") => {
                let val = arg.strip_prefix("--save-weights=").unwrap_or("");
                if val.is_empty() {
                    anyhow::bail!("Missing file path after `--save-weights=`");
                }
                save_weights_path = Some(PathBuf::from(val));
            }
            "--calibration-data" => {
                idx += 1;
                let val = args.get(idx).ok_or_else(|| {
                    anyhow::anyhow!("Missing file or directory path after `--calibration-data`")
                })?;
                calibration_data.push(PathBuf::from(val));
            }
            arg if arg.starts_with("--calibration-data=") => {
                let val = arg.strip_prefix("--calibration-data=").unwrap_or("");
                if val.is_empty() {
                    anyhow::bail!("Missing file or directory path after `--calibration-data=`");
                }
                calibration_data.push(PathBuf::from(val));
            }
            "--quantize-exclude-nodes" => {
                idx += 1;
                let val = args.get(idx).ok_or_else(|| {
                    anyhow::anyhow!("Missing pattern after `--quantize-exclude-nodes`")
                })?;
                quantize_exclude_nodes.push(val.clone());
            }
            arg if arg.starts_with("--quantize-exclude-nodes=") => {
                let val = arg.strip_prefix("--quantize-exclude-nodes=").unwrap_or("");
                if val.is_empty() {
                    anyhow::bail!("Missing pattern after `--quantize-exclude-nodes=`");
                }
                quantize_exclude_nodes.push(val.to_string());
            }
            "--quantize-include-nodes" => {
                idx += 1;
                let val = args.get(idx).ok_or_else(|| {
                    anyhow::anyhow!("Missing pattern after `--quantize-include-nodes`")
                })?;
                quantize_include_nodes.push(val.clone());
            }
            arg if arg.starts_with("--quantize-include-nodes=") => {
                let val = arg.strip_prefix("--quantize-include-nodes=").unwrap_or("");
                if val.is_empty() {
                    anyhow::bail!("Missing pattern after `--quantize-include-nodes=`");
                }
                quantize_include_nodes.push(val.to_string());
            }
            "--quantize-op-types" => {
                idx += 1;
                let val = args.get(idx).ok_or_else(|| {
                    anyhow::anyhow!("Missing op type pattern after `--quantize-op-types`")
                })?;
                quantize_op_types.push(val.clone());
            }
            arg if arg.starts_with("--quantize-op-types=") => {
                let val = arg.strip_prefix("--quantize-op-types=").unwrap_or("");
                if val.is_empty() {
                    anyhow::bail!("Missing op type pattern after `--quantize-op-types=`");
                }
                quantize_op_types.push(val.to_string());
            }
            "--tolerance" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| anyhow::anyhow!("Missing float value after `--tolerance`"))?;
                tolerance = val
                    .parse()
                    .with_context(|| format!("Invalid tolerance `{val}`"))?;
                explicit_tolerance = true;
            }
            arg if arg.starts_with("--tolerance=") => {
                let val = arg.strip_prefix("--tolerance=").unwrap_or("");
                if val.is_empty() {
                    anyhow::bail!("Missing float value after `--tolerance=`");
                }
                tolerance = val
                    .parse()
                    .with_context(|| format!("Invalid tolerance `{val}`"))?;
                explicit_tolerance = true;
            }
            "--atol" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| anyhow::anyhow!("Missing float value after `--atol`"))?;
                atol = Some(
                    val.parse()
                        .with_context(|| format!("Invalid atol `{val}`"))?,
                );
            }
            "--rtol" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| anyhow::anyhow!("Missing float value after `--rtol`"))?;
                rtol = Some(
                    val.parse()
                        .with_context(|| format!("Invalid rtol `{val}`"))?,
                );
            }
            "--inputs" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| anyhow::anyhow!("Missing tensor spec after `--inputs`"))?;
                raw_inputs = Some(val.clone());
            }
            "--input-file" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| anyhow::anyhow!("Missing file path after `--input-file`"))?;
                input_files.push(PathBuf::from(val));
            }
            "--generic" => {
                generic = true;
            }
            "--emit-bytecode" => {
                emit_bytecode = true;
            }
            "--bytecode-version" => {
                idx += 1;
                let val = args.get(idx).ok_or_else(|| {
                    anyhow::anyhow!("Missing version number after `--bytecode-version`")
                })?;
                let parsed: u64 = val
                    .parse()
                    .with_context(|| format!("Invalid `--bytecode-version` `{val}`"))?;
                if !(MIN_BYTECODE_VERSION..=MAX_BYTECODE_VERSION).contains(&parsed) {
                    anyhow::bail!(
                        "Unsupported `--bytecode-version` `{parsed}` \
                         (expected {MIN_BYTECODE_VERSION}..={MAX_BYTECODE_VERSION})"
                    );
                }
                bytecode_version = Some(parsed);
            }
            arg if arg.starts_with("--bytecode-version=") => {
                let val = arg.strip_prefix("--bytecode-version=").unwrap_or("");
                let parsed: u64 = val
                    .parse()
                    .with_context(|| format!("Invalid `--bytecode-version` `{val}`"))?;
                if !(MIN_BYTECODE_VERSION..=MAX_BYTECODE_VERSION).contains(&parsed) {
                    anyhow::bail!(
                        "Unsupported `--bytecode-version` `{parsed}` \
                         (expected {MIN_BYTECODE_VERSION}..={MAX_BYTECODE_VERSION})"
                    );
                }
                bytecode_version = Some(parsed);
            }
            "--locations" => {
                locations = true;
            }
            "--emit-resources" => {
                idx += 1;
                let val = args.get(idx).ok_or_else(|| {
                    anyhow::anyhow!("Missing policy after `--emit-resources` (auto|always|never)")
                })?;
                emit_resources = val
                    .parse::<ResourceEmitPolicy>()
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            arg if arg.starts_with("--emit-resources=") => {
                let val = arg.strip_prefix("--emit-resources=").unwrap_or("");
                emit_resources = val
                    .parse::<ResourceEmitPolicy>()
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            "--max-inline-resource-bytes" => {
                idx += 1;
                let val = args.get(idx).ok_or_else(|| {
                    anyhow::anyhow!("Missing byte count after `--max-inline-resource-bytes`")
                })?;
                max_inline_resource_bytes = val
                    .parse::<usize>()
                    .with_context(|| format!("Invalid `--max-inline-resource-bytes` `{val}`"))?;
            }
            arg if arg.starts_with("--max-inline-resource-bytes=") => {
                let val = arg
                    .strip_prefix("--max-inline-resource-bytes=")
                    .unwrap_or("");
                max_inline_resource_bytes = val
                    .parse::<usize>()
                    .with_context(|| format!("Invalid `--max-inline-resource-bytes` `{val}`"))?;
            }
            "--verify-shapes" | "--verify-shapes=true" => {
                verify_shapes = Some(true);
            }
            "--verify-shapes=false" => {
                verify_shapes = Some(false);
            }
            arg if arg.starts_with("--verify-shapes=") => {
                let val = arg.strip_prefix("--verify-shapes=").unwrap_or("");
                anyhow::bail!(
                    "Invalid value `{val}` for `--verify-shapes` (expected `true` or `false`)"
                );
            }
            "--color" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| anyhow::anyhow!("Missing value after `--color`"))?;
                color = parse_direct_pass_color_arg(val)?;
            }
            arg if arg.starts_with("--color=") => {
                let val = arg.strip_prefix("--color=").unwrap_or("");
                color = parse_direct_pass_color_arg(val)?;
            }
            "-q" | "--quiet" => {
                quiet = true;
            }
            "-v" | "--verbose" => {
                verbose = true;
            }
            "--verify-numerics" => {
                verify_numerics = true;
            }
            "--bisect" => {
                bisect = true;
            }
            "--bisect-cmd" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| anyhow::anyhow!("Missing command after `--bisect-cmd`"))?;
                bisect_cmd = Some(val.clone());
            }
            "--stats=false" => {
                stats_enabled = false;
            }
            "--stats" | "--stats=true" => {
                stats_enabled = true;
            }
            kv if !kv.starts_with('-') && kv.contains('=') && !Path::new(kv).exists() => {
                extra_opts.push(kv.to_string());
            }
            positional if !positional.starts_with('-') && input_path.is_none() => {
                input_path = Some(PathBuf::from(positional));
            }
            "-" if input_path.is_none() => {
                input_path = Some(PathBuf::from("-"));
            }
            other => {
                anyhow::bail!("Unrecognized argument `{other}` for pass `{pass_name}`");
            }
        }
        idx += 1;
    }

    if quiet && verbose {
        anyhow::bail!("the argument '--quiet' cannot be used with '--verbose'");
    }
    set_output_config(CliOutputConfig::new(color, quiet, verbose));
    let show_stats = stats_enabled && !quiet;

    let loaded_config = load_cli_config(explicit_config.as_deref(), no_config, cwd, false)?;
    let project_cfg = loaded_config.project();
    weights_path = resolve_config_weights(
        weights_path,
        project_cfg.and_then(|cfg| cfg.opt.weights.as_ref()),
        project_cfg.and_then(|cfg| cfg.weights.as_ref()),
    );
    let verify_shapes = resolve_config_verify_shapes(
        verify_shapes,
        project_cfg.and_then(|cfg| cfg.opt.verify_shapes),
        project_cfg.and_then(|cfg| cfg.verify_shapes),
    );
    if let Some(cfg) = project_cfg
        && !explicit_tolerance
        && (verify_numerics || bisect)
    {
        tolerance = cfg.opt.tolerance.or(cfg.tolerance).unwrap_or(tolerance);
    }

    let (atol_val, rtol_val) = resolve_tolerances(Some(tolerance), atol, rtol)?;
    let inferred_mlirbc = !emit_bytecode && output_path_is_mlirbc(output_path.as_ref());
    let emit_bytecode = emit_bytecode || inferred_mlirbc;
    if bytecode_version.is_some() && !emit_bytecode {
        anyhow::bail!("--bytecode-version requires --emit-bytecode or an `.mlirbc` output path");
    }
    validate_emit_bytecode_flags(emit_bytecode, inferred_mlirbc, generic, false)?;
    if raw_inputs.is_some() && !input_files.is_empty() {
        anyhow::bail!("Conflicting flags: specify either --inputs or --input-file, not both");
    }

    let full_spec = if extra_opts.is_empty() {
        pass_name.clone()
    } else if let Some(prefix) = pass_name.strip_suffix(')') {
        format!("{prefix},{})", extra_opts.join(","))
    } else {
        format!("{pass_name}({})", extra_opts.join(","))
    };

    verbose_eprintln!(
        "[castforge:verbose] direct-pass: spec={}, input={}, color={:?}",
        full_spec,
        source_label(input_path.as_ref()),
        color,
    );

    let mut module = load_mlir_module(input_path.as_ref())?;
    load_optional_weights(&mut module, weights_path.as_ref(), show_stats)?;
    let baseline_eval = if verify_numerics {
        let inputs = resolve_eval_inputs(&module, None, raw_inputs.as_deref(), &input_files)?;
        let out_before = evaluate_module(&module, &inputs)?;
        Some((inputs, out_before))
    } else if bisect && bisect_cmd.is_none() {
        if raw_inputs.is_some() || !input_files.is_empty() {
            let inputs = resolve_eval_inputs(&module, None, raw_inputs.as_deref(), &input_files)?;
            let out_before = evaluate_module(&module, &inputs)?;
            Some((inputs, out_before))
        } else {
            match generate_synthetic_inputs(&module, None)
                .and_then(|inputs| evaluate_module(&module, &inputs).map(|out| (inputs, out)))
            {
                Ok(pair) => Some(pair),
                Err(err) => {
                    status_eprintln!(
                        "[castforge:bisect] note: skipping numeric baseline ({err}); \
                         bisecting pass/verifier errors only"
                    );
                    None
                }
            }
        }
    } else {
        None
    };

    let mut pm = PassManager::from_pipeline_str(registry, &full_spec)?;
    pm.set_quiet(quiet);
    apply_cli_calibration_data(&mut pm, &calibration_data)?;
    apply_cli_quantize_filter(
        &mut pm,
        &quantize_exclude_nodes,
        &quantize_include_nodes,
        &quantize_op_types,
    )?;
    if bisect {
        let numeric_baseline = baseline_eval
            .as_ref()
            .map(|(inputs, out)| (inputs.as_slice(), out.as_slice()));
        run_pipeline_with_bisect_func(
            registry,
            &mut pm,
            &mut module,
            None,
            numeric_baseline,
            atol_val,
            rtol_val,
            verify_shapes,
            bisect_cmd.as_deref(),
            show_stats,
        )?;
    } else {
        let results = pm.run(&mut module)?;
        if show_stats {
            log_pass_results(registry, &results);
            warn_non_rewrite_tiers(registry, &results);
        }
        if let Some((inputs, out_before)) = &baseline_eval {
            let out_after = evaluate_module(&module, inputs)?;
            let rep = compare_output_tensors_with_tol(out_before, &out_after, atol_val, rtol_val)?;
            if !rep.passed {
                anyhow::bail!("{}", rep.format_failure());
            }
        }
    }
    if verify_shapes {
        module.verify()?;
        verify_all_stablehlo_shapes(&module)?;
    }
    let saved_weights = save_weights_path.is_some();
    if let Some(sw_path) = save_weights_path {
        save_weights_to_path(&module.tensor_store, &sw_path, show_stats)?;
    }
    emit_module_output(
        "direct-pass",
        &module,
        output_path.as_ref(),
        PrintOptions {
            generic_form: generic,
            print_locations: locations,
            emit_resources: effective_resource_policy(emit_resources, saved_weights),
            max_inline_resource_bytes,
        },
        emit_bytecode,
        bytecode_version,
        saved_weights,
        true,
    )
}

fn csv_escape_field(value: &str) -> String {
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

fn format_bench_csv(bench: &JitBenchmarkResult) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "kind,target,function,repetition,iterations,min_ns,max_ns,mean_ns,\
         p50_ns,p90_ns,p95_ns,p99_ns,stddev_ns,throughput_ips,numerics_verified,max_abs_diff"
    );
    let target_str = bench.target.as_str();
    let func_str = csv_escape_field(&bench.function_name);
    let verified_str = if bench.verification_skipped {
        match bench.verification_skip_reason {
            Some(VerificationSkipReason::PrecompiledArtifact) => "unavailable",
            _ => "skipped",
        }
    } else if bench.numerics_verified {
        "true"
    } else {
        "false"
    };
    for rep in &bench.repetition_results {
        let _ = writeln!(
            out,
            "repetition,{target_str},{func_str},{},{},{:.3},{:.3},{:.3},\
             {:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{verified_str},{:.6e}",
            rep.repetition,
            rep.iterations,
            rep.min_latency_ns,
            rep.max_latency_ns,
            rep.avg_latency_ns,
            rep.p50_latency_ns,
            rep.p90_latency_ns,
            rep.p95_latency_ns,
            rep.p99_latency_ns,
            rep.stddev_ns,
            rep.throughput_ips,
            bench.max_abs_diff
        );
    }
    if bench.repetition_results.len() > 1 {
        let agg = &bench.repetition_aggregates;
        let _ = writeln!(
            out,
            "overall,{target_str},{func_str},all,{},{:.3},{:.3},{:.3},\
             {:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{verified_str},{:.6e}",
            bench.iterations,
            bench.min_latency_ns,
            bench.max_latency_ns,
            bench.avg_latency_ns,
            bench.p50_latency_ns,
            bench.p90_latency_ns,
            bench.p95_latency_ns,
            bench.p99_latency_ns,
            bench.stddev_ns,
            bench.throughput_ips,
            bench.max_abs_diff
        );
        let _ = writeln!(
            out,
            "aggregate_mean,{target_str},{func_str},all,{},,,{:.3},{:.3},,,{:.3},,{:.3},\
             {verified_str},{:.6e}",
            agg.repetitions,
            agg.mean_avg_latency_ns,
            agg.mean_p50_latency_ns,
            agg.mean_p99_latency_ns,
            agg.mean_throughput_ips,
            bench.max_abs_diff
        );
        let _ = writeln!(
            out,
            "aggregate_median,{target_str},{func_str},all,{},,,{:.3},{:.3},,,{:.3},,{:.3},\
             {verified_str},{:.6e}",
            agg.repetitions,
            agg.median_avg_latency_ns,
            agg.median_p50_latency_ns,
            agg.median_p99_latency_ns,
            agg.median_throughput_ips,
            bench.max_abs_diff
        );
        let _ = writeln!(
            out,
            "aggregate_stddev,{target_str},{func_str},all,{},,,{:.3},{:.3},,,{:.3},,{:.3},\
             {verified_str},{:.6e}",
            agg.repetitions,
            agg.stddev_avg_latency_ns,
            agg.stddev_p50_latency_ns,
            agg.stddev_p99_latency_ns,
            agg.stddev_throughput_ips,
            bench.max_abs_diff
        );
    }
    out
}

fn format_bench_human(bench: &JitBenchmarkResult, warmup: usize) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== CastForge Native JIT Benchmark ({:?} | @{}) ===",
        bench.target, bench.function_name
    );
    if let (Some(uri), Some(name)) = (&bench.device_uri, &bench.adapter_name) {
        let _ = writeln!(out, "Device: {uri} ({name})");
    }
    let _ = writeln!(
        out,
        "Iterations: {} (Warmup: {}, Repetitions: {})",
        bench.iterations,
        warmup,
        bench.repetition_results.len()
    );
    let _ = writeln!(
        out,
        "Latency (ns): min={:.2} | mean={:.2} | p50={:.2} | p90={:.2} | p95={:.2} | \
         p99={:.2} | max={:.2} | stddev={:.2}",
        bench.min_latency_ns,
        bench.avg_latency_ns,
        bench.p50_latency_ns,
        bench.p90_latency_ns,
        bench.p95_latency_ns,
        bench.p99_latency_ns,
        bench.max_latency_ns,
        bench.stddev_ns
    );
    let _ = writeln!(out, "Throughput: {:.2} inf/s", bench.throughput_ips);
    let threads_label = match bench.intra_op_num_threads {
        Some(n) => n.to_string(),
        None if bench.openmp_enabled => "default".to_string(),
        None => "1".to_string(),
    };
    let _ = writeln!(
        out,
        "OpenMP: {} (intra_op_num_threads={threads_label})",
        if bench.openmp_enabled {
            "enabled"
        } else {
            "disabled"
        }
    );
    if bench.repetition_results.len() > 1 {
        let _ = writeln!(out, "Repetitions:");
        for rep in &bench.repetition_results {
            let _ = writeln!(
                out,
                "  #{} (iters={}): min={:.2} | mean={:.2} | p50={:.2} | p95={:.2} | \
                 p99={:.2} | max={:.2} | stddev={:.2} | {:.2} inf/s",
                rep.repetition + 1,
                rep.iterations,
                rep.min_latency_ns,
                rep.avg_latency_ns,
                rep.p50_latency_ns,
                rep.p95_latency_ns,
                rep.p99_latency_ns,
                rep.max_latency_ns,
                rep.stddev_ns,
                rep.throughput_ips
            );
        }
        let agg = &bench.repetition_aggregates;
        let _ = writeln!(out, "Repetition Aggregates (N={}):", agg.repetitions);
        let _ = writeln!(
            out,
            "  mean_ns: mean={:.2} | median={:.2} | stddev={:.2}",
            agg.mean_avg_latency_ns, agg.median_avg_latency_ns, agg.stddev_avg_latency_ns
        );
        let _ = writeln!(
            out,
            "  p50_ns:  mean={:.2} | median={:.2} | stddev={:.2}",
            agg.mean_p50_latency_ns, agg.median_p50_latency_ns, agg.stddev_p50_latency_ns
        );
        let _ = writeln!(
            out,
            "  p99_ns:  mean={:.2} | median={:.2} | stddev={:.2}",
            agg.mean_p99_latency_ns, agg.median_p99_latency_ns, agg.stddev_p99_latency_ns
        );
        let _ = writeln!(
            out,
            "  throughput (inf/s): mean={:.2} | median={:.2} | stddev={:.2}",
            agg.mean_throughput_ips, agg.median_throughput_ips, agg.stddev_throughput_ips
        );
    }
    if bench.verification_skipped {
        match bench.verification_skip_reason {
            Some(VerificationSkipReason::PrecompiledArtifact) => {
                let _ = writeln!(
                    out,
                    "Numerics Verified: UNAVAILABLE (precompiled artifact; no MLIR reference)"
                );
            }
            _ => {
                let _ = writeln!(out, "Numerics Verified: SKIPPED (--skip-verify)");
            }
        }
    } else {
        let _ = writeln!(
            out,
            "Numerics Verified: {} (max_abs_diff = {:.6e}, max_rel_diff = {:.6e}, \
             atol = {:.2e}, rtol = {:.2e})",
            if bench.numerics_verified {
                "PASSED"
            } else {
                "FAILED"
            },
            bench.max_abs_diff,
            bench.max_rel_diff,
            bench.atol,
            bench.rtol
        );
        if !bench.numerics_verified {
            let _ = writeln!(out, "Mismatch Detail: {}", bench.format_failure());
        }
    }
    out
}

fn resolve_target_func(module: &Module, func_name: Option<&str>) -> Result<OpId> {
    let fns = module.functions();
    let Some(target) = func_name else {
        return fns
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("Module contains no `func.func` operations"));
    };
    let clean = target.trim().trim_start_matches('@');
    let mut available: Vec<&str> = Vec::with_capacity(fns.len());
    for fn_id in fns {
        if let Some(sym) = module.ops[fn_id]
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str())
        {
            if sym == clean {
                return Ok(fn_id);
            }
            available.push(sym);
        }
    }
    if available.is_empty() {
        anyhow::bail!(
            "Function `@{clean}` not found in module (module contains no named functions)"
        );
    }
    let suggestions = crate::suggest::closest_matches(clean, available.iter().copied(), 3);
    let hint = crate::suggest::format_did_you_mean_with_prefix(&suggestions, "@");
    const MAX_SHOWN: usize = 10;
    let shown: Vec<String> = available
        .iter()
        .take(MAX_SHOWN)
        .map(|s| format!("@{s}"))
        .collect();
    let avail_str = if available.len() > MAX_SHOWN {
        format!(
            "{} (and {} more; {} total)",
            shown.join(", "),
            available.len() - MAX_SHOWN,
            available.len()
        )
    } else {
        shown.join(", ")
    };
    anyhow::bail!("Function `@{clean}` not found in module.{hint} Available functions: {avail_str}")
}

fn json_float(v: f64) -> serde_json::Value {
    if v.is_nan() {
        serde_json::Value::String("NaN".to_string())
    } else if v == f64::INFINITY {
        serde_json::Value::String("Infinity".to_string())
    } else if v == f64::NEG_INFINITY {
        serde_json::Value::String("-Infinity".to_string())
    } else {
        serde_json::json!(v)
    }
}

fn format_numeric_diff_base_json(rep: &NumericDiffReport, passed: bool) -> serde_json::Value {
    serde_json::json!({
        "passed": passed,
        "tolerance_passed": rep.verification.passed,
        "rmse_passed": rep.rmse_passed,
        "cosine_passed": rep.cosine_passed,
        "max_abs_diff": json_float(f64::from(rep.verification.max_abs_diff)),
        "max_rel_diff": json_float(f64::from(rep.verification.max_rel_diff)),
        "rmse": json_float(rep.rmse),
        "cosine_similarity": json_float(rep.cosine_similarity),
        "atol": rep.verification.atol,
        "rtol": rep.verification.rtol,
        "min_cosine": rep.min_cosine,
        "max_rmse": rep.max_rmse,
        "num_outputs_checked": rep.verification.num_outputs_checked,
        "worst_mismatch": format_worst_mismatch_json(rep.verification.worst_mismatch),
    })
}

fn format_numeric_diff_summary_text(rep: &NumericDiffReport, passed: bool) -> String {
    let status = if passed { "PASSED" } else { "FAILED" };
    let rmse_thresh = rep
        .max_rmse
        .map(|limit| format!(" (max_rmse = {limit:.2e})"))
        .unwrap_or_default();
    let cos_thresh = rep
        .min_cosine
        .map(|limit| format!(" (min_cosine = {limit:.6})"))
        .unwrap_or_default();
    format!(
        "Numeric diff: {status}\n\
         \x20 max_abs_diff:      {:.6e} (atol = {:.2e})\n\
         \x20 max_rel_diff:      {:.6e} (rtol = {:.2e})\n\
         \x20 rmse:              {:.6e}{rmse_thresh}\n\
         \x20 cosine_similarity: {:.6}{cos_thresh}\n\
         \x20 elements_checked:  {}\n",
        rep.verification.max_abs_diff,
        rep.verification.atol,
        rep.verification.max_rel_diff,
        rep.verification.rtol,
        rep.rmse,
        rep.cosine_similarity,
        rep.verification.num_outputs_checked,
    )
}

fn format_numeric_diff_output(rep: &NumericDiffReport, json: bool) -> Result<String> {
    if json {
        let payload = format_numeric_diff_base_json(rep, rep.passed);
        return Ok(format!("{}\n", serde_json::to_string_pretty(&payload)?));
    }

    Ok(format_numeric_diff_summary_text(rep, rep.passed))
}

fn format_worst_mismatch_json(
    mismatch: Option<crate::codegen::NumericMismatchDetail>,
) -> serde_json::Value {
    match mismatch {
        Some(m) => serde_json::json!({
            "output_index": m.output_index,
            "element_index": m.element_index,
            "expected": json_float(f64::from(m.expected)),
            "actual": json_float(f64::from(m.actual)),
            "abs_diff": json_float(f64::from(m.abs_diff)),
            "non_finite_kind": m.non_finite_kind,
        }),
        None => serde_json::Value::Null,
    }
}

struct AllTensorsDiffFormatOptions {
    json: bool,
    mismatches_only: bool,
    max_tensors: Option<usize>,
    baseline_omitted_subgraphs: OmittedSubgraphCounts,
    candidate_omitted_subgraphs: OmittedSubgraphCounts,
}

fn format_omitted_subgraphs_json(counts: OmittedSubgraphCounts) -> serde_json::Value {
    serde_json::json!({
        "while_regions": counts.while_regions,
        "case_branches": counts.case_branches,
        "func_calls": counts.func_calls,
        "total": counts.total(),
    })
}

fn format_intermediate_tensor_json(t: &IntermediateTensorDiff) -> serde_json::Value {
    serde_json::json!({
        "baseline_index": t.baseline_index,
        "candidate_index": t.candidate_index,
        "ssa_name": t.ssa_name,
        "candidate_ssa_name": t.candidate_ssa_name,
        "op_name": t.op_name,
        "candidate_op_name": t.candidate_op_name,
        "match_kind": t.match_kind,
        "shape": t.shape,
        "candidate_shape": t.candidate_shape,
        "dtype": t.dtype,
        "candidate_dtype": t.candidate_dtype,
        "type_mismatch": t.type_mismatch,
        "element_count": t.element_count,
        "passed": t.report.passed,
        "tolerance_passed": t.report.verification.passed,
        "rmse_passed": t.report.rmse_passed,
        "cosine_passed": t.report.cosine_passed,
        "max_abs_diff": json_float(f64::from(t.report.verification.max_abs_diff)),
        "max_rel_diff": json_float(f64::from(t.report.verification.max_rel_diff)),
        "rmse": json_float(t.report.rmse),
        "cosine_similarity": json_float(t.report.cosine_similarity),
        "worst_mismatch": format_worst_mismatch_json(t.report.verification.worst_mismatch),
    })
}

fn format_all_tensors_numeric_diff_output(
    rep: &NumericDiffReport,
    inter: &IntermediateDiffSummary,
    opts: &AllTensorsDiffFormatOptions,
) -> Result<String> {
    let overall_passed = rep.passed && inter.passed;
    let filtered_matched: Vec<&IntermediateTensorDiff> = inter
        .tensors
        .iter()
        .filter(|t| !opts.mismatches_only || !t.report.passed)
        .collect();
    let hidden_passing = inter.tensors.len().saturating_sub(filtered_matched.len());
    let displayed_matched_len = opts.max_tensors.map_or(filtered_matched.len(), |limit| {
        filtered_matched.len().min(limit)
    });
    let omitted_matched = filtered_matched.len().saturating_sub(displayed_matched_len);
    let displayed_unmatched_len = opts
        .max_tensors
        .map_or(inter.unmatched_tensors.len(), |limit| {
            inter.unmatched_tensors.len().min(limit)
        });
    let omitted_unmatched = inter
        .unmatched_tensors
        .len()
        .saturating_sub(displayed_unmatched_len);

    if opts.json {
        let tensors_json: Vec<serde_json::Value> = filtered_matched[..displayed_matched_len]
            .iter()
            .map(|t| format_intermediate_tensor_json(t))
            .collect();
        let first_mismatch_json = match &inter.first_mismatch {
            Some(first) => {
                let mut obj = format_intermediate_tensor_json(first);
                if let Some(map) = obj.as_object_mut() {
                    map.insert(
                        "reason".to_string(),
                        serde_json::Value::String(first.format_failure()),
                    );
                }
                obj
            }
            None => serde_json::Value::Null,
        };
        let omitted_subgraphs_total =
            opts.baseline_omitted_subgraphs.total() + opts.candidate_omitted_subgraphs.total();
        let mut payload = format_numeric_diff_base_json(rep, overall_passed);
        if let Some(map) = payload.as_object_mut() {
            map.insert(
                "final_output_passed".to_string(),
                serde_json::json!(rep.passed),
            );
            map.insert(
                "tensors_checked".to_string(),
                serde_json::json!(inter.tensors.len()),
            );
            map.insert(
                "stopped_early".to_string(),
                serde_json::json!(inter.stopped_early),
            );
            map.insert(
                "alignment_failure".to_string(),
                serde_json::json!(inter.alignment_failure),
            );
            map.insert(
                "omitted_subgraphs".to_string(),
                serde_json::json!({
                    "baseline": format_omitted_subgraphs_json(opts.baseline_omitted_subgraphs),
                    "candidate": format_omitted_subgraphs_json(opts.candidate_omitted_subgraphs),
                    "total": omitted_subgraphs_total,
                }),
            );
            map.insert(
                "hidden_passing_tensors".to_string(),
                serde_json::json!(hidden_passing),
            );
            map.insert(
                "omitted_matched_tensors".to_string(),
                serde_json::json!(omitted_matched),
            );
            map.insert(
                "omitted_unmatched_tensors".to_string(),
                serde_json::json!(omitted_unmatched),
            );
            map.insert(
                "tensors".to_string(),
                serde_json::Value::Array(tensors_json),
            );
            map.insert("first_mismatch".to_string(), first_mismatch_json);
            map.insert(
                "unmatched_tensors".to_string(),
                serde_json::json!(&inter.unmatched_tensors[..displayed_unmatched_len]),
            );
        }
        return Ok(format!("{}\n", serde_json::to_string_pretty(&payload)?));
    }

    use std::fmt::Write as _;
    let mut out = format_numeric_diff_summary_text(rep, overall_passed);

    let base_om = opts.baseline_omitted_subgraphs;
    let cand_om = opts.candidate_omitted_subgraphs;
    if !base_om.is_empty() || !cand_om.is_empty() {
        let _ = writeln!(
            out,
            "Coverage notice: skipped nested subgraphs \
             (baseline: while={}, case={}, call={}; candidate: while={}, case={}, call={})",
            base_om.while_regions,
            base_om.case_branches,
            base_om.func_calls,
            cand_om.while_regions,
            cand_om.case_branches,
            cand_om.func_calls,
        );
    }

    if let Some(reason) = &inter.alignment_failure {
        let _ = writeln!(out, "Alignment failure: {reason}");
    }

    if let Some(first) = &inter.first_mismatch {
        let _ = writeln!(out, "First mismatch: {}", first.format_failure());
    }

    let early_note = if inter.stopped_early {
        ", stopped early on first mismatch"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "Intermediate tensors ({} checked, {} unmatched{early_note}):",
        inter.tensors.len(),
        inter.unmatched_tensors.len()
    );
    for t in &filtered_matched[..displayed_matched_len] {
        let tag = if t.report.passed { "PASS" } else { "FAIL" };
        let ssa_label = if t.ssa_name == t.candidate_ssa_name {
            t.ssa_name.clone()
        } else {
            format!("{} -> {}", t.ssa_name, t.candidate_ssa_name)
        };
        let op_label = if t.op_name == t.candidate_op_name {
            t.op_name.clone()
        } else {
            format!("{} -> {}", t.op_name, t.candidate_op_name)
        };
        let base_ty = format_tensor_type_label(&t.shape, &t.dtype);
        let cand_ty = format_tensor_type_label(&t.candidate_shape, &t.candidate_dtype);
        let ty_label = if base_ty == cand_ty {
            base_ty
        } else {
            format!("{base_ty} -> {cand_ty}")
        };
        if let Some(type_err) = &t.type_mismatch {
            let _ = writeln!(
                out,
                "  [{tag}] {ssa_label} ({op_label}, {ty_label}, {} elems, match={}): {type_err}",
                t.element_count, t.match_kind,
            );
        } else {
            let _ = writeln!(
                out,
                "  [{tag}] {ssa_label} ({op_label}, {ty_label}, {} elems, match={}): \
                 max_abs_diff={:.6e}, max_rel_diff={:.6e}, rmse={:.6e}, cosine={:.6}",
                t.element_count,
                t.match_kind,
                t.report.verification.max_abs_diff,
                t.report.verification.max_rel_diff,
                t.report.rmse,
                t.report.cosine_similarity,
            );
        }
    }
    if hidden_passing > 0 {
        let _ = writeln!(
            out,
            "  ... {hidden_passing} passing tensor(s) hidden (--mismatches-only)"
        );
    }
    if omitted_matched > 0
        && let Some(limit) = opts.max_tensors
    {
        let _ = writeln!(
            out,
            "  ... {omitted_matched} more matched tensor(s) omitted (--max-tensors {limit})"
        );
    }

    if !inter.unmatched_tensors.is_empty() {
        let _ = writeln!(
            out,
            "Unmatched tensors ({}):",
            inter.unmatched_tensors.len()
        );
        for u in &inter.unmatched_tensors[..displayed_unmatched_len] {
            let u_ty = format_tensor_type_label(&u.shape, &u.dtype);
            let _ = writeln!(
                out,
                "  [{}] #{} {} ({}, {}, {} elems)",
                u.side, u.order_index, u.ssa_name, u.op_name, u_ty, u.element_count
            );
        }
        if omitted_unmatched > 0
            && let Some(limit) = opts.max_tensors
        {
            let _ = writeln!(
                out,
                "  ... {omitted_unmatched} more unmatched tensor(s) omitted (--max-tensors {limit})"
            );
        }
    }

    Ok(out)
}

fn resolve_tolerances(
    tolerance: Option<f32>,
    atol: Option<f32>,
    rtol: Option<f32>,
) -> Result<(f32, f32)> {
    let tolerance_val = tolerance.unwrap_or(1e-4);
    if !tolerance_val.is_finite() || tolerance_val < 0.0 {
        anyhow::bail!("Invalid --tolerance `{tolerance_val}`: must be finite and >= 0");
    }
    let atol_val = atol.unwrap_or(tolerance_val);
    let rtol_val = rtol.unwrap_or(0.0);
    if !atol_val.is_finite() || atol_val < 0.0 {
        anyhow::bail!("Invalid --atol `{atol_val}`: must be finite and >= 0");
    }
    if !rtol_val.is_finite() || rtol_val < 0.0 {
        anyhow::bail!("Invalid --rtol `{rtol_val}`: must be finite and >= 0");
    }
    Ok((atol_val, rtol_val))
}

#[derive(Debug, Clone, PartialEq)]
struct LoadedInputTensor {
    shape: Option<Vec<usize>>,
    values: Vec<f32>,
}

fn format_expected_shape(ty: &TensorType) -> String {
    if ty.shape.is_empty() {
        return "[]".to_string();
    }
    ty.shape
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("x")
}

fn format_actual_shape(shape: &[usize]) -> String {
    if shape.is_empty() {
        return "[]".to_string();
    }
    shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("x")
}

fn load_input_tensor_file(path: &Path) -> Result<Vec<LoadedInputTensor>> {
    Ok(crate::passes::load_f32_tensor_file(path)?
        .into_iter()
        .map(|t| LoadedInputTensor {
            shape: t.shape,
            values: t.values,
        })
        .collect())
}

fn parse_cli_inputs(spec: &str) -> Result<Vec<LoadedInputTensor>> {
    let mut tensors = Vec::new();
    for group in spec.split(';') {
        let g = group.trim();
        if g.is_empty() {
            continue;
        }
        if let Some(raw_path) = g.strip_prefix('@') {
            let p = raw_path.trim();
            if p.is_empty() {
                anyhow::bail!("Empty file path after `@` in --inputs");
            }
            tensors.extend(load_input_tensor_file(Path::new(p))?);
            continue;
        }
        let mut vals = Vec::new();
        for tok in g.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            let v: f32 = t
                .parse()
                .with_context(|| format!("Invalid float value `{t}` in --inputs"))?;
            vals.push(v);
        }
        tensors.push(LoadedInputTensor {
            shape: None,
            values: vals,
        });
    }
    Ok(tensors)
}

fn synthetic_aot_input_bytes(
    arg_idx: usize,
    spec: &crate::ffi::SessionTensorInfo,
) -> Result<Vec<u8>> {
    use crate::ffi::CastForgeDType;
    let len = spec.num_elements;
    match spec.dtype {
        CastForgeDType::F32 | CastForgeDType::F16 | CastForgeDType::BF16 => {
            let vals: Vec<f32> = (0..len)
                .map(|i| {
                    let raw = ((i * 7 + arg_idx * 13 + 3) % 19) as f32;
                    (raw - 9.0) * 0.1
                })
                .collect();
            spec.dtype
                .encode_f32_slice(&vals)
                .map_err(|e| anyhow::anyhow!("{e}"))
        }
        CastForgeDType::F64 => {
            let mut bytes = Vec::with_capacity(len * 8);
            for i in 0..len {
                let raw = ((i * 7 + arg_idx * 13 + 3) % 19) as f64;
                bytes.extend_from_slice(&((raw - 9.0) * 0.1).to_le_bytes());
            }
            Ok(bytes)
        }
        CastForgeDType::I1 => Ok((0..len)
            .map(|i| u8::from(!(i + arg_idx).is_multiple_of(2)))
            .collect()),
        CastForgeDType::I8 => Ok((0..len)
            .map(|i| ((((i * 7 + arg_idx * 13 + 3) % 19) as i8) - 9) as u8)
            .collect()),
        CastForgeDType::I16 => {
            let mut bytes = Vec::with_capacity(len * 2);
            for i in 0..len {
                let v = (((i * 7 + arg_idx * 13 + 3) % 19) as i16) - 9;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        CastForgeDType::I32 => {
            let mut bytes = Vec::with_capacity(len * 4);
            for i in 0..len {
                let v = (((i * 7 + arg_idx * 13 + 3) % 19) as i32) - 9;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        CastForgeDType::I64 | CastForgeDType::Index => {
            let mut bytes = Vec::with_capacity(len * 8);
            for i in 0..len {
                let v = (((i * 7 + arg_idx * 13 + 3) % 19) as i64) - 9;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        CastForgeDType::U8 => Ok((0..len)
            .map(|i| ((i * 7 + arg_idx * 13 + 3) % 19) as u8)
            .collect()),
        CastForgeDType::U16 => {
            let mut bytes = Vec::with_capacity(len * 2);
            for i in 0..len {
                let v = ((i * 7 + arg_idx * 13 + 3) % 19) as u16;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        CastForgeDType::U32 => {
            let mut bytes = Vec::with_capacity(len * 4);
            for i in 0..len {
                let v = ((i * 7 + arg_idx * 13 + 3) % 19) as u32;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        CastForgeDType::U64 => {
            let mut bytes = Vec::with_capacity(len * 8);
            for i in 0..len {
                let v = ((i * 7 + arg_idx * 13 + 3) % 19) as u64;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        other => anyhow::bail!(
            "Unsupported dtype `{}` for artifact input `{}`",
            other.as_str(),
            spec.name
        ),
    }
}

fn parse_typed_cli_tokens(
    tokens: &[&str],
    spec: &crate::ffi::SessionTensorInfo,
) -> Result<Vec<u8>> {
    use crate::ffi::CastForgeDType;
    match spec.dtype {
        CastForgeDType::F32 | CastForgeDType::F16 | CastForgeDType::BF16 => {
            let mut vals = Vec::with_capacity(tokens.len());
            for &t in tokens {
                let v: f32 = t.parse().with_context(|| {
                    format!(
                        "Invalid {} value `{t}` in --inputs for `{}`",
                        spec.dtype.as_str(),
                        spec.name
                    )
                })?;
                vals.push(v);
            }
            spec.dtype
                .encode_f32_slice(&vals)
                .map_err(|e| anyhow::anyhow!("{e}"))
        }
        CastForgeDType::F64 => {
            let mut bytes = Vec::with_capacity(tokens.len() * 8);
            for &t in tokens {
                let v: f64 = t.parse().with_context(|| {
                    format!("Invalid f64 value `{t}` in --inputs for `{}`", spec.name)
                })?;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        CastForgeDType::I1 => {
            let mut bytes = Vec::with_capacity(tokens.len());
            for &t in tokens {
                let b = match t {
                    "true" | "1" => 1u8,
                    "false" | "0" => 0u8,
                    _ => anyhow::bail!(
                        "Invalid i1 boolean value `{t}` in --inputs for `{}` \
                         (expected true/false or 1/0)",
                        spec.name
                    ),
                };
                bytes.push(b);
            }
            Ok(bytes)
        }
        CastForgeDType::I8 => {
            let mut bytes = Vec::with_capacity(tokens.len());
            for &t in tokens {
                let v: i8 = t.parse().with_context(|| {
                    format!("Invalid i8 value `{t}` in --inputs for `{}`", spec.name)
                })?;
                bytes.push(v as u8);
            }
            Ok(bytes)
        }
        CastForgeDType::I16 => {
            let mut bytes = Vec::with_capacity(tokens.len() * 2);
            for &t in tokens {
                let v: i16 = t.parse().with_context(|| {
                    format!("Invalid i16 value `{t}` in --inputs for `{}`", spec.name)
                })?;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        CastForgeDType::I32 => {
            let mut bytes = Vec::with_capacity(tokens.len() * 4);
            for &t in tokens {
                let v: i32 = t.parse().with_context(|| {
                    format!("Invalid i32 value `{t}` in --inputs for `{}`", spec.name)
                })?;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        CastForgeDType::I64 | CastForgeDType::Index => {
            let mut bytes = Vec::with_capacity(tokens.len() * 8);
            for &t in tokens {
                let v: i64 = t.parse().with_context(|| {
                    format!(
                        "Invalid {} value `{t}` in --inputs for `{}`",
                        spec.dtype.as_str(),
                        spec.name
                    )
                })?;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        CastForgeDType::U8 => {
            let mut bytes = Vec::with_capacity(tokens.len());
            for &t in tokens {
                let v: u8 = t.parse().with_context(|| {
                    format!("Invalid ui8 value `{t}` in --inputs for `{}`", spec.name)
                })?;
                bytes.push(v);
            }
            Ok(bytes)
        }
        CastForgeDType::U16 => {
            let mut bytes = Vec::with_capacity(tokens.len() * 2);
            for &t in tokens {
                let v: u16 = t.parse().with_context(|| {
                    format!("Invalid ui16 value `{t}` in --inputs for `{}`", spec.name)
                })?;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        CastForgeDType::U32 => {
            let mut bytes = Vec::with_capacity(tokens.len() * 4);
            for &t in tokens {
                let v: u32 = t.parse().with_context(|| {
                    format!("Invalid ui32 value `{t}` in --inputs for `{}`", spec.name)
                })?;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        CastForgeDType::U64 => {
            let mut bytes = Vec::with_capacity(tokens.len() * 8);
            for &t in tokens {
                let v: u64 = t.parse().with_context(|| {
                    format!("Invalid ui64 value `{t}` in --inputs for `{}`", spec.name)
                })?;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        other => anyhow::bail!(
            "Unsupported dtype `{}` for artifact input `{}`",
            other.as_str(),
            spec.name
        ),
    }
}

fn session_tensor_to_json_value(
    tensor: &crate::ffi::SessionTensorData,
) -> Result<serde_json::Value> {
    use crate::ffi::CastForgeDType;
    match tensor.dtype {
        CastForgeDType::F32 | CastForgeDType::F16 | CastForgeDType::BF16 => {
            let vals = tensor.to_f32_vec().map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok(serde_json::to_value(vals)?)
        }
        CastForgeDType::F64 => {
            let vals: Vec<f64> = tensor
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect();
            Ok(serde_json::to_value(vals)?)
        }
        CastForgeDType::I1 => {
            let vals: Vec<bool> = tensor.bytes.iter().map(|&b| b != 0).collect();
            Ok(serde_json::to_value(vals)?)
        }
        CastForgeDType::I8 => {
            let vals: Vec<i8> = tensor.bytes.iter().map(|&b| b as i8).collect();
            Ok(serde_json::to_value(vals)?)
        }
        CastForgeDType::I16 => {
            let vals: Vec<i16> = tensor
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| i16::from_le_bytes(c))
                .collect();
            Ok(serde_json::to_value(vals)?)
        }
        CastForgeDType::I32 => {
            let vals: Vec<i32> = tensor
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect();
            Ok(serde_json::to_value(vals)?)
        }
        CastForgeDType::I64 | CastForgeDType::Index => {
            let vals: Vec<i64> = tensor
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| i64::from_le_bytes(c))
                .collect();
            Ok(serde_json::to_value(vals)?)
        }
        CastForgeDType::U8 => Ok(serde_json::to_value(&tensor.bytes)?),
        CastForgeDType::U16 => {
            let vals: Vec<u16> = tensor
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            Ok(serde_json::to_value(vals)?)
        }
        CastForgeDType::U32 => {
            let vals: Vec<u32> = tensor
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            Ok(serde_json::to_value(vals)?)
        }
        CastForgeDType::U64 => {
            let vals: Vec<u64> = tensor
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| u64::from_le_bytes(c))
                .collect();
            Ok(serde_json::to_value(vals)?)
        }
        other => anyhow::bail!(
            "Unsupported dtype `{}` for artifact output `{}`",
            other.as_str(),
            tensor.name
        ),
    }
}

fn format_session_outputs_json(
    outputs: &[crate::ffi::SessionTensorData],
) -> Result<serde_json::Value> {
    let mut json_outputs = Vec::with_capacity(outputs.len());
    for tensor in outputs {
        json_outputs.push(session_tensor_to_json_value(tensor)?);
    }
    Ok(serde_json::json!({ "outputs": json_outputs }))
}

fn format_session_tensor_text(tensor: &crate::ffi::SessionTensorData) -> Result<String> {
    use crate::ffi::CastForgeDType;
    match tensor.dtype {
        CastForgeDType::F32 | CastForgeDType::F16 | CastForgeDType::BF16 => {
            let vals = tensor.to_f32_vec().map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok(format!("{vals:?}"))
        }
        CastForgeDType::F64 => {
            let vals: Vec<f64> = tensor
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect();
            Ok(format!("{vals:?}"))
        }
        CastForgeDType::I1 => {
            let vals: Vec<bool> = tensor.bytes.iter().map(|&b| b != 0).collect();
            Ok(format!("{vals:?}"))
        }
        CastForgeDType::I8 => {
            let vals: Vec<i8> = tensor.bytes.iter().map(|&b| b as i8).collect();
            Ok(format!("{vals:?}"))
        }
        CastForgeDType::I16 => {
            let vals: Vec<i16> = tensor
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| i16::from_le_bytes(c))
                .collect();
            Ok(format!("{vals:?}"))
        }
        CastForgeDType::I32 => {
            let vals: Vec<i32> = tensor
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect();
            Ok(format!("{vals:?}"))
        }
        CastForgeDType::I64 | CastForgeDType::Index => {
            let vals: Vec<i64> = tensor
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| i64::from_le_bytes(c))
                .collect();
            Ok(format!("{vals:?}"))
        }
        CastForgeDType::U8 => Ok(format!("{:?}", tensor.bytes)),
        CastForgeDType::U16 => {
            let vals: Vec<u16> = tensor
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| u16::from_le_bytes(c))
                .collect();
            Ok(format!("{vals:?}"))
        }
        CastForgeDType::U32 => {
            let vals: Vec<u32> = tensor
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            Ok(format!("{vals:?}"))
        }
        CastForgeDType::U64 => {
            let vals: Vec<u64> = tensor
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| u64::from_le_bytes(c))
                .collect();
            Ok(format!("{vals:?}"))
        }
        other => anyhow::bail!(
            "Unsupported dtype `{}` for artifact output `{}`",
            other.as_str(),
            tensor.name
        ),
    }
}

fn format_session_outputs_text(outputs: &[crate::ffi::SessionTensorData]) -> Result<String> {
    let mut parts = Vec::with_capacity(outputs.len());
    for tensor in outputs {
        parts.push(format_session_tensor_text(tensor)?);
    }
    Ok(format!("Outputs: [{}]\n", parts.join(", ")))
}

struct LoadedAotTensorFile {
    path: PathBuf,
    tensor: LoadedTypedTensor,
}

fn load_typed_input_tensor_file(path: &Path) -> Result<Vec<LoadedAotTensorFile>> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("npy") => {
            let tensor = load_npy_typed_file(path)
                .with_context(|| format!("Failed to load .npy input {}", path.display()))?;
            Ok(vec![LoadedAotTensorFile {
                path: path.to_path_buf(),
                tensor,
            }])
        }
        Some("safetensors") => {
            let loaded = load_safetensors_typed_file(path)
                .with_context(|| format!("Failed to load .safetensors input {}", path.display()))?;
            if loaded.is_empty() {
                anyhow::bail!(
                    "SafeTensors input file {} contains no tensors",
                    path.display()
                );
            }
            Ok(loaded
                .into_iter()
                .map(|tensor| LoadedAotTensorFile {
                    path: path.to_path_buf(),
                    tensor,
                })
                .collect())
        }
        _ => anyhow::bail!(
            "Unsupported input tensor file extension for {} (expected .npy or .safetensors)",
            path.display()
        ),
    }
}

fn format_session_shape(shape: &[i64]) -> String {
    if shape.is_empty() {
        return "[]".to_string();
    }
    shape
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join("x")
}

enum AotInputSource<'a> {
    InlineTokens(Vec<&'a str>),
    LoadedTyped(LoadedAotTensorFile),
}

fn resolve_aot_inputs(
    session: &crate::ffi::CastForgeSession,
    raw_inputs: Option<&str>,
    input_files: &[PathBuf],
) -> Result<Vec<Vec<u8>>> {
    use crate::ffi::CastForgeDType;
    if raw_inputs.is_some() && !input_files.is_empty() {
        anyhow::bail!("Conflicting flags: specify either --inputs or --input-file, not both");
    }
    let specs = session.input_specs().map_err(|e| anyhow::anyhow!("{e}"))?;
    if raw_inputs.is_none() && input_files.is_empty() {
        let mut synthetic = Vec::with_capacity(specs.len());
        for (arg_idx, spec) in specs.iter().enumerate() {
            synthetic.push(synthetic_aot_input_bytes(arg_idx, spec)?);
        }
        return Ok(synthetic);
    }

    let mut sources: Vec<AotInputSource<'_>> = Vec::new();
    if let Some(spec_str) = raw_inputs {
        for group in spec_str.split(';') {
            let g = group.trim();
            if g.is_empty() {
                continue;
            }
            if let Some(raw_path) = g.strip_prefix('@') {
                let p = raw_path.trim();
                if p.is_empty() {
                    anyhow::bail!("Empty file path after `@` in --inputs");
                }
                for tensor in load_typed_input_tensor_file(Path::new(p))? {
                    sources.push(AotInputSource::LoadedTyped(tensor));
                }
            } else {
                let tokens: Vec<&str> = g
                    .split(',')
                    .map(str::trim)
                    .filter(|t| !t.is_empty())
                    .collect();
                sources.push(AotInputSource::InlineTokens(tokens));
            }
        }
    } else {
        for path in input_files {
            for tensor in load_typed_input_tensor_file(path)? {
                sources.push(AotInputSource::LoadedTyped(tensor));
            }
        }
    }

    if sources.len() != specs.len() {
        anyhow::bail!(
            "Input tensor count mismatch: artifact expects {} input(s), got {}",
            specs.len(),
            sources.len()
        );
    }
    let mut encoded = Vec::with_capacity(specs.len());
    for (idx, (spec, source)) in specs.iter().zip(sources).enumerate() {
        match source {
            AotInputSource::InlineTokens(tokens) => {
                if tokens.len() != spec.num_elements {
                    anyhow::bail!(
                        "Input tensor #{idx} (`{}`) length mismatch: expected {} element(s), \
                         got {}",
                        spec.name,
                        spec.num_elements,
                        tokens.len()
                    );
                }
                encoded.push(parse_typed_cli_tokens(&tokens, spec)?);
            }
            AotInputSource::LoadedTyped(loaded) => {
                let file_dtype = CastForgeDType::from_ir(&loaded.tensor.dtype);
                let dtype_matches = file_dtype == spec.dtype
                    || (spec.dtype == CastForgeDType::Index && file_dtype == CastForgeDType::I64);
                if !dtype_matches {
                    anyhow::bail!(
                        "Input tensor #{idx} (`{}`) dtype mismatch in `{}`: file has dtype `{}`, \
                         artifact expects `{}`",
                        spec.name,
                        loaded.path.display(),
                        loaded.tensor.dtype,
                        spec.dtype.as_str()
                    );
                }
                let expected_shape = format_session_shape(&spec.shape);
                let actual_shape = format_actual_shape(&loaded.tensor.shape);
                if loaded.tensor.shape.len() != spec.shape.len() {
                    anyhow::bail!(
                        "Input tensor #{idx} (`{}`) shape mismatch in `{}`: expected \
                         {expected_shape} (rank {}), got {actual_shape} (rank {})",
                        spec.name,
                        loaded.path.display(),
                        spec.shape.len(),
                        loaded.tensor.shape.len()
                    );
                }
                for (&exp_dim, &act_dim) in spec.shape.iter().zip(loaded.tensor.shape.iter()) {
                    if exp_dim < 0 || act_dim != exp_dim as usize {
                        anyhow::bail!(
                            "Input tensor #{idx} (`{}`) shape mismatch in `{}`: expected \
                             {expected_shape}, got {actual_shape}",
                            spec.name,
                            loaded.path.display()
                        );
                    }
                }
                let file_elems = loaded
                    .tensor
                    .shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Input tensor #{idx} (`{}`) shape {actual_shape} in `{}` overflows \
                             element count",
                            spec.name,
                            loaded.path.display()
                        )
                    })?;
                if file_elems != spec.num_elements {
                    anyhow::bail!(
                        "Input tensor #{idx} (`{}`) length mismatch in `{}`: expected {} \
                         element(s), got {file_elems}",
                        spec.name,
                        loaded.path.display(),
                        spec.num_elements
                    );
                }
                if loaded.tensor.bytes.len() != spec.byte_len {
                    anyhow::bail!(
                        "Input tensor #{idx} (`{}`) byte length mismatch in `{}`: expected {} \
                         byte(s), got {}",
                        spec.name,
                        loaded.path.display(),
                        spec.byte_len,
                        loaded.tensor.bytes.len()
                    );
                }
                encoded.push(loaded.tensor.bytes);
            }
        }
    }
    Ok(encoded)
}

#[expect(clippy::too_many_arguments)]
fn benchmark_precompiled_artifact(
    artifact_path: &Path,
    raw_inputs: Option<&str>,
    input_files: &[PathBuf],
    threads: Option<usize>,
    warmup: usize,
    iters: usize,
    min_time: Option<f64>,
    repetitions: usize,
    atol: f32,
    rtol: f32,
) -> Result<JitBenchmarkResult> {
    let session = crate::ffi::CastForgeSession::from_precompiled_lib_with_threads(
        artifact_path,
        None,
        threads,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    let resolved_inputs = resolve_aot_inputs(&session, raw_inputs, input_files)?;
    let mut workspace = session
        .create_compiled_workspace()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    for _ in 0..warmup {
        session
            .run_typed_with_workspace(&resolved_inputs, &mut workspace)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    let min_time_ns = min_time.map(|s| s * 1e9_f64).unwrap_or(0.0);
    let mut rep_samples: Vec<Vec<f64>> = Vec::with_capacity(repetitions);
    let mut ran_measured = false;
    for _ in 0..repetitions {
        let mut samples = Vec::with_capacity(iters);
        let mut elapsed_total = 0.0_f64;
        while samples.len() < iters || elapsed_total < min_time_ns {
            let t0 = std::time::Instant::now();
            session
                .run_typed_with_workspace(&resolved_inputs, &mut workspace)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let dt = t0.elapsed().as_nanos() as f64;
            samples.push(dt);
            elapsed_total += dt;
            ran_measured = true;
        }
        rep_samples.push(samples);
    }
    let mut last_out = Vec::new();
    if ran_measured {
        for idx in 0..workspace.num_outputs() {
            last_out.extend(
                workspace
                    .output_to_f32_vec(idx)
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
            );
        }
    }
    let mut result = crate::codegen::build_benchmark_result_from_samples(
        session.function_name().to_string(),
        &rep_samples,
        last_out,
        atol,
        rtol,
    );
    result.openmp_enabled = session.openmp_enabled();
    result.intra_op_num_threads = session.intra_op_num_threads();
    Ok(result)
}

fn resolve_eval_inputs(
    module: &Module,
    fn_op_id: Option<OpId>,
    raw_inputs: Option<&str>,
    input_files: &[PathBuf],
) -> Result<Vec<Vec<f32>>> {
    if raw_inputs.is_some() && !input_files.is_empty() {
        anyhow::bail!("Conflicting flags: specify either --inputs or --input-file, not both");
    }
    let tensors = if let Some(spec) = raw_inputs {
        parse_cli_inputs(spec)?
    } else if !input_files.is_empty() {
        let mut loaded = Vec::new();
        for path in input_files {
            loaded.extend(load_input_tensor_file(path)?);
        }
        loaded
    } else {
        return generate_synthetic_inputs(module, fn_op_id);
    };
    validate_eval_inputs(module, fn_op_id, &tensors)?;
    Ok(tensors.into_iter().map(|t| t.values).collect())
}

fn validate_eval_inputs(
    module: &Module,
    fn_op_id: Option<OpId>,
    tensors: &[LoadedInputTensor],
) -> Result<()> {
    let target_fn = match fn_op_id {
        Some(id) => id,
        None => resolve_target_func(module, None)?,
    };
    let fn_op = &module.ops[target_fn];
    let reg_id = *fn_op
        .regions
        .first()
        .ok_or_else(|| anyhow::anyhow!("Function has no body region"))?;
    let blk_id = *module.regions[reg_id]
        .blocks
        .first()
        .ok_or_else(|| anyhow::anyhow!("Function region has no entry block"))?;
    let block = &module.blocks[blk_id];

    if tensors.len() != block.arguments.len() {
        anyhow::bail!(
            "Input tensor count mismatch: function expects {} input(s), got {}",
            block.arguments.len(),
            tensors.len()
        );
    }
    for (idx, (&arg_id, tensor)) in block.arguments.iter().zip(tensors.iter()).enumerate() {
        if let Some(expected_ty) = module.values[arg_id].ty.as_tensor() {
            let has_static_len = expected_ty.num_elements().is_some();
            if has_static_len {
                let expected_len = tensor_len(module, arg_id);
                if tensor.values.len() != expected_len {
                    anyhow::bail!(
                        "Input tensor #{idx} length mismatch: expected {expected_len} \
                         element(s), got {}",
                        tensor.values.len()
                    );
                }
            }
            if let Some(actual_shape) = &tensor.shape {
                let expected_str = format_expected_shape(expected_ty);
                let actual_str = format_actual_shape(actual_shape);
                if actual_shape.len() != expected_ty.shape.len() {
                    anyhow::bail!(
                        "Input tensor #{idx} shape mismatch: expected {expected_str} (rank {}), \
                         got {actual_str} (rank {})",
                        expected_ty.shape.len(),
                        actual_shape.len()
                    );
                }
                for (exp_dim, &act_dim) in expected_ty.shape.iter().zip(actual_shape.iter()) {
                    if let Dim::Static(n) = exp_dim
                        && (*n < 0 || act_dim != *n as usize)
                    {
                        anyhow::bail!(
                            "Input tensor #{idx} shape mismatch: expected {expected_str}, \
                             got {actual_str}"
                        );
                    }
                }
                let shape_elems = actual_shape
                    .iter()
                    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Input tensor #{idx} shape {actual_str} overflows element count"
                        )
                    })?;
                if tensor.values.len() != shape_elems {
                    anyhow::bail!(
                        "Input tensor #{idx} length mismatch: expected {shape_elems} element(s) \
                         for shape {actual_str}, got {}",
                        tensor.values.len()
                    );
                }
            } else if !has_static_len {
                let expected_len = tensor_len(module, arg_id);
                if tensor.values.len() != expected_len {
                    anyhow::bail!(
                        "Input tensor #{idx} length mismatch: expected {expected_len} \
                         element(s), got {}",
                        tensor.values.len()
                    );
                }
            }
        } else {
            let expected_len = tensor_len(module, arg_id);
            if tensor.values.len() != expected_len {
                anyhow::bail!(
                    "Input tensor #{idx} length mismatch: expected {expected_len} element(s), \
                     got {}",
                    tensor.values.len()
                );
            }
        }
    }
    Ok(())
}

fn parse_cli_free_dim_overrides(raw_specs: &[String]) -> Result<indexmap::IndexMap<String, i64>> {
    let mut overrides = indexmap::IndexMap::new();
    for spec in raw_specs {
        for entry in spec.split([',', ';']) {
            let trimmed = entry.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some((raw_name, raw_val)) = trimmed.split_once('=') else {
                anyhow::bail!(
                    "Invalid `--free-dim-override` entry `{trimmed}`: expected `NAME=VALUE`"
                );
            };
            let name = raw_name.trim();
            if name.is_empty() {
                anyhow::bail!(
                    "Invalid `--free-dim-override` entry `{trimmed}`: \
                     dimension name must not be empty"
                );
            }
            let val = raw_val.trim().parse::<i64>().with_context(|| {
                format!(
                    "Invalid `--free-dim-override` for dimension `{name}`: \
                     expected positive integer (> 0), got `{}`",
                    raw_val.trim()
                )
            })?;
            if val <= 0 {
                anyhow::bail!(
                    "Invalid `--free-dim-override` for dimension `{name}`: \
                     expected positive integer (> 0), got {val}"
                );
            }
            overrides.insert(name.to_string(), val);
        }
    }
    Ok(overrides)
}

fn load_optional_weights(
    module: &mut Module,
    weights: Option<&PathBuf>,
    log_stats: bool,
) -> Result<()> {
    if let Some(w_path) = weights {
        let count = module
            .tensor_store
            .load_safetensors_path(w_path)
            .with_context(|| format!("Failed to load weights {}", w_path.display()))?;
        if log_stats {
            status_eprintln!(
                "[castforge:weights] Loaded {} tensors from {}",
                count,
                w_path.display()
            );
        }
    }
    Ok(())
}

fn parse_pass_tier_strict(s: &str) -> Result<&'static str> {
    match s.trim().to_ascii_lowercase().as_str() {
        "rewrite" => Ok("rewrite"),
        "hint" => Ok("hint"),
        "simulation" => Ok("simulation"),
        "preset" => Ok("preset"),
        other => anyhow::bail!(
            "Unknown pass tier `{other}` (expected: rewrite, hint, simulation, or preset)"
        ),
    }
}

fn resolve_pass_tier(registry: &PassRegistry, pass_name: &str) -> &'static str {
    registry
        .catalog_entry(pass_name)
        .map(|c| c.tier.as_str())
        .unwrap_or("rewrite")
}

fn validate_strict_rewrites(
    registry: &PassRegistry,
    pm: &PassManager,
    pipeline_spec: Option<&str>,
) -> Result<()> {
    let mut disallowed = Vec::new();
    for name in pm.pass_names() {
        let tier = if matches!(name, "optimize-serving" | "schedule-loops") {
            "hint"
        } else {
            resolve_pass_tier(registry, name)
        };
        if matches!(tier, "hint" | "simulation") {
            let entry = format!("{name} ({tier})");
            if !disallowed.contains(&entry) {
                disallowed.push(entry);
            }
        }
    }
    if let Some(spec) = pipeline_spec {
        for item in crate::passes::split_pipeline_spec(spec) {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (name, opts) = crate::passes::parse_pass_spec_item(trimmed)?;
            let eff_tier =
                crate::passes::registry::manager::effective_tier_for_pass_spec(&name, &opts);
            if matches!(eff_tier, "hint" | "simulation") {
                let entry = format!("{name} ({eff_tier})");
                if !disallowed.contains(&entry) {
                    disallowed.push(entry);
                }
            }
        }
    }
    if !disallowed.is_empty() {
        anyhow::bail!(
            "--strict-rewrites rejected non-executable pass(es): {}",
            disallowed.join(", ")
        );
    }
    Ok(())
}

fn log_single_pass_result(registry: &PassRegistry, r: &PassResult) {
    let tier = resolve_pass_tier(registry, &r.pass_name);
    let tier_tag = match tier {
        "hint" | "simulation" => format!(" [{tier}]"),
        _ => String::new(),
    };
    status_eprintln!(
        "[castforge:pass] {:<18}{} | changed: {:<5} | \
         removed: {:<3} | modified: {:<3} | created: {:<3}",
        r.pass_name,
        tier_tag,
        r.changed,
        r.ops_removed,
        r.ops_modified,
        r.ops_created
    );
}

fn log_pass_results(registry: &PassRegistry, results: &[PassResult]) {
    for r in results {
        log_single_pass_result(registry, r);
    }
}

fn warn_non_rewrite_tiers(registry: &PassRegistry, results: &[PassResult]) {
    let mut hint_passes: Vec<&str> = Vec::new();
    let mut sim_passes: Vec<&str> = Vec::new();
    for r in results {
        match resolve_pass_tier(registry, &r.pass_name) {
            "hint" if !hint_passes.contains(&r.pass_name.as_str()) => {
                hint_passes.push(&r.pass_name);
            }
            "simulation" if !sim_passes.contains(&r.pass_name.as_str()) => {
                sim_passes.push(&r.pass_name);
            }
            _ => {}
        }
    }
    if !hint_passes.is_empty() {
        status_eprintln!(
            "[castforge:warn] Executed `hint` pass(es) ({}): metadata attributes stamped by \
             hint passes are not lowered by `src/codegen/`.",
            hint_passes.join(", ")
        );
    }
    if !sim_passes.is_empty() {
        status_eprintln!(
            "[castforge:warn] Executed `simulation` pass(es) ({}): fake-quantization passes \
             emulate precision loss without emitting packed hardware types.",
            sim_passes.join(", ")
        );
    }
}

fn composite_contains_child(
    registry: &PassRegistry,
    direct_children: &[&str],
    target: &str,
) -> bool {
    let mut stack: Vec<&str> = direct_children.to_vec();
    let mut visited = std::collections::HashSet::<&str>::new();
    while let Some(child) = stack.pop() {
        if child == target {
            return true;
        }
        if !visited.insert(child) {
            continue;
        }
        if let Some(entry) = registry.catalog_entry(child) {
            for nested in &entry.child_passes {
                stack.push(nested.as_str());
            }
        }
    }
    false
}

fn validate_ir_print_pass_names(
    registry: &PassRegistry,
    scheduled_with_children: &[(&str, &[&str])],
    flag: &str,
    raw_names: &[String],
) -> Result<Vec<String>> {
    let mut validated = Vec::with_capacity(raw_names.len());
    for raw in raw_names {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        if !registry.has_pass(name) {
            let suggestions = crate::suggest::closest_matches(
                name,
                registry.list().map(|(pass_name, _)| pass_name),
                3,
            );
            let hint = crate::suggest::format_did_you_mean(&suggestions);
            anyhow::bail!(
                "Unknown pass `{name}` in {flag}.{hint} \
                 Run `castforge list-passes` to see available passes."
            );
        }
        let is_top_level = scheduled_with_children
            .iter()
            .any(|&(pass_name, _)| pass_name == name);
        if !is_top_level {
            let mut enclosing: Vec<&str> = Vec::new();
            for &(parent, children) in scheduled_with_children {
                if composite_contains_child(registry, children, name)
                    && !enclosing.contains(&parent)
                {
                    enclosing.push(parent);
                }
            }
            if !enclosing.is_empty() {
                let parents = enclosing.join(", ");
                let first_parent = enclosing[0];
                status_eprintln!(
                    "[castforge:warn] Pass `{name}` specified in {flag} runs inside \
                     scheduled composite pass `{parents}` and is not instrumented \
                     individually. Target `{flag}={first_parent}` or expand the pipeline \
                     (e.g. `-p {name}` or explicit child passes) to dump IR around `{name}`."
                );
            } else {
                status_eprintln!(
                    "[castforge:warn] Pass `{name}` specified in {flag} \
                     is not scheduled in the active pipeline"
                );
            }
        }
        validated.push(name.to_string());
    }
    Ok(validated)
}

fn build_roofline(
    arch: Option<&str>,
    peak_gflops: Option<f64>,
    peak_bw_gbps: Option<f64>,
) -> Result<HardwareRoofline> {
    let mut roofline = match arch {
        Some(a) => {
            validate_arch_profile(a)?;
            HardwareRoofline::for_arch(a)
        }
        None => HardwareRoofline::default(),
    };
    if let Some(g) = peak_gflops {
        if !g.is_finite() || g <= 0.0 {
            anyhow::bail!("Invalid --peak-gflops `{g}`: must be finite and > 0");
        }
        roofline.peak_gflops = g;
    }
    if let Some(bw) = peak_bw_gbps {
        if !bw.is_finite() || bw <= 0.0 {
            anyhow::bail!("Invalid --peak-bw-gbps `{bw}`: must be finite and > 0");
        }
        roofline.peak_bandwidth_gbps = bw;
    }
    Ok(roofline)
}

fn parse_usize_csv_list(flag: &str, raw: &str, min_value: usize) -> Result<Vec<usize>> {
    if raw.trim().is_empty() {
        anyhow::bail!(
            "Invalid {flag}: expected a comma-separated list of integers >= {min_value}, \
             got empty list"
        );
    }
    let mut values = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            anyhow::bail!("Invalid {flag} `{raw}`: contains an empty list entry");
        }
        let val = trimmed.parse::<usize>().map_err(|_| {
            anyhow::anyhow!("Invalid {flag} entry `{trimmed}`: expected an integer >= {min_value}")
        })?;
        if val < min_value {
            anyhow::bail!("Invalid {flag} entry `{val}`: must be >= {min_value}");
        }
        if !values.contains(&val) {
            values.push(val);
        }
    }
    Ok(values)
}

fn build_autotune_search_space(
    arch: Option<&str>,
    tile_sizes: Option<&str>,
    l2_tile_sizes: Option<&str>,
    unrolls: Option<&str>,
    split_k_values: Option<&str>,
    simd_isa: Option<&str>,
    max_candidates: Option<usize>,
) -> Result<AutotuneSearchSpace> {
    let mut space = match arch.and_then(|a| target_catalog().find_arch_profile(a)) {
        Some(profile) => AutotuneSearchSpace::from_arch_profile(profile),
        None => AutotuneSearchSpace::default(),
    };
    if let Some(raw) = tile_sizes {
        space.l1_tiles = parse_usize_csv_list("--tile-sizes", raw, 0)?;
    }
    if let Some(raw) = l2_tile_sizes {
        space.l2_tiles = parse_usize_csv_list("--l2-tile-sizes", raw, 0)?;
    }
    if let Some(raw) = unrolls {
        space.unroll_factors = parse_usize_csv_list("--unrolls", raw, 1)?;
    }
    if let Some(raw) = split_k_values {
        space.split_k_values = parse_usize_csv_list("--split-k-values", raw, 1)?;
    }
    if let Some(raw_isa) = simd_isa {
        let parsed = parse_simd_isa_strict(raw_isa)?;
        space.simd_isa = parsed;
        space.simd_width = parsed.default_lanes().max(1);
    }
    if let Some(max_cands) = max_candidates {
        if max_cands == 0 {
            anyhow::bail!("Invalid --max-candidates `0`: must be >= 1");
        }
        space.max_candidates = max_cands;
    }
    space.validate()?;
    Ok(space)
}

fn apply_tuned_config_preserving_arch(cfg: &mut TargetConfig, tuned: TargetConfig, has_arch: bool) {
    let simd_isa_base = cfg.simd_isa;
    let simd_w_base = cfg.simd_width;
    *cfg = tuned;
    if has_arch {
        cfg.simd_isa = simd_isa_base;
        cfg.simd_width = simd_w_base;
    }
}

fn resolve_schedule_from_records_or_autotune(
    module: &Module,
    cfg: &mut TargetConfig,
    records_path: &Path,
    target: CodegenTarget,
    fallback_to_autotune: bool,
    arch: Option<&str>,
) -> Result<()> {
    if crate::cli::output::is_quiet() {
        resolve_schedule_from_records_or_autotune_with_warn(
            module,
            cfg,
            records_path,
            target,
            fallback_to_autotune,
            arch,
            std::io::sink(),
        )
    } else {
        resolve_schedule_from_records_or_autotune_with_warn(
            module,
            cfg,
            records_path,
            target,
            fallback_to_autotune,
            arch,
            std::io::stderr(),
        )
    }
}

fn resolve_schedule_from_records_or_autotune_with_warn<W: Write>(
    module: &Module,
    cfg: &mut TargetConfig,
    records_path: &Path,
    target: CodegenTarget,
    fallback_to_autotune: bool,
    arch: Option<&str>,
    mut warn_out: W,
) -> Result<()> {
    let db = TuningDatabase::load_from_path(records_path)?;
    let workload_hash = compute_workload_hash(module);
    let roofline = build_roofline(arch, None, None)?;
    if let Some(best_cfg) = db.best_verified_config(&workload_hash, target, &roofline) {
        apply_tuned_config_preserving_arch(cfg, best_cfg, arch.is_some());
        return Ok(());
    }
    if fallback_to_autotune {
        let _ = writeln!(
            warn_out,
            "[castforge:warn] No JitVerified tuning record found in {} for \
             workload_hash={workload_hash}, target={}, roofline=({:.1} GFLOP/s, {:.1} GB/s); \
             falling back to analytical autotune",
            records_path.display(),
            target.as_str(),
            roofline.peak_gflops,
            roofline.peak_bandwidth_gbps,
        );
        let report = autotune_module(module, &roofline);
        apply_tuned_config_preserving_arch(cfg, report.best.config, arch.is_some());
        return Ok(());
    }
    anyhow::bail!(
        "No JitVerified tuning record found in {} for workload_hash={workload_hash}, \
         target={}, roofline=({:.1} GFLOP/s, {:.1} GB/s) \
         (pass --autotune to fall back to analytical schedule search)",
        records_path.display(),
        target.as_str(),
        roofline.peak_gflops,
        roofline.peak_bandwidth_gbps,
    );
}

fn generate_shell_completion_script(shell: clap_complete::Shell) -> Result<String> {
    let mut cmd = Cli::command();
    let mut buf = Vec::new();
    clap_complete::generate(shell, &mut cmd, "castforge", &mut buf);
    String::from_utf8(buf).context("Generated shell completion script was not valid UTF-8")
}

fn format_profile_comparison(before: &ModuleCostReport, after: &ModuleCostReport) -> String {
    let delta_bytes = i128::from(after.total_memory_traffic_bytes)
        - i128::from(before.total_memory_traffic_bytes);
    let traffic_str = if delta_bytes < 0 {
        let saved = (-delta_bytes) as u64;
        let pct = if before.total_memory_traffic_bytes > 0 {
            100.0 * saved as f64 / before.total_memory_traffic_bytes as f64
        } else {
            0.0
        };
        format!("Memory Traffic Saved: {saved} B ({pct:.1}% reduction)")
    } else if delta_bytes > 0 {
        let increase = delta_bytes as u64;
        if before.total_memory_traffic_bytes > 0 {
            let pct = 100.0 * increase as f64 / before.total_memory_traffic_bytes as f64;
            format!("Memory Traffic Increase: +{increase} B (+{pct:.1}% regression)")
        } else {
            format!("Memory Traffic Increase: +{increase} B (regression)")
        }
    } else {
        "Memory Traffic Delta: 0 B (0.0% change)".to_string()
    };

    let speedup_str = if after.estimated_latency_ns > 0.0 {
        format!(
            "{:.2}x",
            before.estimated_latency_ns / after.estimated_latency_ns
        )
    } else if before.estimated_latency_ns > 0.0 {
        "inf (all compute eliminated)".to_string()
    } else {
        "1.00x".to_string()
    };

    format!("{traffic_str} | Est. Speedup: {speedup_str}")
}

enum OptOutput {
    Text(String),
    Bytes(Vec<u8>),
}

struct OptExecConfig<'a> {
    weights: Option<&'a PathBuf>,
    save_weights: Option<&'a PathBuf>,
    print_opts: PrintOptions,
    emit_bytecode: bool,
    bytecode_version: Option<u64>,
    verify_shapes: bool,
    show_stats: bool,
    verify_numerics: bool,
    bisect: bool,
    bisect_cmd: Option<&'a str>,
    atol_val: f32,
    rtol_val: f32,
    raw_inputs: Option<&'a str>,
    input_files: &'a [PathBuf],
    crash_repro_slot: Option<&'a Arc<Mutex<Option<CrashReproducerArtifact>>>>,
    crash_replay_context: &'a CrashReplayContext,
}

fn note_no_crash_reproducer(repro_path: &Path) {
    status_eprintln!(
        "[castforge:reproducer] No crash reproducer written to {}: no pass or post-pass \
         verification failure was captured",
        repro_path.display()
    );
}

fn record_post_pass_reproducer(
    slot: Option<&Arc<Mutex<Option<CrashReproducerArtifact>>>>,
    snapshot: Option<&Module>,
    failing_stage: &str,
    pm: &PassManager,
    replay_context: &CrashReplayContext,
    err: &anyhow::Error,
) {
    if let (Some(slot), Some(snapshot)) = (slot, snapshot)
        && let Ok(mut guard) = slot.lock()
    {
        *guard = Some(CrashReproducerArtifact {
            failing_pass: failing_stage.to_string(),
            error_summary: format!("{err:#}"),
            replay_pipeline: pm.canonical_pipeline_spec(),
            mode: CrashReproducerMode::Global,
            replay_context: replay_context.clone(),
            module: snapshot.clone(),
        });
    }
}

fn execute_opt_module(
    registry: &PassRegistry,
    pm: &mut PassManager,
    module: &mut Module,
    cfg: &OptExecConfig<'_>,
) -> Result<OptOutput> {
    load_optional_weights(module, cfg.weights, cfg.show_stats)?;
    let pre_pipeline_snapshot = (cfg.crash_repro_slot.is_some()
        && (cfg.verify_numerics || cfg.verify_shapes))
        .then(|| module.clone());

    let baseline_eval = if cfg.verify_numerics {
        let inputs = resolve_eval_inputs(module, None, cfg.raw_inputs, cfg.input_files)?;
        let out_before = evaluate_module(module, &inputs)?;
        Some((inputs, out_before))
    } else if cfg.bisect && cfg.bisect_cmd.is_none() {
        if cfg.raw_inputs.is_some() || !cfg.input_files.is_empty() {
            let inputs = resolve_eval_inputs(module, None, cfg.raw_inputs, cfg.input_files)?;
            let out_before = evaluate_module(module, &inputs)?;
            Some((inputs, out_before))
        } else {
            match generate_synthetic_inputs(module, None)
                .and_then(|inputs| evaluate_module(module, &inputs).map(|out| (inputs, out)))
            {
                Ok(pair) => Some(pair),
                Err(err) => {
                    status_eprintln!(
                        "[castforge:bisect] note: skipping numeric baseline ({err}); \
                         bisecting pass/verifier errors only"
                    );
                    None
                }
            }
        }
    } else {
        None
    };

    if cfg.bisect {
        let numeric_baseline = baseline_eval
            .as_ref()
            .map(|(inputs, out)| (inputs.as_slice(), out.as_slice()));
        run_pipeline_with_bisect_func(
            registry,
            pm,
            module,
            None,
            numeric_baseline,
            cfg.atol_val,
            cfg.rtol_val,
            cfg.verify_shapes,
            cfg.bisect_cmd,
            cfg.show_stats,
        )?;
    } else {
        let results = pm.run(module)?;
        if cfg.show_stats {
            log_pass_results(registry, &results);
            warn_non_rewrite_tiers(registry, &results);
        }
        if let Some((inputs, out_before)) = &baseline_eval {
            let numeric_check: Result<()> = (|| {
                let out_after = evaluate_module(module, inputs)?;
                let rep = compare_output_tensors_with_tol(
                    out_before,
                    &out_after,
                    cfg.atol_val,
                    cfg.rtol_val,
                )?;
                if rep.passed {
                    if cfg.show_stats {
                        status_eprintln!(
                            "[castforge:verify] passed: true | max_abs_diff: {:.6e} | \
                             max_rel_diff: {:.6e} (atol: {:.2e}, rtol: {:.2e}, \
                             checked {} elements)",
                            rep.max_abs_diff,
                            rep.max_rel_diff,
                            rep.atol,
                            rep.rtol,
                            rep.num_outputs_checked
                        );
                    }
                    Ok(())
                } else {
                    let detail = rep.format_failure();
                    eprintln!("[castforge:verify] {detail}");
                    anyhow::bail!("{detail}");
                }
            })();
            if let Err(err) = numeric_check {
                record_post_pass_reproducer(
                    cfg.crash_repro_slot,
                    pre_pipeline_snapshot.as_ref(),
                    "verify-numerics",
                    pm,
                    cfg.crash_replay_context,
                    &err,
                );
                return Err(err);
            }
        }
    }

    if cfg.verify_shapes {
        let shape_check: Result<()> = (|| {
            module.verify()?;
            verify_all_stablehlo_shapes(module)?;
            Ok(())
        })();
        if let Err(err) = shape_check {
            record_post_pass_reproducer(
                cfg.crash_repro_slot,
                pre_pipeline_snapshot.as_ref(),
                "verify-shapes",
                pm,
                cfg.crash_replay_context,
                &err,
            );
            return Err(err);
        }
    }

    if let Some(sw_path) = cfg.save_weights {
        save_weights_to_path(&module.tensor_store, sw_path, cfg.show_stats)?;
    }

    if cfg.emit_bytecode {
        let bc_opts = BytecodeWriteOptions {
            version: cfg.bytecode_version.unwrap_or(DEFAULT_BYTECODE_VERSION),
            emit_resources: cfg.print_opts.emit_resources,
            max_inline_resource_bytes: cfg.print_opts.max_inline_resource_bytes,
            ..BytecodeWriteOptions::default()
        };
        let (bytes, report) = write_mlir_bytecode_with_report(module, bc_opts)?;
        warn_omitted_resources(
            "opt",
            &report,
            cfg.save_weights.is_some(),
            ResourceWarningMode::SaveWeights,
            true,
        );
        Ok(OptOutput::Bytes(bytes))
    } else {
        let (formatted, report) = print_mlir_with_report(module, cfg.print_opts);
        warn_omitted_resources(
            "opt",
            &report,
            cfg.save_weights.is_some(),
            ResourceWarningMode::SaveWeights,
            false,
        );
        Ok(OptOutput::Text(formatted))
    }
}

fn parse_duration_arg(raw: &str) -> Result<Duration> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        anyhow::bail!(
            "Invalid --max-age ``: expected a non-empty duration (e.g. 60s, 30m, 24h, 7d)"
        );
    }
    let (num_part, mult_secs): (&str, u64) = if let Some(s) = trimmed.strip_suffix('d') {
        (s, 86_400)
    } else if let Some(s) = trimmed.strip_suffix('h') {
        (s, 3_600)
    } else if let Some(s) = trimmed.strip_suffix('m') {
        (s, 60)
    } else if let Some(s) = trimmed.strip_suffix('s') {
        (s, 1)
    } else {
        (trimmed, 1)
    };
    let val: u64 = num_part.trim().parse().map_err(|_| {
        anyhow::anyhow!(
            "Invalid --max-age `{raw}`: expected non-negative integer with optional s/m/h/d suffix"
        )
    })?;
    let total_secs = val
        .checked_mul(mult_secs)
        .ok_or_else(|| anyhow::anyhow!("Invalid --max-age `{raw}`: duration overflows u64"))?;
    Ok(Duration::from_secs(total_secs))
}

fn parse_byte_size_arg(raw: &str) -> Result<u64> {
    parse_byte_size(raw).map_err(|err| anyhow::anyhow!("Invalid --max-bytes `{raw}`: {err}"))
}

fn cache_unavailable_error() -> anyhow::Error {
    if is_cache_disabled_by_env() {
        anyhow::anyhow!(
            "Persistent disk cache is disabled via `{NO_CACHE_ENV}`; unset `{NO_CACHE_ENV}` to \
             manage the disk cache"
        )
    } else {
        anyhow::anyhow!(
            "No cache directory configured and no platform default available; pass \
             `--cache-dir <DIR>` or set `{CACHE_DIR_ENV}`"
        )
    }
}

fn format_cache_cap_label(max_bytes: Option<u64>) -> String {
    match max_bytes {
        Some(limit) => format!("{} ({limit} bytes)", format_byte_size(limit)),
        None => "unlimited".to_string(),
    }
}

fn run_cache_command(args: CacheArgs) -> Result<()> {
    use std::fmt::Write as _;

    let resolved = resolve_cache_dir(args.cache_dir.as_deref());
    let max_bytes = resolve_cache_max_bytes();
    match args.command {
        CacheCommand::Dir => {
            if args.json {
                let payload = serde_json::json!({
                    "configured": resolved.is_some(),
                    "cache_dir": resolved.as_ref().map(|p| p.display().to_string()),
                    "max_bytes": max_bytes,
                });
                let text = format!("{}\n", serde_json::to_string_pretty(&payload)?);
                return write_text_output(None, &text);
            }
            let Some(dir) = resolved else {
                return Err(cache_unavailable_error());
            };
            let text = format!("{}\n", dir.display());
            write_text_output(None, &text)
        }
        CacheCommand::Status { verify } => {
            let Some(dir) = resolved else {
                let text = if args.json {
                    let payload = serde_json::json!({
                        "configured": false,
                        "cache_dir": null,
                        "max_bytes": max_bytes,
                        "exists": false,
                        "entry_count": 0,
                        "total_bytes": 0,
                        "sidecar_bytes": 0,
                        "corrupt_entries": 0,
                        "orphan_sidecars": 0,
                        "orphan_temp_files": 0,
                    });
                    format!("{}\n", serde_json::to_string_pretty(&payload)?)
                } else if is_cache_disabled_by_env() {
                    format!("Persistent disk cache is disabled ({NO_CACHE_ENV} is set)\n")
                } else {
                    format!(
                        "Persistent disk cache is disabled ({CACHE_DIR_ENV} is not set and no \
                         platform default cache directory is available)\n"
                    )
                };
                return write_text_output(None, &text);
            };
            let report = DiskArtifactCache::new(&dir).inspect_with_verify(verify)?;
            let text = if args.json {
                let payload = serde_json::json!({
                    "configured": true,
                    "cache_dir": report.cache_dir,
                    "max_bytes": max_bytes,
                    "exists": report.exists,
                    "entry_count": report.entry_count,
                    "total_bytes": report.total_bytes,
                    "sidecar_bytes": report.sidecar_bytes,
                    "corrupt_entries": report.corrupt_entries,
                    "orphan_sidecars": report.orphan_sidecars,
                    "orphan_temp_files": report.orphan_temp_files,
                });
                format!("{}\n", serde_json::to_string_pretty(&payload)?)
            } else {
                let mut out = String::new();
                let cap_label = format_cache_cap_label(max_bytes);
                if !report.exists {
                    let _ = writeln!(
                        out,
                        "Cache directory: {} (does not exist yet)",
                        dir.display()
                    );
                    let _ = writeln!(out, "Entries: 0 | Total bytes: 0 | Max size: {cap_label}");
                } else {
                    let _ = writeln!(out, "Cache directory: {}", report.cache_dir.display());
                    let _ = writeln!(
                        out,
                        "Valid entries: {} | Total bytes: {} (sidecars: {} bytes) | Max size: \
                         {cap_label}",
                        report.entry_count, report.total_bytes, report.sidecar_bytes
                    );
                    if report.problem_count() > 0 {
                        let _ = writeln!(
                            out,
                            "Problems: {} corrupt entries, {} orphan sidecars, {} orphan temp \
                             files",
                            report.corrupt_entries,
                            report.orphan_sidecars,
                            report.orphan_temp_files
                        );
                    }
                }
                out
            };
            write_text_output(None, &text)
        }
        CacheCommand::Clear => {
            let Some(dir) = resolved else {
                return Err(cache_unavailable_error());
            };
            let cleaned = DiskArtifactCache::new(&dir).clear()?;
            let text = if args.json {
                format!("{}\n", serde_json::to_string_pretty(&cleaned)?)
            } else {
                format!(
                    "Cleared cache `{}`: removed {} entries ({} files, {} bytes freed)\n",
                    dir.display(),
                    cleaned.removed_entries,
                    cleaned.removed_files,
                    cleaned.freed_bytes
                )
            };
            write_text_output(None, &text)
        }
        CacheCommand::Prune {
            max_age,
            max_bytes,
            verify,
        } => {
            let Some(dir) = resolved else {
                return Err(cache_unavailable_error());
            };
            let parsed_age = max_age.as_deref().map(parse_duration_arg).transpose()?;
            let parsed_bytes = max_bytes.as_deref().map(parse_byte_size_arg).transpose()?;
            let cleaned =
                DiskArtifactCache::new(&dir).prune_with_verify(parsed_age, parsed_bytes, verify)?;
            let text = if args.json {
                format!("{}\n", serde_json::to_string_pretty(&cleaned)?)
            } else {
                format!(
                    "Pruned cache `{}`: removed {} entries ({} files, {} bytes freed)\n",
                    dir.display(),
                    cleaned.removed_entries,
                    cleaned.removed_files,
                    cleaned.freed_bytes
                )
            };
            write_text_output(None, &text)
        }
    }
}

fn effective_resource_policy(
    policy: ResourceEmitPolicy,
    has_save_weights: bool,
) -> ResourceEmitPolicy {
    if has_save_weights && policy == ResourceEmitPolicy::Auto {
        ResourceEmitPolicy::Never
    } else {
        policy
    }
}

enum ResourceWarningMode<'a> {
    SaveWeights,
    InlineOnly,
    Reproducer(Option<&'a Path>),
}

fn format_omitted_resources_warning_with_mode(
    cmd_label: &str,
    report: &ResourcePrintReport,
    saved_weights: bool,
    mode: ResourceWarningMode<'_>,
    is_bytecode: bool,
) -> Option<String> {
    if saved_weights || report.omitted.is_empty() {
        return None;
    }
    let count = report.omitted.len();
    let total_bytes = report.omitted_bytes();
    let preview: Vec<String> = report
        .omitted
        .iter()
        .take(3)
        .map(|entry| format!("{} ({})", entry.key, entry.reason))
        .collect();
    let suffix = if count > 3 {
        format!(", +{} more", count - 3)
    } else {
        String::new()
    };
    let output_format = if is_bytecode {
        "MLIR bytecode"
    } else {
        "printed MLIR"
    };
    let has_inlineable = report.omitted.iter().any(|entry| {
        matches!(
            entry.reason,
            OmittedResourceReason::ExceedsByteCap | OmittedResourceReason::PolicyNever
        )
    });
    let has_external_or_quantized = report.omitted.iter().any(|entry| {
        matches!(
            entry.reason,
            OmittedResourceReason::ExternalFile | OmittedResourceReason::QuantizedBlocks
        )
    });
    let remediation = match (has_inlineable, has_external_or_quantized, mode) {
        (true, false, ResourceWarningMode::SaveWeights) => {
            "Pass `--save-weights <path>` to export weights to `.safetensors`, or \
             `--emit-resources=always` / `--max-inline-resource-bytes <bytes>` to inline them."
                .to_string()
        }
        (true, false, ResourceWarningMode::InlineOnly) => {
            "Pass `--emit-resources=always` or increase `--max-inline-resource-bytes <bytes>` \
             to inline eligible weights."
                .to_string()
        }
        (false, true, ResourceWarningMode::SaveWeights) => {
            "External-file and quantized-block weights stay out-of-line; keep the source weight \
             file alongside the output or pass `--save-weights <path>` to export a companion \
             `.safetensors` file."
                .to_string()
        }
        (false, true, ResourceWarningMode::InlineOnly) => {
            "External-file and quantized-block weights stay out-of-line; keep the source weight \
             file alongside the output."
                .to_string()
        }
        (true, true, ResourceWarningMode::SaveWeights) => {
            "Pass `--save-weights <path>` to export weights to `.safetensors` (or keep the \
             source weight file for external/quantized tensors), or pass `--emit-resources=always` \
             / `--max-inline-resource-bytes <bytes>` to inline eligible in-memory weights."
                .to_string()
        }
        (true, true, ResourceWarningMode::InlineOnly) => {
            "Keep the source weight file for external/quantized tensors, and pass \
             `--emit-resources=always` or increase `--max-inline-resource-bytes <bytes>` to \
             inline eligible in-memory weights."
                .to_string()
        }
        (true, false, ResourceWarningMode::Reproducer(weights_path)) => {
            let weights_flag = weights_path
                .map(|p| format!("-w \"{}\"", p.display()))
                .unwrap_or_else(|| "-w <weights.safetensors>".to_string());
            format!(
                "Replay with `{weights_flag}`, or pass `--emit-resources=always` / increase \
                 `--max-inline-resource-bytes <bytes>` to inline eligible weights."
            )
        }
        (false, true, ResourceWarningMode::Reproducer(weights_path)) => {
            let weights_flag = weights_path
                .map(|p| format!("-w \"{}\"", p.display()))
                .unwrap_or_else(|| "-w <weights.safetensors>".to_string());
            format!(
                "External-file and quantized-block weights stay out-of-line; keep the source \
                 weight file and replay with `{weights_flag}`."
            )
        }
        (true, true, ResourceWarningMode::Reproducer(weights_path)) => {
            let weights_flag = weights_path
                .map(|p| format!("-w \"{}\"", p.display()))
                .unwrap_or_else(|| "-w <weights.safetensors>".to_string());
            format!(
                "Replay with `{weights_flag}` (keeping source files for external/quantized \
                 tensors), or pass `--emit-resources=always` / increase \
                 `--max-inline-resource-bytes <bytes>` to inline eligible in-memory weights."
            )
        }
        (false, false, _) => {
            "Symbolic weight tensors have no concrete payload to serialize inline.".to_string()
        }
    };
    Some(format!(
        "[castforge:{cmd_label}] warning: omitted {count} referenced weight resource(s) \
         ({total_bytes} bytes) from {output_format} [{}{suffix}]. {remediation}",
        preview.join(", ")
    ))
}

fn warn_omitted_resources(
    cmd_label: &str,
    report: &ResourcePrintReport,
    saved_weights: bool,
    mode: ResourceWarningMode<'_>,
    is_bytecode: bool,
) {
    if let Some(msg) = format_omitted_resources_warning_with_mode(
        cmd_label,
        report,
        saved_weights,
        mode,
        is_bytecode,
    ) {
        status_eprintln!("{msg}");
    }
}

const MAX_REPORTED_GGUF_FALLBACKS: usize = 10;

fn format_gguf_export_summary(report: &GgufExportReport) -> Option<String> {
    if !report.has_fallbacks_or_skipped() && report.imatrix_entries == 0 {
        return None;
    }

    let mut sections = Vec::new();
    if !report.fallbacks.is_empty() {
        let count = report.fallbacks.len();
        let preview: Vec<String> = report
            .fallbacks
            .iter()
            .take(MAX_REPORTED_GGUF_FALLBACKS)
            .map(|fb| format!("{} -> {:?} ({})", fb.name, fb.actual_type, fb.reason))
            .collect();
        let suffix = if count > MAX_REPORTED_GGUF_FALLBACKS {
            format!(", +{} more", count - MAX_REPORTED_GGUF_FALLBACKS)
        } else {
            String::new()
        };
        sections.push(format!(
            "{count} fell back: [{}{suffix}]",
            preview.join(", ")
        ));
    }

    let left_unquantized: Vec<String> = report
        .output_tensors
        .iter()
        .filter_map(|entry| match entry {
            GgufOutputTensorDisposition::LeftUnquantized { name, actual_type } => {
                Some(format!("{name} ({actual_type:?})"))
            }
            _ => None,
        })
        .collect();
    if !left_unquantized.is_empty() {
        sections.push(format!(
            "left unquantized: [{}]",
            left_unquantized.join(", ")
        ));
    }

    if report.imatrix_entries > 0 {
        let total_k = report.imatrix_matched_tensors + report.imatrix_fallback_tensors;
        if report.imatrix_fallback_tensors > 0 {
            let count = report.imatrix_fallbacks.len();
            let preview: Vec<String> = report
                .imatrix_fallbacks
                .iter()
                .take(MAX_REPORTED_GGUF_FALLBACKS)
                .map(|fb| format!("{} ({})", fb.name, fb.reason))
                .collect();
            let suffix = if count > MAX_REPORTED_GGUF_FALLBACKS {
                format!(", +{} more", count - MAX_REPORTED_GGUF_FALLBACKS)
            } else {
                String::new()
            };
            sections.push(format!(
                "imatrix matched {}/{total_k} K-quant tensor(s), {} unweighted fallback(s): \
                 [{}{suffix}]",
                report.imatrix_matched_tensors,
                report.imatrix_fallback_tensors,
                preview.join(", ")
            ));
        } else if total_k > 0 {
            sections.push(format!(
                "imatrix matched {}/{total_k} K-quant tensor(s) ({} loaded)",
                report.imatrix_matched_tensors, report.imatrix_entries
            ));
        }
    }

    if sections.is_empty() {
        return None;
    }

    Some(format!(
        "[castforge:export] note: quantized {}/{} GGUF tensor(s); {}",
        report.quantized_tensors,
        report.total_tensors,
        sections.join("; ")
    ))
}

fn format_gguf_export_warnings(report: &GgufExportReport) -> Vec<String> {
    let mut warnings = Vec::new();
    for pattern in &report.unmatched_tensor_type_overrides {
        warnings.push(format!(
            "[castforge:warn] export-gguf: `--gguf-tensor-type` pattern `{pattern}` \
             matched zero tensors in model"
        ));
    }
    if report.imatrix_entries > 0
        && report.imatrix_matched_tensors + report.imatrix_fallback_tensors == 0
    {
        warnings.push(format!(
            "[castforge:warn] export-gguf: importance matrix loaded ({} entries) \
             but zero K-quant (`Q4_K`, `Q5_K`, `Q6_K`) tensors were encoded; \
             importance weighting had no effect",
            report.imatrix_entries
        ));
    }
    warnings
}

pub(crate) fn warn_gguf_export_fallbacks(report: &GgufExportReport) {
    if let Some(msg) = format_gguf_export_summary(report) {
        status_eprintln!("{msg}");
    }
    for warn in format_gguf_export_warnings(report) {
        status_eprintln!("{warn}");
    }
}

fn format_payload_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} bytes")
    } else {
        format!("{} ({bytes} bytes)", format_byte_size(bytes))
    }
}

fn format_shard_range(shard_files: &[PathBuf]) -> Option<String> {
    let first = shard_files.first()?;
    let first_name = first
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| first.display().to_string());
    if shard_files.len() == 1 {
        return Some(first_name);
    }
    let last = shard_files.last()?;
    let last_name = last
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_string)
        .unwrap_or_else(|| last.display().to_string());
    Some(format!("{first_name}..{last_name}"))
}

fn format_safetensors_save_summary(
    prefix: &str,
    requested_path: &Path,
    report: &SafetensorsSaveReport,
) -> Vec<String> {
    let mut lines = Vec::new();
    let size_str = format_payload_size(report.total_size);
    if let Some(index_path) = &report.index_file {
        let redirected = index_path != requested_path;
        let shard_count = report.shard_files.len();
        if redirected {
            let pattern = format_shard_range(&report.shard_files)
                .map(|r| format!("; shards: {r}"))
                .unwrap_or_default();
            lines.push(format!(
                "{prefix} Wrote {shard_count} shard(s) ({} tensor(s), {size_str}) to {} \
                 (redirected from {}{pattern})",
                report.tensor_count,
                index_path.display(),
                requested_path.display(),
            ));
        } else {
            lines.push(format!(
                "{prefix} Wrote {shard_count} shard(s) ({} tensor(s), {size_str}) to {}",
                report.tensor_count,
                index_path.display(),
            ));
        }
    } else {
        let target = report
            .shard_files
            .first()
            .map(PathBuf::as_path)
            .unwrap_or(requested_path);
        lines.push(format!(
            "{prefix} Wrote single SafeTensors file {} ({} tensor(s), {size_str})",
            target.display(),
            report.tensor_count,
        ));
    }

    if !report.removed_stale_files.is_empty() {
        let removed_list: Vec<String> = report
            .removed_stale_files
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        lines.push(format!(
            "{prefix} Removed {} stale sibling file(s): {}",
            removed_list.len(),
            removed_list.join(", "),
        ));
    }
    lines
}

fn format_stale_removal_warnings(report: &SafetensorsSaveReport) -> Vec<String> {
    report
        .stale_removal_errors
        .iter()
        .map(|(path, err)| {
            format!(
                "[castforge:warn] Failed to remove stale SafeTensors file {}: {err}",
                path.display()
            )
        })
        .collect()
}

fn report_safetensors_save(
    prefix: &str,
    requested_path: &Path,
    report: &SafetensorsSaveReport,
    log_summary: bool,
) {
    if log_summary {
        for line in format_safetensors_save_summary(prefix, requested_path, report) {
            status_eprintln!("{line}");
        }
    }
    for warn in format_stale_removal_warnings(report) {
        status_eprintln!("{warn}");
    }
}

fn save_weights_to_path(store: &TensorStore, sw_path: &Path, log_summary: bool) -> Result<()> {
    if TensorStore::is_safetensors_index_path(sw_path) {
        let opts = SafetensorsShardOptions {
            max_shard_size: DEFAULT_SAFETENSORS_MAX_SHARD_SIZE,
        };
        let report = store
            .save_safetensors_sharded(sw_path, opts)
            .with_context(|| format!("Failed to save sharded weights {}", sw_path.display()))?;
        report_safetensors_save("[castforge:weights]", sw_path, &report, log_summary);
    } else {
        store
            .save_safetensors_file(sw_path)
            .with_context(|| format!("Failed to save weights {}", sw_path.display()))?;
        if log_summary {
            status_eprintln!(
                "[castforge:weights] Saved {} tensors to {}",
                store.len(),
                sw_path.display()
            );
        }
    }
    Ok(())
}

struct RunExecConfig<'a> {
    passes: Option<&'a str>,
    weights: Option<&'a PathBuf>,
    func: Option<&'a str>,
    target: Option<CodegenTarget>,
    wgpu_device: crate::codegen::WgpuDeviceOptions,
    raw_inputs: Option<&'a str>,
    input_files: &'a [PathBuf],
    bisect: bool,
    bisect_cmd: Option<&'a str>,
    atol_val: f32,
    rtol_val: f32,
    json: bool,
    enable_profile: bool,
    trace_out: Option<&'a PathBuf>,
}

enum RunChunkOutput {
    Text(String),
    Json(serde_json::Value),
}

fn run_module_pass_pipeline(
    module: &mut Module,
    spec: &str,
    cfg: &RunExecConfig<'_>,
    baseline: NumericBaseline<'_>,
) -> Result<()> {
    let registry = PassRegistry::with_builtin_passes();
    let mut pm = crate::cli::output::build_cli_pass_manager(&registry, spec)?;
    if cfg.bisect {
        run_pipeline_with_bisect_func(
            &registry,
            &mut pm,
            module,
            cfg.func,
            Some(baseline),
            cfg.atol_val,
            cfg.rtol_val,
            false,
            cfg.bisect_cmd,
            true,
        )?;
    } else {
        pm.run(module)?;
    }
    Ok(())
}

fn execute_run_module(
    module: &mut Module,
    cfg: &RunExecConfig<'_>,
) -> Result<(RunChunkOutput, Option<String>)> {
    load_optional_weights(module, cfg.weights, false)?;
    let fn_id = resolve_target_func(module, cfg.func)?;
    let inputs = resolve_eval_inputs(module, Some(fn_id), cfg.raw_inputs, cfg.input_files)?;
    if cfg.target == Some(CodegenTarget::Wgsl) {
        let baseline = evaluate_function(module, fn_id, &inputs)?;
        if let Some(spec) = cfg.passes {
            run_module_pass_pipeline(module, spec, cfg, (&inputs, &baseline))?;
        }
        let target_fn_id = resolve_target_func(module, cfg.func)?;
        let fn_name = module.ops[target_fn_id]
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str());
        let (wgsl_res, op_records) = if cfg.enable_profile {
            let (res, records) = crate::codegen::execute_wgsl_module_profiled_with_device(
                module,
                &TargetConfig::default(),
                fn_name,
                &inputs,
                &cfg.wgpu_device,
            )?;
            (res, Some(records))
        } else {
            let res = crate::codegen::execute_wgsl_module_with_device(
                module,
                &TargetConfig::default(),
                fn_name,
                &inputs,
                &cfg.wgpu_device,
            )?;
            (res, None)
        };
        let mut trace_written = false;
        if let Some(trace_path) = cfg.trace_out {
            if let Some(records) = op_records.as_deref() {
                let spans = trace_spans_from_records(records, "wgsl");
                write_chrome_trace(trace_path, &spans, "wgsl")?;
                trace_written = true;
            } else {
                anyhow::bail!(
                    "--trace-out was requested, but target `wgsl` produced no operator profile \
                     records"
                );
            }
        }
        let wgsl_outputs = wgsl_res.all_outputs;
        let device = wgsl_res.device;
        let rep =
            compare_output_tensors_with_tol(&baseline, &wgsl_outputs, cfg.atol_val, cfg.rtol_val)?;
        let chunk_out = if cfg.json {
            let mut payload = serde_json::json!({
                "target": "wgsl",
                "device_uri": device.uri,
                "adapter_name": device.name,
                "device_backend": device.backend,
                "device_type": device.device_type,
                "is_cpu_adapter": device.is_cpu,
                "passed": rep.passed,
                "max_abs_diff": rep.max_abs_diff,
                "max_rel_diff": rep.max_rel_diff,
                "tolerance": rep.tolerance,
                "atol": rep.atol,
                "rtol": rep.rtol,
                "outputs": wgsl_outputs,
            });
            if let (Some(records), Some(obj)) = (op_records.as_ref(), payload.as_object_mut()) {
                obj.insert("op_profiles".to_string(), serde_json::to_value(records)?);
            }
            RunChunkOutput::Json(payload)
        } else {
            let cpu_note = if device.is_cpu {
                " [software CPU fallback]"
            } else {
                ""
            };
            let mut s = format!(
                "Target: wgsl\n\
                 Device: {} ({}, {}){cpu_note}\n\
                 Numerical verification: {} (max_abs_diff = {:.6e}, \
                 max_rel_diff = {:.6e}, atol = {:.2e}, rtol = {:.2e})\n\
                 Outputs: {wgsl_outputs:?}\n",
                device.uri,
                device.name,
                device.backend,
                if rep.passed { "PASSED" } else { "FAILED" },
                rep.max_abs_diff,
                rep.max_rel_diff,
                rep.atol,
                rep.rtol
            );
            if let Some(records) = op_records.as_deref() {
                s.push('\n');
                s.push_str(&format_op_profile_table(records, None));
            }
            if trace_written && let Some(trace_path) = cfg.trace_out {
                use std::fmt::Write as _;
                let _ = writeln!(s, "Chrome Trace written to: {}", trace_path.display());
            }
            RunChunkOutput::Text(s)
        };
        let failure = if rep.passed {
            None
        } else {
            Some(rep.format_failure())
        };
        return Ok((chunk_out, failure));
    }
    if let Some(spec) = cfg.passes {
        let baseline = evaluate_function(module, fn_id, &inputs)?;
        run_module_pass_pipeline(module, spec, cfg, (&inputs, &baseline))?;
        let opt_fn_id = resolve_target_func(module, cfg.func)?;
        let mut profiler = cfg
            .enable_profile
            .then(|| OpProfiler::with_span_collection(cfg.trace_out.is_some()));
        let optimized_out = if let Some(prof) = profiler.as_mut() {
            evaluate_function_profiled(module, opt_fn_id, &inputs, prof)?
        } else {
            evaluate_function(module, opt_fn_id, &inputs)?
        };
        let op_records = profiler.as_ref().map(OpProfiler::build_records);
        if let (Some(trace_path), Some(prof)) = (cfg.trace_out, profiler.as_ref()) {
            write_chrome_trace(trace_path, &prof.trace_spans(), "eval")?;
        }
        let rep =
            compare_output_tensors_with_tol(&baseline, &optimized_out, cfg.atol_val, cfg.rtol_val)?;
        let chunk_out = if cfg.json {
            let mut payload = serde_json::json!({
                "passed": rep.passed,
                "max_abs_diff": rep.max_abs_diff,
                "max_rel_diff": rep.max_rel_diff,
                "tolerance": rep.tolerance,
                "atol": rep.atol,
                "rtol": rep.rtol,
                "outputs": optimized_out,
            });
            if let (Some(records), Some(obj)) = (op_records.as_ref(), payload.as_object_mut()) {
                obj.insert("op_profiles".to_string(), serde_json::to_value(records)?);
            }
            RunChunkOutput::Json(payload)
        } else {
            let mut s = format!(
                "Numerical verification: {} (max_abs_diff = {:.6e}, \
                 max_rel_diff = {:.6e}, atol = {:.2e}, rtol = {:.2e})\n\
                 Outputs: {optimized_out:?}\n",
                if rep.passed { "PASSED" } else { "FAILED" },
                rep.max_abs_diff,
                rep.max_rel_diff,
                rep.atol,
                rep.rtol
            );
            if let Some(records) = op_records.as_deref() {
                s.push('\n');
                s.push_str(&format_op_profile_table(records, None));
            }
            if let Some(trace_path) = cfg.trace_out {
                use std::fmt::Write as _;
                let _ = writeln!(s, "Chrome Trace written to: {}", trace_path.display());
            }
            RunChunkOutput::Text(s)
        };
        let failure = if rep.passed {
            None
        } else {
            Some(rep.format_failure())
        };
        Ok((chunk_out, failure))
    } else {
        let mut profiler = cfg
            .enable_profile
            .then(|| OpProfiler::with_span_collection(cfg.trace_out.is_some()));
        let baseline = if let Some(prof) = profiler.as_mut() {
            evaluate_function_profiled(module, fn_id, &inputs, prof)?
        } else {
            evaluate_function(module, fn_id, &inputs)?
        };
        let op_records = profiler.as_ref().map(OpProfiler::build_records);
        if let (Some(trace_path), Some(prof)) = (cfg.trace_out, profiler.as_ref()) {
            write_chrome_trace(trace_path, &prof.trace_spans(), "eval")?;
        }
        let chunk_out = if cfg.json {
            let mut payload = serde_json::json!({ "outputs": baseline });
            if let (Some(records), Some(obj)) = (op_records.as_ref(), payload.as_object_mut()) {
                obj.insert("op_profiles".to_string(), serde_json::to_value(records)?);
            }
            RunChunkOutput::Json(payload)
        } else {
            let mut s = format!("Outputs: {baseline:?}\n");
            if let Some(records) = op_records.as_deref() {
                s.push('\n');
                s.push_str(&format_op_profile_table(records, None));
            }
            if let Some(trace_path) = cfg.trace_out {
                use std::fmt::Write as _;
                let _ = writeln!(s, "Chrome Trace written to: {}", trace_path.display());
            }
            RunChunkOutput::Text(s)
        };
        Ok((chunk_out, None))
    }
}

fn verify_all_stablehlo_shapes(module: &Module) -> Result<()> {
    let errors = verify_module_stablehlo_shapes(module);
    if !errors.is_empty() {
        anyhow::bail!("{}", format_shape_verify_errors(&errors));
    }
    Ok(())
}

fn output_path_is_mlirbc(output: Option<&PathBuf>) -> bool {
    output.is_some_and(|p| {
        p.to_string_lossy()
            .to_ascii_lowercase()
            .ends_with(".mlirbc")
    })
}

fn collect_parse_chunk_diagnostics(
    chunk: InputChunk<'_>,
    file_label: &str,
    verify_shapes: bool,
) -> Vec<ObservedDiagnostic> {
    let mut observed = Vec::new();
    match parse_mlir_with_source_locations(chunk.text, file_label, chunk.line_offset) {
        Err(parse_err) => observed.push(diagnostic_from_parse_error(&parse_err)),
        Ok(module) => match module.verify() {
            Err(verify_err) => observed.extend(diagnostics_from_verify_error(&verify_err)),
            Ok(()) => {
                if verify_shapes {
                    let shape_errs = verify_module_stablehlo_shapes(&module);
                    observed.extend(diagnostics_from_shape_errors(&shape_errs));
                }
            }
        },
    }
    observed
}

fn collect_opt_chunk_diagnostics(
    chunk: InputChunk<'_>,
    file_label: &str,
    pm: &mut PassManager,
    weights: Option<&PathBuf>,
    verify_shapes: bool,
    show_stats: bool,
) -> Vec<ObservedDiagnostic> {
    let mut observed = Vec::new();
    let mut module =
        match parse_mlir_with_source_locations(chunk.text, file_label, chunk.line_offset) {
            Ok(module) => module,
            Err(parse_err) => {
                observed.push(diagnostic_from_parse_error(&parse_err));
                return observed;
            }
        };
    if let Err(err) = load_optional_weights(&mut module, weights, show_stats) {
        observed.extend(diagnostics_from_anyhow_error(&err));
        return observed;
    }
    if let Err(err) = pm.run(&mut module) {
        observed.extend(diagnostics_from_anyhow_error(&err));
        return observed;
    }
    if verify_shapes {
        match module.verify() {
            Err(verify_err) => observed.extend(diagnostics_from_verify_error(&verify_err)),
            Ok(()) => {
                let shape_errs = verify_module_stablehlo_shapes(&module);
                observed.extend(diagnostics_from_shape_errors(&shape_errs));
            }
        }
    }
    observed
}

fn validate_emit_bytecode_flags(
    emit_bytecode: bool,
    inferred_from_output: bool,
    generic: bool,
    split_input_file: bool,
) -> Result<()> {
    if emit_bytecode && generic {
        if inferred_from_output {
            anyhow::bail!("`.mlirbc` binary bytecode output cannot be combined with --generic");
        }
        anyhow::bail!("--emit-bytecode cannot be combined with --generic");
    }
    if emit_bytecode && split_input_file {
        if inferred_from_output {
            anyhow::bail!(
                "`.mlirbc` binary bytecode output is not supported with --split-input-file"
            );
        }
        anyhow::bail!("--emit-bytecode is not supported with --split-input-file");
    }
    Ok(())
}

#[expect(clippy::too_many_arguments)]
fn emit_module_output(
    cmd_name: &str,
    module: &Module,
    output: Option<&PathBuf>,
    print_opts: PrintOptions,
    emit_bytecode: bool,
    bytecode_version: Option<u64>,
    saved_weights: bool,
    suggest_save_weights: bool,
) -> Result<()> {
    let emit_bytecode = emit_bytecode || output_path_is_mlirbc(output);
    if emit_bytecode {
        let bc_opts = BytecodeWriteOptions {
            version: bytecode_version.unwrap_or(DEFAULT_BYTECODE_VERSION),
            emit_resources: print_opts.emit_resources,
            max_inline_resource_bytes: print_opts.max_inline_resource_bytes,
            ..BytecodeWriteOptions::default()
        };
        let (bytes, report) = write_mlir_bytecode_with_report(module, bc_opts)?;
        let warning_mode = if suggest_save_weights {
            ResourceWarningMode::SaveWeights
        } else {
            ResourceWarningMode::InlineOnly
        };
        warn_omitted_resources(cmd_name, &report, saved_weights, warning_mode, true);
        write_bytecode_output(output, &bytes)
    } else {
        let (formatted, report) = print_mlir_with_report(module, print_opts);
        let warning_mode = if suggest_save_weights {
            ResourceWarningMode::SaveWeights
        } else {
            ResourceWarningMode::InlineOnly
        };
        warn_omitted_resources(cmd_name, &report, saved_weights, warning_mode, false);
        write_text_output(output, &formatted)
    }
}

fn write_bytecode_output(output: Option<&PathBuf>, bytes: &[u8]) -> Result<()> {
    if output.is_none() && std::io::stdout().is_terminal() {
        anyhow::bail!(
            "Refusing to write binary MLIR bytecode ({} bytes) to an interactive terminal; \
             pass `-o <FILE>` or pipe stdout",
            bytes.len()
        );
    }
    write_binary_output(output, bytes)
}

fn write_binary_output(output: Option<&PathBuf>, bytes: &[u8]) -> Result<()> {
    if let Some(out_path) = output {
        atomic_write_bytes(out_path, bytes)?;
    } else {
        let mut stdout = std::io::stdout();
        if stdout.is_terminal() {
            println!(
                "({} bytes — use -o <FILE> to save binary output)",
                bytes.len()
            );
        } else {
            if let Err(err) = stdout.write_all(bytes) {
                if err.kind() != std::io::ErrorKind::BrokenPipe {
                    return Err(err).context("Failed to write binary output to stdout");
                }
                return Ok(());
            }
            if let Err(err) = stdout.flush()
                && err.kind() != std::io::ErrorKind::BrokenPipe
            {
                return Err(err).context("Failed to flush binary output");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        Cli, LoadedInputTensor, atomic_write_bytes, resolve_tolerances, validate_eval_inputs,
    };
    use crate::cli::open_exclusive_temp;
    use crate::ir::parse_mlir;
    use clap::{CommandFactory, Parser};
    use std::fs;
    use std::path::PathBuf;

    fn format_omitted_resources_warning(
        cmd_label: &str,
        report: &crate::ir::ResourcePrintReport,
        saved_weights: bool,
        supports_save_weights: bool,
        is_bytecode: bool,
    ) -> Option<String> {
        let mode = if supports_save_weights {
            super::ResourceWarningMode::SaveWeights
        } else {
            super::ResourceWarningMode::InlineOnly
        };
        super::format_omitted_resources_warning_with_mode(
            cmd_label,
            report,
            saved_weights,
            mode,
            is_bytecode,
        )
    }

    #[test]
    fn test_cli_clap_command_debug_assert() {
        Cli::command().debug_assert();
    }

    #[test]
    fn test_cli_declarative_flag_constraints() {
        // Run requires -p/--passes for --bisect, --tolerance, --atol, --rtol; --bisect for
        // --bisect-cmd.
        for args in [
            vec!["castforge", "run", "m.mlir", "--bisect"],
            vec!["castforge", "run", "m.mlir", "--bisect-cmd", "true"],
            vec!["castforge", "run", "m.mlir", "--tolerance", "1e-3"],
            vec!["castforge", "run", "m.mlir", "--atol", "1e-3"],
            vec!["castforge", "run", "m.mlir", "--rtol", "1e-3"],
            vec![
                "castforge",
                "run",
                "m.mlir",
                "-p",
                "dce",
                "--bisect-cmd",
                "true",
            ],
        ] {
            assert!(
                Cli::try_parse_from(&args).is_err(),
                "expected clap parse error for {args:?}"
            );
        }

        // Valid Run combinations.
        assert!(Cli::try_parse_from(["castforge", "run", "m.mlir"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "castforge",
                "run",
                "m.mlir",
                "-p",
                "dce",
                "--bisect",
                "--bisect-cmd",
                "true",
                "--tolerance",
                "1e-3",
                "--atol",
                "1e-4",
                "--rtol",
                "1e-2",
            ])
            .is_ok()
        );

        // Opt requires --verify-numerics or --bisect for inputs/tolerances, --bisect for
        // --bisect-cmd, and forbids --inputs with --input-file.
        for args in [
            vec!["castforge", "opt", "m.mlir", "--inputs", "1,2"],
            vec!["castforge", "opt", "m.mlir", "--input-file", "a.npy"],
            vec!["castforge", "opt", "m.mlir", "--tolerance", "1e-3"],
            vec!["castforge", "opt", "m.mlir", "--atol", "1e-3"],
            vec!["castforge", "opt", "m.mlir", "--rtol", "1e-3"],
            vec!["castforge", "opt", "m.mlir", "--bisect-cmd", "true"],
            vec![
                "castforge",
                "opt",
                "m.mlir",
                "--verify-numerics",
                "--bisect-cmd",
                "true",
            ],
            vec![
                "castforge",
                "opt",
                "m.mlir",
                "--verify-numerics",
                "--inputs",
                "1,2",
                "--input-file",
                "a.npy",
            ],
        ] {
            assert!(
                Cli::try_parse_from(&args).is_err(),
                "expected clap parse error for {args:?}"
            );
        }

        // Valid Opt combinations (including both --verify-numerics and --bisect together).
        assert!(Cli::try_parse_from(["castforge", "opt", "m.mlir"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "castforge",
                "opt",
                "m.mlir",
                "--verify-numerics",
                "--bisect",
                "--bisect-cmd",
                "true",
                "--inputs",
                "1,2",
                "--tolerance",
                "1e-3",
            ])
            .is_ok()
        );

        // Diff rejects second positional file combined with -p/--passes.
        assert!(
            Cli::try_parse_from(["castforge", "diff", "a.mlir", "b.mlir", "-p", "dce"]).is_err()
        );
        assert!(Cli::try_parse_from(["castforge", "diff", "a.mlir", "b.mlir"]).is_ok());
        assert!(Cli::try_parse_from(["castforge", "diff", "a.mlir", "-p", "dce"]).is_ok());
    }

    #[test]
    fn test_resolve_tolerances_defaults_and_overrides() {
        let (atol, rtol) = resolve_tolerances(None, None, None).expect("default tolerances");
        assert!((atol - 1e-4).abs() < 1e-9);
        assert_eq!(rtol, 0.0);

        let (atol, rtol) = resolve_tolerances(Some(1e-2), None, Some(1e-3)).expect("custom tol");
        assert!((atol - 1e-2).abs() < 1e-9);
        assert!((rtol - 1e-3).abs() < 1e-9);

        assert!(resolve_tolerances(Some(-1.0), None, None).is_err());
    }

    #[test]
    fn test_validate_eval_inputs_static_and_dynamic_shapes() {
        let static_mlir = r#"module @m {
  func.func @main(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
    func.return %x : tensor<2x3xf32>
  }
}"#;
        let static_mod = parse_mlir(static_mlir).expect("parse static mlir");

        // Matching shape passes.
        validate_eval_inputs(
            &static_mod,
            None,
            &[LoadedInputTensor {
                shape: Some(vec![2, 3]),
                values: vec![0.0; 6],
            }],
        )
        .expect("matching 2x3 shape should pass");

        // Inline (no shape) with matching element count passes.
        validate_eval_inputs(
            &static_mod,
            None,
            &[LoadedInputTensor {
                shape: None,
                values: vec![0.0; 6],
            }],
        )
        .expect("inline 6 elements should pass");

        // Transposed 3x2 fails with expected and actual shapes.
        let err = validate_eval_inputs(
            &static_mod,
            None,
            &[LoadedInputTensor {
                shape: Some(vec![3, 2]),
                values: vec![0.0; 6],
            }],
        )
        .expect_err("transposed 3x2 should fail");
        let msg = err.to_string();
        assert!(msg.contains("2x3") && msg.contains("3x2"), "got: {msg}");

        // Rank mismatch (1D [6] vs 2D 2x3) fails with both shapes.
        let rank_err = validate_eval_inputs(
            &static_mod,
            None,
            &[LoadedInputTensor {
                shape: Some(vec![6]),
                values: vec![0.0; 6],
            }],
        )
        .expect_err("rank mismatch should fail");
        let rank_msg = rank_err.to_string();
        assert!(
            rank_msg.contains("2x3") && rank_msg.contains("rank 2") && rank_msg.contains("rank 1"),
            "got: {rank_msg}"
        );

        // Dynamic dimension tensor<?x3xf32>.
        let dyn_mlir = r#"module @dyn {
  func.func @main(%x: tensor<?x3xf32>) -> tensor<?x3xf32> {
    func.return %x : tensor<?x3xf32>
  }
}"#;
        let dyn_mod = parse_mlir(dyn_mlir).expect("parse dynamic mlir");

        // Valid dynamic batch size 4 with matching static dim 3 passes.
        validate_eval_inputs(
            &dyn_mod,
            None,
            &[LoadedInputTensor {
                shape: Some(vec![4, 3]),
                values: vec![0.0; 12],
            }],
        )
        .expect("4x3 should match ?x3");

        // Mismatched static dim 4 != 3 fails.
        let dyn_err = validate_eval_inputs(
            &dyn_mod,
            None,
            &[LoadedInputTensor {
                shape: Some(vec![4, 4]),
                values: vec![0.0; 16],
            }],
        )
        .expect_err("4x4 should not match ?x3");
        let dyn_msg = dyn_err.to_string();
        assert!(
            dyn_msg.contains("?x3") && dyn_msg.contains("4x4"),
            "got: {dyn_msg}"
        );

        // Element count inconsistent with shape fails.
        let len_err = validate_eval_inputs(
            &dyn_mod,
            None,
            &[LoadedInputTensor {
                shape: Some(vec![4, 3]),
                values: vec![0.0; 10],
            }],
        )
        .expect_err("10 values for 4x3 should fail");
        assert!(len_err.to_string().contains("length mismatch"));
    }

    fn make_test_dir(tag: &str) -> PathBuf {
        let mut rand_bytes = [0u8; 8];
        getrandom::fill(&mut rand_bytes).expect("generate test dir entropy");
        let suffix = u64::from_ne_bytes(rand_bytes);
        let dir = std::env::temp_dir().join(format!(
            "castforge_atomic_write_{tag}_{}_{suffix:016x}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create test directory");
        dir
    }

    #[test]
    fn test_atomic_write_bytes_replaces_existing_file_cleanly() {
        let dir = make_test_dir("replace");
        let out_path = dir.join("model.mlir");

        atomic_write_bytes(&out_path, b"first payload").expect("first atomic write");
        assert_eq!(fs::read(&out_path).expect("read first"), b"first payload");

        atomic_write_bytes(&out_path, b"second payload").expect("second atomic write");
        assert_eq!(fs::read(&out_path).expect("read second"), b"second payload");

        let entries: Vec<_> = fs::read_dir(&dir)
            .expect("read test dir")
            .map(|e| e.expect("dir entry").file_name())
            .collect();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0], "model.mlir");

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_atomic_write_bytes_ignores_predictable_temp_symlink() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let dir = make_test_dir("symlink");
        let canary = dir.join("canary.txt");
        let out_path = dir.join("marker_out.mlir");
        fs::write(&canary, b"CANARY_UNTOUCHED").expect("write canary");

        let pid = std::process::id();
        let mut links = Vec::new();
        for seq in 0..3 {
            let link = dir.join(format!(".marker_out.mlir.castforge_tmp.{pid}.{seq}"));
            symlink(&canary, &link).expect("create predictable symlink");
            links.push(link);
        }

        atomic_write_bytes(&out_path, b"compiled output").expect("atomic write should succeed");

        let meta = fs::symlink_metadata(&out_path).expect("stat output file");
        assert!(meta.file_type().is_file());
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        assert_eq!(
            fs::read(&out_path).expect("read output"),
            b"compiled output"
        );
        assert_eq!(fs::read(&canary).expect("read canary"), b"CANARY_UNTOUCHED");
        for link in &links {
            assert!(
                fs::symlink_metadata(link)
                    .expect("stat pre-existing symlink")
                    .file_type()
                    .is_symlink()
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn test_open_exclusive_temp_rejects_live_and_dangling_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = make_test_dir("excl_symlink");
        let canary = dir.join("canary.txt");
        fs::write(&canary, b"ORIGINAL").expect("write canary");

        let live_link = dir.join("live_link");
        symlink(&canary, &live_link).expect("create live symlink");
        let err = open_exclusive_temp(&live_link).expect_err("live symlink must be rejected");
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&canary).expect("read canary"), b"ORIGINAL");
        assert!(
            fs::symlink_metadata(&live_link)
                .expect("live symlink preserved")
                .file_type()
                .is_symlink()
        );

        let dangling_target = dir.join("does_not_exist.txt");
        let dangling_link = dir.join("dangling_link");
        symlink(&dangling_target, &dangling_link).expect("create dangling symlink");
        let err =
            open_exclusive_temp(&dangling_link).expect_err("dangling symlink must be rejected");
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert!(!dangling_target.exists());
        assert!(
            fs::symlink_metadata(&dangling_link)
                .expect("dangling symlink preserved")
                .file_type()
                .is_symlink()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_optional_weights_single_safetensors_is_lazy() {
        use super::load_optional_weights;
        use crate::ir::{DType, Dim, Module, TensorBacking, TensorEntry, TensorStore, TensorType};

        let dir = make_test_dir("lazy_optional_weights");
        let st_path = dir.join("model.safetensors");
        let mut src = TensorStore::new();
        src.insert(TensorEntry::from_f32(
            "w",
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        ));
        src.save_safetensors_file(&st_path)
            .expect("save safetensors");

        let mut module = Module::new(Some("lazy_test".to_string()));
        load_optional_weights(&mut module, Some(&st_path), false)
            .expect("load_optional_weights lazy");
        assert_eq!(module.tensor_store.materialized_bytes(), 0);
        assert!(matches!(
            module.tensor_store.get("w").map(|e| &e.backing),
            Some(TensorBacking::ExternalFile { length: 16, .. })
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_resolve_schedule_from_records_warns_on_fallback_and_isolates_roofline() {
        use super::resolve_schedule_from_records_or_autotune_with_warn;
        use crate::codegen::{
            AutotuneCandidateStatus, CodegenTarget, GemmLoopOrder, HardwareRoofline,
            TUNING_RECORD_SCHEMA_VERSION, TargetConfig, TuningDatabase, TuningRecord,
            compute_workload_hash,
        };
        use crate::ir::parse_mlir;

        let mlir_src = concat!(
            "module @m {\n",
            "  func.func @forward(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {\n",
            "    %c = stablehlo.dot_general %a, %b : ",
            "(tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>\n",
            "    func.return %c : tensor<4x4xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = parse_mlir(mlir_src).expect("parse mlir");
        let hash = compute_workload_hash(&module);
        let dir = make_test_dir("resolve_records_warn");
        let db_path = dir.join("records.jsonl");

        let neon_rf = HardwareRoofline::for_arch("aarch64-neon");
        let neon_cfg = TargetConfig {
            loop_order: GemmLoopOrder::Nkm,
            ..TargetConfig::default()
        };
        let rec = TuningRecord {
            schema_version: TUNING_RECORD_SCHEMA_VERSION,
            workload_hash: hash.clone(),
            target: CodegenTarget::C,
            roofline: neon_rf,
            config: neon_cfg,
            min_latency_ns: Some(11.0),
            avg_latency_ns: Some(12.0),
            status: AutotuneCandidateStatus::JitVerified,
            recorded_at_unix_s: 1_700_000_000,
        };
        TuningDatabase::append_record_to_path(&db_path, &rec).expect("append neon record");

        // Matching arch hits cache with no warning.
        let mut hit_cfg = TargetConfig::for_arch("aarch64-neon");
        let mut hit_warn = Vec::new();
        resolve_schedule_from_records_or_autotune_with_warn(
            &module,
            &mut hit_cfg,
            &db_path,
            CodegenTarget::C,
            true,
            Some("aarch64-neon"),
            &mut hit_warn,
        )
        .expect("matching roofline hits");
        assert!(hit_warn.is_empty(), "cache hit should not warn");
        assert_eq!(hit_cfg.loop_order, GemmLoopOrder::Nkm);

        // Different arch (x86_64-avx512) misses and errors with DB path, hash, target, roofline.
        let mut miss_cfg = TargetConfig::for_arch("x86_64-avx512");
        let mut miss_warn = Vec::new();
        let err = resolve_schedule_from_records_or_autotune_with_warn(
            &module,
            &mut miss_cfg,
            &db_path,
            CodegenTarget::C,
            false,
            Some("x86_64-avx512"),
            &mut miss_warn,
        )
        .expect_err("different roofline without fallback must error");
        let err_msg = err.to_string();
        assert!(err_msg.contains("records.jsonl"), "{err_msg}");
        assert!(err_msg.contains(&hash), "{err_msg}");
        assert!(err_msg.contains("target=c"), "{err_msg}");
        assert!(err_msg.contains("2048.0 GFLOP/s"), "{err_msg}");
        assert!(err_msg.contains("200.0 GB/s"), "{err_msg}");

        // With fallback_to_autotune=true, emits [castforge:warn] containing all diagnostic fields.
        let mut fb_cfg = TargetConfig::for_arch("x86_64-avx512");
        let mut fb_warn = Vec::new();
        resolve_schedule_from_records_or_autotune_with_warn(
            &module,
            &mut fb_cfg,
            &db_path,
            CodegenTarget::C,
            true,
            Some("x86_64-avx512"),
            &mut fb_warn,
        )
        .expect("fallback succeeds");
        let warn_str = String::from_utf8(fb_warn).expect("utf8 warning");
        assert!(warn_str.contains("[castforge:warn]"), "{warn_str}");
        assert!(warn_str.contains("records.jsonl"), "{warn_str}");
        assert!(warn_str.contains(&hash), "{warn_str}");
        assert!(warn_str.contains("target=c"), "{warn_str}");
        assert!(warn_str.contains("2048.0 GFLOP/s"), "{warn_str}");
        assert!(warn_str.contains("200.0 GB/s"), "{warn_str}");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_cli_threads_flag_parsing_and_validation() {
        use crate::cli::Commands;
        use clap::Parser;

        let cg = Cli::try_parse_from(["castforge", "codegen", "-t", "c", "--threads", "4"])
            .expect("codegen --threads 4");
        match cg.command {
            Commands::Codegen(args) => assert_eq!(args.threads, Some(4)),
            _ => panic!("expected Codegen"),
        }

        let bench = Cli::try_parse_from(["castforge", "bench", "-t", "c", "--threads", "2"])
            .expect("bench --threads 2");
        match bench.command {
            Commands::Bench(args) => assert_eq!(args.threads, Some(2)),
            _ => panic!("expected Bench"),
        }

        let run =
            Cli::try_parse_from(["castforge", "run", "--threads", "1"]).expect("run --threads 1");
        match run.command {
            Commands::Run(args) => assert_eq!(args.threads, Some(1)),
            _ => panic!("expected Run"),
        }

        for cmd in [
            vec!["castforge", "codegen", "--threads", "0"],
            vec!["castforge", "bench", "--threads", "0"],
            vec!["castforge", "run", "--threads", "0"],
        ] {
            let err = Cli::try_parse_from(cmd)
                .err()
                .expect("zero threads must be rejected by CLI");
            let msg = err.to_string();
            assert!(
                msg.contains("Invalid intra-op thread count 0"),
                "unexpected CLI error: {msg}"
            );
        }
    }

    #[test]
    fn test_format_omitted_resources_warning_reason_and_format_aware() {
        use crate::ir::{OmittedResource, OmittedResourceReason, ResourcePrintReport};

        let make_report = |reasons: &[OmittedResourceReason]| ResourcePrintReport {
            emitted_count: 0,
            emitted_bytes: 0,
            omitted: reasons
                .iter()
                .enumerate()
                .map(|(i, &reason)| OmittedResource {
                    key: format!("w{i}"),
                    byte_len: 1024,
                    reason,
                })
                .collect(),
        };

        // Saved weights or empty report suppresses warnings.
        let ext_report = make_report(&[OmittedResourceReason::ExternalFile]);
        assert!(
            format_omitted_resources_warning("export", &ext_report, true, true, true).is_none()
        );
        let empty = make_report(&[]);
        assert!(format_omitted_resources_warning("export", &empty, false, true, true).is_none());

        // ExternalFile in MLIR bytecode: names MLIR bytecode and external-file,
        // without suggesting --emit-resources=always.
        let ext_msg = format_omitted_resources_warning("export", &ext_report, false, true, true)
            .expect("external warning");
        assert!(ext_msg.contains("from MLIR bytecode"), "{ext_msg}");
        assert!(ext_msg.contains("external-file"), "{ext_msg}");
        assert!(ext_msg.contains("--save-weights"), "{ext_msg}");
        assert!(ext_msg.contains("keep the source weight file"), "{ext_msg}");
        assert!(!ext_msg.contains("--emit-resources=always"), "{ext_msg}");
        assert!(
            !ext_msg.contains("--max-inline-resource-bytes"),
            "{ext_msg}"
        );

        // QuantizedBlocks without save_weights support: omits inline and save-weights flags.
        let q_report = make_report(&[OmittedResourceReason::QuantizedBlocks]);
        let q_msg = format_omitted_resources_warning("parse", &q_report, false, false, false)
            .expect("quantized warning");
        assert!(q_msg.contains("from printed MLIR"), "{q_msg}");
        assert!(q_msg.contains("quantized-blocks"), "{q_msg}");
        assert!(q_msg.contains("keep the source weight file"), "{q_msg}");
        assert!(!q_msg.contains("--emit-resources=always"), "{q_msg}");
        assert!(!q_msg.contains("--save-weights"), "{q_msg}");

        // Symbolic only: no --emit-resources=always.
        let sym_report = make_report(&[OmittedResourceReason::Symbolic]);
        let sym_msg = format_omitted_resources_warning("opt", &sym_report, false, true, true)
            .expect("symbolic warning");
        assert!(sym_msg.contains("from MLIR bytecode"), "{sym_msg}");
        assert!(sym_msg.contains("symbolic"), "{sym_msg}");
        assert!(!sym_msg.contains("--emit-resources=always"), "{sym_msg}");

        // ExceedsByteCap: suggests --emit-resources=always and --max-inline-resource-bytes.
        let cap_report = make_report(&[OmittedResourceReason::ExceedsByteCap]);
        let cap_msg = format_omitted_resources_warning("export", &cap_report, false, true, true)
            .expect("cap warning");
        assert!(cap_msg.contains("from MLIR bytecode"), "{cap_msg}");
        assert!(cap_msg.contains("over-byte-cap"), "{cap_msg}");
        assert!(cap_msg.contains("--emit-resources=always"), "{cap_msg}");
        assert!(cap_msg.contains("--max-inline-resource-bytes"), "{cap_msg}");
        assert!(cap_msg.contains("--save-weights"), "{cap_msg}");

        // Mixed ExternalFile + PolicyNever: advises both out-of-line handling and inline flags.
        let mixed_report = make_report(&[
            OmittedResourceReason::ExternalFile,
            OmittedResourceReason::PolicyNever,
        ]);
        let mixed_msg =
            format_omitted_resources_warning("import", &mixed_report, false, true, false)
                .expect("mixed warning");
        assert!(mixed_msg.contains("from printed MLIR"), "{mixed_msg}");
        assert!(mixed_msg.contains("--save-weights"), "{mixed_msg}");
        assert!(mixed_msg.contains("--emit-resources=always"), "{mixed_msg}");
        assert!(mixed_msg.contains("external/quantized"), "{mixed_msg}");
    }

    #[test]
    fn test_export_cli_mlirbc_flags_and_extension_inference_helper() {
        use super::output_path_is_mlirbc;
        use crate::cli::Commands;
        use crate::cli::args::EmitResourcesArg;
        use clap::Parser;

        let parsed = Cli::try_parse_from([
            "castforge",
            "export",
            "model.mlir",
            "-o",
            "out.mlirbc",
            "--emit-resources=always",
            "--max-inline-resource-bytes",
            "65536",
            "--bytecode-version",
            "4",
            "--save-weights",
            "weights.safetensors",
        ])
        .expect("export mlirbc flags parse");
        match parsed.command {
            Commands::Export(args) => {
                assert_eq!(
                    args.save_weights,
                    Some(PathBuf::from("weights.safetensors"))
                );
                assert_eq!(args.bytecode_version, Some(4));
                assert_eq!(args.resources.emit_resources, EmitResourcesArg::Always);
                assert_eq!(args.resources.max_inline_resource_bytes, 65536);
            }
            _ => panic!("expected Export"),
        }

        assert!(output_path_is_mlirbc(Some(&PathBuf::from("out.mlirbc"))));
        assert!(output_path_is_mlirbc(Some(&PathBuf::from("OUT.MLIRBC"))));
        assert!(!output_path_is_mlirbc(Some(&PathBuf::from("out.mlir"))));
        assert!(!output_path_is_mlirbc(None));
    }

    #[test]
    fn test_generate_shell_completion_parsing_and_scripts() {
        use crate::cli::Commands;
        use clap_complete::Shell;

        let cases = [
            ("bash", Shell::Bash, "_castforge()"),
            ("zsh", Shell::Zsh, "#compdef castforge"),
            ("fish", Shell::Fish, "__fish_castforge"),
            (
                "elvish",
                Shell::Elvish,
                "edit:completion:arg-completer[castforge]",
            ),
            (
                "powershell",
                Shell::PowerShell,
                "Register-ArgumentCompleter",
            ),
        ];

        for (shell_name, expected_shell, expected_marker) in cases {
            for subcmd in ["generate-shell-completion", "completions"] {
                let parsed = Cli::try_parse_from(["castforge", subcmd, shell_name])
                    .expect("valid shell completion command must parse");
                match parsed.command {
                    Commands::GenerateShellCompletion { shell } => {
                        assert_eq!(shell, expected_shell);
                    }
                    _ => panic!("expected Commands::GenerateShellCompletion"),
                }
            }

            let script = super::generate_shell_completion_script(expected_shell)
                .expect("completion script generation must succeed");
            assert!(
                script.contains(expected_marker),
                "expected `{expected_marker}` in {shell_name} script"
            );
            assert!(
                script.contains("opt")
                    && script.contains("serve")
                    && script.contains("generate-shell-completion"),
                "expected built-in subcommands in {shell_name} script"
            );
        }

        let err = Cli::try_parse_from(["castforge", "generate-shell-completion", "nushell"])
            .err()
            .expect("unsupported shell must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("bash") && msg.contains("zsh") && msg.contains("fish"),
            "expected valid shell list in error, got: {msg}"
        );
    }

    #[cfg(not(feature = "serving"))]
    #[test]
    fn test_serve_command_reports_missing_serving_feature_hint() {
        let cli = Cli::try_parse_from(["castforge", "serve", "--model", "model.so"])
            .expect("serve subcommand must parse even without serving feature");
        let err =
            super::run_cli(cli).expect_err("serve must fail when built without serving feature");
        let msg = err.to_string();
        assert!(
            msg.contains("--features serving"),
            "expected `--features serving` rebuild hint, got: {msg}"
        );
        assert!(
            msg.contains("`serving`"),
            "expected `serving` feature name in error, got: {msg}"
        );
        assert!(
            !msg.contains("Unknown subcommand or pass"),
            "serve must not fall through to DirectPass, got: {msg}"
        );
    }

    #[test]
    fn test_cache_cli_arg_parsing_and_unit_parsers() {
        use crate::cli::{CacheCommand, Commands};
        use std::time::Duration;

        assert_eq!(
            super::parse_duration_arg("30s").expect("30s"),
            Duration::from_secs(30)
        );
        assert_eq!(
            super::parse_duration_arg("5m").expect("5m"),
            Duration::from_secs(300)
        );
        assert_eq!(
            super::parse_duration_arg("2h").expect("2h"),
            Duration::from_secs(7200)
        );
        assert_eq!(
            super::parse_duration_arg("7d").expect("7d"),
            Duration::from_secs(7 * 86_400)
        );
        assert_eq!(
            super::parse_duration_arg("0s").expect("0s"),
            Duration::from_secs(0)
        );
        assert!(super::parse_duration_arg("").is_err());
        assert!(super::parse_duration_arg("-5s").is_err());
        assert!(super::parse_duration_arg("10w").is_err());

        assert_eq!(super::parse_byte_size_arg("0").expect("0"), 0);
        assert_eq!(super::parse_byte_size_arg("1024").expect("1024"), 1024);
        assert_eq!(super::parse_byte_size_arg("4K").expect("4K"), 4 * 1024);
        assert_eq!(
            super::parse_byte_size_arg("2MiB").expect("2MiB"),
            2 * 1024 * 1024
        );
        assert_eq!(
            super::parse_byte_size_arg("1G").expect("1G"),
            1024 * 1024 * 1024
        );
        assert!(super::parse_byte_size_arg("").is_err());
        assert!(super::parse_byte_size_arg("10TB").is_err());

        let parsed_bench =
            Cli::try_parse_from(["castforge", "bench", "--no-cache"]).expect("bench --no-cache");
        match parsed_bench.command {
            Commands::Bench(args) => assert!(args.no_cache),
            _ => panic!("expected Commands::Bench"),
        }
        assert!(
            Cli::try_parse_from([
                "castforge",
                "bench",
                "--no-cache",
                "--cache-dir",
                "/tmp/cache",
            ])
            .is_err(),
            "--no-cache must conflict with --cache-dir"
        );

        let parsed_status =
            Cli::try_parse_from(["castforge", "cache", "status"]).expect("cache status");
        match parsed_status.command {
            Commands::Cache(args) => match args.command {
                CacheCommand::Status { verify } => assert!(!verify),
                _ => panic!("expected CacheCommand::Status"),
            },
            _ => panic!("expected Commands::Cache"),
        }

        let parsed_status_verify =
            Cli::try_parse_from(["castforge", "cache", "status", "--verify"])
                .expect("cache status --verify");
        match parsed_status_verify.command {
            Commands::Cache(args) => match args.command {
                CacheCommand::Status { verify } => assert!(verify),
                _ => panic!("expected CacheCommand::Status"),
            },
            _ => panic!("expected Commands::Cache"),
        }

        let parsed_dir =
            Cli::try_parse_from(["castforge", "cache", "dir", "--json"]).expect("cache dir");
        match parsed_dir.command {
            Commands::Cache(args) => {
                assert!(args.json);
                assert!(matches!(args.command, CacheCommand::Dir));
            }
            _ => panic!("expected Commands::Cache"),
        }

        let parsed_codegen = Cli::try_parse_from([
            "castforge",
            "codegen",
            "-t",
            "lib",
            "--cache-dir",
            "/tmp/cf_cache",
        ])
        .expect("codegen --cache-dir");
        match parsed_codegen.command {
            Commands::Codegen(args) => {
                assert_eq!(args.cache_dir, Some(PathBuf::from("/tmp/cf_cache")));
                assert!(!args.no_cache);
            }
            _ => panic!("expected Commands::Codegen"),
        }
        assert!(
            Cli::try_parse_from([
                "castforge",
                "codegen",
                "-t",
                "lib",
                "--no-cache",
                "--cache-dir",
                "/tmp/cf_cache",
            ])
            .is_err(),
            "codegen --no-cache must conflict with --cache-dir"
        );

        let parsed_autotune =
            Cli::try_parse_from(["castforge", "autotune", "--bench-jit", "--no-cache"])
                .expect("autotune --no-cache");
        match parsed_autotune.command {
            Commands::Autotune(args) => {
                assert!(args.no_cache);
                assert!(args.cache_dir.is_none());
            }
            _ => panic!("expected Commands::Autotune"),
        }
        assert!(
            Cli::try_parse_from([
                "castforge",
                "autotune",
                "--bench-jit",
                "--no-cache",
                "--cache-dir",
                "/tmp/cf_cache",
            ])
            .is_err(),
            "autotune --no-cache must conflict with --cache-dir"
        );

        let parsed_prune = Cli::try_parse_from([
            "castforge",
            "cache",
            "prune",
            "--cache-dir",
            "/tmp/cache",
            "--max-age",
            "24h",
            "--max-bytes",
            "128M",
            "--json",
        ])
        .expect("cache prune");
        match parsed_prune.command {
            Commands::Cache(args) => {
                assert!(args.json);
                assert_eq!(args.cache_dir, Some(PathBuf::from("/tmp/cache")));
                match args.command {
                    CacheCommand::Prune {
                        max_age,
                        max_bytes,
                        verify,
                    } => {
                        assert_eq!(max_age.as_deref(), Some("24h"));
                        assert_eq!(max_bytes.as_deref(), Some("128M"));
                        assert!(!verify);
                    }
                    _ => panic!("expected CacheCommand::Prune"),
                }
            }
            _ => panic!("expected Commands::Cache"),
        }

        let parsed_prune_verify = Cli::try_parse_from([
            "castforge",
            "cache",
            "prune",
            "--verify",
            "--cache-dir",
            "/tmp/cache",
        ])
        .expect("cache prune --verify");
        match parsed_prune_verify.command {
            Commands::Cache(args) => match args.command {
                CacheCommand::Prune {
                    max_age,
                    max_bytes,
                    verify,
                } => {
                    assert!(max_age.is_none());
                    assert!(max_bytes.is_none());
                    assert!(verify);
                }
                _ => panic!("expected CacheCommand::Prune"),
            },
            _ => panic!("expected Commands::Cache"),
        }
    }

    #[test]
    fn format_gguf_export_summary_reports_fallbacks_output_and_caps_names() {
        use super::format_gguf_export_summary;
        use crate::ir::{
            GgmlType, GgufExportReport, GgufFallbackReason, GgufFallbackTensor,
            GgufOutputTensorDisposition,
        };

        let clean = GgufExportReport {
            total_tensors: 4,
            quantized_tensors: 4,
            fallbacks: Vec::new(),
            output_tensors: vec![GgufOutputTensorDisposition::PresetOrTarget {
                name: "output.weight".to_string(),
                actual_type: GgmlType::Q6_K,
            }],
            ..GgufExportReport::default()
        };
        assert_eq!(format_gguf_export_summary(&clean), None);

        let fallbacks: Vec<GgufFallbackTensor> = (0..13)
            .map(|idx| GgufFallbackTensor {
                name: format!("blk.{idx}.norm.weight"),
                requested_type: GgmlType::Q4_K,
                actual_type: if idx % 2 == 0 {
                    GgmlType::F32
                } else {
                    GgmlType::F16
                },
                reason: if idx % 2 == 0 {
                    GgufFallbackReason::LowRank
                } else {
                    GgufFallbackReason::UnalignedInnerDim {
                        inner_dim: 100,
                        block_elements: 256,
                    }
                },
            })
            .collect();
        let capped = GgufExportReport {
            total_tensors: 20,
            quantized_tensors: 6,
            fallbacks,
            output_tensors: vec![GgufOutputTensorDisposition::LeftUnquantized {
                name: "output.weight".to_string(),
                actual_type: GgmlType::F32,
            }],
            ..GgufExportReport::default()
        };
        let msg = format_gguf_export_summary(&capped).expect("expected fallback summary");
        assert!(msg.contains("quantized 6/20 GGUF tensor(s)"));
        assert!(msg.contains("13 fell back:"));
        assert!(msg.contains("blk.0.norm.weight -> F32 (1D/0D tensor)"));
        assert!(
            msg.contains(
                "blk.1.norm.weight -> F16 (inner dim 100 not divisible by block size 256)"
            )
        );
        assert!(msg.contains("blk.9.norm.weight"));
        assert!(!msg.contains("blk.10.norm.weight"));
        assert!(msg.contains("+3 more"));
        assert!(msg.contains("left unquantized: [output.weight (F32)]"));

        let imatrix_report = GgufExportReport {
            total_tensors: 4,
            quantized_tensors: 3,
            imatrix_entries: 2,
            imatrix_matched_tensors: 1,
            imatrix_fallback_tensors: 2,
            imatrix_fallbacks: vec![
                crate::ir::GgufImatrixFallback {
                    name: "blk.0.attn_k.weight".to_string(),
                    reason: crate::ir::GgufImatrixFallbackReason::MissingEntry,
                },
                crate::ir::GgufImatrixFallback {
                    name: "blk.0.attn_v.weight".to_string(),
                    reason: crate::ir::GgufImatrixFallbackReason::DimensionMismatch {
                        entry_len: 128,
                        inner_dim: 300,
                    },
                },
            ],
            ..GgufExportReport::default()
        };
        let im_msg = format_gguf_export_summary(&imatrix_report).expect("imatrix summary");
        assert!(im_msg.contains("imatrix matched 1/3 K-quant tensor(s)"));
        assert!(im_msg.contains("2 unweighted fallback(s)"));
        assert!(im_msg.contains("blk.0.attn_k.weight (missing imatrix entry)"));
        assert!(
            im_msg
                .contains("blk.0.attn_v.weight (imatrix length 128 does not divide inner dim 300)")
        );
        assert!(super::format_gguf_export_warnings(&imatrix_report).is_empty());

        let zero_k_and_unmatched = GgufExportReport {
            total_tensors: 2,
            quantized_tensors: 0,
            imatrix_entries: 4,
            imatrix_matched_tensors: 0,
            imatrix_fallback_tensors: 0,
            unmatched_tensor_type_overrides: vec![".*ffn_gat_inp.*".to_string()],
            ..GgufExportReport::default()
        };
        assert_eq!(format_gguf_export_summary(&zero_k_and_unmatched), None);
        let warnings = super::format_gguf_export_warnings(&zero_k_and_unmatched);
        assert_eq!(warnings.len(), 2, "expected 2 warnings: {warnings:?}");
        assert!(
            warnings[0].starts_with("[castforge:warn]") && warnings[0].contains(".*ffn_gat_inp.*"),
            "unexpected unmatched override warning: {}",
            warnings[0]
        );
        assert!(
            warnings[1].starts_with("[castforge:warn]")
                && warnings[1].contains("4 entries")
                && warnings[1].contains("zero K-quant"),
            "unexpected zero-K-quant warning: {}",
            warnings[1]
        );
    }

    #[test]
    fn format_safetensors_save_summary_handles_sharded_redirected_single_and_stale() {
        use super::{format_safetensors_save_summary, format_stale_removal_warnings};
        use crate::ir::SafetensorsSaveReport;

        let idx_path = PathBuf::from("out/model.safetensors.index.json");
        let req_single = PathBuf::from("out/model.safetensors");
        let sharded_report = SafetensorsSaveReport {
            shard_files: vec![
                PathBuf::from("out/model-00001-of-00002.safetensors"),
                PathBuf::from("out/model-00002-of-00002.safetensors"),
            ],
            index_file: Some(idx_path.clone()),
            total_size: 2048,
            tensor_count: 4,
            removed_stale_files: vec![req_single.clone()],
            stale_removal_errors: vec![(
                PathBuf::from("out/model-00001-of-00004.safetensors"),
                "permission denied".to_string(),
            )],
        };

        // Redirected from `-o out/model.safetensors`
        let redirected_lines =
            format_safetensors_save_summary("[castforge:export]", &req_single, &sharded_report);
        assert_eq!(redirected_lines.len(), 2);
        assert!(redirected_lines[0].starts_with("[castforge:export] Wrote 2 shard(s)"));
        assert!(redirected_lines[0].contains("4 tensor(s)"));
        assert!(redirected_lines[0].contains("2.0 KiB (2048 bytes)"));
        assert!(redirected_lines[0].contains("out/model.safetensors.index.json"));
        assert!(redirected_lines[0].contains("redirected from out/model.safetensors"));
        assert!(
            redirected_lines[0]
                .contains("model-00001-of-00002.safetensors..model-00002-of-00002.safetensors")
        );
        assert!(redirected_lines[1].contains("Removed 1 stale sibling file(s)"));
        assert!(redirected_lines[1].contains("out/model.safetensors"));

        // Direct index path (no redirection)
        let direct_lines =
            format_safetensors_save_summary("[castforge:weights]", &idx_path, &sharded_report);
        assert!(direct_lines[0].starts_with("[castforge:weights] Wrote 2 shard(s)"));
        assert!(!direct_lines[0].contains("redirected"));

        // Single-file fallback
        let single_report = SafetensorsSaveReport {
            shard_files: vec![req_single.clone()],
            index_file: None,
            total_size: 96,
            tensor_count: 3,
            removed_stale_files: Vec::new(),
            stale_removal_errors: Vec::new(),
        };
        let single_lines =
            format_safetensors_save_summary("[castforge:export]", &req_single, &single_report);
        assert_eq!(single_lines.len(), 1);
        assert!(single_lines[0].contains("Wrote single SafeTensors file out/model.safetensors"));
        assert!(single_lines[0].contains("3 tensor(s), 96 bytes"));

        // Stale removal warnings
        let warns = format_stale_removal_warnings(&sharded_report);
        assert_eq!(warns.len(), 1);
        assert!(warns[0].starts_with("[castforge:warn]"));
        assert!(warns[0].contains("out/model-00001-of-00004.safetensors"));
        assert!(warns[0].contains("permission denied"));
    }

    #[test]
    fn save_weights_to_path_dispatches_single_and_sharded_index() {
        use super::save_weights_to_path;
        use crate::ir::{DType, Dim, TensorEntry, TensorStore, TensorType};

        let dir = std::env::temp_dir().join(format!(
            "castforge_save_weights_helper_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let mut store = TensorStore::new();
        store.insert(TensorEntry::from_f32(
            "w0",
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        ));

        // 1. Single `.safetensors` path
        let single = dir.join("weights.safetensors");
        save_weights_to_path(&store, &single, false).expect("save single weights");
        assert!(single.is_file());
        let mut loaded_single = TensorStore::new();
        assert_eq!(
            loaded_single
                .load_safetensors_path(&single)
                .expect("load single"),
            1
        );

        // 2. Sharded `.safetensors.index.json` path writes valid JSON manifest + shard
        let sharded = dir.join("sharded.safetensors.index.json");
        save_weights_to_path(&store, &sharded, false).expect("save sharded weights");
        assert!(sharded.is_file());
        assert!(dir.join("sharded-00001-of-00001.safetensors").is_file());
        let manifest: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&sharded).expect("read manifest"))
                .expect("valid json manifest");
        assert_eq!(
            manifest["weight_map"]["w0"].as_str(),
            Some("sharded-00001-of-00001.safetensors")
        );
        let mut loaded_sharded = TensorStore::new();
        assert_eq!(
            loaded_sharded
                .load_safetensors_path(&sharded)
                .expect("load sharded"),
            1
        );
        assert_eq!(
            loaded_sharded
                .get("w0")
                .expect("w0")
                .to_f32_vec()
                .expect("f32"),
            vec![1.0, 2.0, 3.0, 4.0]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_global_color_quiet_verbose_flags_parsing() {
        use super::run_direct_pass;
        use crate::cli::args::{ColorChoiceArg, Commands};
        use crate::cli::output::CliOutputConfig;
        use crate::ir::ColorChoice;
        use crate::passes::PassRegistry;

        // Defaults on any subcommand.
        let default_opt = Cli::try_parse_from(["castforge", "opt", "m.mlir"]).expect("default opt");
        assert_eq!(default_opt.color, ColorChoiceArg::Auto);
        assert!(!default_opt.quiet);
        assert!(!default_opt.verbose);

        // Before subcommand (`opt`, `chain`, `DirectPass`).
        let before_opt = Cli::try_parse_from([
            "castforge",
            "--color",
            "always",
            "-q",
            "opt",
            "m.mlir",
            "--stats=false",
        ])
        .expect("global flags before opt");
        assert_eq!(before_opt.color, ColorChoiceArg::Always);
        assert!(before_opt.quiet);
        assert!(!before_opt.verbose);
        match before_opt.command {
            Commands::Opt(args) => assert!(!args.stats),
            _ => panic!("expected Opt subcommand"),
        }

        let before_chain = Cli::try_parse_from([
            "castforge",
            "--color=never",
            "-v",
            "chain",
            "m.mlir",
            "-s",
            "parse-mlir | print-mlir",
        ])
        .expect("global flags before chain");
        assert_eq!(before_chain.color, ColorChoiceArg::Never);
        assert!(!before_chain.quiet);
        assert!(before_chain.verbose);
        assert!(matches!(before_chain.command, Commands::Chain { .. }));

        let before_direct = Cli::try_parse_from([
            "castforge",
            "-q",
            "--color",
            "never",
            "canonicalize",
            "m.mlir",
        ])
        .expect("global flags before DirectPass");
        assert_eq!(before_direct.color, ColorChoiceArg::Never);
        assert!(before_direct.quiet);
        assert!(!before_direct.verbose);
        match before_direct.command {
            Commands::DirectPass(args) => {
                assert_eq!(args, vec!["canonicalize", "m.mlir"]);
            }
            _ => panic!("expected DirectPass subcommand"),
        }

        // After subcommand (`opt`, `chain`, `DirectPass`).
        let after_opt =
            Cli::try_parse_from(["castforge", "opt", "m.mlir", "--quiet", "--color", "never"])
                .expect("global flags after opt");
        assert_eq!(after_opt.color, ColorChoiceArg::Never);
        assert!(after_opt.quiet);
        assert!(!after_opt.verbose);

        let after_chain = Cli::try_parse_from([
            "castforge",
            "chain",
            "m.mlir",
            "-s",
            "parse-mlir | print-mlir",
            "--verbose",
            "--color=always",
        ])
        .expect("global flags after chain");
        assert_eq!(after_chain.color, ColorChoiceArg::Always);
        assert!(!after_chain.quiet);
        assert!(after_chain.verbose);

        let after_direct = Cli::try_parse_from([
            "castforge",
            "canonicalize",
            "m.mlir",
            "--color=always",
            "-v",
        ])
        .expect("trailing flags after DirectPass");
        match after_direct.command {
            Commands::DirectPass(args) => {
                assert_eq!(args, vec!["canonicalize", "m.mlir", "--color=always", "-v"]);
            }
            _ => panic!("expected DirectPass subcommand"),
        }

        // Mutually exclusive -q / -v rejected at parse time when at the same level.
        for conflicting in [
            vec!["castforge", "-q", "-v", "opt", "m.mlir"],
            vec!["castforge", "opt", "m.mlir", "--quiet", "--verbose"],
        ] {
            assert!(
                Cli::try_parse_from(&conflicting).is_err(),
                "expected conflict error for {conflicting:?}"
            );
        }

        // Split global -q / -v across subcommand boundary is rejected cleanly by run_cli.
        for split_conflict in [
            vec!["castforge", "-q", "opt", "m.mlir", "-v"],
            vec![
                "castforge",
                "-v",
                "chain",
                "m.mlir",
                "-s",
                "parse-mlir",
                "-q",
            ],
        ] {
            match Cli::try_parse_from(&split_conflict) {
                Err(_) => {}
                Ok(parsed) => {
                    let err = super::run_cli(parsed)
                        .expect_err("split -q / -v must be rejected by run_cli");
                    assert!(err.to_string().contains("--quiet"));
                }
            }
        }

        // DirectPass rejects conflicting trailing or top-level + trailing quiet/verbose.
        use std::path::Path;
        let registry = PassRegistry::with_builtin_passes();
        let err_trailing = run_direct_pass(
            &registry,
            &[
                "canonicalize".to_string(),
                "-q".to_string(),
                "-v".to_string(),
            ],
            None,
            true,
            Path::new("."),
            CliOutputConfig::default(),
        )
        .expect_err("DirectPass must reject -q -v");
        assert!(err_trailing.to_string().contains("--quiet"));

        let err_mixed = run_direct_pass(
            &registry,
            &["canonicalize".to_string(), "-v".to_string()],
            None,
            true,
            Path::new("."),
            CliOutputConfig::new(ColorChoice::Auto, true, false),
        )
        .expect_err("DirectPass must reject global -q with trailing -v");
        assert!(err_mixed.to_string().contains("--quiet"));

        let err_bad_color = run_direct_pass(
            &registry,
            &["canonicalize".to_string(), "--color=bogus".to_string()],
            None,
            true,
            Path::new("."),
            CliOutputConfig::default(),
        )
        .expect_err("DirectPass must reject invalid --color");
        assert!(err_bad_color.to_string().contains("Invalid `--color`"));
    }

    fn parse_and_resolve_serve(
        argv: &[&str],
        loaded_project: Option<&crate::cli::config::LoadedProjectConfig>,
        env_api_key_set: bool,
    ) -> anyhow::Result<super::ResolvedServeConfig> {
        use clap::FromArgMatches;
        let matches = Cli::command().try_get_matches_from(argv)?;
        let cli = Cli::from_arg_matches(&matches)?;
        let sub_matches = matches.subcommand().map(|(_, sub)| sub);
        match cli.command {
            crate::cli::args::Commands::Serve(args) => {
                super::resolve_serve_config(&args, sub_matches, loaded_project, env_api_key_set)
            }
            _ => panic!("expected Commands::Serve"),
        }
    }

    fn explicit_project(
        config: crate::cli::config::ProjectConfig,
    ) -> crate::cli::config::LoadedProjectConfig {
        crate::cli::config::LoadedProjectConfig {
            path: PathBuf::from("/srv/castforge.toml"),
            source: crate::cli::config::ConfigSource::Explicit,
            config,
        }
    }

    fn discovered_project(
        config: crate::cli::config::ProjectConfig,
    ) -> crate::cli::config::LoadedProjectConfig {
        crate::cli::config::LoadedProjectConfig {
            path: PathBuf::from("/untrusted/castforge.toml"),
            source: crate::cli::config::ConfigSource::Discovered,
            config,
        }
    }

    #[test]
    fn test_resolve_serve_config_from_toml_and_cli_precedence() {
        use crate::cli::args::{LogFormatArg, ModelControlModeArg, ModelVersionPolicyArg};
        use crate::cli::config::{ProjectConfig, ServeProjectConfig};

        // 1. Single-model config with zero CLI flags + top-level `threads` fallback.
        let single_cfg = explicit_project(ProjectConfig {
            threads: Some(3),
            serve: ServeProjectConfig {
                model: Some(PathBuf::from("/srv/model.so")),
                metadata: Some(PathBuf::from("/srv/model.castforge.json")),
                host: Some("0.0.0.0".to_string()),
                port: Some(9000),
                max_body_bytes: Some(1_048_576),
                keep_alive_timeout_secs: Some(10),
                max_keep_alive_requests: Some(500),
                cors_allow_origin: Some("  https://example.com  ".to_string()),
                api_key_file: Some(PathBuf::from("/srv/keys.txt")),
                metrics: Some(true),
                metrics_port: Some(9091),
                metrics_address: Some("127.0.0.1".to_string()),
                max_batch_size: Some(16),
                max_batch_delay_us: Some(2000),
                preferred_batch_sizes: Some(vec![4, 8]),
                access_log: Some(true),
                log_format: Some("json".to_string()),
                access_log_health: Some(true),
                ..ServeProjectConfig::default()
            },
            ..ProjectConfig::default()
        });

        let from_toml = parse_and_resolve_serve(&["castforge", "serve"], Some(&single_cfg), false)
            .expect("zero-flag serve from explicit single-model TOML");
        assert_eq!(from_toml.model, Some(PathBuf::from("/srv/model.so")));
        assert_eq!(from_toml.model_repository, None);
        assert_eq!(
            from_toml.metadata,
            Some(PathBuf::from("/srv/model.castforge.json"))
        );
        assert_eq!(from_toml.host, "0.0.0.0");
        assert_eq!(from_toml.port, 9000);
        assert_eq!(from_toml.workers, Some(3));
        assert_eq!(from_toml.max_body_bytes, 1_048_576);
        assert_eq!(from_toml.keep_alive_timeout_secs, 10);
        assert_eq!(from_toml.max_keep_alive_requests, 500);
        assert_eq!(
            from_toml.cors_allow_origin.as_deref(),
            Some("https://example.com")
        );
        assert_eq!(from_toml.api_key_file, Some(PathBuf::from("/srv/keys.txt")));
        assert!(from_toml.metrics);
        assert_eq!(from_toml.metrics_port, Some(9091));
        assert_eq!(from_toml.metrics_address.as_deref(), Some("127.0.0.1"));
        assert_eq!(from_toml.max_batch_size, Some(16));
        assert_eq!(from_toml.max_batch_delay_us, Some(2000));
        assert_eq!(from_toml.preferred_batch_sizes, vec![4, 8]);
        assert!(from_toml.access_log);
        assert_eq!(from_toml.log_format, Some(LogFormatArg::Json));
        assert!(from_toml.access_log_health);

        // 1b. Explicit CLI `--model` clears stale config `[serve].metadata` unless `--metadata` is
        // also explicitly passed on CLI.
        let override_model = parse_and_resolve_serve(
            &["castforge", "serve", "--model", "./debug.so"],
            Some(&single_cfg),
            false,
        )
        .expect("CLI --model should clear stale config metadata");
        assert_eq!(override_model.model, Some(PathBuf::from("./debug.so")));
        assert_eq!(override_model.metadata, None);

        let override_model_with_meta = parse_and_resolve_serve(
            &[
                "castforge",
                "serve",
                "--model",
                "./debug.so",
                "--metadata",
                "./debug.castforge.json",
            ],
            Some(&single_cfg),
            false,
        )
        .expect("CLI --model + --metadata should keep explicit CLI metadata");
        assert_eq!(
            override_model_with_meta.metadata,
            Some(PathBuf::from("./debug.castforge.json"))
        );

        // 1c. Auth precedence: `--api-key` or non-empty `CASTFORGE_API_KEY` suppresses config
        // `[serve].api_key_file` unless `--api-key-file` is explicitly passed on CLI.
        let cli_api_key = parse_and_resolve_serve(
            &["castforge", "serve", "--api-key", "sk-cli"],
            Some(&single_cfg),
            false,
        )
        .expect("CLI --api-key suppresses config api_key_file");
        assert_eq!(cli_api_key.api_key_file, None);

        let env_api_key = parse_and_resolve_serve(&["castforge", "serve"], Some(&single_cfg), true)
            .expect("CASTFORGE_API_KEY suppresses config api_key_file");
        assert_eq!(env_api_key.api_key_file, None);

        let cli_both_auth = parse_and_resolve_serve(
            &[
                "castforge",
                "serve",
                "--api-key",
                "sk-cli",
                "--api-key-file",
                "/tmp/explicit.txt",
            ],
            Some(&single_cfg),
            true,
        )
        .expect("explicit CLI --api-key-file is preserved alongside --api-key / env");
        assert_eq!(
            cli_both_auth.api_key_file,
            Some(PathBuf::from("/tmp/explicit.txt"))
        );

        // 1d. Explicit CLI `--access-log=false` suppresses config `log_format` and
        // `access_log_health`.
        let disable_access_log = parse_and_resolve_serve(
            &["castforge", "serve", "--access-log=false"],
            Some(&single_cfg),
            false,
        )
        .expect("CLI --access-log=false suppresses config log_format and access_log_health");
        assert!(!disable_access_log.access_log);
        assert_eq!(disable_access_log.log_format, None);
        assert!(!disable_access_log.access_log_health);

        // 2. `[serve].workers` beats top-level `threads`; explicit `--workers` beats both.
        let mut with_workers = single_cfg.clone();
        with_workers.config.serve.workers = Some(6);
        let cfg_workers =
            parse_and_resolve_serve(&["castforge", "serve"], Some(&with_workers), false)
                .expect("serve.workers beats threads");
        assert_eq!(cfg_workers.workers, Some(6));

        let cli_override = parse_and_resolve_serve(
            &[
                "castforge",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "8081",
                "--workers",
                "2",
                "--max-body-bytes",
                "4096",
                "--keep-alive-timeout-secs",
                "0",
                "--max-keep-alive-requests",
                "0",
                "--cors-allow-origin",
                "*",
                "--api-key-file",
                "/tmp/other_keys.txt",
                "--metrics=false",
                "--max-batch-size",
                "8",
                "--max-batch-delay-us",
                "500",
                "--preferred-batch-size",
                "2",
                "--access-log=true",
                "--log-format",
                "text",
                "--access-log-health=false",
            ],
            Some(&with_workers),
            false,
        )
        .expect("explicit CLI flags override every [serve] field");
        assert_eq!(cli_override.host, "127.0.0.1");
        assert_eq!(cli_override.port, 8081);
        assert_eq!(cli_override.workers, Some(2));
        assert_eq!(cli_override.max_body_bytes, 4096);
        assert_eq!(cli_override.keep_alive_timeout_secs, 0);
        assert_eq!(cli_override.max_keep_alive_requests, 0);
        assert_eq!(cli_override.cors_allow_origin.as_deref(), Some("*"));
        assert_eq!(
            cli_override.api_key_file,
            Some(PathBuf::from("/tmp/other_keys.txt"))
        );
        assert!(!cli_override.metrics);
        assert_eq!(cli_override.metrics_port, None);
        assert_eq!(cli_override.metrics_address, None);
        assert_eq!(cli_override.max_batch_size, Some(8));
        assert_eq!(cli_override.max_batch_delay_us, Some(500));
        assert_eq!(cli_override.preferred_batch_sizes, vec![2]);
        assert!(cli_override.access_log);
        assert_eq!(cli_override.log_format, Some(LogFormatArg::Text));
        assert!(!cli_override.access_log_health);

        // 3. Explicit CLI `--model-repository` supersedes config `serve.model` + `serve.metadata`.
        let switch_to_repo = parse_and_resolve_serve(
            &[
                "castforge",
                "serve",
                "--model-repository",
                "/srv/repo",
                "--model-control-mode",
                "explicit",
                "--exit-on-error",
            ],
            Some(&single_cfg),
            false,
        )
        .expect("CLI --model-repository supersedes config model + metadata");
        assert_eq!(switch_to_repo.model, None);
        assert_eq!(
            switch_to_repo.model_repository,
            Some(PathBuf::from("/srv/repo"))
        );
        assert_eq!(switch_to_repo.metadata, None);
        assert_eq!(
            switch_to_repo.model_control_mode,
            ModelControlModeArg::Explicit
        );
        assert!(switch_to_repo.exit_on_error);
        assert_eq!(switch_to_repo.max_batch_size, None);

        // 4. Multi-model repo config + explicit CLI `--model` supersedes repo & repo-only fields.
        let repo_cfg = explicit_project(ProjectConfig {
            serve: ServeProjectConfig {
                model_repository: Some(PathBuf::from("/srv/repo")),
                model_control_mode: Some("poll".to_string()),
                repository_poll_secs: Some(5),
                model_version_policy: Some("specific:1,3".to_string()),
                exit_on_error: Some(true),
                port: Some(8088),
                ..ServeProjectConfig::default()
            },
            ..ProjectConfig::default()
        });
        let repo_from_toml =
            parse_and_resolve_serve(&["castforge", "serve"], Some(&repo_cfg), false)
                .expect("zero-flag serve from repo TOML");
        assert_eq!(
            repo_from_toml.model_repository,
            Some(PathBuf::from("/srv/repo"))
        );
        assert_eq!(repo_from_toml.model_control_mode, ModelControlModeArg::Poll);
        assert_eq!(repo_from_toml.repository_poll_secs, Some(5));
        assert_eq!(
            repo_from_toml.model_version_policy,
            ModelVersionPolicyArg::Specific(vec![1, 3])
        );
        assert!(repo_from_toml.exit_on_error);

        // Explicit CLI `--model-control-mode explicit` suppresses config `repository_poll_secs`.
        let override_control_mode = parse_and_resolve_serve(
            &["castforge", "serve", "--model-control-mode", "explicit"],
            Some(&repo_cfg),
            false,
        )
        .expect("CLI --model-control-mode explicit suppresses config repository_poll_secs");
        assert_eq!(
            override_control_mode.model_control_mode,
            ModelControlModeArg::Explicit
        );
        assert_eq!(override_control_mode.repository_poll_secs, None);

        // Explicit CLI `--exit-on-error=false` overrides `exit_on_error = true` in TOML.
        let disable_exit = parse_and_resolve_serve(
            &["castforge", "serve", "--exit-on-error=false"],
            Some(&repo_cfg),
            false,
        )
        .expect("CLI --exit-on-error=false overrides TOML");
        assert!(!disable_exit.exit_on_error);

        // Explicit CLI `--model` supersedes config `model_repository` and ignores repo-only fields.
        let switch_to_model = parse_and_resolve_serve(
            &[
                "castforge",
                "serve",
                "--model",
                "./debug.so",
                "--port",
                "9090",
            ],
            Some(&repo_cfg),
            false,
        )
        .expect("CLI --model supersedes config model_repository");
        assert_eq!(switch_to_model.model, Some(PathBuf::from("./debug.so")));
        assert_eq!(switch_to_model.model_repository, None);
        assert_eq!(
            switch_to_model.model_control_mode,
            ModelControlModeArg::None
        );
        assert_eq!(switch_to_model.repository_poll_secs, None);
        assert!(!switch_to_model.exit_on_error);
        assert_eq!(switch_to_model.port, 9090);

        // 5. Auto-discovered config without `[serve]` still allows `castforge serve --model ...`.
        let discovered_non_serve = discovered_project(ProjectConfig {
            passes: Some("O2".to_string()),
            threads: Some(2),
            ..ProjectConfig::default()
        });
        let ok_discovered = parse_and_resolve_serve(
            &["castforge", "serve", "--model", "./m.so"],
            Some(&discovered_non_serve),
            false,
        )
        .expect("auto-discovered config without [serve] should succeed");
        assert_eq!(ok_discovered.model, Some(PathBuf::from("./m.so")));
        assert_eq!(ok_discovered.workers, Some(2));
    }

    #[test]
    fn test_resolve_serve_config_post_merge_validation_errors() {
        use crate::cli::config::{ProjectConfig, ServeProjectConfig};

        // Auto-discovered config containing `[serve]` must be rejected with actionable error.
        let discovered_serve = discovered_project(ProjectConfig {
            serve: ServeProjectConfig {
                host: Some("0.0.0.0".to_string()),
                ..ServeProjectConfig::default()
            },
            ..ProjectConfig::default()
        });
        let err = parse_and_resolve_serve(
            &["castforge", "serve", "--model", "m.so"],
            Some(&discovered_serve),
            false,
        )
        .expect_err("auto-discovered [serve] must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("[serve]") && msg.contains("--config") && msg.contains("--no-config"),
            "expected actionable --config/--no-config error, got: {msg}"
        );

        // Neither model nor model_repository
        let err = parse_and_resolve_serve(&["castforge", "serve"], None, false)
            .expect_err("neither model nor repo must fail");
        assert!(
            err.to_string()
                .contains("either --model or --model-repository")
        );

        // Both model and model_repository in [serve]
        let both_cfg = explicit_project(ProjectConfig {
            serve: ServeProjectConfig {
                model: Some(PathBuf::from("m.so")),
                model_repository: Some(PathBuf::from("repo")),
                ..ServeProjectConfig::default()
            },
            ..ProjectConfig::default()
        });
        let err = parse_and_resolve_serve(&["castforge", "serve"], Some(&both_cfg), false)
            .expect_err("both model and model_repository in [serve] must fail");
        assert!(
            err.to_string()
                .contains("--model and --model-repository cannot be used together")
        );

        // Explicit CLI `--model-control-mode none` in single-model mode (model from config)
        let single_model_cfg = explicit_project(ProjectConfig {
            serve: ServeProjectConfig {
                model: Some(PathBuf::from("m.so")),
                ..ServeProjectConfig::default()
            },
            ..ProjectConfig::default()
        });
        let err = parse_and_resolve_serve(
            &["castforge", "serve", "--model-control-mode", "none"],
            Some(&single_model_cfg),
            false,
        )
        .expect_err("explicit --model-control-mode none in single-model mode must fail");
        assert!(
            err.to_string()
                .contains("--model-control-mode none requires --model-repository"),
            "unexpected error: {err}"
        );

        // Explicit CLI `--model-control-mode explicit --repository-poll-secs 5` -> error
        let err = parse_and_resolve_serve(
            &[
                "castforge",
                "serve",
                "--model-repository",
                "repo",
                "--model-control-mode",
                "explicit",
                "--repository-poll-secs",
                "5",
            ],
            None,
            false,
        )
        .expect_err("repository_poll_secs outside poll mode must fail");
        assert!(
            err.to_string()
                .contains("--repository-poll-secs requires --model-control-mode poll")
        );

        // Explicit CLI `--access-log=false --log-format json` -> error
        let err = parse_and_resolve_serve(
            &[
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--access-log=false",
                "--log-format",
                "json",
            ],
            None,
            false,
        )
        .expect_err("access-log=false with log-format must fail");
        assert!(
            err.to_string()
                .contains("--log-format cannot be used with --access-log=false")
        );

        // Explicit CLI `--access-log=false --access-log-health` -> error
        let err = parse_and_resolve_serve(
            &[
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--access-log=false",
                "--access-log-health",
            ],
            None,
            false,
        )
        .expect_err("access-log=false with access-log-health must fail");
        assert!(
            err.to_string()
                .contains("--access-log-health cannot be used with --access-log=false")
        );

        // metrics_address without metrics_port
        let err = parse_and_resolve_serve(
            &[
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--metrics-address",
                "127.0.0.1",
            ],
            None,
            false,
        )
        .expect_err("metrics_address without metrics_port must fail");
        assert!(
            err.to_string()
                .contains("--metrics-address requires --metrics-port")
        );

        // metrics_port in TOML + --metrics-address on CLI -> valid!
        let metrics_port_cfg = explicit_project(ProjectConfig {
            serve: ServeProjectConfig {
                model: Some(PathBuf::from("m.so")),
                metrics_port: Some(9091),
                ..ServeProjectConfig::default()
            },
            ..ProjectConfig::default()
        });
        let merged_metrics = parse_and_resolve_serve(
            &["castforge", "serve", "--metrics-address", "127.0.0.1"],
            Some(&metrics_port_cfg),
            false,
        )
        .expect("metrics_port from TOML + --metrics-address on CLI should succeed");
        assert_eq!(merged_metrics.metrics_port, Some(9091));
        assert_eq!(merged_metrics.metrics_address.as_deref(), Some("127.0.0.1"));

        // max_batch_delay_us without max_batch_size
        let err = parse_and_resolve_serve(
            &[
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--max-batch-delay-us",
                "1000",
            ],
            None,
            false,
        )
        .expect_err("max_batch_delay_us without max_batch_size must fail");
        assert!(
            err.to_string()
                .contains("--max-batch-delay-us requires --max-batch-size")
        );

        // preferred_batch_size without max_batch_size
        let err = parse_and_resolve_serve(
            &[
                "castforge",
                "serve",
                "--model",
                "m.so",
                "--preferred-batch-size",
                "4",
            ],
            None,
            false,
        )
        .expect_err("preferred_batch_size without max_batch_size must fail");
        assert!(
            err.to_string()
                .contains("--preferred-batch-size requires --max-batch-size")
        );

        // Invalid TOML enum / policy / CORS / numeric bounds / cross-field rules
        let bad_cases: Vec<(ServeProjectConfig, &str)> = vec![
            (
                ServeProjectConfig {
                    model_repository: Some(PathBuf::from("repo")),
                    model_control_mode: Some("bogus".to_string()),
                    ..ServeProjectConfig::default()
                },
                "model_control_mode",
            ),
            (
                ServeProjectConfig {
                    model: Some(PathBuf::from("m.so")),
                    model_control_mode: Some("none".to_string()),
                    ..ServeProjectConfig::default()
                },
                "--model-control-mode none requires --model-repository",
            ),
            (
                ServeProjectConfig {
                    model_repository: Some(PathBuf::from("repo")),
                    model_control_mode: Some("explicit".to_string()),
                    repository_poll_secs: Some(5),
                    ..ServeProjectConfig::default()
                },
                "--repository-poll-secs requires --model-control-mode poll",
            ),
            (
                ServeProjectConfig {
                    model: Some(PathBuf::from("m.so")),
                    log_format: Some("yaml".to_string()),
                    ..ServeProjectConfig::default()
                },
                "log_format",
            ),
            (
                ServeProjectConfig {
                    model: Some(PathBuf::from("m.so")),
                    access_log: Some(false),
                    log_format: Some("json".to_string()),
                    ..ServeProjectConfig::default()
                },
                "--log-format cannot be used with --access-log=false",
            ),
            (
                ServeProjectConfig {
                    model: Some(PathBuf::from("m.so")),
                    access_log: Some(false),
                    access_log_health: Some(true),
                    ..ServeProjectConfig::default()
                },
                "--access-log-health cannot be used with --access-log=false",
            ),
            (
                ServeProjectConfig {
                    model_repository: Some(PathBuf::from("repo")),
                    model_version_policy: Some("latest:0".to_string()),
                    ..ServeProjectConfig::default()
                },
                "model_version_policy",
            ),
            (
                ServeProjectConfig {
                    model: Some(PathBuf::from("m.so")),
                    cors_allow_origin: Some("   ".to_string()),
                    ..ServeProjectConfig::default()
                },
                "cors_allow_origin",
            ),
            (
                ServeProjectConfig {
                    model: Some(PathBuf::from("m.so")),
                    workers: Some(0),
                    ..ServeProjectConfig::default()
                },
                "--workers must be >= 1",
            ),
            (
                ServeProjectConfig {
                    model: Some(PathBuf::from("m.so")),
                    max_body_bytes: Some(0),
                    ..ServeProjectConfig::default()
                },
                "--max-body-bytes must be >= 1",
            ),
            (
                ServeProjectConfig {
                    model_repository: Some(PathBuf::from("repo")),
                    model_control_mode: Some("poll".to_string()),
                    repository_poll_secs: Some(0),
                    ..ServeProjectConfig::default()
                },
                "--repository-poll-secs must be >= 1",
            ),
            (
                ServeProjectConfig {
                    model: Some(PathBuf::from("m.so")),
                    max_batch_size: Some(0),
                    ..ServeProjectConfig::default()
                },
                "--max-batch-size must be >= 1",
            ),
            (
                ServeProjectConfig {
                    model: Some(PathBuf::from("m.so")),
                    max_batch_size: Some(4),
                    preferred_batch_sizes: Some(vec![0]),
                    ..ServeProjectConfig::default()
                },
                "--preferred-batch-size values must be >= 1",
            ),
            (
                ServeProjectConfig {
                    model: Some(PathBuf::from("m.so")),
                    exit_on_error: Some(true),
                    ..ServeProjectConfig::default()
                },
                "--exit-on-error requires --model-repository",
            ),
            (
                ServeProjectConfig {
                    model: Some(PathBuf::from("m.so")),
                    repository_poll_secs: Some(5),
                    ..ServeProjectConfig::default()
                },
                "--repository-poll-secs requires --model-repository",
            ),
            (
                ServeProjectConfig {
                    model_repository: Some(PathBuf::from("repo")),
                    metadata: Some(PathBuf::from("m.json")),
                    ..ServeProjectConfig::default()
                },
                "--metadata cannot be used with --model-repository",
            ),
        ];

        for (serve, expected_substr) in bad_cases {
            let cfg = explicit_project(ProjectConfig {
                serve,
                ..ProjectConfig::default()
            });
            let err = parse_and_resolve_serve(&["castforge", "serve"], Some(&cfg), false)
                .expect_err("expected invalid [serve] config to fail");
            assert!(
                err.to_string().contains(expected_substr),
                "expected `{expected_substr}` in error: {err}"
            );
        }
    }
}
