//! Lowering, distributed, memory, surgery, verification, and preset registrations for
//! [`PassRegistry`].

use super::*;
use crate::passes::*;
use anyhow::Result;

pub(super) fn register_lowering_passes(reg: &mut PassRegistry) {
    reg.register(
        "specialize-shapes",
        "Unified shape specialization, static batch resizing, bucketing, and token pruning",
        |opts| {
            let mut p = OptionParser::new("specialize-shapes", opts);
            let default_dim = p.i64_or(&["default", "?"], 1)?;
            let batch = p.i64_opt(&["batch", "size"])?;
            let buckets = p.string_opt(&["buckets"]);
            let token_prune_ratio = p.f32_opt(&["token_prune_ratio", "prune_ratio"])?;
            let bindings = p.dim_bindings()?;
            p.finish()?;
            Ok(Box::new(SpecializeShapesPass {
                default_dim,
                bindings,
                batch,
                buckets,
                token_prune_ratio,
                preserve_unbound: false,
            }))
        },
    );
    reg.register(
        "optimize-memory",
        "Unified memory pass (mode=all|inplace|zero_copy|remat|offload, min_distance)",
        |opts| {
            let mut p = OptionParser::new("optimize-memory", opts);
            let mode = p.string_opt(&["mode"]).unwrap_or_else(|| {
                if p.has_any(&["min_distance"]) {
                    "remat".to_string()
                } else if p.has_any(&["min_span"]) {
                    "offload".to_string()
                } else {
                    "all".to_string()
                }
            });
            let min_distance = p.usize_or(&["min_distance"], 3)?;
            let min_span = p.usize_or(&["min_span", "min_distance"], 2)?;
            p.finish()?;
            Ok(Box::new(OptimizeMemoryPass {
                mode,
                min_distance,
                min_span,
            }))
        },
    );
    reg.register(
        "rematerialize",
        "Activation rematerialization / checkpointing for long-lived intermediates",
        |opts| {
            let mut p = OptionParser::new("rematerialize", opts);
            let min_distance = p.usize_or(&["min_distance"], 3)?;
            p.finish()?;
            Ok(Box::new(RematerializePass { min_distance }))
        },
    );
    reg.register(
        "offload-activations",
        "Inserts host-device DRAM offload markers on long-lived activations",
        |opts| {
            let mut p = OptionParser::new("offload-activations", opts);
            let min_span = p.usize_or(&["min_span", "min_distance"], 2)?;
            p.finish()?;
            Ok(Box::new(OffloadActivationsPass { min_span }))
        },
    );
    reg.register(
        "shard-distributed",
        "Unified distributed parallelism (TP, Ring-CP, PP, FSDP, EP, streams, & reverse VJP)",
        |opts| {
            let mut p = OptionParser::new("shard-distributed", opts);
            let learning_rate = p.f32_or(&["lr", "learning_rate"], 0.0)?;
            let mode = p.string_opt(&["mode"]).unwrap_or_else(|| {
                if p.has_any(&["lr", "learning_rate"]) {
                    "autodiff".to_string()
                } else if p.has_any(&["ring_size"]) {
                    "ring_cp".to_string()
                } else if p.has_any(&["stages", "microbatches", "schedule"]) {
                    "pp".to_string()
                } else if p.has_any(&["streams", "num_streams"]) {
                    "streams".to_string()
                } else {
                    "tp".to_string()
                }
            });
            let devices = p.usize_or(&["devices", "num_devices"], 2)?;
            let ring_size = p.usize_or(&["ring_size", "devices"], 4)?;
            let coalesce = p.bool_or(
                &["coalesce"],
                !matches!(mode.as_str(), "autodiff" | "vjp" | "sgd"),
            )?;
            let stages = p.usize_or(&["stages"], 2)?;
            let microbatches = p.usize_or(&["microbatches"], 4)?;
            let schedule = p.string_or(&["schedule"], "1f1b");
            let streams = p.usize_or(&["streams", "num_streams"], 2)?;
            p.finish()?;
            Ok(Box::new(ShardDistributedPass {
                mode,
                devices,
                ring_size,
                coalesce,
                stages,
                microbatches,
                schedule,
                streams,
                learning_rate,
            }))
        },
    );
    reg.register(
        "autodiff",
        "Reverse-mode automatic differentiation (VJP backward graph + SGD/AdamW update)",
        |opts| {
            let mut p = OptionParser::new("autodiff", opts);
            let learning_rate = p.f32_or(&["lr", "learning_rate"], 0.0)?;
            let optimizer = p.string_or(&["optimizer", "opt"], "sgd");
            let weight_decay = p.f32_or(&["weight_decay", "wd"], 0.01)?;
            p.finish()?;
            Ok(Box::new(AutodiffPass {
                learning_rate,
                optimizer,
                weight_decay,
            }))
        },
    );
    reg.register(
        "coalesce-all-reduce",
        "Coalesces adjacent all_reduce ops and annotates compute-communication overlap",
        |opts| {
            OptionParser::new("coalesce-all-reduce", opts).finish()?;
            Ok(Box::new(CoalesceAllReducePass))
        },
    );
    reg.register(
        "schedule-loops",
        "Unified loop schedule, conv-to-gemm & tensor-core pass (tile, permute, unroll, max_n)",
        |opts| {
            let mut p = OptionParser::new("schedule-loops", opts);
            let tile_is_mma = p
                .peek("tile")
                .is_some_and(|t| t.contains('x') || t.contains('X'));
            let tile_size = if tile_is_mma {
                p.usize_or(&["size", "tile_size"], 16)?
            } else {
                p.usize_or(&["size", "tile_size", "tile"], 16)?
            };
            let l2_tile = p.usize_or(&["l2_size", "l2_tile"], 0)?;
            let reg_tile = p.usize_or(&["reg_tile"], 0)?;
            let order = p.string_or(&["order"], "mkn");
            let collapse = p.bool_or(&["collapse"], false)?;
            let skew = p.bool_or(&["skew"], false)?;
            let unroll_factor = p.usize_or(&["factor", "unroll"], 4)?;
            let prefetch = p.usize_or(&["prefetch"], 0)?;
            let split_k = p.usize_or(&["split_k"], 1)?;
            let double_buffer = p.bool_or(&["double_buffer"], false)?;
            let isa = p.string_or(&["isa"], "avx2");
            let default_w = match isa.to_ascii_lowercase().as_str() {
                "avx512" | "avx-512" | "avx512f" => 16,
                "neon" | "aarch64" | "arm64" | "wasm" | "wasm32" | "simd128" => 4,
                _ => 8,
            };
            let vector_width = p.usize_or(&["width"], default_w)?;
            let parallel = p.bool_or(&["parallel"], true)?;
            let align = p.i64_or(&["align", "multiple"], 8)?;
            let tensor_cores = p
                .string_opt(&["tensor_cores", "arch"])
                .filter(|s| s != "none" && !s.is_empty());
            let mma_tile = if tile_is_mma {
                p.mma_tile_or(&["mma_tile", "tile"], (16, 16, 16))?
            } else {
                p.mma_tile_or(&["mma_tile"], (16, 16, 16))?
            };
            let max_n = p.i64_opt(&["max_n", "limit"])?;
            let lower_conv = p.bool_or(&["lower_conv"], false)?;
            let warp_specialized = p.bool_or(&["warp_specialized"], false)?;
            let tmem_columns = p.usize_or(&["tmem_columns"], 512)?;
            p.finish()?;
            Ok(Box::new(ScheduleLoopsPass {
                tile_size,
                l2_tile,
                reg_tile,
                order,
                collapse,
                skew,
                unroll_factor,
                prefetch,
                split_k,
                double_buffer,
                isa,
                vector_width,
                parallel,
                align,
                tensor_cores,
                mma_tile,
                max_n,
                lower_conv,
                warp_specialized,
                tmem_columns,
            }))
        },
    );
    reg.register(
        "lower-conv-to-gemm",
        "Lowers 1x1 NHWC 2D convolutions into reshape + dot_general GEMMs",
        |opts| {
            OptionParser::new("lower-conv-to-gemm", opts).finish()?;
            Ok(Box::new(LowerConvToGemmPass))
        },
    );
    reg.register(
        "split-large-gemm",
        "Splits wide dot_general RHS weights along N into cache-friendly chunks",
        |opts| {
            let mut p = OptionParser::new("split-large-gemm", opts);
            let max_n = p.i64_or(&["max_n", "limit"], 2)?;
            p.finish()?;
            Ok(Box::new(SplitLargeGemmPass { max_n }))
        },
    );
    reg.register(
        "normalize-ir",
        "Unified IR normalization, subgraph outlining/inlining/extraction, freezing & tapping",
        |opts| {
            let mut p = OptionParser::new("normalize-ir", opts);
            let target = p.string_or(&["target", "output"], "");
            let stop_at = p.string_or(&["stop_at", "inputs"], "");
            let max_ops = p.usize_opt(&["max_ops"])?;
            let keep_op = p.string_or(&["keep_op"], "");
            let inline_flag = p.bool_or(&["inline"], false)?;
            let outline_flag = p.bool_or(&["outline"], false)?;
            let mode = p.string_opt(&["mode"]).or_else(|| {
                if inline_flag {
                    Some("inline".to_string())
                } else if outline_flag {
                    Some("outline".to_string())
                } else if max_ops.is_some() || !keep_op.is_empty() {
                    Some("reduce".to_string())
                } else if !target.is_empty() || !stop_at.is_empty() {
                    Some("extract".to_string())
                } else {
                    None
                }
            });
            let dedup_default = matches!(
                mode.as_deref(),
                Some("outline" | "all" | "gemm" | "composites" | "dedup")
            );
            let dedup = p.bool_or(&["dedup"], dedup_default)?;
            let first = p.string_or(&["first"], "");
            let second = p.string_or(&["second"], "");
            let entry_name = p.string_or(&["entry", "name"], "composed_main");
            let repeat = p.usize_or(&["repeat", "count"], 0)?;
            let rename_op = p.string_opt(&["rename_op"]);
            let annotate_op = p.string_opt(&["annotate_op", "set_attr"]);
            let unfreeze =
                p.bool_or(&["unfreeze", "parameterize"], false)? || p.has_any(&["min_elements"]);
            let freeze = p.bool_or(&["freeze"], false)? || p.has_any(&["args", "value"]);
            let args = p.string_or(&["args"], "");
            let value = p.f64_or(&["value"], 0.5)?;
            let min_elements = p.usize_or(&["min_elements"], 2)?;
            let tap = p.string_opt(&["tap", "values", "targets"]);
            let ssa = p.bool_or(&["ssa"], p.has_any(&["prefix"]))?;
            let prefix = p.string_or(&["prefix"], "v");
            let debuginfo = p.bool_or(&["debuginfo"], false)?;
            let attributes = p.bool_or(&["attributes"], false)?;
            p.finish()?;
            Ok(Box::new(NormalizeIrPass {
                mode,
                dedup,
                first,
                second,
                entry_name,
                repeat,
                target,
                stop_at,
                max_ops,
                keep_op,
                rename_op,
                annotate_op,
                freeze,
                unfreeze,
                args,
                value,
                min_elements,
                tap,
                ssa,
                prefix,
                debuginfo,
                attributes,
            }))
        },
    );
    reg.register(
        "inline-calls",
        "Inlines func.call sites by cloning callee body operations into the caller",
        |opts| {
            OptionParser::new("inline-calls", opts).finish()?;
            Ok(Box::new(InlineCallsPass))
        },
    );
    reg.register(
        "outline-subgraphs",
        "Outlines composite/GEMM ops into reusable private functions and deduplicates",
        |opts| {
            let mut p = OptionParser::new("outline-subgraphs", opts);
            let mode = p.string_or(&["mode"], "all");
            let dedup = p.bool_or(&["dedup"], true)?;
            let first = p.string_or(&["first"], "");
            let second = p.string_or(&["second"], "");
            let entry_name = p.string_or(&["entry", "name"], "composed_main");
            let repeat = p.usize_or(&["repeat", "count"], 1)?;
            let target = p.string_or(&["target", "output"], "");
            let stop_at = p.string_or(&["stop_at", "inputs"], "");
            let max_ops = p.usize_opt(&["max_ops"])?;
            let keep_op = p.string_or(&["keep_op"], "");
            p.finish()?;
            Ok(Box::new(OutlineSubgraphsPass {
                mode,
                dedup,
                first,
                second,
                entry_name,
                repeat,
                target,
                stop_at,
                max_ops,
                keep_op,
            }))
        },
    );
    reg.register(
        "extract-subgraph",
        "Slices the backward dependency cone of target SSA values",
        |opts| {
            let mut p = OptionParser::new("extract-subgraph", opts);
            let target = p.string_or(&["target", "output"], "");
            let stop_at = p.string_or(&["stop_at", "inputs"], "");
            let max_ops = p.usize_opt(&["max_ops"])?;
            let keep_op = p.string_or(&["keep_op"], "");
            p.finish()?;
            Ok(Box::new(ExtractSubgraphPass {
                target,
                stop_at,
                max_ops,
                keep_op,
            }))
        },
    );
    reg.register(
        "reduce-ir",
        "Delta-debugging IR reducer (truncates function body to max_ops or keep_op)",
        |opts| {
            let mut p = OptionParser::new("reduce-ir", opts);
            let max_ops = p.usize_or(&["max_ops"], 2)?;
            let keep_op = p.string_or(&["keep_op"], "");
            p.finish()?;
            Ok(Box::new(ReduceIrPass { max_ops, keep_op }))
        },
    );
    reg.register(
        "verify-ir",
        "Unified IR verifier, structural hasher, equivalence, sanitizer, bisection & profiling",
        |opts| {
            let mut p = OptionParser::new("verify-ir", opts);
            let sanitize = p.bool_or(&["sanitize"], p.has_any(&["clamp_max", "eps"]))?;
            let clamp_max = p.f64_or(&["clamp_max"], 65504.0)?;
            let eps = p.f64_or(&["eps"], 1e-6)?;
            let instrument = p.bool_or(&["instrument"], p.has_any(&["filter", "ops"]))?;
            let profile = p.bool_or(&["profile", "stats"], p.has_any(&["ridge"]))?;
            let filter = p.string_or(&["filter", "ops"], "gemm");
            let ridge_flops_per_byte = p.f64_or(&["ridge"], 10.0)?;
            let shapes = p.bool_or(&["shapes"], true)?;
            let equiv = p.bool_or(&["equiv"], !sanitize && !instrument)?;
            let tolerance = p.f64_or(&["tol", "tolerance"], 1e-4)?;
            let hash = p.bool_or(&["hash"], !sanitize && !instrument)?;
            let bisect_limit = p.usize_opt(&["bisect", "limit"])?;
            p.finish()?;
            Ok(Box::new(VerifyIrPass {
                shapes,
                equiv,
                tolerance,
                hash,
                bisect_limit,
                sanitize,
                clamp_max,
                eps,
                profile,
                instrument,
                filter,
                ridge_flops_per_byte,
            }))
        },
    );
    reg.register(
        "sanitize-numerics",
        "Inserts FP16/BF16 finite clamps and non-zero division guards",
        |opts| {
            let mut p = OptionParser::new("sanitize-numerics", opts);
            let clamp_max = p.f64_or(&["clamp_max"], 65504.0)?;
            let eps = p.f64_or(&["eps"], 1e-6)?;
            let stride = p.usize_or(&["stride"], 1)?.max(1);
            let check_all_floats = p.bool_or(&["all"], false)?;
            p.finish()?;
            Ok(Box::new(SanitizeNumericsPass {
                clamp_max,
                eps,
                stride,
                check_all_floats,
            }))
        },
    );
    reg.register(
        "instrument-profiling",
        "Wraps target ops in castforge.profile_region timing markers",
        |opts| {
            let mut p = OptionParser::new("instrument-profiling", opts);
            let filter = p.string_or(&["filter", "ops"], "gemm");
            p.finish()?;
            Ok(Box::new(InstrumentProfilingPass { filter }))
        },
    );
    reg.register(
        "O1",
        "Preset O1: Inlining, simplify-algebraic, LICM, GVN, fold-views, canonicalize, dce",
        |opts| {
            OptionParser::new("O1", opts).finish()?;
            Ok(Box::new(OptO1Pass))
        },
    );
    reg.register(
        "O2",
        "Preset O2: O1 + LoRA/BatchNorm weight folding + unified Transformer/GEMM fusions",
        |opts| {
            OptionParser::new("O2", opts).finish()?;
            Ok(Box::new(OptO2Pass))
        },
    );
    reg.register(
        "O3",
        "Preset O3: Shape specialization + O2 + MoE/FMA/zero-copy + weight packing + arena",
        |opts| Ok(Box::new(build_o3_preset("O3", opts)?)),
    );
    reg.register(
        "sink-transposes",
        "Sinks sole-use transposes past elementwise ops and right-aligned broadcasts",
        |opts| {
            OptionParser::new("sink-transposes", opts).finish()?;
            Ok(Box::new(SinkTransposesPass))
        },
    );
    reg.register(
        "flatten-elementwise",
        "Flattens high-rank elementwise chains to 1D tensors and folds interior reshapes",
        |opts| {
            OptionParser::new("flatten-elementwise", opts).finish()?;
            Ok(Box::new(FlattenElementwisePass))
        },
    );
    reg.register(
        "fuse-reshape-epilogue",
        "Commutes elementwise epilogues across reshape to enable matmul-epilogue fusion",
        |opts| {
            OptionParser::new("fuse-reshape-epilogue", opts).finish()?;
            Ok(Box::new(FuseReshapeEpiloguePass))
        },
    );
    reg.register(
        "promote-narrow-accumulators",
        "Marks narrow-float GEMM/conv/reduce ops to accumulate in f32 with epilogue downcast",
        |opts| {
            OptionParser::new("promote-narrow-accumulators", opts).finish()?;
            Ok(Box::new(PromoteNarrowAccumulatorsPass))
        },
    );
    reg.register(
        "optimize-serving",
        "Unified serving pass (mode=all|layout|precision|kv)",
        |opts| {
            let mut p = OptionParser::new("optimize-serving", opts);
            let mode = p.string_or(&["mode"], "all");
            p.finish()?;
            Ok(Box::new(OptimizeServingPass { mode }))
        },
    );
}

fn build_o3_preset(preset_name: &'static str, opts: &PassOptions) -> Result<OptO3Pass> {
    let mut p = OptionParser::new(preset_name, opts);
    let default_dim = p.i64_or(&["default", "?"], 1)?;
    let bindings = p.dim_bindings()?;
    p.finish()?;
    Ok(OptO3Pass {
        preset_name,
        default_dim,
        bindings,
    })
}
