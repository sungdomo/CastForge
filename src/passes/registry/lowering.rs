//! Lowering, distributed, memory, surgery, verification, and preset registrations for
//! [`PassRegistry`].

use super::*;
use crate::passes::*;
use indexmap::IndexMap;

pub(super) fn register_lowering_passes(reg: &mut PassRegistry) {
    reg.register(
        "specialize-shapes",
        "Unified shape specialization, static batch resizing, bucketing, and token pruning",
        |opts| {
            let mut default_dim = 1i64;
            let mut bindings = IndexMap::new();
            let batch = options::opt_parse(opts, &["batch", "size"]);
            let buckets = options::opt_string(opts, &["buckets"]);
            let token_prune_ratio = options::opt_parse(opts, &["token_prune_ratio", "prune_ratio"]);
            for (k, v) in opts {
                if matches!(
                    k.as_str(),
                    "batch" | "size" | "buckets" | "token_prune_ratio" | "prune_ratio"
                ) {
                    continue;
                }
                if let Ok(n) = v.parse::<i64>() {
                    if k == "default" || k == "?" {
                        default_dim = n;
                    } else {
                        bindings.insert(k.clone(), n);
                    }
                }
            }
            Ok(Box::new(SpecializeShapesPass {
                default_dim,
                bindings,
                batch,
                buckets,
                token_prune_ratio,
            }))
        },
    );
    reg.register(
        "optimize-memory",
        "Unified memory pass (mode=all|inplace|zero_copy|remat|offload, min_distance)",
        |opts| {
            let mode = options::string_or_else(opts, &["mode"], || {
                if opts.contains_key("min_distance") {
                    "remat".to_string()
                } else if opts.contains_key("min_span") {
                    "offload".to_string()
                } else {
                    "all".to_string()
                }
            });
            let min_distance = options::parse_or(opts, &["min_distance"], 3);
            let min_span = options::parse_or(opts, &["min_span", "min_distance"], 2);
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
            let min_distance = options::parse_or(opts, &["min_distance"], 3);
            Ok(Box::new(RematerializePass { min_distance }))
        },
    );
    reg.register(
        "offload-activations",
        "Inserts host-device DRAM offload markers on long-lived activations",
        |opts| {
            let min_span = options::parse_or(opts, &["min_span", "min_distance"], 2);
            Ok(Box::new(OffloadActivationsPass { min_span }))
        },
    );
    reg.register(
        "shard-distributed",
        "Unified distributed parallelism (TP, Ring-CP, PP, FSDP, EP, streams, & reverse VJP)",
        |opts| {
            let learning_rate = options::parse_or(opts, &["lr", "learning_rate"], 0.0);
            let mode = options::string_or_else(opts, &["mode"], || {
                if opts.contains_key("lr") || opts.contains_key("learning_rate") {
                    "autodiff".to_string()
                } else if opts.contains_key("ring_size") {
                    "ring_cp".to_string()
                } else if opts.contains_key("stages")
                    || opts.contains_key("microbatches")
                    || opts.contains_key("schedule")
                {
                    "pp".to_string()
                } else if opts.contains_key("streams") || opts.contains_key("num_streams") {
                    "streams".to_string()
                } else {
                    "tp".to_string()
                }
            });
            let devices = options::parse_or(opts, &["devices", "num_devices"], 2);
            let ring_size = options::parse_or(opts, &["ring_size", "devices"], 4);
            let coalesce = options::bool_not_false_or_0(
                opts,
                &["coalesce"],
                !matches!(mode.as_str(), "autodiff" | "vjp" | "sgd"),
            );
            let stages = options::parse_or(opts, &["stages"], 2);
            let microbatches = options::parse_or(opts, &["microbatches"], 4);
            let schedule = options::string_or(opts, &["schedule"], "1f1b");
            let streams = options::parse_or(opts, &["streams", "num_streams"], 2);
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
            let learning_rate = options::parse_or(opts, &["lr", "learning_rate"], 0.0);
            let optimizer = options::string_or(opts, &["optimizer", "opt"], "sgd");
            let weight_decay = options::parse_or(opts, &["weight_decay", "wd"], 0.01);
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
        |_opts| Ok(Box::new(CoalesceAllReducePass)),
    );
    reg.register(
        "schedule-loops",
        "Unified loop schedule, conv-to-gemm & tensor-core pass (tile, permute, unroll, max_n)",
        |opts| {
            let tile_size = options::raw(opts, &["size", "tile_size"])
                .or_else(|| options::raw(opts, &["tile"]).filter(|t| !t.contains('x')))
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(16);
            let l2_tile = options::parse_or(opts, &["l2_size", "l2_tile"], 0);
            let reg_tile = options::parse_or(opts, &["reg_tile"], 0);
            let order = options::string_or(opts, &["order"], "mkn");
            let collapse = options::bool_true_or_1(opts, &["collapse"], false);
            let skew = options::bool_true_or_1(opts, &["skew"], false);
            let unroll_factor = options::parse_or(opts, &["factor", "unroll"], 4);
            let prefetch = options::parse_or(opts, &["prefetch"], 0);
            let split_k = options::parse_or(opts, &["split_k"], 1);
            let double_buffer = options::bool_true_or_1(opts, &["double_buffer"], false);
            let isa = options::string_or(opts, &["isa"], "avx2");
            let default_w = match isa.to_ascii_lowercase().as_str() {
                "avx512" | "avx-512" | "avx512f" => 16,
                "neon" | "aarch64" | "arm64" | "wasm" | "wasm32" | "simd128" => 4,
                _ => 8,
            };
            let vector_width = options::parse_or(opts, &["width"], default_w);
            let parallel = options::bool_true_or_1(opts, &["parallel"], true);
            let align = options::parse_or(opts, &["align", "multiple"], 8);
            let tensor_cores = options::opt_string(opts, &["tensor_cores", "arch"])
                .filter(|s| s != "none" && !s.is_empty());
            let mma_tile = options::raw(opts, &["mma_tile"])
                .or_else(|| options::raw(opts, &["tile"]).filter(|t| t.contains('x')))
                .map(|t| {
                    let parts: Vec<i64> =
                        t.split('x').filter_map(|p| p.parse::<i64>().ok()).collect();
                    if parts.len() == 3 {
                        (parts[0], parts[1], parts[2])
                    } else {
                        (16, 16, 16)
                    }
                })
                .unwrap_or((16, 16, 16));
            let max_n = options::opt_parse(opts, &["max_n", "limit"]);
            let lower_conv = options::bool_true_or_1(opts, &["lower_conv"], false);
            let warp_specialized = options::bool_true_or_1(opts, &["warp_specialized"], false);
            let tmem_columns = options::parse_or(opts, &["tmem_columns"], 512);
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
        |_opts| Ok(Box::new(LowerConvToGemmPass)),
    );
    reg.register(
        "split-large-gemm",
        "Splits wide dot_general RHS weights along N into cache-friendly chunks",
        |opts| {
            let max_n = options::parse_or(opts, &["max_n", "limit"], 2);
            Ok(Box::new(SplitLargeGemmPass { max_n }))
        },
    );
    reg.register(
        "normalize-ir",
        "Unified IR normalization, subgraph outlining/inlining/extraction, freezing & tapping",
        |opts| {
            let options::SubgraphOptions {
                target,
                stop_at,
                max_ops,
                keep_op,
            } = options::subgraph_options(opts);
            let mode = options::opt_string(opts, &["mode"]).or_else(|| {
                if options::bool_true_or_1(opts, &["inline"], false) {
                    Some("inline".to_string())
                } else if options::bool_true_or_1(opts, &["outline"], false) {
                    Some("outline".to_string())
                } else if max_ops.is_some() || !keep_op.is_empty() {
                    Some("reduce".to_string())
                } else if !target.is_empty() || !stop_at.is_empty() {
                    Some("extract".to_string())
                } else {
                    None
                }
            });
            let dedup = options::bool_not_false_or_0(
                opts,
                &["dedup"],
                matches!(
                    mode.as_deref(),
                    Some("outline" | "all" | "gemm" | "composites" | "dedup")
                ),
            );
            let first = options::string_or_empty(opts, &["first"]);
            let second = options::string_or_empty(opts, &["second"]);
            let entry_name = options::string_or(opts, &["entry", "name"], "composed_main");
            let repeat = options::parse_or(opts, &["repeat", "count"], 0);
            let rename_op = options::opt_string(opts, &["rename_op"]);
            let annotate_op = options::opt_string(opts, &["annotate_op", "set_attr"]);
            let unfreeze = options::bool_true_or_1(opts, &["unfreeze", "parameterize"], false)
                || opts.contains_key("min_elements");
            let freeze = options::bool_true_or_1(opts, &["freeze"], false)
                || opts.contains_key("args")
                || opts.contains_key("value");
            let args = options::string_or_empty(opts, &["args"]);
            let value = options::parse_or(opts, &["value"], 0.5);
            let min_elements = options::parse_or(opts, &["min_elements"], 2);
            let tap = options::opt_string(opts, &["tap", "values", "targets"]);
            let ssa = options::bool_true_or_1(opts, &["ssa"], opts.contains_key("prefix"));
            let prefix = options::string_or(opts, &["prefix"], "v");
            let debuginfo = options::bool_true_or_1(opts, &["debuginfo"], false);
            let attributes = options::bool_true_or_1(opts, &["attributes"], false);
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
        |_opts| Ok(Box::new(InlineCallsPass)),
    );
    reg.register(
        "outline-subgraphs",
        "Outlines composite/GEMM ops into reusable private functions and deduplicates",
        |opts| {
            let mode = options::string_or(opts, &["mode"], "all");
            let dedup = options::bool_not_false_or_0(opts, &["dedup"], true);
            let first = options::string_or_empty(opts, &["first"]);
            let second = options::string_or_empty(opts, &["second"]);
            let entry_name = options::string_or(opts, &["entry", "name"], "composed_main");
            let repeat = options::parse_or(opts, &["repeat", "count"], 1);
            let options::SubgraphOptions {
                target,
                stop_at,
                max_ops,
                keep_op,
            } = options::subgraph_options(opts);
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
            let options::SubgraphOptions {
                target,
                stop_at,
                max_ops,
                keep_op,
            } = options::subgraph_options(opts);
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
            let max_ops = options::parse_or(opts, &["max_ops"], 2);
            let keep_op = options::string_or_empty(opts, &["keep_op"]);
            Ok(Box::new(ReduceIrPass { max_ops, keep_op }))
        },
    );
    reg.register(
        "verify-ir",
        "Unified IR verifier, structural hasher, equivalence, sanitizer, bisection & profiling",
        |opts| {
            let sanitize = options::bool_true_or_1(
                opts,
                &["sanitize"],
                opts.contains_key("clamp_max") || opts.contains_key("eps"),
            );
            let clamp_max = options::parse_or(opts, &["clamp_max"], 65504.0);
            let eps = options::parse_or(opts, &["eps"], 1e-6);
            let instrument = options::bool_true_or_1(
                opts,
                &["instrument"],
                opts.contains_key("filter") || opts.contains_key("ops"),
            );
            let profile = options::bool_not_false_or_0(
                opts,
                &["profile", "stats"],
                opts.contains_key("ridge"),
            );
            let filter = options::string_or(opts, &["filter", "ops"], "gemm");
            let ridge_flops_per_byte = options::parse_or(opts, &["ridge"], 10.0);
            let shapes = options::bool_not_false_or_0(opts, &["shapes"], true);
            let equiv = options::bool_not_false_or_0(opts, &["equiv"], !sanitize && !instrument);
            let tolerance = options::parse_or(opts, &["tol", "tolerance"], 1e-4);
            let hash = options::bool_not_false_or_0(opts, &["hash"], !sanitize && !instrument);
            let bisect_limit = options::opt_parse(opts, &["bisect", "limit"]);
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
            let clamp_max = options::parse_or(opts, &["clamp_max"], 65504.0);
            let eps = options::parse_or(opts, &["eps"], 1e-6);
            let stride = options::parse_or(opts, &["stride"], 1usize).max(1);
            let check_all_floats = options::bool_true_1_or_yes(opts, &["all"], false);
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
            let filter = options::string_or(opts, &["filter", "ops"], "gemm");
            Ok(Box::new(InstrumentProfilingPass { filter }))
        },
    );
    reg.register(
        "O1",
        "Preset O1: Inlining, simplify-algebraic, LICM, GVN, fold-views, canonicalize, dce",
        |_opts| Ok(Box::new(OptO1Pass)),
    );
    reg.register(
        "O2",
        "Preset O2: O1 + LoRA/BatchNorm weight folding + unified Transformer/GEMM fusions",
        |_opts| Ok(Box::new(OptO2Pass)),
    );
    reg.register(
        "O3",
        "Preset O3: Shape specialization + O2 + MoE/FMA/zero-copy + weight packing + arena",
        |opts| Ok(Box::new(build_o3_preset("O3", opts))),
    );
    reg.register(
        "sink-transposes",
        "Sinks sole-use transposes past elementwise ops and right-aligned broadcasts",
        |_opts| Ok(Box::new(SinkTransposesPass)),
    );
    reg.register(
        "flatten-elementwise",
        "Flattens high-rank elementwise chains to 1D tensors and folds interior reshapes",
        |_opts| Ok(Box::new(FlattenElementwisePass)),
    );
    reg.register(
        "fuse-reshape-epilogue",
        "Commutes elementwise epilogues across reshape to enable matmul-epilogue fusion",
        |_opts| Ok(Box::new(FuseReshapeEpiloguePass)),
    );
    reg.register(
        "promote-narrow-accumulators",
        "Marks narrow-float GEMM/conv/reduce ops to accumulate in f32 with epilogue downcast",
        |_opts| Ok(Box::new(PromoteNarrowAccumulatorsPass)),
    );
    reg.register(
        "optimize-serving",
        "Unified serving pass (mode=all|layout|precision|kv)",
        |opts| {
            let mode = options::string_or(opts, &["mode"], "all");
            Ok(Box::new(OptimizeServingPass { mode }))
        },
    );
}

fn build_o3_preset(preset_name: &'static str, opts: &PassOptions) -> OptO3Pass {
    let mut default_dim = 1i64;
    let mut bindings = IndexMap::new();
    for (k, v) in opts {
        if let Ok(n) = v.parse::<i64>() {
            if k == "default" || k == "?" {
                default_dim = n;
            } else {
                bindings.insert(k.clone(), n);
            }
        }
    }
    OptO3Pass {
        preset_name,
        default_dim,
        bindings,
    }
}
