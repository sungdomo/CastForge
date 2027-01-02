//! Built-in [`PassRegistry`] family pass factory registrations.

use super::*;
use crate::passes::*;

impl Default for PassRegistry {
    fn default() -> Self {
        Self::with_builtin_passes()
    }
}

impl PassRegistry {
    /// Create a registry pre-populated with all built-in single-traversal CastForge passes and
    /// `O1`/`O2`/`O3` optimization presets.
    pub fn with_builtin_passes() -> Self {
        let mut reg = Self::new();
        reg.register(
            "dce",
            "Dead Code Elimination (removes unused pure SSA ops and dead private symbols)",
            |opts| {
                let mut p = OptionParser::new("dce", opts);
                let include_symbols = p.bool_or(&["symbols"], true)?;
                p.finish()?;
                Ok(Box::new(DeadCodeEliminationPass { include_symbols }))
            },
        );
        reg.register(
            "cse",
            "Unified CSE, dominator-aware GVN, LICM, and entry constant hoisting",
            |opts| {
                let mut p = OptionParser::new("cse", opts);
                let gvn = p.bool_or(&["gvn"], true)?;
                let hoist_constants = p.bool_or(&["hoist_constants", "hoist"], false)?;
                let licm = p.bool_or(&["licm"], true)?;
                p.finish()?;
                Ok(Box::new(CsePass {
                    gvn,
                    hoist_constants,
                    licm,
                }))
            },
        );
        reg.register(
            "fold-views",
            "Unified folding of transpose, reshape, broadcast, slice/concat, convert, and layout",
            |opts| {
                let mut p = OptionParser::new("fold-views", opts);
                let layout = p.string_opt(&["layout", "target"]);
                let propagate = p.bool_or(&["propagate"], false)?;
                p.finish()?;
                Ok(Box::new(FoldViewsPass { layout, propagate }))
            },
        );
        reg.register(
            "simplify-algebraic",
            "Unified constant folding, SCCP, algebraic identities, e-graph factoring & FMA",
            |opts| {
                let mut p = OptionParser::new("simplify-algebraic", opts);
                let fold_constants = p.bool_or(&["fold_constants", "constants"], true)?;
                let include_conditional = p.bool_or(&["conditional"], true)?;
                let mode = p.string_opt(&["mode"]);
                let const_only = matches!(mode.as_deref(), Some("constants" | "fold"));
                let egraph = p.bool_or(&["egraph"], !const_only)?;
                let fuse_fma = p.bool_or(&["fuse_fma"], !const_only)?;
                p.finish()?;
                Ok(Box::new(SimplifyAlgebraicPass {
                    fold_constants,
                    include_conditional,
                    egraph,
                    fuse_fma,
                }))
            },
        );
        reg.register(
            "quantize",
            "Unified quantization & precision (weight|awq|fp8|nvfp4|f16|bf16|w8a8|smooth|hadamard)",
            |opts| {
                let mut p = OptionParser::new("quantize", opts);
                let scheme = p
                    .string_opt(&["scheme", "mode", "dtype"])
                    .unwrap_or_else(|| {
                        if p.has_any(&["alpha"]) {
                            "smoothquant".to_string()
                        } else if p.has_any(&["salient_ratio"]) {
                            "awq".to_string()
                        } else if p.has_any(&["group_size", "awq_salient"]) {
                            "groupwise".to_string()
                        } else if p.has_any(&["format", "mxfp8"]) {
                            "fp8".to_string()
                        } else if p.has_any(&[
                            "samples",
                            "num_samples",
                            "calibration_data",
                            "observer",
                            "percentile",
                        ]) {
                            "w8a8".to_string()
                        } else if p.has_any(&["block_size"]) && !p.has_any(&["bits"]) {
                            "hadamard".to_string()
                        } else {
                            "weight".to_string()
                        }
                    });
                let default_bits = if matches!(
                    scheme.as_str(),
                    "groupwise" | "awq" | "gptq" | "fp4" | "mxfp4" | "nvfp4"
                ) {
                    4
                } else {
                    8
                };
                let bits = p.u8_or(&["bits"], default_bits)?;
                let min_elements = p.usize_or(&["min_elements"], 2)?;
                let group_size = p.usize_or(&["group_size", "group"], 32)?;
                let awq_salient = p.bool_or(&["awq_salient"], true)?;
                let salient_ratio = p.f32_or(&["salient_ratio"], 0.01)?;
                let format = p.string_or(&["format", "dtype"], "e4m3");
                let mxfp8 = p.bool_or(&["mxfp8"], true)?;
                let block_size = p.usize_or(&["block_size", "size"], 32)?;
                let samples = p.usize_or(&["samples", "num_samples"], 4)?;
                let alpha = p.f32_or(&["alpha"], 0.5)?;
                let hadamard = p.bool_or(&["hadamard"], false)?;
                let calibration_data_opt = p.string_opt(&["calibration_data"]);
                let calibration_data = calibration_data_opt
                    .as_deref()
                    .map(parse_calibration_data_option)
                    .unwrap_or_default();
                if calibration_data_opt.is_some() && !QuantizePass::is_calibrating_scheme(&scheme) {
                    anyhow::bail!(
                        "quantize: option `calibration_data` is not supported for scheme \
                         `{scheme}`; valid calibrating schemes are `w8a8`, `calibrate`, \
                         `static`, `smoothquant`, and `smooth`"
                    );
                }
                let observer = p.enum_or(
                    &["observer"],
                    CalibrationObserver::MinMax,
                    "minmax, percentile, or entropy",
                    CalibrationObserver::parse,
                )?;
                let percentile = p.f64_or(&["percentile"], 99.9)?;
                if !(0.0 < percentile && percentile <= 100.0) {
                    anyhow::bail!(
                        "quantize: invalid value `{percentile}` for option `percentile` \
                         (expected a number in (0, 100])"
                    );
                }
                let filter = QuantizeFilter::from_option_parser(&mut p);
                p.finish()?;
                Ok(Box::new(QuantizePass {
                    scheme,
                    bits,
                    min_elements,
                    group_size,
                    awq_salient,
                    salient_ratio,
                    format,
                    mxfp8,
                    block_size,
                    samples,
                    alpha,
                    hadamard,
                    calibration_data,
                    observer,
                    percentile,
                    filter,
                    quiet: false,
                }))
            },
        );
        reg.register(
            "merge-weights",
            "Unified model merging & adapter baking (method=linear|slerp|ties|dare|lora)",
            |opts| {
                let mut p = OptionParser::new("merge-weights", opts);
                let method = p.string_opt(&["method"]).unwrap_or_else(|| {
                    if p.has_any(&["alpha"]) {
                        "lora".to_string()
                    } else if p.has_any(&["lambda", "drop_rate"]) {
                        "dare".to_string()
                    } else {
                        "linear".to_string()
                    }
                });
                let t = p.f32_or(&["t"], 0.5)?;
                let alpha = p.f32_or(&["alpha"], 1.0)?;
                let lambda = p.f32_or(&["lambda"], 1.0)?;
                let drop_rate = p.f32_or(&["drop_rate"], 0.0)?;
                p.finish()?;
                Ok(Box::new(MergeWeightsPass {
                    method,
                    t,
                    alpha,
                    lambda,
                    drop_rate,
                }))
            },
        );
        reg.register(
            "fold-weights",
            "Unified weight folding, SIMD pre-packing, SafeTensors externalization & pruning",
            |opts| {
                let mut p = OptionParser::new("fold-weights", opts);
                let inline = p.bool_or(&["inline"], false)?;
                let mode = p.string_opt(&["mode", "kind"]).unwrap_or_else(|| {
                    if inline {
                        "inline".to_string()
                    } else if p.has_any(&["sparsity"]) {
                        "structured".to_string()
                    } else if p.has_any(&["min_elements"]) {
                        "externalize".to_string()
                    } else {
                        "batchnorm".to_string()
                    }
                });
                let min_elements = p.usize_or(&["min_elements"], 2)?;
                let sparsity = p.f32_or(&["sparsity"], 0.5)?;
                p.finish()?;
                Ok(Box::new(FoldWeightsPass {
                    mode,
                    min_elements,
                    inline,
                    sparsity,
                }))
            },
        );
        reg.register(
            "prune-weights",
            "Compile-time weight pruning (mode=structured|2to4|activation_sparse, sparsity)",
            |opts| {
                let mut p = OptionParser::new("prune-weights", opts);
                let mode = p.string_or(&["mode", "kind"], "structured");
                let sparsity = p.f32_or(&["sparsity"], 0.5)?;
                p.finish()?;
                Ok(Box::new(PruneWeightsPass { mode, sparsity }))
            },
        );
        reg.register(
            "externalize-weights",
            "Externalize or inline weight constants between IR and SafeTensors TensorStore",
            |opts| {
                let mut p = OptionParser::new("externalize-weights", opts);
                let min_elements = p.usize_or(&["min_elements"], 2)?;
                let inline = p.bool_or(&["inline"], false)?;
                p.finish()?;
                Ok(Box::new(ExternalizeWeightsPass {
                    min_elements,
                    inline,
                }))
            },
        );
        reg.register(
            "fuse-elementwise",
            "Unified elementwise, activation (SwiGLU/GELU/GeGLU/MoE), map-reduce & loop fusion",
            |opts| {
                let mut p = OptionParser::new("fuse-elementwise", opts);
                let shared_expert = p.bool_or(&["shared_expert"], false)?;
                let decompose = p.bool_or(&["decompose"], false)?;
                let mode = p.string_opt(&["mode", "kind"]).unwrap_or_else(|| {
                    if decompose {
                        "decompose".to_string()
                    } else if shared_expert || p.has_any(&["top_k", "capacity_factor"]) {
                        "moe".to_string()
                    } else if p.has_any(&["max_steps"]) {
                        "loops".to_string()
                    } else {
                        "composites".to_string()
                    }
                });
                let max_steps = p.usize_or(&["max_steps"], 0)?;
                let top_k = p.usize_or(&["top_k"], 2)?;
                let capacity_factor = p.f32_or(&["capacity_factor"], 1.25)?;
                p.finish()?;
                Ok(Box::new(FuseElementwisePass {
                    mode,
                    max_steps,
                    shared_expert,
                    top_k,
                    capacity_factor,
                }))
            },
        );
        reg.register(
            "decompose-composites",
            "Expands castforge.* composite operations into primitive StableHLO ops",
            |opts| {
                OptionParser::new("decompose-composites", opts).finish()?;
                Ok(Box::new(DecomposeCompositesPass))
            },
        );
        reg.register(
            "fuse-loops",
            "Fuses multi-step elementwise chains into castforge.fused_elementwise_chain",
            |opts| {
                OptionParser::new("fuse-loops", opts).finish()?;
                Ok(Box::new(FuseLoopsPass))
            },
        );
        reg.register(
            "split-loops",
            "Splits oversized fused_elementwise_chain ops at max_steps register-pressure limits",
            |opts| {
                let mut p = OptionParser::new("split-loops", opts);
                let max_steps = p.usize_or(&["max_steps"], 3)?;
                p.finish()?;
                Ok(Box::new(SplitLoopsPass { max_steps }))
            },
        );
        reg.register(
            "fuse-gemm",
            "Unified GEMM fusion (horizontal QKV/MLP dot, dequant+GEMM, and GEMM+bias/act/res)",
            |opts| {
                let mut p = OptionParser::new("fuse-gemm", opts);
                let kind = p.string_or(&["kind"], "all");
                p.finish()?;
                Ok(Box::new(FuseGemmPass {
                    kind,
                    pack_horizontal_weights: false,
                }))
            },
        );
        reg.register(
            "fuse-norm",
            "Unified normalization & softmax fusion (RMSNorm, LayerNorm, Softmax, Cross-Entropy)",
            |opts| {
                let mut p = OptionParser::new("fuse-norm", opts);
                let kind = p.string_opt(&["kind", "mode"]).unwrap_or_else(|| {
                    if p.has_any(&["chunk_size", "chunk"]) {
                        "cross_entropy".to_string()
                    } else {
                        "all".to_string()
                    }
                });
                let chunk_size = p.i64_or(&["chunk_size", "chunk"], 1024)?;
                p.finish()?;
                Ok(Box::new(FuseNormPass { kind, chunk_size }))
            },
        );
        reg.register(
            "fuse-attention",
            "Unified attention fusion & serving (SDPA/RoPE/MLA/KV-cache/Paged/Flash/Sliding/Share)",
            |opts| {
                let mut p = OptionParser::new("fuse-attention", opts);
                let kind = p.string_opt(&["kind", "mode"]).unwrap_or_else(|| {
                    if p.has_any(&["kv_lora_rank", "latent_rank", "rank"]) {
                        "mla".to_string()
                    } else if p.has_any(&["share_every"]) {
                        "kv_sharing".to_string()
                    } else if p.has_any(&["window_size", "sink_tokens"]) {
                        "sliding_window".to_string()
                    } else if p.has_any(&[
                        "page_block_size",
                        "block_size",
                        "max_blocks",
                        "kv_format",
                    ]) {
                        "paged".to_string()
                    } else if p.has_any(&["split_kv", "splits"]) {
                        "flash_decoding".to_string()
                    } else if p.has_any(&["draft_tokens", "tokens", "tree_depth", "depth"]) {
                        "tree".to_string()
                    } else if p.has_any(&["max_seq_len", "seq_len", "kv_dtype"]) {
                        "kv_cache".to_string()
                    } else if p.has_any(&["rope_scaling", "rope_factor"]) {
                        "rope".to_string()
                    } else if p.has_any(&["state_dim"]) {
                        "ssm".to_string()
                    } else {
                        "all".to_string()
                    }
                });
                let kv_lora_rank = p.i64_or(&["kv_lora_rank", "latent_rank", "rank"], 512)?;
                let max_seq_len = p.usize_or(&["max_seq_len", "seq_len"], 2048)?;
                let page_block_size = p.usize_or(&["page_block_size", "block_size"], 16)?;
                let max_blocks = p.usize_or(&["max_blocks"], 64)?;
                let split_kv = p.usize_or(&["split_kv", "splits"], 4)?;
                let draft_tokens = p.usize_or(&["draft_tokens", "tokens"], 4)?;
                let tree_depth = p.usize_or(&["tree_depth", "depth"], 2)?;
                let window_size = p.usize_or(&["window_size"], 4096)?;
                let sink_tokens = p.usize_or(&["sink_tokens"], 4)?;
                let share_every = p.usize_or(&["share_every"], 2)?;
                let rope_scaling = p.string_opt(&["rope_scaling"]);
                let rope_factor = p.f64_or(&["rope_factor"], 1.0)?;
                let logit_softcap = p.f64_opt(&["logit_softcap", "softcap"])?;
                let qk_norm = p.bool_or(&["qk_norm"], false)?;
                let kv_dtype = p.string_opt(&["kv_dtype"]);
                let kv_format = p.string_or(&["kv_format", "format"], "nhd");
                let state_dim = p.usize_or(&["state_dim"], 128)?;
                let ssm_chunk_size = p.usize_or(&["chunk_size", "ssm_chunk_size"], 64)?;
                p.finish()?;
                Ok(Box::new(FuseAttentionPass {
                    kind,
                    kv_lora_rank,
                    max_seq_len,
                    page_block_size,
                    max_blocks,
                    split_kv,
                    draft_tokens,
                    tree_depth,
                    window_size,
                    sink_tokens,
                    share_every,
                    rope_scaling,
                    rope_factor,
                    logit_softcap,
                    qk_norm,
                    kv_dtype,
                    kv_format,
                    state_dim,
                    ssm_chunk_size,
                }))
            },
        );
        reg.register(
            "canonicalize",
            "Composite canonicalization & topological/peak-memory scheduler (mode=all|min_memory)",
            |opts| {
                let mut p = OptionParser::new("canonicalize", opts);
                let min_memory = p.bool_or(&["min_memory"], false)?;
                let mode = p.string_opt(&["mode", "schedule"]).unwrap_or_else(|| {
                    if min_memory {
                        "min_memory".to_string()
                    } else {
                        "all".to_string()
                    }
                });
                let toposort = p.bool_or(&["toposort"], false)?;
                p.finish()?;
                Ok(Box::new(CanonicalizePass { mode, toposort }))
            },
        );
        lowering::register_lowering_passes(&mut reg);
        leaf::register_leaf_passes(&mut reg);
        reg
    }
}
