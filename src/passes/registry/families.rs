//! Built-in [`PassRegistry`] family pass factory registrations.

use super::{leaf, lowering, options, *};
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
                let include_symbols = options::bool_not_false(opts, &["symbols"], true);
                Ok(Box::new(DeadCodeEliminationPass { include_symbols }))
            },
        );
        reg.register(
            "cse",
            "Unified CSE, dominator-aware GVN, LICM, and entry constant hoisting",
            |opts| {
                let gvn = options::bool_not_false(opts, &["gvn"], true);
                let hoist_constants =
                    options::bool_true_or_1(opts, &["hoist_constants", "hoist"], false);
                let licm = options::bool_not_false_or_0(opts, &["licm"], true);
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
                let layout = options::opt_string(opts, &["layout", "target"]);
                let propagate = options::bool_true_or_1(opts, &["propagate"], false);
                Ok(Box::new(FoldViewsPass { layout, propagate }))
            },
        );
        reg.register(
            "simplify-algebraic",
            "Unified constant folding, SCCP, algebraic identities, e-graph factoring & FMA",
            |opts| {
                let fold_constants =
                    options::bool_not_false_or_0(opts, &["fold_constants", "constants"], true);
                let include_conditional =
                    options::bool_not_false_or_0(opts, &["conditional"], true);
                let const_only =
                    matches!(options::raw(opts, &["mode"]), Some("constants" | "fold"));
                let egraph = options::bool_not_false_or_0(opts, &["egraph"], !const_only);
                let fuse_fma = options::bool_not_false_or_0(opts, &["fuse_fma"], !const_only);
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
                let scheme = options::string_or_else(opts, &["scheme", "mode", "dtype"], || {
                    if opts.contains_key("alpha") {
                        "smoothquant".to_string()
                    } else if opts.contains_key("salient_ratio") {
                        "awq".to_string()
                    } else if opts.contains_key("group_size") || opts.contains_key("awq_salient") {
                        "groupwise".to_string()
                    } else if opts.contains_key("format") || opts.contains_key("mxfp8") {
                        "fp8".to_string()
                    } else if opts.contains_key("samples") || opts.contains_key("num_samples") {
                        "w8a8".to_string()
                    } else if opts.contains_key("block_size") && !opts.contains_key("bits") {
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
                let bits = options::parse_or(opts, &["bits"], default_bits);
                let min_elements = options::parse_or(opts, &["min_elements"], 2);
                let group_size = options::parse_or(opts, &["group_size", "group"], 32);
                let awq_salient = options::bool_not_false(opts, &["awq_salient"], true);
                let salient_ratio = options::parse_or(opts, &["salient_ratio"], 0.01);
                let format = options::string_or(opts, &["format", "dtype"], "e4m3");
                let mxfp8 = options::bool_not_false(opts, &["mxfp8"], true);
                let block_size = options::parse_or(opts, &["block_size", "size"], 32);
                let samples = options::parse_or(opts, &["samples", "num_samples"], 4);
                let alpha = options::parse_or(opts, &["alpha"], 0.5);
                let hadamard = options::bool_true_or_1(opts, &["hadamard"], false);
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
                }))
            },
        );
        reg.register(
            "merge-weights",
            "Unified model merging & adapter baking (method=linear|slerp|ties|dare|lora)",
            |opts| {
                let method = options::string_or_else(opts, &["method"], || {
                    if opts.contains_key("alpha") {
                        "lora".to_string()
                    } else if opts.contains_key("lambda") || opts.contains_key("drop_rate") {
                        "dare".to_string()
                    } else {
                        "linear".to_string()
                    }
                });
                let t = options::parse_or(opts, &["t"], 0.5);
                let alpha = options::parse_or(opts, &["alpha"], 1.0);
                let lambda = options::parse_or(opts, &["lambda"], 1.0);
                let drop_rate = options::parse_or(opts, &["drop_rate"], 0.0);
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
                let inline = options::bool_true_or_1(opts, &["inline"], false);
                let mode = options::string_or_else(opts, &["mode", "kind"], || {
                    if inline {
                        "inline".to_string()
                    } else if opts.contains_key("sparsity") {
                        "structured".to_string()
                    } else if opts.contains_key("min_elements") {
                        "externalize".to_string()
                    } else {
                        "batchnorm".to_string()
                    }
                });
                let min_elements = options::parse_or(opts, &["min_elements"], 2);
                let sparsity = options::parse_or(opts, &["sparsity"], 0.5);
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
                let mode = options::string_or(opts, &["mode", "kind"], "structured");
                let sparsity = options::parse_or(opts, &["sparsity"], 0.5);
                Ok(Box::new(PruneWeightsPass { mode, sparsity }))
            },
        );
        reg.register(
            "externalize-weights",
            "Externalize or inline weight constants between IR and SafeTensors TensorStore",
            |opts| {
                let min_elements = options::parse_or(opts, &["min_elements"], 2);
                let inline = options::bool_true_or_1(opts, &["inline"], false);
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
                let shared_expert = options::bool_true_or_1(opts, &["shared_expert"], false);
                let mode = options::string_or_else(opts, &["mode", "kind"], || {
                    if options::bool_true_or_1(opts, &["decompose"], false) {
                        "decompose".to_string()
                    } else if shared_expert
                        || opts.contains_key("top_k")
                        || opts.contains_key("capacity_factor")
                    {
                        "moe".to_string()
                    } else if opts.contains_key("max_steps") {
                        "loops".to_string()
                    } else {
                        "composites".to_string()
                    }
                });
                let max_steps = options::parse_or(opts, &["max_steps"], 0);
                let top_k = options::parse_or(opts, &["top_k"], 2);
                let capacity_factor = options::parse_or(opts, &["capacity_factor"], 1.25);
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
            |_opts| Ok(Box::new(DecomposeCompositesPass)),
        );
        reg.register(
            "fuse-loops",
            "Fuses multi-step elementwise chains into castforge.fused_elementwise_chain",
            |_opts| Ok(Box::new(FuseLoopsPass)),
        );
        reg.register(
            "split-loops",
            "Splits oversized fused_elementwise_chain ops at max_steps register-pressure limits",
            |opts| {
                let max_steps = options::parse_or(opts, &["max_steps"], 3);
                Ok(Box::new(SplitLoopsPass { max_steps }))
            },
        );
        reg.register(
            "fuse-gemm",
            "Unified GEMM fusion (horizontal QKV/MLP dot, dequant+GEMM, and GEMM+bias/act/res)",
            |opts| {
                let kind = options::string_or(opts, &["kind"], "all");
                Ok(Box::new(FuseGemmPass { kind }))
            },
        );
        reg.register(
            "fuse-norm",
            "Unified normalization & softmax fusion (RMSNorm, LayerNorm, Softmax, Cross-Entropy)",
            |opts| {
                let kind = options::string_or_else(opts, &["kind", "mode"], || {
                    if opts.contains_key("chunk_size") || opts.contains_key("chunk") {
                        "cross_entropy".to_string()
                    } else {
                        "all".to_string()
                    }
                });
                let chunk_size = options::parse_or(opts, &["chunk_size", "chunk"], 1024);
                Ok(Box::new(FuseNormPass { kind, chunk_size }))
            },
        );
        reg.register(
            "fuse-attention",
            "Unified attention fusion & serving (SDPA/RoPE/MLA/KV-cache/Paged/Flash/Sliding/Share)",
            |opts| {
                let kind = options::string_or_else(opts, &["kind", "mode"], || {
                    if opts.contains_key("kv_lora_rank")
                        || opts.contains_key("latent_rank")
                        || opts.contains_key("rank")
                    {
                        "mla".to_string()
                    } else if opts.contains_key("share_every") {
                        "kv_sharing".to_string()
                    } else if opts.contains_key("window_size") || opts.contains_key("sink_tokens") {
                        "sliding_window".to_string()
                    } else if opts.contains_key("page_block_size")
                        || opts.contains_key("block_size")
                        || opts.contains_key("max_blocks")
                        || opts.contains_key("kv_format")
                    {
                        "paged".to_string()
                    } else if opts.contains_key("split_kv") || opts.contains_key("splits") {
                        "flash_decoding".to_string()
                    } else if opts.contains_key("draft_tokens")
                        || opts.contains_key("tokens")
                        || opts.contains_key("tree_depth")
                        || opts.contains_key("depth")
                    {
                        "tree".to_string()
                    } else if opts.contains_key("max_seq_len")
                        || opts.contains_key("seq_len")
                        || opts.contains_key("kv_dtype")
                    {
                        "kv_cache".to_string()
                    } else if opts.contains_key("rope_scaling") || opts.contains_key("rope_factor")
                    {
                        "rope".to_string()
                    } else if opts.contains_key("state_dim") {
                        "ssm".to_string()
                    } else {
                        "all".to_string()
                    }
                });
                let kv_lora_rank =
                    options::parse_or(opts, &["kv_lora_rank", "latent_rank", "rank"], 512);
                let max_seq_len = options::parse_or(opts, &["max_seq_len", "seq_len"], 2048);
                let page_block_size =
                    options::parse_or(opts, &["page_block_size", "block_size"], 16);
                let max_blocks = options::parse_or(opts, &["max_blocks"], 64);
                let split_kv = options::parse_or(opts, &["split_kv", "splits"], 4);
                let draft_tokens = options::parse_or(opts, &["draft_tokens", "tokens"], 4);
                let tree_depth = options::parse_or(opts, &["tree_depth", "depth"], 2);
                let window_size = options::parse_or(opts, &["window_size"], 4096);
                let sink_tokens = options::parse_or(opts, &["sink_tokens"], 4);
                let share_every = options::parse_or(opts, &["share_every"], 2);
                let rope_scaling = options::opt_string(opts, &["rope_scaling"]);
                let rope_factor = options::parse_or(opts, &["rope_factor"], 1.0);
                let logit_softcap = options::opt_parse(opts, &["logit_softcap", "softcap"]);
                let qk_norm = options::bool_true_or_1(opts, &["qk_norm"], false);
                let kv_dtype = options::opt_string(opts, &["kv_dtype"]);
                let kv_format = options::string_or(opts, &["kv_format", "format"], "nhd");
                let state_dim = options::parse_or(opts, &["state_dim"], 128);
                let ssm_chunk_size = options::parse_or(opts, &["chunk_size", "ssm_chunk_size"], 64);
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
                let mode = options::string_or_else(opts, &["mode", "schedule"], || {
                    if options::bool_true_or_1(opts, &["min_memory"], false) {
                        "min_memory".to_string()
                    } else {
                        "all".to_string()
                    }
                });
                let toposort = options::bool_true_or_1(opts, &["toposort"], false);
                Ok(Box::new(CanonicalizePass { mode, toposort }))
            },
        );
        lowering::register_lowering_passes(&mut reg);
        leaf::register_leaf_passes(&mut reg);
        reg
    }
}
