//! Single-optimization leaf pass registrations for [`PassRegistry`].

use super::*;
use crate::ir::DType;
use crate::passes::*;

pub(super) fn register_leaf_passes(reg: &mut PassRegistry) {
    reg.register(
        "topological-sort",
        "Reorders operations for SSA def-before-use and optional peak-memory minimization",
        |opts| {
            let mut p = OptionParser::new("topological-sort", opts);
            let min_memory = p.bool_or(&["min_memory"], false)?;
            let mode = p.string_opt(&["mode", "schedule"]).unwrap_or_else(|| {
                if min_memory {
                    "min_memory".to_string()
                } else {
                    "standard".to_string()
                }
            });
            p.finish()?;
            Ok(Box::new(TopologicalSortPass { mode }))
        },
    );
    reg.register(
        "hoist-loop-invariants",
        "Hoists loop- and region-invariant pure operations out of nested regions (LICM)",
        |opts| {
            OptionParser::new("hoist-loop-invariants", opts).finish()?;
            Ok(Box::new(HoistLoopInvariantsPass))
        },
    );
    reg.register(
        "hoist-constants",
        "Hoists stablehlo.constant operations to block entry and deduplicates identical constants",
        |opts| {
            OptionParser::new("hoist-constants", opts).finish()?;
            Ok(Box::new(HoistConstantsPass))
        },
    );
    reg.register(
        "fold-constants",
        "Evaluates pure operations on constant inputs at compile time (including SCCP)",
        |opts| {
            OptionParser::new("fold-constants", opts).finish()?;
            Ok(Box::new(FoldConstantsPass))
        },
    );
    reg.register(
        "fuse-fma",
        "Applies e-graph distributive factoring (a*b + a*c -> a*(b+c)) and extracts castforge.fma",
        |opts| {
            OptionParser::new("fuse-fma", opts).finish()?;
            Ok(Box::new(FuseFmaPass))
        },
    );
    reg.register(
        "convert-layout",
        "Converts spatial/matrix layouts (nhwc/nchw/col_major) and propagates layout across ops",
        |opts| {
            let mut p = OptionParser::new("convert-layout", opts);
            let layout = p.string_or(&["layout"], "nhwc");
            let propagate = p.bool_or(&["propagate"], false)?;
            p.finish()?;
            Ok(Box::new(ConvertLayoutPass { layout, propagate }))
        },
    );
    reg.register(
        "resize-batch",
        "Rewrites the leading batch dimension across activations while preserving 2D GEMM weights",
        |opts| {
            let mut p = OptionParser::new("resize-batch", opts);
            let batch = p.i64_or(&["batch", "size"], 4)?;
            p.finish()?;
            Ok(Box::new(ResizeBatchPass { batch }))
        },
    );
    reg.register(
        "bucket-shapes",
        "Clones the entry function into batch-specialized bucket variants (@fn_batch_B)",
        |opts| {
            let mut p = OptionParser::new("bucket-shapes", opts);
            let buckets = p.string_or(&["buckets"], "1;4;8");
            p.finish()?;
            Ok(Box::new(BucketShapesPass { buckets }))
        },
    );
    reg.register(
        "prune-tokens",
        "Applies ToMe/FastV dynamic sequence token pruning and bipartite token merging",
        |opts| {
            let mut p = OptionParser::new("prune-tokens", opts);
            let ratio = p.f32_or(&["ratio", "token_prune_ratio"], 0.5)?;
            p.finish()?;
            Ok(Box::new(PruneTokensPass { ratio }))
        },
    );
    reg.register(
        "quantize-weights",
        "Per-tensor symmetric INT8/INT4 weight quantization with uniform_dequantize",
        |opts| {
            let mut p = OptionParser::new("quantize-weights", opts);
            let bits = p.u8_or(&["bits"], 8)?;
            let min_elements = p.usize_or(&["min_elements"], 2)?;
            let filter = QuantizeFilter::from_option_parser(&mut p);
            p.finish()?;
            Ok(Box::new(QuantizeWeightsPass {
                bits,
                min_elements,
                filter,
                quiet: false,
            }))
        },
    );
    reg.register(
        "quantize-groupwise",
        "Group-wise INT4/INT8 weight quantization with AWQ salient-channel protection",
        |opts| {
            let mut p = OptionParser::new("quantize-groupwise", opts);
            let bits = p.u8_or(&["bits"], 4)?;
            let group_size = p.usize_or(&["group_size", "group"], 32)?;
            let awq_salient = p.bool_or(&["awq_salient"], true)?;
            let salient_ratio = p.f32_or(&["salient_ratio"], 0.01)?;
            let filter = QuantizeFilter::from_option_parser(&mut p);
            p.finish()?;
            Ok(Box::new(QuantizeGroupwisePass {
                bits,
                group_size,
                awq_salient,
                salient_ratio,
                filter,
                quiet: false,
            }))
        },
    );
    reg.register(
        "quantize-fp8",
        "FP8 (E4M3FN/E5M2) and OCP Microscaling MXFP8 block-scaled quantization",
        |opts| {
            let mut p = OptionParser::new("quantize-fp8", opts);
            let format = p.string_or(&["format", "dtype"], "e4m3");
            let mxfp8 = p.bool_or(&["mxfp8"], true)?;
            let block_size = p.usize_or(&["block_size"], 32)?;
            let filter = QuantizeFilter::from_option_parser(&mut p);
            p.finish()?;
            Ok(Box::new(QuantizeFp8Pass {
                format,
                mxfp8,
                block_size,
                filter,
                quiet: false,
            }))
        },
    );
    reg.register(
        "quantize-fp4",
        "Quantizes weights to Blackwell NVFP4 / OCP MXFP4 E2M1 4-bit float microscaling blocks",
        |opts| {
            let mut p = OptionParser::new("quantize-fp4", opts);
            let scheme = p.string_or(&["scheme", "format"], "nvfp4");
            let block_size = p.usize_or(&["block_size"], 16)?;
            let filter = QuantizeFilter::from_option_parser(&mut p);
            p.finish()?;
            Ok(Box::new(QuantizeFp4Pass {
                scheme,
                block_size,
                filter,
                quiet: false,
            }))
        },
    );
    reg.register(
        "calibrate-quantize",
        "Profile-guided static W8A8/W4A8 calibration and quantization",
        |opts| {
            let mut p = OptionParser::new("calibrate-quantize", opts);
            let bits = p.u8_or(&["bits"], 8)?;
            let num_samples = p.usize_or(&["samples", "num_samples"], 4)?;
            let calibration_data = p
                .string_opt(&["calibration_data"])
                .map(|raw| parse_calibration_data_option(&raw))
                .unwrap_or_default();
            let observer = p.enum_or(
                &["observer"],
                CalibrationObserver::MinMax,
                "minmax, percentile, or entropy",
                CalibrationObserver::parse,
            )?;
            let percentile = p.f64_or(&["percentile"], 99.9)?;
            if !(0.0 < percentile && percentile <= 100.0) {
                anyhow::bail!(
                    "calibrate-quantize: invalid value `{percentile}` for option `percentile` \
                     (expected a number in (0, 100])"
                );
            }
            let filter = QuantizeFilter::from_option_parser(&mut p);
            p.finish()?;
            Ok(Box::new(CalibrateQuantizePass {
                bits,
                num_samples,
                calibration_data,
                observer,
                percentile,
                filter,
                quiet: false,
            }))
        },
    );
    reg.register(
        "smooth-quantize",
        "Migrates activation outlier difficulty into weights via SmoothQuant alpha scaling",
        |opts| {
            let mut p = OptionParser::new("smooth-quantize", opts);
            let bits = p.u8_or(&["bits"], 8)?;
            let alpha = p.f32_or(&["alpha"], 0.5)?;
            let num_samples = p.usize_or(&["samples", "num_samples"], 4)?;
            let calibration_data = p
                .string_opt(&["calibration_data"])
                .map(|raw| parse_calibration_data_option(&raw))
                .unwrap_or_default();
            let observer = p.enum_or(
                &["observer"],
                CalibrationObserver::MinMax,
                "minmax, percentile, or entropy",
                CalibrationObserver::parse,
            )?;
            let percentile = p.f64_or(&["percentile"], 99.9)?;
            if !(0.0 < percentile && percentile <= 100.0) {
                anyhow::bail!(
                    "smooth-quantize: invalid value `{percentile}` for option `percentile` \
                     (expected a number in (0, 100])"
                );
            }
            let filter = QuantizeFilter::from_option_parser(&mut p);
            p.finish()?;
            Ok(Box::new(SmoothQuantizePass {
                bits,
                alpha,
                num_samples,
                calibration_data,
                observer,
                percentile,
                filter,
                quiet: false,
            }))
        },
    );
    reg.register(
        "insert-qat-ste",
        "Applies fake-quantization with Straight-Through Estimator (QAT-STE) for training",
        |opts| {
            let mut p = OptionParser::new("insert-qat-ste", opts);
            let bits = p.u8_or(&["bits"], 8)?;
            let filter = QuantizeFilter::from_option_parser(&mut p);
            p.finish()?;
            Ok(Box::new(InsertQatStePass {
                bits,
                filter,
                quiet: false,
            }))
        },
    );
    reg.register(
        "rotate-hadamard",
        "Applies orthogonal Walsh-Hadamard rotation (QuaRot/SpinQuant) to suppress outliers",
        |opts| {
            let mut p = OptionParser::new("rotate-hadamard", opts);
            let block_size = p.usize_or(&["block_size", "size"], 4)?;
            let filter = QuantizeFilter::from_option_parser(&mut p);
            p.finish()?;
            Ok(Box::new(RotateHadamardPass {
                block_size,
                filter,
                quiet: false,
            }))
        },
    );
    reg.register(
        "lower-mixed-precision",
        "Lowers heavy GEMM/Conv ops to F16/BF16 while keeping reductions and norms in F32",
        |opts| {
            let mut p = OptionParser::new("lower-mixed-precision", opts);
            let target_dtype =
                p.enum_or(&["dtype", "format"], DType::F16, "f16 or bf16", |s| match s
                    .trim()
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "f16" | "fp16" | "float16" => Some(DType::F16),
                    "bf16" | "bfloat16" => Some(DType::BF16),
                    _ => None,
                })?;
            let filter = QuantizeFilter::from_option_parser(&mut p);
            p.finish()?;
            Ok(Box::new(LowerMixedPrecisionPass {
                target_dtype,
                filter,
                quiet: false,
            }))
        },
    );
    reg.register(
        "bake-lora",
        "Folds low-rank LoRA adapters (W + alpha * A @ B) into base weight constants",
        |opts| {
            let mut p = OptionParser::new("bake-lora", opts);
            let alpha = p.f32_or(&["alpha"], 1.0)?;
            p.finish()?;
            Ok(Box::new(BakeLoraPass { alpha }))
        },
    );
    reg.register(
        "bake-dora",
        "Bakes DoRA adapters via column-wise directional normalization and magnitude rescaling",
        |opts| {
            let mut p = OptionParser::new("bake-dora", opts);
            let alpha = p.f32_or(&["alpha"], 1.0)?;
            p.finish()?;
            Ok(Box::new(BakeDoraPass { alpha }))
        },
    );
    reg.register(
        "merge-task-vectors",
        "Merges fine-tuned task vectors into base weights via Task Arithmetic and DARE",
        |opts| {
            let mut p = OptionParser::new("merge-task-vectors", opts);
            let lambda = p.f32_or(&["lambda"], 1.0)?;
            let drop_rate = p.f32_or(&["drop_rate"], 0.0)?;
            p.finish()?;
            Ok(Box::new(MergeTaskVectorsPass { lambda, drop_rate }))
        },
    );
    reg.register(
        "fold-norm-weights",
        "Absorbs constant RMSNorm/LayerNorm scale multiply into adjacent dot_general weights",
        |opts| {
            OptionParser::new("fold-norm-weights", opts).finish()?;
            Ok(Box::new(FoldNormWeightsPass))
        },
    );
    reg.register(
        "fold-batchnorm",
        "Absorbs BatchNorm / channel scale into preceding convolution or dot_general weights",
        |opts| {
            OptionParser::new("fold-batchnorm", opts).finish()?;
            Ok(Box::new(FoldBatchNormPass))
        },
    );
    reg.register(
        "pack-weights",
        "Pre-packs 2D constant RHS weights from [K, N] to [N, K] for unit-stride SIMD MatMul",
        |opts| {
            OptionParser::new("pack-weights", opts).finish()?;
            Ok(Box::new(PackWeightsPass))
        },
    );
    reg.register(
        "prune-structured",
        "Structured L1 channel pruning on 2D weight matrices in dot_general (sparsity=0.5)",
        |opts| {
            let mut p = OptionParser::new("prune-structured", opts);
            let sparsity = p.f32_or(&["sparsity"], 0.5)?;
            p.finish()?;
            Ok(Box::new(PruneStructuredPass { sparsity }))
        },
    );
    reg.register(
        "prune-2to4",
        "Prunes 2D weight matrices to NVIDIA 2:4 semi-structured sparsity (2 non-zeros per 4)",
        |opts| {
            OptionParser::new("prune-2to4", opts).finish()?;
            Ok(Box::new(Prune2To4Pass))
        },
    );
    reg.register(
        "prune-activations",
        "Applies TEAL/CATS dynamic top-k magnitude activation sparsity to GEMM inputs",
        |opts| {
            let mut p = OptionParser::new("prune-activations", opts);
            let sparsity = p.f32_or(&["sparsity"], 0.5)?;
            p.finish()?;
            Ok(Box::new(PruneActivationsPass { sparsity }))
        },
    );
    reg.register(
        "fuse-map-reduce",
        "Fuses elementwise map producers directly into stablehlo.reduce (fused_map_reduce)",
        |opts| {
            OptionParser::new("fuse-map-reduce", opts).finish()?;
            Ok(Box::new(FuseMapReducePass))
        },
    );
    reg.register(
        "fuse-megakernel",
        "Fuses sequential ops into a single persistent grid-synced megakernel launch",
        |opts| {
            OptionParser::new("fuse-megakernel", opts).finish()?;
            Ok(Box::new(FuseMegakernelPass))
        },
    );
    reg.register(
        "fuse-activations",
        "Unified activation, gated-MLP & MoE fusion (SwiGLU, GELU, GeGLU, GatedMLP, MoE)",
        |opts| {
            let mut p = OptionParser::new("fuse-activations", opts);
            let shared_expert = p.bool_or(&["shared_expert"], false)?;
            let kind = p.string_or(&["kind", "mode"], "all");
            let top_k = p.usize_or(&["top_k"], 2)?;
            let capacity_factor = p.f32_or(&["capacity_factor"], 1.25)?;
            p.finish()?;
            Ok(Box::new(FuseActivationsPass {
                kind,
                shared_expert,
                top_k,
                capacity_factor,
                pack_horizontal_weights: false,
            }))
        },
    );
    reg.register(
        "fuse-swiglu",
        "Fuses SwiGLU (gate / (1 + exp(-gate)) * up) into stablehlo.composite (fused_swiglu)",
        |opts| {
            OptionParser::new("fuse-swiglu", opts).finish()?;
            Ok(Box::new(FuseSwiGluPass))
        },
    );
    reg.register(
        "fuse-gelu",
        "Fuses GELU and GeGLU subgraphs into stablehlo.composite (fused_gelu / fused_geglu)",
        |opts| {
            OptionParser::new("fuse-gelu", opts).finish()?;
            Ok(Box::new(FuseGeluPass))
        },
    );
    reg.register(
        "fuse-gated-mlp",
        "Fuses gate/up projections + SwiGLU/GeGLU + down projection into fused_gated_mlp",
        |opts| {
            OptionParser::new("fuse-gated-mlp", opts).finish()?;
            Ok(Box::new(FuseGatedMlpPass))
        },
    );
    reg.register(
        "fuse-moe",
        "Fuses Top-K router + expert gated MLPs into castforge.fused_moe",
        |opts| {
            let mut p = OptionParser::new("fuse-moe", opts);
            let shared_expert = p.bool_or(&["shared_expert"], false)?;
            let top_k = p.usize_or(&["top_k"], 2)?;
            let capacity_factor = p.f32_or(&["capacity_factor"], 1.25)?;
            p.finish()?;
            Ok(Box::new(FuseMoePass {
                shared_expert,
                top_k,
                capacity_factor,
            }))
        },
    );
    reg.register(
        "fuse-horizontal-dot",
        "Horizontally fuses parallel dot_general ops sharing an LHS input (Q/K/V projections)",
        |opts| {
            OptionParser::new("fuse-horizontal-dot", opts).finish()?;
            Ok(Box::new(FuseHorizontalDotPass))
        },
    );
    reg.register(
        "fuse-dequant-matmul",
        "Fuses uniform_dequantize + dot_general into on-the-fly quantized GEMM (fused_qmatmul)",
        |opts| {
            OptionParser::new("fuse-dequant-matmul", opts).finish()?;
            Ok(Box::new(FuseDequantMatmulPass))
        },
    );
    reg.register(
        "fuse-matmul-epilogue",
        "Fuses dot_general + bias add (+ relu/tanh/silu/scale epilogue) into composite",
        |opts| {
            OptionParser::new("fuse-matmul-epilogue", opts).finish()?;
            Ok(Box::new(FuseMatmulEpiloguePass))
        },
    );
    reg.register(
        "fuse-residual-norm",
        "Fuses add(x, residual) + RMSNorm into stablehlo.composite (fused_residual_rmsnorm)",
        |opts| {
            OptionParser::new("fuse-residual-norm", opts).finish()?;
            Ok(Box::new(FuseResidualNormPass))
        },
    );
    reg.register(
        "fuse-rmsnorm",
        "Fuses x * rsqrt(mean(x^2) + eps) * weight into stablehlo.composite (fused_rmsnorm)",
        |opts| {
            OptionParser::new("fuse-rmsnorm", opts).finish()?;
            Ok(Box::new(FuseRmsNormPass))
        },
    );
    reg.register(
        "fuse-layernorm",
        "Fuses (x - mean(x)) * rsqrt(var(x) + eps) * gamma + beta into fused_layernorm",
        |opts| {
            OptionParser::new("fuse-layernorm", opts).finish()?;
            Ok(Box::new(FuseLayerNormPass))
        },
    );
    reg.register(
        "fuse-softmax",
        "Unified Softmax, LogSoftmax, and chunked Linear Cross-Entropy fusion",
        |opts| {
            let mut p = OptionParser::new("fuse-softmax", opts);
            let kind = p.string_or(&["kind", "mode"], "all");
            let chunk_size = p.i64_or(&["chunk_size", "chunk"], 1024)?;
            p.finish()?;
            Ok(Box::new(FuseSoftmaxPass { kind, chunk_size }))
        },
    );
    reg.register(
        "fuse-linear-cross-entropy",
        "Fuses classifier GEMM + online log-sum-exp Cross-Entropy to avoid materializing logits",
        |opts| {
            let mut p = OptionParser::new("fuse-linear-cross-entropy", opts);
            let chunk_size = p.i64_or(&["chunk_size", "chunk"], 1024)?;
            p.finish()?;
            Ok(Box::new(FuseLinearCrossEntropyPass { chunk_size }))
        },
    );
    reg.register(
        "fuse-rope",
        "Fuses decomposed Rotary Position Embedding (RoPE) subgraphs into stablehlo.composite",
        |opts| {
            OptionParser::new("fuse-rope", opts).finish()?;
            Ok(Box::new(FuseRopePass))
        },
    );
    reg.register(
        "fuse-mla",
        "Fuses Multi-Head Latent Attention (MLA) by absorbing KV up-projections into Q/O weights",
        |opts| {
            let mut p = OptionParser::new("fuse-mla", opts);
            let latent_rank = p.i64_or(&["latent_rank", "kv_lora_rank", "rank"], 512)?;
            p.finish()?;
            Ok(Box::new(FuseMlaPass { latent_rank }))
        },
    );
    reg.register(
        "inject-kv-cache",
        "Injects autoregressive KV-cache state updates (castforge.kv_cache_update)",
        |opts| {
            let mut p = OptionParser::new("inject-kv-cache", opts);
            let max_seq_len = p.usize_or(&["max_seq_len", "seq_len"], 2048)?;
            p.finish()?;
            Ok(Box::new(InjectKvCachePass { max_seq_len }))
        },
    );
    reg.register(
        "lower-paged-attention",
        "Lowers fused_attention to vLLM-style PagedAttention with block-table KV addressing",
        |opts| {
            let mut p = OptionParser::new("lower-paged-attention", opts);
            let page_block_size = p.usize_or(&["page_block_size", "block_size"], 16)?;
            let max_blocks = p.usize_or(&["max_blocks"], 64)?;
            let kv_format = p.string_or(&["kv_format", "format"], "nhd");
            p.finish()?;
            Ok(Box::new(LowerPagedAttentionPass {
                page_block_size,
                max_blocks,
                kv_format,
            }))
        },
    );
    reg.register(
        "lower-flash-decoding",
        "Partitions KV sequence across parallel splits with LSE reduction for LLM decoding",
        |opts| {
            let mut p = OptionParser::new("lower-flash-decoding", opts);
            let split_kv = p.usize_or(&["split_kv", "splits"], 4)?;
            p.finish()?;
            Ok(Box::new(LowerFlashDecodingPass { split_kv }))
        },
    );
    reg.register(
        "lower-tree-attention",
        "Configures Medusa/EAGLE speculative decoding tree-attention verification masks",
        |opts| {
            let mut p = OptionParser::new("lower-tree-attention", opts);
            let draft_tokens = p.usize_or(&["draft_tokens", "tokens"], 4)?;
            let tree_depth = p.usize_or(&["tree_depth", "depth"], 2)?;
            p.finish()?;
            Ok(Box::new(LowerTreeAttentionPass {
                draft_tokens,
                tree_depth,
            }))
        },
    );
    reg.register(
        "bufferize-inplace",
        "Annotates elementwise ops whose input buffer is on its last use for in-place reuse",
        |opts| {
            OptionParser::new("bufferize-inplace", opts).finish()?;
            Ok(Box::new(BufferizeInplacePass))
        },
    );
    reg.register(
        "eliminate-concat-copies",
        "Eliminates intermediate concatenate copies via zero-copy destination subviews",
        |opts| {
            OptionParser::new("eliminate-concat-copies", opts).finish()?;
            Ok(Box::new(EliminateConcatCopiesPass))
        },
    );
    reg.register(
        "shard-spmd",
        "Partitions GEMM ops for Megatron-style SPMD tensor parallelism and inserts all_reduce",
        |opts| {
            let mut p = OptionParser::new("shard-spmd", opts);
            let num_devices = p.usize_or(&["devices", "num_devices"], 2)?;
            p.finish()?;
            Ok(Box::new(ShardSpmdPass { num_devices }))
        },
    );
    reg.register(
        "shard-ring-attention",
        "Shards sequence context across a device ring with overlapped P2P KV send/recv",
        |opts| {
            let mut p = OptionParser::new("shard-ring-attention", opts);
            let ring_size = p.usize_or(&["ring_size", "devices"], 4)?;
            p.finish()?;
            Ok(Box::new(ShardRingAttentionPass { ring_size }))
        },
    );
    reg.register(
        "shard-pipeline-parallel",
        "Partitions ops across pipeline stages with 1F1B / Zero-Bubble microbatch schedules",
        |opts| {
            let mut p = OptionParser::new("shard-pipeline-parallel", opts);
            let stages = p.usize_or(&["stages"], 2)?;
            let microbatches = p.usize_or(&["microbatches"], 4)?;
            let schedule = p.string_or(&["schedule"], "1f1b");
            p.finish()?;
            Ok(Box::new(ShardPipelineParallelPass {
                stages,
                microbatches,
                schedule,
            }))
        },
    );
    reg.register(
        "shard-fsdp",
        "Shards GEMM weights with ZeRO-3/FSDP all_gather prefetch and reduce_scatter grad sync",
        |opts| {
            let mut p = OptionParser::new("shard-fsdp", opts);
            let num_devices = p.usize_or(&["devices", "num_devices"], 2)?;
            p.finish()?;
            Ok(Box::new(ShardFsdpPass { num_devices }))
        },
    );
    reg.register(
        "shard-experts",
        "Shards MoE/MLP experts across devices with all_to_all token dispatch and combine",
        |opts| {
            let mut p = OptionParser::new("shard-experts", opts);
            let num_devices = p.usize_or(&["devices", "num_devices"], 2)?;
            p.finish()?;
            Ok(Box::new(ShardExpertsPass { num_devices }))
        },
    );
    reg.register(
        "schedule-streams",
        "Assigns independent branches to concurrent execution streams with stream_wait barriers",
        |opts| {
            let mut p = OptionParser::new("schedule-streams", opts);
            let num_streams = p.usize_or(&["streams", "num_streams"], 2)?;
            p.finish()?;
            Ok(Box::new(ScheduleStreamsPass { num_streams }))
        },
    );
    reg.register(
        "pad-for-tiling",
        "Computes tile-aligned (M, K, N) multiples for GEMM ops to eliminate remainder tails",
        |opts| {
            let mut p = OptionParser::new("pad-for-tiling", opts);
            let align = p.i64_or(&["align", "multiple"], 8)?;
            p.finish()?;
            Ok(Box::new(PadForTilingPass { align }))
        },
    );
    reg.register(
        "tile-loops",
        "Translates GEMM ops by attaching L1/L2 cache and register tiling schedule attributes",
        |opts| {
            let mut p = OptionParser::new("tile-loops", opts);
            let tile_size = p.usize_or(&["size", "tile_size"], 16)?;
            let tile_m = p.usize_or(&["tile_m"], tile_size)?;
            let tile_n = p.usize_or(&["tile_n"], tile_size)?;
            let tile_k = p.usize_or(&["tile_k"], tile_size)?;
            let l2_tile = p.usize_or(&["l2_tile", "l2_size"], 0)?;
            let reg_m = p.usize_or(&["reg_m", "reg_tile"], 0)?;
            let reg_n = p.usize_or(&["reg_n", "reg_tile"], 0)?;
            p.finish()?;
            Ok(Box::new(TileLoopsPass {
                tile_m,
                tile_n,
                tile_k,
                l2_tile,
                reg_m,
                reg_n,
            }))
        },
    );
    reg.register(
        "permute-loops",
        "Translates loop nests by attaching permutation (mnk/mkn/nkm), collapse, or skew attrs",
        |opts| {
            let mut p = OptionParser::new("permute-loops", opts);
            let order = p.string_or(&["order"], "mkn");
            let collapse = p.bool_or(&["collapse"], false)?;
            let skew = p.bool_or(&["skew"], false)?;
            p.finish()?;
            Ok(Box::new(PermuteLoopsPass {
                order,
                collapse,
                skew,
            }))
        },
    );
    reg.register(
        "unroll-loops",
        "Translates reduction loops by attaching unroll, prefetch, split-k, and double-buffer",
        |opts| {
            let mut p = OptionParser::new("unroll-loops", opts);
            let factor = p.usize_or(&["factor", "unroll"], 4)?;
            let prefetch = p.usize_or(&["prefetch"], 0)?;
            let split_k = p.usize_or(&["split_k"], 1)?;
            let double_buffer = p.bool_or(&["double_buffer"], false)?;
            p.finish()?;
            Ok(Box::new(UnrollLoopsPass {
                factor,
                prefetch,
                split_k,
                double_buffer,
            }))
        },
    );
    reg.register(
        "vectorize-loops",
        "Translates compute ops by attaching SIMD vectorization, ISA, and parallel attrs",
        |opts| {
            let mut p = OptionParser::new("vectorize-loops", opts);
            let isa = p.string_or(&["isa"], "avx2");
            let width = p.usize_or(&["width"], 8)?;
            let parallel = p.bool_or(&["parallel"], true)?;
            p.finish()?;
            Ok(Box::new(VectorizeLoopsPass {
                width,
                isa,
                parallel,
            }))
        },
    );
    reg.register(
        "lower-tensor-cores",
        "Lowers GEMMs to GPU Tensor Core / Matrix Core instructions (WMMA, WGMMA, tcgen05, MFMA)",
        |opts| {
            let mut p = OptionParser::new("lower-tensor-cores", opts);
            let arch = p.string_or(&["arch", "tensor_cores"], "hopper_wgmma");
            let (mma_m, mma_n, mma_k) = p.mma_tile_or(&["mma_tile", "tile"], (16, 16, 16))?;
            let warp_specialized = p.bool_or(&["warp_specialized"], false)?;
            let tmem_columns = p.usize_or(&["tmem_columns"], 512)?;
            p.finish()?;
            Ok(Box::new(LowerTensorCoresPass {
                arch,
                mma_m,
                mma_n,
                mma_k,
                warp_specialized,
                tmem_columns,
            }))
        },
    );
    reg.register(
        "freeze-inputs",
        "Freezes function input arguments into inline constant tensors",
        |opts| {
            let mut p = OptionParser::new("freeze-inputs", opts);
            let args = p.string_or(&["args"], "");
            let value = p.f64_or(&["value"], 0.5)?;
            p.finish()?;
            Ok(Box::new(FreezeInputsPass { args, value }))
        },
    );
    reg.register(
        "parameterize-constants",
        "Hoists inline weight constants into explicit function arguments",
        |opts| {
            let mut p = OptionParser::new("parameterize-constants", opts);
            let min_elements = p.usize_or(&["min_elements"], 2)?;
            p.finish()?;
            Ok(Box::new(ParameterizeConstantsPass { min_elements }))
        },
    );
    reg.register(
        "tap-intermediates",
        "Exposes intermediate SSA values as additional function return outputs",
        |opts| {
            let mut p = OptionParser::new("tap-intermediates", opts);
            let values = p.string_or(&["values", "tap", "targets"], "");
            p.finish()?;
            Ok(Box::new(TapIntermediatesPass { values }))
        },
    );
    reg.register(
        "normalize-ssa",
        "Renames SSA values in canonical topological order and sorts operation attributes",
        |opts| {
            let mut p = OptionParser::new("normalize-ssa", opts);
            let prefix = p.string_or(&["prefix"], "v");
            p.finish()?;
            Ok(Box::new(NormalizeSsaPass { prefix }))
        },
    );
    reg.register(
        "strip-debuginfo",
        "Strips source location metadata (loc(...)) from all operations in the module",
        |opts| {
            OptionParser::new("strip-debuginfo", opts).finish()?;
            Ok(Box::new(StripDebugInfoPass))
        },
    );
    reg.register(
        "strip-attributes",
        "Strips transient castforge.* and schedule attributes for pure portable StableHLO export",
        |opts| {
            OptionParser::new("strip-attributes", opts).finish()?;
            Ok(Box::new(StripAttributesPass))
        },
    );
    reg.register(
        "outline-kernels",
        "Outlines GEMM and composite subgraphs into private func.func kernels + func.call sites",
        |opts| {
            let mut p = OptionParser::new("outline-kernels", opts);
            let mode = p.string_or(&["mode"], "all");
            p.finish()?;
            Ok(Box::new(OutlineKernelsPass { mode }))
        },
    );
    reg.register(
        "dedup-functions",
        "Deduplicates structurally identical private functions and rewrites call sites",
        |opts| {
            OptionParser::new("dedup-functions", opts).finish()?;
            Ok(Box::new(DedupFunctionsPass))
        },
    );
    reg.register(
        "compose-functions",
        "Chains two functions (@first -> @second) into a composed entry pipeline function",
        |opts| {
            let mut p = OptionParser::new("compose-functions", opts);
            let first = p.string_or(&["first"], "");
            let second = p.string_or(&["second"], "");
            let entry_name = p.string_or(&["entry", "name"], "composed_main");
            let strict = p.bool_or(&["strict"], false)?;
            p.finish()?;
            Ok(Box::new(ComposeFunctionsPass {
                first,
                second,
                entry_name,
                strict,
            }))
        },
    );
    reg.register(
        "unroll-calls",
        "Unrolls repeated func.call chains or self-recurrent blocks by a static repeat factor",
        |opts| {
            let mut p = OptionParser::new("unroll-calls", opts);
            let repeat = p.usize_or(&["repeat", "count"], 2)?;
            p.finish()?;
            Ok(Box::new(UnrollCallsPass { repeat }))
        },
    );
    reg.register(
        "verify-shapes",
        "Verifies StableHLO static/dynamic tensor shape and element-type invariants",
        |opts| {
            OptionParser::new("verify-shapes", opts).finish()?;
            Ok(Box::new(VerifyShapesPass))
        },
    );
    reg.register(
        "hash-ir",
        "Computes a 64-bit SSA-invariant structural hash and stamps it onto the entry function",
        |opts| {
            OptionParser::new("hash-ir", opts).finish()?;
            Ok(Box::new(HashIrPass))
        },
    );
    reg.register(
        "verify-equiv",
        "Verifies structural SSA integrity and function I/O signature consistency in a pipeline",
        |opts| {
            let mut p = OptionParser::new("verify-equiv", opts);
            let tolerance = p.f64_or(&["tol", "tolerance"], 1e-4)?;
            p.finish()?;
            Ok(Box::new(VerifyEquivPass { tolerance }))
        },
    );
    reg.register(
        "bisect-passes",
        "Verifies IR invariants and stamps a numbered bisection checkpoint on the entry function",
        |opts| {
            let mut p = OptionParser::new("bisect-passes", opts);
            let limit = p.usize_or(&["limit", "bisect"], 1)?;
            p.finish()?;
            Ok(Box::new(BisectPassesPass { limit }))
        },
    );
    reg.register(
        "print-op-stats",
        "Computes operation counts, parameter sizes, FLOPs, and Roofline arithmetic intensity",
        |opts| {
            let mut p = OptionParser::new("print-op-stats", opts);
            let ridge_flops_per_byte = p.f64_or(&["ridge"], 10.0)?;
            p.finish()?;
            Ok(Box::new(PrintOpStatsPass {
                ridge_flops_per_byte,
            }))
        },
    );
}
