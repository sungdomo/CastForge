//! Commercial-readiness serving integration tests covering KV formats, paged pools,
//! codecs/quantization, CacheBlend/Jenga, ARC/LRU eviction, DMA/GDS slabs, and token wire codecs.
#![cfg(feature = "serving")]

use castforge::ir::{Location, parse_mlir};
use castforge::passes::{
    ArcKvEvictionPolicy, AsymK16V8Codec, CBChunkMatch, CBGroupSpec, CacheBlendRopeSpec,
    CacheGenCdfCodec, ChainedBlockHashConfig, DynamicAllocRequest, EngineKvFormat,
    FULL_ATTENTION_WINDOW, GDS_DEFAULT_ALIGN_BYTES, GdsSlabAddressManager,
    IsolatedLruEvictionPolicy, KV_ZERO_SCALE_SENTINEL, KvAttentionMaskKind, KvBlockPool,
    KvDmaTransferMode, KvPageSpec, KvPrefixBloomFilter, KvSaltQuotaRegistry, KvScaleScope,
    KvStorageKeySpec, L2FaultInjectConfig, L2FaultInjectPolicy, LayerGroupPayloadSharder,
    PassManager, PassRegistry, TOKEN_WIRE_STRIDE, WarmPrefetchJobTable, WarmPrefetchStatus,
    analyze_kv_layer_groups, decode_kv_fs_filename, decode_kv_storage_key,
    direct_copy_format_supported, downsample_subchunk_swa_block_ids, encode_kv_fs_filename,
    encode_kv_storage_key, fold_unfold_hybrid_prefix_bitmaps, hash_packed_token_blocks_be,
    hash_prefix_token_blocks, longest_full_attention_hit, longest_joint_prefix_hit,
    longest_sliding_window_hit, num_packed_tokens, pack_token_ids_be, plan_cacheblend_retrieve,
    plan_dynamic_memory_pool, plan_jenga_kv_geometry, plan_kv_dma_transfer, re_rope_key_in_place,
    recalculate_subchunk_blocks_to_skip, unfold_chunk_range, unpack_token_ids_be,
};

#[test]
fn test_engine_kv_formats_and_heterogeneous_kv_layer_groups() {
    // Verify all 4 physical KV-cache layouts (NHD, HND, CrossLayer, MlaLatent)
    assert_eq!(
        EngineKvFormat::Nhd.physical_shape(32, 64, 16, 8, 128),
        vec![2, 64, 16, 8, 128]
    );
    assert_eq!(
        EngineKvFormat::Hnd.physical_shape(32, 64, 16, 8, 128),
        vec![2, 64, 8, 16, 128]
    );
    assert_eq!(
        EngineKvFormat::CrossLayer.physical_shape(32, 64, 16, 8, 128),
        vec![64, 32, 2, 16, 8, 128]
    );
    assert_eq!(
        EngineKvFormat::MlaLatent.physical_shape(32, 64, 16, 1, 512),
        vec![64, 16, 512]
    );
    assert!(
        EngineKvFormat::CrossLayer
            .index_expr("b", "l", "kv", "t", "h", "d")
            .contains("* NL + l")
    );

    // Build a 2-layer attention module and lower with `kv_format=cross_layer`
    let mlir = r#"
module @paged_kv_test {
  func.func @main(%q: tensor<2x4xf32>, %k: tensor<2x4xf32>, %v: tensor<2x4xf32>)
      -> tensor<2x4xf32> {
    %a0 = stablehlo.composite %q, %k, %v
      {name = "castforge.fused_attention", decomposition = @fused_attention_impl}
      : (tensor<2x4xf32>, tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
    %a1 = stablehlo.composite %a0, %k, %v
      {name = "castforge.fused_attention", decomposition = @fused_attention_impl}
      : (tensor<2x4xf32>, tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
    func.return %a1 : tensor<2x4xf32>
  }
}
"#;
    let mut module = parse_mlir(mlir).unwrap();
    let reg = PassRegistry::with_builtin_passes();
    let mut pm = PassManager::from_pipeline_str(
        &reg,
        "lower-paged-attention(page_block_size=16,max_blocks=32,kv_format=cross_layer)",
    )
    .unwrap();
    pm.run(&mut module).unwrap();

    let groups = analyze_kv_layer_groups(&module);
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].format, EngineKvFormat::CrossLayer);
    assert_eq!(groups[0].layer_indices, vec![0, 1]);
    assert_eq!(groups[0].page_block_size, 16);
    assert_eq!(groups[0].head_size, 4);

    let printed = castforge::ir::print_mlir(&module);
    assert!(printed.contains("castforge.kv_format = \"cross_layer\""));
    assert!(printed.contains("32, 2, 2, 16, 1, 4"));
    assert!(printed.contains("castforge.kv_layer_group = 0"));
    assert!(printed.contains("castforge.jenga_huge_block_bytes = 256"));
    assert!(printed.contains("castforge.jenga_pages_per_huge_block = 1"));
}

#[test]
fn test_jenga_kv_pool_geometry_and_hybrid_prefix_hit_planner() {
    // 1. Jenga Block-Pool Geometry:
    // Group 0 (e.g. MLA latent page): 3584 bytes (7 * 512), aligned to 256 -> can pad to 4096
    // Group 1 (e.g. GQA KV page): 4096 bytes, aligned to 256
    // Without padding, lcm(3584, 4096) = 28672. With <= 15% padding, 3584 pads to 4096.
    let specs = vec![
        KvPageSpec {
            data_bytes: 3584,
            stride_alignment: Some(256),
        },
        KvPageSpec {
            data_bytes: 4096,
            stride_alignment: Some(256),
        },
    ];
    let exact = plan_jenga_kv_geometry(&specs, 0.0, 1024 * 1024).unwrap();
    assert_eq!(exact.huge_block_bytes, 28672);
    assert_eq!(exact.pages_per_huge_block, vec![8, 7]);

    let padded = plan_jenga_kv_geometry(&specs, 0.15, 1024 * 1024).unwrap();
    assert_eq!(padded.huge_block_bytes, 4096);
    assert_eq!(padded.padded_page_bytes, vec![4096, 4096]);
    assert_eq!(padded.pages_per_huge_block, vec![1, 1]);

    // 2. Hybrid Full-Attention + Sliding-Window Prefix-Hit Planner:
    // Suppose we have 6 prompt blocks [0..6):
    // - Full-attention group has cached blocks: [true, true, true, true, true, false] -> max hit 5
    // - Sliding-window group (window = 2 blocks) evicted early blocks [0, 1] and kept [2, 3, 4]:
    //   cached = [false, false, true, true, true, false]
    //   Stopping at h = 5 requires blocks [3, 4] cached -> true!
    //   Stopping at h = 4 requires blocks [2, 3] cached -> true!
    //   Stopping at h = 3 requires blocks [1, 2] cached -> false (block 1 evicted)!
    let full_cached = [true, true, true, true, true, false];
    let sw_cached = [false, false, true, true, true, false];

    assert_eq!(longest_full_attention_hit(6, |i| full_cached[i]), 5);
    assert_eq!(longest_sliding_window_hit(6, 2, |i| sw_cached[i]), 5);

    let f_full = |i: usize| full_cached[i];
    let f_sw = |i: usize| sw_cached[i];
    let joint = longest_joint_prefix_hit(
        6,
        &[
            (KvAttentionMaskKind::FullAttention, &f_full),
            (
                KvAttentionMaskKind::SlidingWindow {
                    blocks_in_window: 2,
                },
                &f_sw,
            ),
        ],
    );
    assert_eq!(joint, 5);

    // Now suppose full-attention only cached [0, 1, 2] (hit = 3), while sliding-window cached
    // [false, false, true, true, true, false]. At upper = 3, sliding-window needs [1, 2] cached,
    // which fails, narrowing to h = 0!
    let full_short = [true, true, true, false, false, false];
    let f_full_short = |i: usize| full_short[i];
    let joint_narrowed = longest_joint_prefix_hit(
        6,
        &[
            (KvAttentionMaskKind::FullAttention, &f_full_short),
            (
                KvAttentionMaskKind::SlidingWindow {
                    blocks_in_window: 2,
                },
                &f_sw,
            ),
        ],
    );
    assert_eq!(joint_narrowed, 0);
}

#[test]
fn test_asym_k16_v8_kv_codec_and_scoped_scales() {
    // Shape: [num_pages = 2, page_tokens = 4, num_kv_heads = 2, head_dim = 8] -> 128 elems
    let (num_pages, page_tokens, num_kv_heads, head_dim) = (2, 4, 2, 8);
    let total = num_pages * page_tokens * num_kv_heads * head_dim;

    let k_orig: Vec<f32> = (0..total).map(|i| ((i as f32) - 64.0) * 0.05).collect();
    // Make page 0 normal-range and page 1 head 1 all-zero to verify KV_ZERO_SCALE_SENTINEL
    let mut v_orig: Vec<f32> = (0..total).map(|i| ((i as f32) - 32.0) * 0.1).collect();
    let head_stride = head_dim;
    let tok_stride = num_kv_heads * head_stride;
    let page_stride = page_tokens * tok_stride;
    for t in 0..page_tokens {
        for d in 0..head_dim {
            v_orig[page_stride + t * tok_stride + head_stride + d] = 0.0;
        }
    }

    for scope in [
        KvScaleScope::PerTensor,
        KvScaleScope::PerLayerHead,
        KvScaleScope::PerPageHead,
    ] {
        let enc = AsymK16V8Codec::encode(
            &k_orig,
            &v_orig,
            num_pages,
            page_tokens,
            num_kv_heads,
            head_dim,
            scope,
        )
        .unwrap();

        match scope {
            KvScaleScope::PerTensor => assert_eq!(enc.v_scales.len(), 1),
            KvScaleScope::PerLayerHead => assert_eq!(enc.v_scales.len(), num_kv_heads),
            KvScaleScope::PerPageHead => {
                assert_eq!(enc.v_scales.len(), num_pages * num_kv_heads);
                // Page 1, head 1 was zeroed -> scale must equal KV_ZERO_SCALE_SENTINEL (1.0)
                assert_eq!(enc.v_scales[3], KV_ZERO_SCALE_SENTINEL);
            }
        }

        // Verify ~25% byte reduction compared to 16-bit K+V (512B -> 384B + scale bytes)
        assert_eq!(enc.uncompressed_fp16_bytes(), 512);
        assert!(enc.payload_bytes() <= 400);

        let (k_dec, v_dec) = AsymK16V8Codec::decode(&enc);
        for (&ko, &kd) in k_orig.iter().zip(k_dec.iter()) {
            assert!((ko - kd).abs() < 5e-3, "K drift: {ko} vs {kd}");
        }
        for (&vo, &vd) in v_orig.iter().zip(v_dec.iter()) {
            assert!(!vd.is_nan());
            assert!((vo - vd).abs() < 0.08, "V drift: {vo} vs {vd}");
        }
    }
}

#[test]
fn test_cacheblend_delta_re_rope_in_place() {
    // Verify that rotating unrotated keys K_raw from 0 -> old_pos and then re-RoPEing in-place
    // from old_pos -> new_pos matches rotating K_raw directly from 0 -> new_pos, for both
    // NeoX half-split and GPT-J interleaved RoPE, including MLA trailing rope_base_offset!
    let k_raw: Vec<f32> = (0..48).map(|i| ((i as f32) + 1.0) * 0.125).collect();
    let zeros = [0i64, 0, 0];
    let old_pos = [5i64, 6, 7];
    let new_pos = [42i64, 43, 44];

    for (is_neox, rope_base_offset) in [(true, 0usize), (false, 0usize), (true, 4usize)] {
        let spec = CacheBlendRopeSpec {
            num_kv_heads: 2,
            head_stride: 8,
            rope_base_offset,
            rot_dim: 4,
            rope_theta: 10000.0,
            is_neox,
        };

        let mut k_via_delta = k_raw.clone();
        re_rope_key_in_place(&mut k_via_delta, &zeros, &old_pos, &spec).unwrap();
        re_rope_key_in_place(&mut k_via_delta, &old_pos, &new_pos, &spec).unwrap();

        let mut k_direct = k_raw.clone();
        re_rope_key_in_place(&mut k_direct, &zeros, &new_pos, &spec).unwrap();

        for (idx, (&a, &b)) in k_via_delta.iter().zip(k_direct.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-5,
                "Re-RoPE mismatch at idx={idx} (neox={is_neox}, offset={rope_base_offset}): \
                 {a} vs {b}"
            );
        }

        // For MLA (rope_base_offset = 4), verify the leading 4 latent dims per head were untouched
        if rope_base_offset == 4 {
            for t in 0..3 {
                for h in 0..2 {
                    let base = t * 16 + h * 8;
                    assert_eq!(&k_via_delta[base..base + 4], &k_raw[base..base + 4]);
                }
            }
        }
    }
}

#[test]
fn test_chained_prefix_cache_block_hashing_and_adapter_salt() {
    // 3 full blocks of 4 + 2 trailing ragged tokens
    let prompt_a = [10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33, 99, 100];
    let prompt_b = [10, 11, 12, 13, 20, 21, 22, 23, 40, 41, 42, 43]; // shares first 2 blocks of 4

    let cfg = ChainedBlockHashConfig {
        block_size: 4,
        seed: 7,
        salt: b"llama3-8b:lora_finance_v1",
        parent_hash: None,
    };

    let hashes_a = hash_prefix_token_blocks(&prompt_a, &cfg).unwrap();
    let hashes_b = hash_prefix_token_blocks(&prompt_b, &cfg).unwrap();

    // Trailing 2 ragged tokens in prompt_a are dropped -> 3 full blocks
    assert_eq!(hashes_a.len(), 3);
    assert_eq!(hashes_b.len(), 3);
    // First 2 blocks match identically; 3rd block diverges
    assert_eq!(hashes_a[0], hashes_b[0]);
    assert_eq!(hashes_a[1], hashes_b[1]);
    assert_ne!(hashes_a[2], hashes_b[2]);

    // Resuming from parent_hash = Some(hashes_a[1]) for block 2 must match hashes_a[2]
    let cfg_resume = ChainedBlockHashConfig {
        block_size: 4,
        seed: 7,
        salt: b"llama3-8b:lora_finance_v1",
        parent_hash: Some(hashes_a[1]),
    };
    let resumed = hash_prefix_token_blocks(&prompt_a[8..12], &cfg_resume).unwrap();
    assert_eq!(resumed, vec![hashes_a[2]]);

    // Changing the LoRA adapter salt changes every block hash from block 0 onward
    let cfg_diff_salt = ChainedBlockHashConfig {
        block_size: 4,
        seed: 7,
        salt: b"llama3-8b:lora_medical_v2",
        parent_hash: None,
    };
    let hashes_diff = hash_prefix_token_blocks(&prompt_a, &cfg_diff_salt).unwrap();
    assert_ne!(hashes_a[0], hashes_diff[0]);
}

#[test]
fn test_intrusive_lru_kv_block_pool_revival_and_reverse_chain_eviction() {
    let mut pool = KvBlockPool::new(3);
    assert_eq!(pool.free_count(), 3);

    // Allocate 3 blocks: commit b0 (root prefix) and b1 (child prefix), leave b2 uncommitted
    let b0 = pool.allocate().unwrap();
    let b1 = pool.allocate().unwrap();
    let b2 = pool.allocate().unwrap();
    assert_eq!((b0, b1, b2), (0, 1, 2));
    assert_eq!(pool.free_count(), 0);

    pool.commit(b0, 0xAAAA);
    pool.commit(b1, 0xBBBB);

    // Release chain [b0, b1] in reverse order -> b1 goes to free list first, then b0 at MRU tail.
    // Release uncommitted b2 -> goes to the FRONT (LRU head) so it is reused before evicting b1/b0!
    pool.release_request_chain(&[b0, b1]);
    pool.release_block(b2);
    assert_eq!(pool.free_count(), 3);

    // Next allocation MUST recycle uncommitted b2 (front of free list) without evicting b0 or b1!
    let recycled = pool.allocate().unwrap();
    assert_eq!(recycled, b2);

    // Revive b0 from the free list via prefix hit in O(1):
    let revived_b0 = pool.touch_or_revive_prefix(0xAAAA).unwrap();
    assert_eq!(revived_b0, b0);
    assert_eq!(pool.free_count(), 1); // Only b1 remains on the free list

    // Next allocation must evict b1 (the tail of the chain, which was freed before b0)
    let evicted = pool.allocate().unwrap();
    assert_eq!(evicted, b1);
    assert!(pool.touch_or_revive_prefix(0xBBBB).is_none());
}

#[test]
fn test_kv_dma_transfer_planner_and_pin_chunk_boundary_splitting() {
    assert!(direct_copy_format_supported(EngineKvFormat::Nhd));
    assert!(direct_copy_format_supported(EngineKvFormat::CrossLayer));
    assert!(direct_copy_format_supported(EngineKvFormat::MlaLatent));
    assert!(!direct_copy_format_supported(EngineKvFormat::Hnd));

    // 1. Hnd format must select StagedSmKernel
    let hnd_plan = plan_kv_dma_transfer(EngineKvFormat::Hnd, 4, 1024, &[0], 0, 4096);
    assert_eq!(hnd_plan.mode, KvDmaTransferMode::StagedSmKernel);
    assert_eq!(hnd_plan.entries.len(), 4);

    // 2. CrossLayer collapses all 4 layers (4 * 1024 = 4096B) into a single DirectCopy2DPitched
    // entry when aligned, or splits across pin-chunk boundaries when straddling `align = 4096`!
    let cross_aligned = plan_kv_dma_transfer(EngineKvFormat::CrossLayer, 4, 1024, &[2], 0, 4096);
    assert_eq!(cross_aligned.mode, KvDmaTransferMode::DirectCopy2DPitched);
    assert_eq!(cross_aligned.entries.len(), 1);
    assert_eq!(cross_aligned.pin_boundary_splits, 0);
    assert_eq!(cross_aligned.entries[0].width_bytes, 4096);

    // Start at host_offset = 3072 with pin-chunk alignment = 4096 -> 4096B transfer straddles
    // boundary 4096 and must split into [3072..4096) (1024B) + [4096..7168) (3072B)!
    let cross_split = plan_kv_dma_transfer(EngineKvFormat::CrossLayer, 4, 1024, &[2], 3072, 4096);
    assert_eq!(cross_split.mode, KvDmaTransferMode::DirectCopy2DPitched);
    assert_eq!(cross_split.pin_boundary_splits, 1);
    assert_eq!(cross_split.entries.len(), 2);
    assert_eq!(cross_split.entries[0].host_offset, 3072);
    assert_eq!(cross_split.entries[0].width_bytes, 1024);
    assert_eq!(cross_split.entries[1].host_offset, 4096);
    assert_eq!(cross_split.entries[1].width_bytes, 3072);
}

#[test]
fn test_cachegen_16bit_monotonic_cdf_and_arithmetic_coding_roundtrip() {
    let codec = CacheGenCdfCodec::new(16);
    // Highly skewed KV quantization bin stream (concentrated around center bin 8)
    let symbols: Vec<u8> = (0..64)
        .map(|i| match i % 8 {
            0..=5 => 8,
            6 => 7,
            _ => 9,
        })
        .collect();

    let cdf = codec.compute_channel_cdf(&symbols);
    assert_eq!(cdf.len(), 17);
    assert_eq!(cdf[0], 0);
    // Strictly monotonic (`cdf[i + 1] > cdf[i]` even for zero-count bins!)
    for pair in cdf.windows(2) {
        assert!(pair[1] > pair[0]);
    }

    let bitstream = codec.encode_channel(&cdf, &symbols);
    // Skewed 64-symbol stream compresses well below 64 raw bytes
    assert!(bitstream.len() < 32);

    let decoded = codec.decode_channel(&cdf, &bitstream, symbols.len());
    assert_eq!(decoded, symbols);
}

#[test]
fn test_cacheblend_batched_retrieve_plan_waves_and_staging() {
    let groups = vec![CBGroupSpec {
        group_idx: 0,
        num_layers: 2,
        slot_tokens: 16,
        num_temp_slots: 2, // double-buffered temporary staging slots
        bytes_per_token_per_layer: 128,
        rope_enabled: true,
    }];

    // 3 non-block-aligned RAG chunks -> must partition into 2 waves (`[chunk0, chunk1]` and
    // `[chunk2]`) because `num_temp_slots = 2`!
    let chunks = vec![
        CBChunkMatch {
            host_offset: 0,
            num_tokens: 8, // 2 * 8 * 128 = 2048B (aligned within [0..4096))
            old_start_pos: 0,
            cur_start_pos: 0, // no position shift -> no re-RoPE needed!
            slot_mapping_offset: 0,
        },
        CBChunkMatch {
            host_offset: 3072,
            num_tokens: 8, // 2048B starting at 3072 -> straddles 4096 pin boundary!
            old_start_pos: 10,
            cur_start_pos: 42, // position shifted -> emits CBRopeVar(old=10, cur=42)
            slot_mapping_offset: 8,
        },
        CBChunkMatch {
            host_offset: 8192,
            num_tokens: 6,
            old_start_pos: 5,
            cur_start_pos: 20,
            slot_mapping_offset: 16,
        },
    ];

    let steps = plan_cacheblend_retrieve(&groups, &chunks, 4096);
    assert_eq!(steps.len(), 2);

    // Wave 0: 2 chunks -> chunk 0 has 1 aligned staging copy, chunk 1 splits into 2 copies
    assert_eq!(steps[0].staging_copies.len(), 3);
    assert_eq!(steps[0].ropes.len(), 1); // only chunk 1 (slot_idx = 1) needed re-RoPE
    assert_eq!(steps[0].ropes[0].slot_idx, 1);
    assert_eq!(steps[0].ropes[0].old_st, 10);
    assert_eq!(steps[0].ropes[0].cur_st, 42);
    assert_eq!(steps[0].scatters.len(), 2);

    // Wave 1: chunk 2 reuses `slot_idx = 0`!
    assert_eq!(steps[1].staging_copies.len(), 1);
    assert_eq!(steps[1].ropes.len(), 1);
    assert_eq!(steps[1].ropes[0].slot_idx, 0);
    assert_eq!(steps[1].scatters.len(), 1);
    assert_eq!(steps[1].scatters[0].slot_idx, 0);
    assert_eq!(steps[1].scatters[0].n_tok, 6);
}

#[test]
fn test_arc_kv_eviction_policy_ghost_adaptation_and_scan_resistance() {
    let mut arc = ArcKvEvictionPolicy::new();
    // Admit request chain [100, 101, 102, 103] -> processed in reverse so 103 is at T1 LRU head
    arc.on_keys_created(&[100, 101, 102, 103]);
    assert_eq!(arc.t1_len(), 4);
    assert_eq!(arc.t2_len(), 0);

    // Touch shared root prefix [100, 101] -> promoted to frequent list `T2`!
    arc.on_keys_touched(&[100, 101]);
    assert_eq!(arc.t1_len(), 2); // [103, 102] remain in T1
    assert_eq!(arc.t2_len(), 2); // [101, 100] in T2

    // Evict 50% (2 keys) -> since |T1| >= int(p=0), victims come from T1 in suffix-first order!
    let victims = arc.select_and_evict_victims(0.5);
    assert_eq!(victims, vec![103, 102]);
    assert_eq!(arc.t1_len(), 0);
    assert_eq!(arc.t2_len(), 2); // Frequent prefix [100, 101] survived the eviction!
    assert_eq!(arc.b1_len(), 2); // [103, 102] recorded in ghost list B1

    // Recreate ghost key 103 from B1 -> grows `target_t1_size` (`p > 0`) and promotes 103 to T2
    arc.on_keys_created(&[103]);
    assert!(arc.target_t1_size() >= 1.0);
    assert_eq!(arc.b1_len(), 1);
    assert_eq!(arc.t2_len(), 3);
}

#[test]
fn test_kv_salt_quota_registry_allowlist_and_bootstrap_exempt_lenses() {
    let mut reg = KvSaltQuotaRegistry::new();
    reg.set_quota("tenant_alpha", 4096);

    // 1. Registered tenant resolves to 4096 under both lenses
    assert!(reg.has_quota("tenant_alpha"));
    assert_eq!(reg.get_limit_bytes("tenant_alpha"), 4096);
    assert_eq!(reg.effective_limit_bytes("tenant_alpha"), Some(4096));
    assert_eq!(reg.over_quota_bytes("tenant_alpha", 5120, false), 1024);

    // 2. Unregistered tenant before `set_default_limit_bytes`:
    // - Strict allowlist lens resolves to `0` (evicts all 2048 bytes on local workers)
    // - Coordinator bootstrap lens resolves to `None` (exempt: 0 bytes over quota!)
    assert!(!reg.has_quota("tenant_unknown"));
    assert_eq!(reg.get_limit_bytes("tenant_unknown"), 0);
    assert_eq!(reg.effective_limit_bytes("tenant_unknown"), None);
    assert_eq!(reg.over_quota_bytes("tenant_unknown", 2048, true), 2048);
    assert_eq!(reg.over_quota_bytes("tenant_unknown", 2048, false), 0);

    // 3. Arm strict allowlist on coordinator (`set_default_limit_bytes(Some(0))`) after sync
    reg.set_default_limit_bytes(Some(0));
    assert_eq!(reg.effective_limit_bytes("tenant_unknown"), Some(0));
    assert_eq!(reg.over_quota_bytes("tenant_unknown", 2048, false), 2048);

    assert!(reg.delete_quota("tenant_alpha"));
    assert!(!reg.has_quota("tenant_alpha"));
}

#[test]
fn test_hybrid_prefix_bitmap_fold_unfold_non_monotonic_recovery() {
    assert_eq!(unfold_chunk_range(4, FULL_ATTENTION_WINDOW), (0, 4));
    assert_eq!(unfold_chunk_range(4, 2), (2, 4));
    assert_eq!(unfold_chunk_range(4, 1), (3, 4)); // Mamba w=1

    // 3 object groups over 4 chunks:
    // - Group 0 (Full attention, w = -1): chunks [0, 1, 2] present, chunk 3 missing
    // - Group 1 (Sliding window, w = 2): chunk 0 evicted! chunks [1, 2, 3] present
    // - Group 2 (Mamba state, w = 1): only chunk 2 present!
    // Notice that at length L = 1 (chunk 0) and L = 2 (chunks 0..2), Group 1 & 2 cannot serve
    // because chunk 0 is missing, so `servable` is `[false, false, true, false]`!
    // Picking `highest_set_bit` recovers `hit_length = 3` (`j = 2`)!
    let presence = vec![
        vec![true, true, true, false],
        vec![false, true, true, true],
        vec![false, false, true, false],
    ];
    let windows = vec![FULL_ATTENTION_WINDOW, 2, 1];
    let (hit_len, servable, retain) = fold_unfold_hybrid_prefix_bitmaps(&presence, &windows);

    assert_eq!(hit_len, 3);
    assert_eq!(servable, vec![false, false, true, false]);
    // Unfold retain masks for `hit_len = 3`:
    assert_eq!(retain[0], vec![true, true, true, false]); // Full attention: [0..3)
    assert_eq!(retain[1], vec![false, true, true, false]); // Sliding w=2: [1..3)
    assert_eq!(retain[2], vec![false, false, true, false]); // Mamba w=1: [2..3)
}

#[test]
fn test_isolated_lru_per_salt_eviction_preserves_other_tenants() {
    let mut policy = IsolatedLruEvictionPolicy::new();

    // Tenant A creates sequence chunks [10, 11, 12, 13] -> inserted in reverse order
    // so LRU order is [13, 12, 11, 10] (later chunks evicted before earlier prefix chunks!)
    policy.on_keys_created("tenant-a", &[10, 11, 12, 13]);
    policy.on_keys_created("tenant-b", &[20, 21]);

    assert_eq!(policy.resident_len_for_salt("tenant-a"), 4);
    assert_eq!(policy.resident_len_for_salt("tenant-b"), 2);
    assert_eq!(policy.total_resident_len(), 6);

    // Touching chunk 13 in tenant-a promotes it to MRU -> LRU order becomes [12, 11, 10, 13]
    policy.on_keys_touched("tenant-a", &[13]);

    // Evict 50% of tenant-a's bucket -> evicts [12, 11]; tenant-b is completely untouched!
    let evicted = policy.evict_for_salt("tenant-a", 0.5);
    assert_eq!(evicted, vec![12, 11]);
    assert_eq!(policy.resident_len_for_salt("tenant-a"), 2);
    assert_eq!(policy.resident_len_for_salt("tenant-b"), 2);
}

#[test]
fn test_gds_slab_address_manager_alignment_all_or_nothing_and_coalescing() {
    // 16 KiB total backing file (4 x 4096-byte pages)
    let mut mgr = GdsSlabAddressManager::new(16_384, GDS_DEFAULT_ALIGN_BYTES);
    assert_eq!(mgr.free_size_bytes(), 16_384);
    assert_eq!(mgr.align_up(5_000), 8_192);

    // Allocate 2 slabs of 3,000 logical bytes -> each rounds up to 4,096 physical bytes
    let batch1 = mgr
        .allocate_batch(3_000, 2)
        .expect("2 x 4KiB should succeed");
    assert_eq!(batch1.len(), 2);
    assert_eq!(batch1[0].offset, 0);
    assert_eq!(batch1[0].physical_size, 4_096);
    assert_eq!(batch1[1].offset, 4_096);
    assert_eq!(mgr.free_size_bytes(), 8_192);

    // Request 3 more 4KiB slabs when only 2 (8,192B) remain -> all-or-nothing rollback!
    assert!(mgr.allocate_batch(3_000, 3).is_none());
    // Free size and fragment count must be completely restored after rollback!
    assert_eq!(mgr.free_size_bytes(), 8_192);
    assert_eq!(mgr.free_fragment_count(), 1);

    // Freeing the first slab creates 2 fragments ([0..4096) and [8192..16384));
    // freeing the second slab ([4096..8192)) coalesces everything back into 1 contiguous region!
    mgr.free_region(batch1[0]);
    assert_eq!(mgr.free_fragment_count(), 2);
    mgr.free_region(batch1[1]);
    assert_eq!(mgr.free_fragment_count(), 1);
    assert_eq!(mgr.free_size_bytes(), 16_384);
}

#[test]
fn test_kv_prefix_bloom_filter_optimal_sizing_and_batch_dedup() {
    let mut bf = KvPrefixBloomFilter::new(1_000, 0.01);
    // m = floor(-(1000 * ln(0.01)) / (ln(2)^2)) = 9585, k = floor((9585/1000) * ln(2)) = 6
    assert_eq!(bf.bit_size(), 9_585);
    assert_eq!(bf.hash_count(), 6);
    assert_eq!(bf.bits_set(), 0);

    // Batch with duplicates [101, 202, 101, 303, 202] -> exactly 3 newly observed unique keys!
    let new_count = bf.add_batch_and_count_new(&[101, 202, 101, 303, 202]);
    assert_eq!(new_count, 3);
    assert_eq!(bf.item_count(), 3);
    assert!(bf.contains(101));
    assert!(bf.contains(202));
    assert!(bf.contains(303));
    assert!(!bf.contains(999_999));
    assert!(bf.fill_rate() > 0.0);

    bf.clear();
    assert_eq!(bf.item_count(), 0);
    assert_eq!(bf.bits_set(), 0);
}

#[test]
fn test_warm_prefetch_job_table_consume_once_lifecycle() {
    let mut table = WarmPrefetchJobTable::new();
    assert_eq!(table.poll("req-missing"), WarmPrefetchStatus::Unknown);

    // Submit 2 object groups of 3 keys each (6 total requested keys)
    table.submit("req-1", &[vec![10, 11, 12], vec![20, 21, 22]]);
    assert_eq!(table.active_job_count(), 1);
    assert_eq!(table.poll("req-1"), WarmPrefetchStatus::Pending);

    // Complete with 4 out of 6 keys found in L2
    assert!(table.record_completion("req-1", &[vec![true, true, false], vec![true, false, true]]));

    // First poll after completion returns `Completed { found_keys: 4, total_keys: 6 }` and drops it
    assert_eq!(
        table.poll("req-1"),
        WarmPrefetchStatus::Completed {
            found_keys: 4,
            total_keys: 6,
        }
    );
    assert_eq!(table.active_job_count(), 0);
    // Subsequent poll for the same request_id returns `Unknown` (consume-once semantics)
    assert_eq!(table.poll("req-1"), WarmPrefetchStatus::Unknown);
}

#[test]
fn test_layer_group_payload_sharder_qualifiers_and_roundtrip() {
    // 5 layers, group size 2 -> 3 groups: layers_0_1 (2), layers_2_3 (2), layers_4_4 (1)
    let sharder = LayerGroupPayloadSharder::new(5, 2, 2);
    assert_eq!(sharder.num_groups(), 3);
    assert_eq!(sharder.group_qualifier(0), "layers_0_1");
    assert_eq!(sharder.group_qualifier(1), "layers_2_3");
    assert_eq!(sharder.group_qualifier(2), "layers_4_4");

    // 4 bytes per layer per KV component -> total = 2 * 5 * 4 = 40 bytes
    let payload: Vec<u8> = (0u8..40u8).collect();
    // Indivisible payload length (39) must be rejected
    assert!(sharder.shard(&payload[..39]).is_none());

    let mut shards = sharder.shard(&payload).expect("valid payload");
    assert_eq!(shards.len(), 3);
    assert_eq!(shards["layers_0_1"].len(), 16);
    assert_eq!(shards["layers_2_3"].len(), 16);
    assert_eq!(shards["layers_4_4"].len(), 8);

    let reassembled = sharder.reassemble(&shards).expect("valid shards");
    assert_eq!(reassembled, payload);

    // Removing a required group shard causes reassembly to fail cleanly
    shards.shift_remove("layers_2_3");
    assert!(sharder.reassemble(&shards).is_none());
}

#[test]
fn test_reversible_kv_storage_key_and_fs_filename_codec() {
    let unsalted = KvStorageKeySpec {
        model_name: "meta-llama/Llama-3-8B".to_string(),
        kv_rank: 3,
        object_group_id: 1,
        chunk_hash: 0x0123_4567_89ab_cdef,
        cache_salt: String::new(),
    };
    let wire = encode_kv_storage_key(&unsalted);
    // Unsalted key omits trailing `@salt`
    assert_eq!(wire, "meta-llama/Llama-3-8B@00000003@1@0123456789abcdef");
    assert_eq!(decode_kv_storage_key(&wire), Some(unsalted.clone()));

    let fs_name = encode_kv_fs_filename(&unsalted);
    assert_eq!(
        fs_name,
        "meta-llama-SEP-Llama-3-8B@0x00000003@1@0123456789abcdef.data"
    );
    assert_eq!(decode_kv_fs_filename(&fs_name), Some(unsalted));

    let salted = KvStorageKeySpec {
        model_name: "deepseek-ai/DeepSeek-V3".to_string(),
        kv_rank: 12,
        object_group_id: 2,
        chunk_hash: 0xfedc_ba98_7654_3210,
        cache_salt: "tenant-prod".to_string(),
    };
    let salted_fs = encode_kv_fs_filename(&salted);
    assert!(salted_fs.ends_with("@tenant-prod.data"));
    assert_eq!(decode_kv_fs_filename(&salted_fs), Some(salted));
    assert!(decode_kv_fs_filename("missing_extension").is_none());
}

#[test]
fn test_l2_fault_inject_policy_tail_ratios_and_trim_mask() {
    let keys: Vec<KvStorageKeySpec> = (0..5)
        .map(|i| KvStorageKeySpec {
            model_name: "llama".to_string(),
            kv_rank: 0,
            object_group_id: 0,
            chunk_hash: 1000 + i,
            cache_salt: String::new(),
        })
        .collect();

    // `gap_indices = [1]` (2nd chunk) + `gap_tail_ratios = [0.5, 0.0]`
    // For n = 5:
    // - ratio 0.5 -> round((1 - 0.5) * 4) = 2 (middle chunk)
    // - ratio 0.0 -> round((1 - 0.0) * 4) = 4 (last chunk)
    let policy = L2FaultInjectPolicy::new(L2FaultInjectConfig {
        rate: 0.0,
        seed: 42,
        gap_indices: vec![1],
        gap_tail_ratios: vec![0.5, 0.0],
    });
    assert_eq!(policy.drop_positions(&keys), vec![1, 2, 4]);

    let lookup_bitmap = vec![true, true, true, true, true];
    let (load_bitmap, trim_mask) = policy.fault_load_bitmap(&keys, &lookup_bitmap);
    assert_eq!(load_bitmap, vec![true, false, false, true, false]);
    assert_eq!(trim_mask, vec![false, true, true, false, true]);
}

#[test]
fn test_subchunk_swa_block_id_downsampling_and_skip_recalculation() {
    // Example for `downsample_and_stage_block_ids`:
    // block_size = 32, chunk_tokens = 128 (4 blocks/chunk), 2 chunks (8 blocks total):
    // - Full attention (subchunk_sw = 128): keeps all [1..=8]
    // - SWA (subchunk_sw = 64 -> 2 blocks/chunk): keeps trailing 2 blocks -> [13, 14, 17, 18]
    let full_blocks = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let swa_blocks = vec![11, 12, 13, 14, 15, 16, 17, 18];

    assert_eq!(
        downsample_subchunk_swa_block_ids(&full_blocks, 128, 128, 32),
        Some(vec![1, 2, 3, 4, 5, 6, 7, 8])
    );
    assert_eq!(
        downsample_subchunk_swa_block_ids(&swa_blocks, 128, 64, 32),
        Some(vec![13, 14, 17, 18])
    );
    // Non-multiple of blocks_per_chunk (4) is rejected
    assert!(downsample_subchunk_swa_block_ids(&[11, 12, 13], 128, 64, 32).is_none());

    // Skip recalculation when blocks_per_chunk = 4, blocks_per_window = 2:
    // - skipping 5 original blocks = 1 full chunk (2 window blocks) + 1 tail block (which falls
    //   inside the 2 already-dropped blocks of chunk 1 -> 0 extra tail skip) = 2
    // - skipping 7 original blocks = 1 full chunk (2 window blocks) + (3 - 2 = 1 tail skip) = 3
    assert_eq!(recalculate_subchunk_blocks_to_skip(4, 2, 5), 2);
    assert_eq!(recalculate_subchunk_blocks_to_skip(4, 2, 7), 3);
}

#[test]
fn test_token_wire_codec_be_and_zero_unpack_chunk_hashing() {
    assert_eq!(TOKEN_WIRE_STRIDE, 4);
    let tokens = vec![101u32, 2054, 3099, 4096, 5120, 6144];
    let packed = pack_token_ids_be(&tokens);
    assert_eq!(packed.len(), 6 * 4);
    assert_eq!(num_packed_tokens(&packed), 6);
    assert_eq!(unpack_token_ids_be(&packed), Some(tokens));

    // Ragged byte slice not divisible by `TOKEN_WIRE_STRIDE` (4) is rejected
    assert!(unpack_token_ids_be(&packed[..23]).is_none());

    // Zero-unpack chained hashing over 2 chunks of 3 tokens each
    let h_all = hash_packed_token_blocks_be(&packed, 3, 0);
    assert_eq!(h_all.len(), 2);
    assert_ne!(h_all[0], h_all[1]);

    // Modifying a token in chunk 0 cascades to chunk 1's chained hash!
    let mut modified = packed.clone();
    modified[3] ^= 1;
    let h_mod = hash_packed_token_blocks_be(&modified, 3, 0);
    assert_ne!(h_all[0], h_mod[0]);
    assert_ne!(h_all[1], h_mod[1]);
}

#[test]
fn test_dynamic_memory_pool_lcm_alignment_can_share_and_bulk_slice() {
    // Provide 3 allocations out of topological order:
    // - `buf_late` (first_use = 5..8, size = 256, align = 128)
    // - `buf_a` (first_use = 1..3, size = 256, align = 64)
    // - `buf_b` (first_use = 2..4, size = 128, align = 96) -> overlaps `buf_a`!
    // Notice `buf_late` (5..8) executes strictly after both `buf_a` (1..3) and `buf_b` (2..4),
    // so `buf_late` can share offset 0 with `buf_a`!
    let allocs = vec![
        DynamicAllocRequest {
            name: "buf_late".to_string(),
            size_bytes: 256,
            alignment_bytes: 128,
            first_use_idx: 5,
            last_use_idx: 8,
            location: Location::Named("loc_late".to_string()),
        },
        DynamicAllocRequest {
            name: "buf_a".to_string(),
            size_bytes: 256,
            alignment_bytes: 64,
            first_use_idx: 1,
            last_use_idx: 3,
            location: Location::Named("loc_a".to_string()),
        },
        DynamicAllocRequest {
            name: "buf_b".to_string(),
            size_bytes: 128,
            alignment_bytes: 96,
            first_use_idx: 2,
            last_use_idx: 4,
            location: Location::Named("loc_b".to_string()),
        },
    ];

    let plan = plan_dynamic_memory_pool(&allocs);
    // Ordered by `first_use_idx`: ["buf_a", "buf_b", "buf_late"]
    assert_eq!(plan.ordered_names, vec!["buf_a", "buf_b", "buf_late"]);
    // LCM(64, 96, 128) = 384
    assert_eq!(plan.pool_alignment_bytes, 384);
    // `buf_a` at 0 (size 256); `buf_b` conflicts with `buf_a` and needs 96-byte alignment -> 288;
    // `buf_late` shares with both `buf_a` and `buf_b` -> placed at offset 0!
    assert_eq!(plan.bulk_slice_offsets, vec![0, 288, 0]);
    assert_eq!(plan.high_watermark_bytes, 288 + 128);
    assert_eq!(
        plan.fused_location,
        Location::Named("loc_a+loc_b+loc_late".to_string())
    );
}
