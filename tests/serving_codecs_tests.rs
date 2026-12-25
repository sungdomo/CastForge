//! Integration tests for optional pure-Rust KV-cache codecs and cryptographic framing utilities
//! in `castforge-serving` (`--features serving`).

#![cfg(feature = "serving")]

use castforge::passes::serving::{
    AESGCM_FRAME_OVERHEAD_BYTES, AESGCM_IV_BYTES, AESGCM_WIRE_VERSION, AesGcmFrameSerde,
    ApiKeyVerifier, ArcKvEvictionPolicy, AsymK16V8Codec, BlendTokenRangeMatcher,
    CacheBlendRopeSpec, CacheGenCdfCodec, EncodedAsymKvPage, HkdfTenantKeyProvider, KvScaleScope,
    MAX_CACHED_TENANTS, re_rope_key_in_place,
};
use std::time::Instant;

#[test]
fn test_asym_k16v8_codec_roundtrip_all_scopes() {
    let (pages, toks, heads, dim) = (2, 2, 2, 4);
    let n = pages * toks * heads * dim;
    let k: Vec<f32> = (0..n).map(|i| (i as f32 - 16.0) * 0.125).collect();
    let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.3).sin() * 2.0).collect();

    for scope in [
        KvScaleScope::PerTensor,
        KvScaleScope::PerLayerHead,
        KvScaleScope::PerPageHead,
    ] {
        let enc =
            AsymK16V8Codec::encode(&k, &v, pages, toks, heads, dim, scope).expect("encode k16v8");
        assert!(enc.payload_bytes() < enc.uncompressed_fp16_bytes());
        let (k_dec, v_dec) = AsymK16V8Codec::decode(&enc).expect("decode k16v8");
        for (&a, &b) in k.iter().zip(&k_dec) {
            assert!((a - b).abs() < 1e-2, "k diff: {a} vs {b}");
        }
        for (&a, &b) in v.iter().zip(&v_dec) {
            assert!((a - b).abs() < 0.03, "v diff: {a} vs {b}");
        }
    }

    // Zero tensor uses sentinel scale without NaNs.
    let zeros = vec![0.0_f32; n];
    let enc_z = AsymK16V8Codec::encode(
        &zeros,
        &zeros,
        pages,
        toks,
        heads,
        dim,
        KvScaleScope::PerPageHead,
    )
    .expect("encode zeros");
    let (_, v_z) = AsymK16V8Codec::decode(&enc_z).expect("decode zeros");
    assert!(v_z.iter().all(|&x| x == 0.0 && x.is_finite()));
}

#[test]
fn test_re_rope_key_in_place_is_invertible() {
    let spec = CacheBlendRopeSpec {
        num_kv_heads: 2,
        head_stride: 4,
        rope_base_offset: 0,
        rot_dim: 4,
        rope_theta: 10_000.0,
        is_neox: true,
    };
    let orig: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.25).collect();
    let mut buf = orig.clone();
    re_rope_key_in_place(&mut buf, &[2, 3], &[10, 15], &spec).expect("forward rope");
    assert!((buf[0] - orig[0]).abs() > 1e-3);
    re_rope_key_in_place(&mut buf, &[10, 15], &[2, 3], &spec).expect("inverse rope");
    for (&a, &b) in orig.iter().zip(&buf) {
        assert!((a - b).abs() < 1e-5, "rope roundtrip diff: {a} vs {b}");
    }
}

/// Baseline un-hoisted reference implementation matching the original per-head/per-dim algorithm.
fn naive_re_rope_key_in_place(
    key_buf: &mut [f32],
    old_positions: &[i64],
    new_positions: &[i64],
    spec: &CacheBlendRopeSpec,
) {
    let num_tokens = old_positions.len();
    let tok_stride = spec.num_kv_heads * spec.head_stride;
    let half = spec.rot_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / spec.rope_theta.powf((2 * i) as f32 / spec.rot_dim as f32))
        .collect();
    for t in 0..num_tokens {
        let delta_pos = (new_positions[t] - old_positions[t]) as f32;
        if delta_pos == 0.0 {
            continue;
        }
        for h in 0..spec.num_kv_heads {
            let base = t * tok_stride + h * spec.head_stride + spec.rope_base_offset;
            for (i, &freq) in inv_freq.iter().enumerate() {
                let angle = delta_pos * freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let (idx0, idx1) = if spec.is_neox {
                    (base + i, base + i + half)
                } else {
                    (base + 2 * i, base + 2 * i + 1)
                };
                let k0 = key_buf[idx0];
                let k1 = key_buf[idx1];
                key_buf[idx0] = k0 * cos_a - k1 * sin_a;
                key_buf[idx1] = k0 * sin_a + k1 * cos_a;
            }
        }
    }
}

#[test]
fn test_re_rope_key_in_place_layouts_deltas_and_base_offset() {
    let cases: &[(&str, &[i64], &[i64])] = &[
        (
            "constant_delta",
            &[10, 11, 12, 13, 14, 15],
            &[42, 43, 44, 45, 46, 47],
        ),
        (
            "varying_deltas",
            &[0, 5, 10, 20, 30, 40],
            &[7, 2, 17, 20, 37, 15],
        ),
        ("zero_delta_skips", &[4, 5, 6, 7, 8, 9], &[4, 5, 6, 7, 8, 9]),
        (
            "mixed_zero_and_repeated",
            &[0, 1, 2, 3, 4, 5],
            &[12, 1, 14, 3, 16, 17],
        ),
    ];

    for is_neox in [true, false] {
        for &(rope_base_offset, head_stride, rot_dim) in &[(0usize, 8usize, 8usize), (4, 16, 8)] {
            let spec = CacheBlendRopeSpec {
                num_kv_heads: 3,
                head_stride,
                rope_base_offset,
                rot_dim,
                rope_theta: 10_000.0,
                is_neox,
            };
            let num_tokens = 6;
            let total = num_tokens * spec.num_kv_heads * spec.head_stride;
            let orig: Vec<f32> = (0..total)
                .map(|i| ((i as f32) * 0.17 - 1.3).sin())
                .collect();

            for &(label, old_pos, new_pos) in cases {
                let mut opt_buf = orig.clone();
                let mut ref_buf = orig.clone();

                re_rope_key_in_place(&mut opt_buf, old_pos, new_pos, &spec)
                    .expect("optimized re_rope");
                naive_re_rope_key_in_place(&mut ref_buf, old_pos, new_pos, &spec);

                for (idx, (&a, &b)) in opt_buf.iter().zip(&ref_buf).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "bit mismatch at idx={idx} case={label} neox={is_neox} \
                         offset={rope_base_offset}: opt={a} ref={b}"
                    );
                }

                // Prefix and suffix outside [rope_base_offset..rope_base_offset + rot_dim]
                // must remain bit-for-bit untouched.
                let tok_stride = spec.num_kv_heads * spec.head_stride;
                for t in 0..num_tokens {
                    for h in 0..spec.num_kv_heads {
                        let head_base = t * tok_stride + h * spec.head_stride;
                        for d in 0..spec.head_stride {
                            if d < rope_base_offset || d >= rope_base_offset + rot_dim {
                                assert_eq!(
                                    opt_buf[head_base + d].to_bits(),
                                    orig[head_base + d].to_bits(),
                                    "untouched dim {d} modified for case={label}"
                                );
                            }
                        }
                    }
                    if old_pos[t] == new_pos[t] {
                        let tok_slice_opt = &opt_buf[t * tok_stride..(t + 1) * tok_stride];
                        let tok_slice_orig = &orig[t * tok_stride..(t + 1) * tok_stride];
                        for (&a, &b) in tok_slice_opt.iter().zip(tok_slice_orig) {
                            assert_eq!(a.to_bits(), b.to_bits(), "zero-delta token {t} mutated");
                        }
                    }
                }

                // Verify invertibility for all cases and layouts.
                re_rope_key_in_place(&mut opt_buf, new_pos, old_pos, &spec)
                    .expect("inverse re_rope");
                for (&a, &b) in orig.iter().zip(&opt_buf) {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "inverse diff for case={label} neox={is_neox}: {a} vs {b}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_re_rope_key_in_place_empty_and_validation_edge_cases() {
    let valid_spec = CacheBlendRopeSpec {
        num_kv_heads: 4,
        head_stride: 8,
        rope_base_offset: 2,
        rot_dim: 4,
        rope_theta: 10_000.0,
        is_neox: true,
    };

    // Zero tokens returns Ok(()) early without touching buffer.
    let mut untouched = vec![1.5_f32; 8];
    re_rope_key_in_place(&mut untouched, &[], &[], &valid_spec).expect("zero tokens");
    assert_eq!(untouched, vec![1.5_f32; 8]);

    // Zero KV heads returns Ok(()) early without touching buffer.
    let zero_heads_spec = CacheBlendRopeSpec {
        num_kv_heads: 0,
        ..valid_spec
    };
    re_rope_key_in_place(&mut untouched, &[0, 1], &[10, 11], &zero_heads_spec)
        .expect("zero kv heads");
    assert_eq!(untouched, vec![1.5_f32; 8]);

    // Validation still runs even when num_tokens == 0 or num_kv_heads == 0.
    assert!(re_rope_key_in_place(&mut untouched, &[0], &[], &valid_spec).is_err());
    let odd_rot = CacheBlendRopeSpec {
        rot_dim: 3,
        ..zero_heads_spec
    };
    assert!(re_rope_key_in_place(&mut untouched, &[], &[], &odd_rot).is_err());
    let bad_offset = CacheBlendRopeSpec {
        rope_base_offset: 6,
        rot_dim: 4,
        head_stride: 8,
        ..zero_heads_spec
    };
    assert!(re_rope_key_in_place(&mut untouched, &[], &[], &bad_offset).is_err());
    let mut too_small = vec![0.0_f32; 4];
    assert!(re_rope_key_in_place(&mut too_small, &[0], &[1], &valid_spec).is_err());
}

#[test]
fn test_re_rope_key_in_place_2048_chunk_latency_benchmark() {
    let num_tokens = 2_048;
    let num_kv_heads = 8;
    let head_dim = 128;
    let spec = CacheBlendRopeSpec {
        num_kv_heads,
        head_stride: head_dim,
        rope_base_offset: 0,
        rot_dim: head_dim,
        rope_theta: 10_000.0,
        is_neox: true,
    };

    let total = num_tokens * num_kv_heads * head_dim;
    let orig: Vec<f32> = (0..total)
        .map(|i| ((i % 997) as f32 - 498.0) * 0.01)
        .collect();
    let old_pos: Vec<i64> = (0..num_tokens as i64).collect();
    let new_pos: Vec<i64> = (0..num_tokens as i64).map(|p| p + 512).collect();

    let mut ref_buf = orig.clone();
    let t_ref = Instant::now();
    naive_re_rope_key_in_place(&mut ref_buf, &old_pos, &new_pos, &spec);
    let ref_dur = t_ref.elapsed();

    let mut opt_buf = orig;
    let t_opt = Instant::now();
    re_rope_key_in_place(&mut opt_buf, &old_pos, &new_pos, &spec).expect("optimized 2048 chunk");
    let opt_dur = t_opt.elapsed();

    for (i, (&a, &b)) in opt_buf.iter().zip(&ref_buf).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "2048 chunk bit mismatch at {i}");
    }

    let speedup = ref_dur.as_secs_f64() / opt_dur.as_secs_f64().max(1e-9);
    eprintln!(
        "re_rope_key_in_place (2048 tokens x 8 heads x 128 dim): \
         before={ref_dur:?}, after={opt_dur:?}, speedup={speedup:.2}x"
    );
}

#[test]
fn test_cachegen_cdf_codec_lossless_roundtrip() {
    let codec = CacheGenCdfCodec::new(16);
    let symbols: Vec<u8> = (0..128)
        .map(|i| match i % 8 {
            0..=3 => 2,
            4..=5 => 3,
            6 => 1,
            _ => 11,
        })
        .collect();
    let cdf = codec.compute_channel_cdf(&symbols);
    assert_eq!(cdf.len(), 17);
    assert!(cdf.windows(2).all(|w| w[0] < w[1]));
    let bits = codec
        .encode_channel(&cdf, &symbols)
        .expect("encode channel");
    let decoded = codec
        .decode_channel(&cdf, &bits, symbols.len())
        .expect("decode channel");
    assert_eq!(decoded, symbols);
}

#[test]
fn test_kv_codecs_reject_malformed_cdf_and_page_metadata() {
    let codec = CacheGenCdfCodec::new(4);

    // Verification checks for all four panic paths.
    assert!(codec.decode_channel(&[], &[], 2).is_err());
    assert!(
        codec
            .decode_channel(&[100, 200, 300], &[0u8; 8], 2)
            .is_err()
    );
    assert!(codec.encode_channel(&[], &[0]).is_err());
    let malformed = EncodedAsymKvPage {
        k_fp16_bits: vec![0; 4],
        v_int8_codes: vec![0; 1],
        v_scales: vec![],
        scope: KvScaleScope::PerTensor,
        num_pages: 1,
        page_tokens: 1,
        num_kv_heads: 1,
        head_dim: 4,
    };
    assert!(AsymK16V8Codec::decode(&malformed).is_err());

    // Additional malformed CDF cases for both encode_channel and decode_channel.
    let too_long_cdf: Vec<u16> = (0..=(CacheGenCdfCodec::MAX_BINS_SUPPORTED as u16 + 1)).collect();
    let invalid_cdfs: [&[u16]; 6] = [
        &[],
        &[0],
        &[1, 2, 3],
        &[0, 100, 100, 200],
        &[0, 300, 200, 400],
        &too_long_cdf,
    ];
    for bad_cdf in invalid_cdfs {
        assert!(codec.encode_channel(bad_cdf, &[0, 1]).is_err());
        assert!(codec.encode_channel(bad_cdf, &[]).is_err());
        assert!(codec.decode_channel(bad_cdf, &[0u8; 8], 2).is_err());
        assert!(codec.decode_channel(bad_cdf, &[0u8; 8], 0).is_err());
    }

    // Valid CDF with empty symbols and num_tokens == 0 should succeed.
    let valid_cdf = codec.compute_channel_cdf(&[0, 1, 2, 3]);
    let empty_bits = codec
        .encode_channel(&valid_cdf, &[])
        .expect("encode empty symbols");
    let empty_dec = codec
        .decode_channel(&valid_cdf, &empty_bits, 0)
        .expect("decode zero tokens");
    assert!(empty_dec.is_empty());

    // Excessive num_tokens must return Err instead of panicking/OOMing.
    assert!(
        codec
            .decode_channel(
                &valid_cdf,
                &[0u8; 8],
                CacheGenCdfCodec::MAX_DECODE_TOKENS + 1
            )
            .is_err()
    );
    assert!(
        codec
            .decode_channel(&valid_cdf, &[0u8; 8], usize::MAX)
            .is_err()
    );

    // Additional malformed EncodedAsymKvPage cases.
    let mismatched_k = EncodedAsymKvPage {
        k_fp16_bits: vec![0; 3],
        v_int8_codes: vec![0; 4],
        v_scales: vec![1.0],
        scope: KvScaleScope::PerTensor,
        num_pages: 1,
        page_tokens: 1,
        num_kv_heads: 1,
        head_dim: 4,
    };
    assert!(AsymK16V8Codec::decode(&mismatched_k).is_err());

    let mismatched_per_layer_scales = EncodedAsymKvPage {
        k_fp16_bits: vec![0; 8],
        v_int8_codes: vec![0; 8],
        v_scales: vec![1.0],
        scope: KvScaleScope::PerLayerHead,
        num_pages: 1,
        page_tokens: 1,
        num_kv_heads: 2,
        head_dim: 4,
    };
    assert!(AsymK16V8Codec::decode(&mismatched_per_layer_scales).is_err());

    let mismatched_per_page_scales = EncodedAsymKvPage {
        k_fp16_bits: vec![0; 16],
        v_int8_codes: vec![0; 16],
        v_scales: vec![1.0; 2],
        scope: KvScaleScope::PerPageHead,
        num_pages: 2,
        page_tokens: 1,
        num_kv_heads: 2,
        head_dim: 4,
    };
    assert!(AsymK16V8Codec::decode(&mismatched_per_page_scales).is_err());

    let zero_dims = EncodedAsymKvPage {
        k_fp16_bits: vec![],
        v_int8_codes: vec![],
        v_scales: vec![1.0],
        scope: KvScaleScope::PerTensor,
        num_pages: 0,
        page_tokens: 1,
        num_kv_heads: 1,
        head_dim: 4,
    };
    assert!(AsymK16V8Codec::decode(&zero_dims).is_err());

    let overflow_dims = EncodedAsymKvPage {
        k_fp16_bits: vec![0; 4],
        v_int8_codes: vec![0; 4],
        v_scales: vec![1.0],
        scope: KvScaleScope::PerTensor,
        num_pages: usize::MAX,
        page_tokens: 2,
        num_kv_heads: 2,
        head_dim: 4,
    };
    assert!(AsymK16V8Codec::decode(&overflow_dims).is_err());
}

#[test]
fn test_arc_eviction_policy_and_blend_matcher() {
    let mut policy = ArcKvEvictionPolicy::new();
    policy.on_keys_created(&[1, 2, 3, 4]);
    policy.on_keys_touched(&[1, 2]);
    assert_eq!(policy.t1_len(), 2);
    assert_eq!(policy.t2_len(), 2);
    let victims = policy.select_and_evict_victims(0.5);
    assert_eq!(victims.len(), 2);
    assert_eq!(policy.resident_len(), 2);

    let mut matcher = BlendTokenRangeMatcher::new(4, 8, true);
    let added = matcher.on_new_token_hashes(&[10, 11, 12, 13, 20, 21, 22, 23], &[100, 200], 0);
    assert_eq!(added, 2);
    let hits = matcher.match_sub_sequence(&[99, 20, 21, 22, 23, 88]);
    assert_eq!(hits.len(), 1);
    assert_eq!((hits[0].old_st, hits[0].old_ed), (4, 8));
    assert_eq!((hits[0].cur_st, hits[0].cur_ed), (1, 5));
}

#[test]
fn test_arc_eviction_policy_lru_order_and_duplicate_admission() {
    let mut policy = ArcKvEvictionPolicy::new();
    // Keys are admitted in reverse slice order, so t1 LRU -> MRU is [4, 3, 2, 1].
    policy.on_keys_created(&[1, 2, 3, 4]);
    assert_eq!(policy.t1_len(), 4);
    assert_eq!(policy.t2_len(), 0);
    assert_eq!(policy.capacity(), 4);

    let victims = policy.select_and_evict_victims(0.5);
    assert_eq!(victims, vec![4, 3]);
    assert_eq!(policy.t1_len(), 2);
    assert_eq!(policy.b1_len(), 2);

    // Reverse admission: 5 is new (t1 = [2, 1, 5]), then 2 is duplicate in t1 (promoted to t2).
    policy.on_keys_created(&[2, 5]);
    assert_eq!(policy.t1_len(), 2);
    assert_eq!(policy.t2_len(), 1);

    // Touching [1, 2] in reverse refreshes 2 in t2, then promotes 1 to t2 tail => t2 = [2, 1].
    policy.on_keys_touched(&[1, 2]);
    assert_eq!(policy.t1_len(), 1);
    assert_eq!(policy.t2_len(), 2);

    // Re-admitting 2 moves it to the MRU tail of t2 => t2 = [1, 2].
    policy.on_keys_created(&[2]);
    assert_eq!(policy.t1_len(), 1);
    assert_eq!(policy.t2_len(), 2);

    // Evicting all drains t1 ([5]) then t2 ([1, 2]) in LRU order.
    let all_victims = policy.select_and_evict_victims(1.0);
    assert_eq!(all_victims, vec![5, 1, 2]);
    assert_eq!(policy.resident_len(), 0);
}

#[test]
fn test_arc_eviction_policy_ghost_hits_adaptation_and_trimming() {
    let mut policy = ArcKvEvictionPolicy::new();
    policy.on_keys_created(&[1, 2, 3, 4]);
    policy.on_keys_touched(&[1, 2]);
    let evicted = policy.select_and_evict_victims(1.0);
    assert_eq!(evicted, vec![4, 3, 2, 1]);
    assert_eq!(policy.b1_len(), 2);
    assert_eq!(policy.b2_len(), 2);
    assert!((policy.target_t1_size() - 0.0).abs() < 1e-12);

    // b1 hit on 4: delta = max(2 / 2, 1.0) = 1.0 -> target_t1_size = 1.0.
    policy.on_keys_created(&[4]);
    assert!((policy.target_t1_size() - 1.0).abs() < 1e-12);
    assert_eq!(policy.b1_len(), 1);
    assert_eq!(policy.t2_len(), 1);

    // b1 hit on 3: delta = max(2 / 1, 1.0) = 2.0 -> target_t1_size = 3.0.
    policy.on_keys_created(&[3]);
    assert!((policy.target_t1_size() - 3.0).abs() < 1e-12);
    assert_eq!(policy.b1_len(), 0);
    assert_eq!(policy.t2_len(), 2);

    // b2 hit on 2: delta = max(0 / 2, 1.0) = 1.0 -> target_t1_size = 2.0.
    policy.on_keys_created(&[2]);
    assert!((policy.target_t1_size() - 2.0).abs() < 1e-12);
    assert_eq!(policy.b2_len(), 1);
    assert_eq!(policy.t2_len(), 3);

    // b2 hit on 1: delta = max(0 / 1, 1.0) = 1.0 -> target_t1_size = 1.0.
    policy.on_keys_created(&[1]);
    assert!((policy.target_t1_size() - 1.0).abs() < 1e-12);
    assert_eq!(policy.b2_len(), 0);
    assert_eq!(policy.t2_len(), 4);

    // Repeated evictions trim b1 and b2 to capacity (4).
    let _ = policy.select_and_evict_victims(1.0);
    assert_eq!(policy.b2_len(), 4);
    policy.on_keys_created(&[10, 11, 12, 13]);
    let _ = policy.select_and_evict_victims(1.0);
    assert_eq!(policy.b1_len(), 4);
    assert_eq!(policy.b2_len(), 4);

    policy.on_keys_created(&[20, 21, 22, 23]);
    let _ = policy.select_and_evict_victims(1.0);
    assert_eq!(policy.b1_len(), 4);
    assert!(policy.b1_len() + policy.b2_len() <= 2 * policy.capacity());

    // Old b1 keys (10..=13) were trimmed out; re-admitting 13 is a cold miss into t1.
    policy.on_keys_created(&[13]);
    assert_eq!(policy.t1_len(), 1);
    assert_eq!(policy.t2_len(), 0);
}

#[test]
fn test_arc_eviction_policy_edge_cases() {
    let mut policy = ArcKvEvictionPolicy::new();
    assert!(policy.select_and_evict_victims(0.5).is_empty());

    policy.on_keys_created(&[1, 2, 3, 4]);
    assert!(policy.select_and_evict_victims(0.0).is_empty());
    assert!(policy.select_and_evict_victims(-0.25).is_empty());
    assert_eq!(policy.resident_len(), 4);

    // Tiny positive ratio evicts at least 1 resident.
    let one = policy.select_and_evict_victims(1e-9);
    assert_eq!(one, vec![4]);
    assert_eq!(policy.resident_len(), 3);

    // Ratio > 1.0 clamps to 1.0 and evicts all remaining residents.
    let rest = policy.select_and_evict_victims(2.5);
    assert_eq!(rest, vec![3, 2, 1]);
    assert_eq!(policy.resident_len(), 0);

    // Preferred list fallback when t2 is empty while target_t1_size > t1.len().
    policy.on_keys_created(&[4]); // b1 hit raises target_t1_size to 1.0, moves 4 to t2.
    policy.on_keys_created(&[3]); // b1 hit raises target_t1_size to 2.0, moves 3 to t2.
    let _ = policy.select_and_evict_victims(1.0); // drains t2, target_t1_size = 2.0.
    policy.on_keys_created(&[99]); // t1 = [99], t2 = [], prefer_t1 is false (1 < 2).
    let fallback_t1 = policy.select_and_evict_victims(1.0);
    assert_eq!(fallback_t1, vec![99]);

    // Preferred list fallback when t1 is empty and prefer_t1 is true.
    let mut p2 = ArcKvEvictionPolicy::new();
    p2.on_keys_created(&[10, 20]);
    p2.on_keys_touched(&[10, 20]);
    assert_eq!(p2.t1_len(), 0);
    assert_eq!(p2.t2_len(), 2);
    let fallback_t2 = p2.select_and_evict_victims(0.5);
    assert_eq!(fallback_t2, vec![20]);

    // Repeated cycles verify free-list stability and ghost bounds.
    let mut churn = ArcKvEvictionPolicy::new();
    for round in 0..100u64 {
        let batch: Vec<u64> = (0..32).map(|i| round * 16 + i).collect();
        churn.on_keys_created(&batch);
        churn.on_keys_touched(&batch[..8]);
        let evicted = churn.select_and_evict_victims(0.5);
        assert!(!evicted.is_empty());
        assert!(churn.b1_len() <= churn.capacity());
        assert!(churn.b2_len() <= churn.capacity());
    }
}

#[test]
fn test_arc_eviction_policy_scaling_regression() {
    use std::time::Instant;

    let run_scale = |n: usize| -> (f64, f64, f64) {
        let keys: Vec<u64> = (0..n as u64).collect();
        let batch_1k: Vec<u64> = ((n - 1_000) as u64..n as u64).collect();

        // 1. Touch 1,000 resident keys.
        let mut p_touch = ArcKvEvictionPolicy::new();
        p_touch.on_keys_created(&keys);
        let t0 = Instant::now();
        p_touch.on_keys_touched(&batch_1k);
        let touch_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(p_touch.t2_len(), 1_000);

        // 2. Re-admit 1,000 existing t1 keys.
        let mut p_readmit = ArcKvEvictionPolicy::new();
        p_readmit.on_keys_created(&keys);
        let t1 = Instant::now();
        p_readmit.on_keys_created(&batch_1k);
        let readmit_ms = t1.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(p_readmit.t2_len(), 1_000);

        // 3. Evict 10% of resident keys.
        let mut p_evict = ArcKvEvictionPolicy::new();
        p_evict.on_keys_created(&keys);
        let t2 = Instant::now();
        let victims = p_evict.select_and_evict_victims(0.10);
        let evict_ms = t2.elapsed().as_secs_f64() * 1_000.0;

        assert_eq!(victims.len(), n / 10);
        assert_eq!(p_evict.resident_len(), n - n / 10);
        (touch_ms, readmit_ms, evict_ms)
    };

    let (touch_1k, readmit_1k, evict_1k) = run_scale(1_000);
    let (touch_50k, readmit_50k, evict_50k) = run_scale(50_000);

    eprintln!(
        "ARC scaling: 1k(touch={touch_1k:.3}ms, readmit={readmit_1k:.3}ms, \
         evict10%={evict_1k:.3}ms) | 50k(touch={touch_50k:.3}ms, \
         readmit={readmit_50k:.3}ms, evict10%={evict_50k:.3}ms)"
    );

    let max_ms = if cfg!(debug_assertions) { 500.0 } else { 50.0 };
    assert!(
        touch_50k < max_ms,
        "50k touch regression: {touch_50k:.3}ms >= {max_ms:.1}ms"
    );
    assert!(
        readmit_50k < max_ms,
        "50k readmit regression: {readmit_50k:.3}ms >= {max_ms:.1}ms"
    );
    assert!(
        evict_50k < max_ms,
        "50k 10% eviction regression: {evict_50k:.3}ms >= {max_ms:.1}ms"
    );
}

#[test]
fn test_aes_gcm_frame_serde_and_api_key_verifier() {
    let master = vec![0x42u8; 32];
    let provider =
        HkdfTenantKeyProvider::new(master, 256, b"castforge-kv".to_vec()).expect("key provider");
    let mut serde = AesGcmFrameSerde::new(provider);
    let payload = b"secret kv block payload";
    let frame = serde
        .serialize_with_context(payload, "tenant-a", b"layer-0")
        .expect("encrypt");
    assert_eq!(frame.len(), payload.len() + AESGCM_FRAME_OVERHEAD_BYTES);

    let mut plain = vec![0u8; payload.len()];
    serde
        .deserialize_with_context(&frame, &mut plain, "tenant-a", b"layer-0")
        .expect("decrypt");
    assert_eq!(&plain, payload);

    // Wrong tenant fails and zeroizes destination buffer.
    let mut bad_plain = vec![0xAAu8; payload.len()];
    assert!(
        serde
            .deserialize_with_context(&frame, &mut bad_plain, "tenant-b", b"layer-0")
            .is_err()
    );
    assert!(bad_plain.iter().all(|&b| b == 0));

    // Tampered ciphertext fails authentication.
    let mut tampered = frame.clone();
    tampered[15] ^= 0x01;
    assert!(
        serde
            .deserialize_with_context(&tampered, &mut bad_plain, "tenant-a", b"layer-0")
            .is_err()
    );

    // API key verifier supports rotation and hides keys in Debug/Display.
    let verifier = ApiKeyVerifier::new(["sk-old-key", "sk-new-key"]).expect("verifier");
    assert!(verifier.enabled());
    assert_eq!(verifier.key_count(), 2);
    assert!(verifier.verify_token(Some("sk-old-key")));
    assert!(verifier.verify_token(Some("sk-new-key")));
    assert!(!verifier.verify_token(Some("sk-wrong")));
    assert!(!verifier.verify_token(None));
    let dbg = format!("{verifier:?}");
    assert!(!dbg.contains("sk-old-key"));
    assert!(!dbg.contains("sk-new-key"));
}

#[test]
fn test_aes_gcm_frame_serde_cached_cipher_and_nonce_regressions() {
    let master = vec![0x5Au8; 32];
    let payload = b"cached cipher regression payload for kv frames";

    // AES-128 and AES-256 roundtrips, distinct nonces, and cloned serde interoperability.
    for aes_bits in [128usize, 256usize] {
        let provider = HkdfTenantKeyProvider::new(master.clone(), aes_bits, b"cf-kv".to_vec())
            .expect("key provider");
        let mut serde = AesGcmFrameSerde::new(provider);

        let frame1 = serde
            .serialize_with_context(payload, "tenant-alpha", b"ctx-1")
            .expect("encrypt frame1");
        let frame2 = serde
            .serialize_with_context(payload, "tenant-alpha", b"ctx-1")
            .expect("encrypt frame2");
        assert_eq!(frame1[0], AESGCM_WIRE_VERSION);
        assert_eq!(frame2[0], AESGCM_WIRE_VERSION);
        assert_ne!(
            &frame1[1..1 + AESGCM_IV_BYTES],
            &frame2[1..1 + AESGCM_IV_BYTES],
            "consecutive nonces must be distinct"
        );
        assert_ne!(frame1, frame2);
        assert_eq!(serde.key_provider().cached_tenant_count(), 1);

        // Clone after caching shares cached cipher and interoperates in both directions.
        let mut cloned = serde.clone();
        let mut plain = vec![0u8; payload.len()];
        cloned
            .deserialize_with_context(&frame1, &mut plain, "tenant-alpha", b"ctx-1")
            .expect("clone decrypts original frame");
        assert_eq!(&plain, payload);

        let clone_frame = cloned
            .serialize(payload, "tenant-beta")
            .expect("clone encrypts new tenant");
        plain.fill(0);
        serde
            .deserialize(&clone_frame, &mut plain, "tenant-beta")
            .expect("original decrypts clone frame");
        assert_eq!(&plain, payload);

        // Verify get_key still returns deterministic derived keys matching cached ciphers.
        let k1 = serde
            .key_provider_mut()
            .get_key("tenant-alpha")
            .expect("get_key cached");
        let k2 = cloned
            .key_provider_mut()
            .get_key("tenant-alpha")
            .expect("get_key cloned");
        assert_eq!(k1.len(), aes_bits / 8);
        assert_eq!(k1, k2);
    }

    // Error paths reject empty salt / malformed version and zeroize destination buffers.
    let provider =
        HkdfTenantKeyProvider::new(master.clone(), 256, b"cf-kv".to_vec()).expect("key provider");
    let mut serde = AesGcmFrameSerde::new(provider);
    assert!(serde.serialize(payload, "").is_err());

    let valid_frame = serde
        .serialize_with_context(payload, "tenant-err", b"aad")
        .expect("encrypt");
    let mut dst = vec![0xEEu8; payload.len()];
    assert!(
        serde
            .deserialize_with_context(&valid_frame, &mut dst, "", b"aad")
            .is_err()
    );
    assert!(dst.iter().all(|&b| b == 0));

    let mut bad_version = valid_frame.clone();
    bad_version[0] = AESGCM_WIRE_VERSION.wrapping_add(1);
    dst.fill(0xDD);
    assert!(
        serde
            .deserialize_with_context(&bad_version, &mut dst, "tenant-err", b"aad")
            .is_err()
    );
    assert!(dst.iter().all(|&b| b == 0));

    dst.fill(0xCC);
    assert!(
        serde
            .deserialize_with_context(&valid_frame, &mut dst, "tenant-err", b"wrong-aad")
            .is_err()
    );
    assert!(dst.iter().all(|&b| b == 0));

    // Cache eviction past MAX_CACHED_TENANTS bounds memory and re-derives evicted tenants.
    let mut evict_serde = AesGcmFrameSerde::new(
        HkdfTenantKeyProvider::new(master, 128, b"cf-evict".to_vec()).expect("key provider"),
    );
    let first_frame = evict_serde
        .serialize(payload, "tenant-0")
        .expect("encrypt tenant-0");
    for i in 1..=(MAX_CACHED_TENANTS + 16) {
        let salt = format!("tenant-{i}");
        let _ = evict_serde
            .serialize(b"ok", &salt)
            .expect("encrypt eviction tenant");
    }
    assert_eq!(
        evict_serde.key_provider().cached_tenant_count(),
        MAX_CACHED_TENANTS
    );

    let mut recovered = vec![0u8; payload.len()];
    evict_serde
        .deserialize(&first_frame, &mut recovered, "tenant-0")
        .expect("re-derive evicted tenant-0");
    assert_eq!(&recovered, payload);
    assert_eq!(
        evict_serde.key_provider().cached_tenant_count(),
        MAX_CACHED_TENANTS
    );
}
