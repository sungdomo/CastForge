//! Integration tests for optional pure-Rust KV-cache codecs and cryptographic framing utilities
//! in `castforge-serving` (`--features serving`).

#![cfg(feature = "serving")]

use castforge::passes::serving::{
    AESGCM_FRAME_OVERHEAD_BYTES, AesGcmFrameSerde, ApiKeyVerifier, ArcKvEvictionPolicy,
    AsymK16V8Codec, BlendTokenRangeMatcher, CacheBlendRopeSpec, CacheGenCdfCodec,
    EncodedAsymKvPage, HkdfTenantKeyProvider, KvScaleScope, re_rope_key_in_place,
};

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
