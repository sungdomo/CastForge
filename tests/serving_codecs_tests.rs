//! Integration tests for optional pure-Rust KV-cache codecs and cryptographic framing utilities
//! in `castforge-serving` (`--features serving`).

#![cfg(feature = "serving")]

use castforge::passes::serving::{
    AESGCM_FRAME_OVERHEAD_BYTES, AesGcmFrameSerde, ApiKeyVerifier, ArcKvEvictionPolicy,
    AsymK16V8Codec, BlendTokenRangeMatcher, CacheBlendRopeSpec, CacheGenCdfCodec,
    HkdfTenantKeyProvider, KvScaleScope, re_rope_key_in_place,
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
        let (k_dec, v_dec) = AsymK16V8Codec::decode(&enc);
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
    let (_, v_z) = AsymK16V8Codec::decode(&enc_z);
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
    let bits = codec.encode_channel(&cdf, &symbols);
    let decoded = codec.decode_channel(&cdf, &bits, symbols.len());
    assert_eq!(decoded, symbols);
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
