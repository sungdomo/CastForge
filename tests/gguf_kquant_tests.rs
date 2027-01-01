use castforge::ir::{
    Attribute, DType, Dim, GgmlBlockStorage, GgmlType, GgufMetadataValue, GgufValueType, Module,
    TensorBacking, TensorEntry, TensorStore, TensorType, decode_ggml_blocks, encode_ggml_blocks,
    export_gguf_bytes, export_gguf_bytes_with_target, f16_bits_to_f32, f32_to_f16_bits,
    import_gguf_bytes, import_gguf_file, print_mlir,
};
use indexmap::IndexMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_tmp_gguf(tag: &str) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("castforge_{tag}_{pid}_{id}.gguf"))
}

fn make_q4_0_block(d_f32: f32) -> ([u8; 18], [f32; 32]) {
    let d_bits = f32_to_f16_bits(d_f32);
    let d = f16_bits_to_f32(d_bits);
    let mut blk = [0u8; 18];
    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
    let mut expected = [0.0f32; 32];
    for j in 0..16 {
        let lo = (j as u8) & 0x0f;
        let hi = (15 - j as u8) & 0x0f;
        blk[2 + j] = lo | (hi << 4);
        expected[j] = ((i32::from(lo) - 8) as f32) * d;
        expected[j + 16] = ((i32::from(hi) - 8) as f32) * d;
    }
    (blk, expected)
}

fn make_q4_1_block(d_f32: f32, m_f32: f32) -> ([u8; 20], [f32; 32]) {
    let d_bits = f32_to_f16_bits(d_f32);
    let m_bits = f32_to_f16_bits(m_f32);
    let d = f16_bits_to_f32(d_bits);
    let m = f16_bits_to_f32(m_bits);
    let mut blk = [0u8; 20];
    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
    blk[2..4].copy_from_slice(&m_bits.to_le_bytes());
    let mut expected = [0.0f32; 32];
    for j in 0..16 {
        let lo = (j as u8) & 0x0f;
        let hi = ((j as u8).wrapping_mul(3)) & 0x0f;
        blk[4 + j] = lo | (hi << 4);
        expected[j] = f32::from(lo) * d + m;
        expected[j + 16] = f32::from(hi) * d + m;
    }
    (blk, expected)
}

fn make_q5_0_block(d_f32: f32) -> ([u8; 22], [f32; 32]) {
    let d_bits = f32_to_f16_bits(d_f32);
    let d = f16_bits_to_f32(d_bits);
    let qh: u32 = 0xA5A5_5A5A;
    let mut blk = [0u8; 22];
    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
    blk[2..6].copy_from_slice(&qh.to_le_bytes());
    let mut expected = [0.0f32; 32];
    for j in 0..16 {
        let lo = (j as u8) & 0x0f;
        let hi = ((15 - j) as u8) & 0x0f;
        blk[6 + j] = lo | (hi << 4);
        let xh0 = (((qh >> j) & 1) << 4) as u8;
        let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
        expected[j] = ((i32::from(lo | xh0) - 16) as f32) * d;
        expected[j + 16] = ((i32::from(hi | xh1) - 16) as f32) * d;
    }
    (blk, expected)
}

fn make_q5_1_block(d_f32: f32, m_f32: f32) -> ([u8; 24], [f32; 32]) {
    let d_bits = f32_to_f16_bits(d_f32);
    let m_bits = f32_to_f16_bits(m_f32);
    let d = f16_bits_to_f32(d_bits);
    let m = f16_bits_to_f32(m_bits);
    let qh: u32 = 0xF0F0_0F0F;
    let mut blk = [0u8; 24];
    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
    blk[2..4].copy_from_slice(&m_bits.to_le_bytes());
    blk[4..8].copy_from_slice(&qh.to_le_bytes());
    let mut expected = [0.0f32; 32];
    for j in 0..16 {
        let lo = ((j * 5) as u8) & 0x0f;
        let hi = ((j * 7 + 1) as u8) & 0x0f;
        blk[8 + j] = lo | (hi << 4);
        let xh0 = (((qh >> j) & 1) << 4) as u8;
        let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
        expected[j] = f32::from(lo | xh0) * d + m;
        expected[j + 16] = f32::from(hi | xh1) * d + m;
    }
    (blk, expected)
}

fn make_q2_k_block() -> ([u8; 84], [f32; 256]) {
    let mut blk = [0u8; 84];
    let d_bits = f32_to_f16_bits(0.5);
    let dmin_bits = f32_to_f16_bits(0.25);
    let d = f16_bits_to_f32(d_bits);
    let dmin = f16_bits_to_f32(dmin_bits);
    for (i, s) in blk[0..16].iter_mut().enumerate() {
        let sc = ((i as u8) % 7) + 1;
        let mn = ((i as u8) % 5) + 1;
        *s = sc | (mn << 4);
    }
    for (i, q) in blk[16..80].iter_mut().enumerate() {
        *q = ((i * 37 + 11) & 0xff) as u8;
    }
    blk[80..82].copy_from_slice(&d_bits.to_le_bytes());
    blk[82..84].copy_from_slice(&dmin_bits.to_le_bytes());

    let mut expected = [0.0f32; 256];
    let mut idx = 0usize;
    let mut is = 0usize;
    for n in 0..2 {
        let q = &blk[16 + n * 32..16 + (n + 1) * 32];
        for j in 0..4 {
            let shift = j * 2;
            let sc0 = blk[is];
            is += 1;
            let dl0 = d * f32::from(sc0 & 0x0f);
            let ml0 = dmin * f32::from(sc0 >> 4);
            for &qb in &q[0..16] {
                expected[idx] = dl0 * f32::from((qb >> shift) & 3) - ml0;
                idx += 1;
            }
            let sc1 = blk[is];
            is += 1;
            let dl1 = d * f32::from(sc1 & 0x0f);
            let ml1 = dmin * f32::from(sc1 >> 4);
            for &qb in &q[16..32] {
                expected[idx] = dl1 * f32::from((qb >> shift) & 3) - ml1;
                idx += 1;
            }
        }
    }
    (blk, expected)
}

fn make_q3_k_block() -> ([u8; 110], [f32; 256]) {
    let mut blk = [0u8; 110];
    let d_bits = f32_to_f16_bits(0.125);
    let d_all = f16_bits_to_f32(d_bits);
    for (i, h) in blk[0..32].iter_mut().enumerate() {
        *h = ((i * 19 + 3) & 0xff) as u8;
    }
    for (i, q) in blk[32..96].iter_mut().enumerate() {
        *q = ((i * 29 + 7) & 0xff) as u8;
    }
    // Pack 16 known 6-bit scales in [0..63] into 12 bytes matching GGML Q3_K layout.
    let raw_sc: [u8; 16] = [
        34, 30, 40, 20, 33, 31, 45, 18, 36, 28, 50, 12, 35, 29, 42, 24,
    ];
    for i in 0..4 {
        blk[96 + i] = (raw_sc[i] & 0x0f) | ((raw_sc[i + 8] & 0x0f) << 4);
        blk[96 + 4 + i] = (raw_sc[i + 4] & 0x0f) | ((raw_sc[i + 12] & 0x0f) << 4);
        blk[96 + 8 + i] = ((raw_sc[i] >> 4) & 3)
            | (((raw_sc[i + 4] >> 4) & 3) << 2)
            | (((raw_sc[i + 8] >> 4) & 3) << 4)
            | (((raw_sc[i + 12] >> 4) & 3) << 6);
    }
    blk[108..110].copy_from_slice(&d_bits.to_le_bytes());

    let mut expected = [0.0f32; 256];
    let mut idx = 0usize;
    let mut is = 0usize;
    let mut m = 1u8;
    for n in 0..2 {
        let q = &blk[32 + n * 32..32 + (n + 1) * 32];
        for j in 0..4 {
            let shift = j * 2;
            let dl0 = d_all * ((i32::from(raw_sc[is]) - 32) as f32);
            is += 1;
            for l in 0..16 {
                let low = i32::from((q[l] >> shift) & 3);
                let hi = if (blk[l] & m) != 0 { 0 } else { 4 };
                expected[idx] = dl0 * ((low - hi) as f32);
                idx += 1;
            }
            let dl1 = d_all * ((i32::from(raw_sc[is]) - 32) as f32);
            is += 1;
            for l in 0..16 {
                let low = i32::from((q[l + 16] >> shift) & 3);
                let hi = if (blk[l + 16] & m) != 0 { 0 } else { 4 };
                expected[idx] = dl1 * ((low - hi) as f32);
                idx += 1;
            }
            m = m.wrapping_shl(1);
        }
    }
    (blk, expected)
}

fn pack_k4_scales(sc: &[u8; 8], mn: &[u8; 8]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for j in 0..4 {
        out[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        out[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
        out[j + 8] = (sc[j + 4] & 0x0f) | ((mn[j + 4] & 0x0f) << 4);
    }
    out
}

fn make_q4_k_block() -> ([u8; 144], [f32; 256]) {
    let mut blk = [0u8; 144];
    let d_bits = f32_to_f16_bits(0.5);
    let dmin_bits = f32_to_f16_bits(0.25);
    let d = f16_bits_to_f32(d_bits);
    let dmin = f16_bits_to_f32(dmin_bits);
    let sc = [3, 5, 7, 11, 19, 27, 35, 51];
    let mn = [2, 4, 6, 8, 17, 25, 33, 49];
    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
    blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
    blk[4..16].copy_from_slice(&pack_k4_scales(&sc, &mn));
    for (i, q) in blk[16..144].iter_mut().enumerate() {
        *q = ((i * 13 + 5) & 0xff) as u8;
    }

    let mut expected = [0.0f32; 256];
    let mut idx = 0usize;
    for chunk_i in 0..4 {
        let d1 = d * f32::from(sc[chunk_i * 2]);
        let m1 = dmin * f32::from(mn[chunk_i * 2]);
        let d2 = d * f32::from(sc[chunk_i * 2 + 1]);
        let m2 = dmin * f32::from(mn[chunk_i * 2 + 1]);
        let chunk = &blk[16 + chunk_i * 32..16 + (chunk_i + 1) * 32];
        for &qb in chunk {
            expected[idx] = d1 * f32::from(qb & 0x0f) - m1;
            idx += 1;
        }
        for &qb in chunk {
            expected[idx] = d2 * f32::from(qb >> 4) - m2;
            idx += 1;
        }
    }
    (blk, expected)
}

fn make_q5_k_block() -> ([u8; 176], [f32; 256]) {
    let mut blk = [0u8; 176];
    let d_bits = f32_to_f16_bits(0.25);
    let dmin_bits = f32_to_f16_bits(0.125);
    let d = f16_bits_to_f32(d_bits);
    let dmin = f16_bits_to_f32(dmin_bits);
    let sc = [4, 6, 9, 13, 21, 29, 37, 55];
    let mn = [1, 3, 5, 7, 18, 22, 34, 46];
    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
    blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
    blk[4..16].copy_from_slice(&pack_k4_scales(&sc, &mn));
    for (i, h) in blk[16..48].iter_mut().enumerate() {
        *h = ((i * 41 + 9) & 0xff) as u8;
    }
    for (i, q) in blk[48..176].iter_mut().enumerate() {
        *q = ((i * 23 + 3) & 0xff) as u8;
    }

    let mut expected = [0.0f32; 256];
    let mut idx = 0usize;
    for chunk_i in 0..4 {
        let u1 = 1u8 << (chunk_i * 2);
        let u2 = 2u8 << (chunk_i * 2);
        let d1 = d * f32::from(sc[chunk_i * 2]);
        let m1 = dmin * f32::from(mn[chunk_i * 2]);
        let d2 = d * f32::from(sc[chunk_i * 2 + 1]);
        let m2 = dmin * f32::from(mn[chunk_i * 2 + 1]);
        let chunk = &blk[48 + chunk_i * 32..48 + (chunk_i + 1) * 32];
        for l in 0..32 {
            let hi = if (blk[16 + l] & u1) != 0 { 16 } else { 0 };
            expected[idx] = d1 * f32::from((chunk[l] & 0x0f) + hi) - m1;
            idx += 1;
        }
        for l in 0..32 {
            let hi = if (blk[16 + l] & u2) != 0 { 16 } else { 0 };
            expected[idx] = d2 * f32::from((chunk[l] >> 4) + hi) - m2;
            idx += 1;
        }
    }
    (blk, expected)
}

fn make_q6_k_block() -> ([u8; 210], [f32; 256]) {
    let mut blk = [0u8; 210];
    let d_bits = f32_to_f16_bits(0.125);
    let d = f16_bits_to_f32(d_bits);
    for (i, q) in blk[0..128].iter_mut().enumerate() {
        *q = ((i * 17 + 1) & 0xff) as u8;
    }
    for (i, h) in blk[128..192].iter_mut().enumerate() {
        *h = ((i * 31 + 5) & 0xff) as u8;
    }
    for (i, s) in blk[192..208].iter_mut().enumerate() {
        *s = ((i as i8) - 8) as u8;
    }
    blk[208..210].copy_from_slice(&d_bits.to_le_bytes());

    let mut expected = [0.0f32; 256];
    for half in 0..2 {
        let ql = &blk[half * 64..(half + 1) * 64];
        let qh = &blk[128 + half * 32..128 + (half + 1) * 32];
        let sc = &blk[192 + half * 8..192 + (half + 1) * 8];
        let y = &mut expected[half * 128..(half + 1) * 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = i32::from((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) - 32;
            let q2 = i32::from((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
            let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l] = d * f32::from(sc[is] as i8) * (q1 as f32);
            y[l + 32] = d * f32::from(sc[is + 2] as i8) * (q2 as f32);
            y[l + 64] = d * f32::from(sc[is + 4] as i8) * (q3 as f32);
            y[l + 96] = d * f32::from(sc[is + 6] as i8) * (q4 as f32);
        }
    }
    (blk, expected)
}

fn make_q8_k_block() -> ([u8; 292], [f32; 256]) {
    let mut blk = [0u8; 292];
    let d = 0.0625f32;
    blk[0..4].copy_from_slice(&d.to_le_bytes());
    let mut expected = [0.0f32; 256];
    for i in 0..256 {
        let q = ((i as i32) - 128).clamp(-127, 127) as i8;
        blk[4 + i] = q as u8;
        expected[i] = d * f32::from(q);
    }
    for g in 0..16 {
        let sum: i16 = (0..16).map(|j| i16::from(blk[4 + g * 16 + j] as i8)).sum();
        blk[260 + g * 2..260 + (g + 1) * 2].copy_from_slice(&sum.to_le_bytes());
    }
    (blk, expected)
}

fn assert_close(got: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label} length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}] mismatch: got {a}, expected {b}"
        );
    }
}

#[test]
fn test_all_kquant_and_legacy_block_decoders_and_bounds_checks() {
    let (b_q4_0, e_q4_0) = make_q4_0_block(0.25);
    assert_close(
        &decode_ggml_blocks(&b_q4_0, 32, GgmlType::Q4_0).expect("Q4_0"),
        &e_q4_0,
        1e-6,
        "Q4_0",
    );

    let (b_q4_1, e_q4_1) = make_q4_1_block(0.5, -1.5);
    assert_close(
        &decode_ggml_blocks(&b_q4_1, 32, GgmlType::Q4_1).expect("Q4_1"),
        &e_q4_1,
        1e-6,
        "Q4_1",
    );

    let (b_q5_0, e_q5_0) = make_q5_0_block(0.125);
    assert_close(
        &decode_ggml_blocks(&b_q5_0, 32, GgmlType::Q5_0).expect("Q5_0"),
        &e_q5_0,
        1e-6,
        "Q5_0",
    );

    let (b_q5_1, e_q5_1) = make_q5_1_block(0.25, -2.0);
    assert_close(
        &decode_ggml_blocks(&b_q5_1, 32, GgmlType::Q5_1).expect("Q5_1"),
        &e_q5_1,
        1e-6,
        "Q5_1",
    );

    let (b_q2_k, e_q2_k) = make_q2_k_block();
    assert_close(
        &decode_ggml_blocks(&b_q2_k, 256, GgmlType::Q2_K).expect("Q2_K"),
        &e_q2_k,
        1e-6,
        "Q2_K",
    );

    let (b_q3_k, e_q3_k) = make_q3_k_block();
    assert_close(
        &decode_ggml_blocks(&b_q3_k, 256, GgmlType::Q3_K).expect("Q3_K"),
        &e_q3_k,
        1e-6,
        "Q3_K",
    );

    let (b_q4_k, e_q4_k) = make_q4_k_block();
    assert_close(
        &decode_ggml_blocks(&b_q4_k, 256, GgmlType::Q4_K).expect("Q4_K"),
        &e_q4_k,
        1e-6,
        "Q4_K",
    );

    let (b_q5_k, e_q5_k) = make_q5_k_block();
    assert_close(
        &decode_ggml_blocks(&b_q5_k, 256, GgmlType::Q5_K).expect("Q5_K"),
        &e_q5_k,
        1e-6,
        "Q5_K",
    );

    let (b_q6_k, e_q6_k) = make_q6_k_block();
    assert_close(
        &decode_ggml_blocks(&b_q6_k, 256, GgmlType::Q6_K).expect("Q6_K"),
        &e_q6_k,
        1e-6,
        "Q6_K",
    );

    let (b_q8_k, e_q8_k) = make_q8_k_block();
    assert_close(
        &decode_ggml_blocks(&b_q8_k, 256, GgmlType::Q8_K).expect("Q8_K"),
        &e_q8_k,
        1e-6,
        "Q8_K",
    );

    // Reject misaligned and truncated slices for every K-quant format.
    for ty in [
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q8_K,
    ] {
        let bs = ty.block_byte_size();
        // Misaligned: 1 byte short of 1 block
        assert!(decode_ggml_blocks(&vec![0u8; bs - 1], 256, ty).is_err());
        // Aligned to 1 block, but truncated for 512 elements (needs 2 blocks)
        assert!(decode_ggml_blocks(&vec![0u8; bs], 512, ty).is_err());
    }

    // Encode -> decode accuracy for Q4_0, Q8_0, and Q8_K.
    let vals_256: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.05).collect();
    let enc_q8_0 = encode_ggml_blocks(&vals_256, GgmlType::Q8_0).expect("encode Q8_0");
    let dec_q8_0 = decode_ggml_blocks(&enc_q8_0, 256, GgmlType::Q8_0).expect("decode Q8_0");
    assert_close(&dec_q8_0, &vals_256, 0.08, "Q8_0 roundtrip");

    let enc_q8_k = encode_ggml_blocks(&vals_256, GgmlType::Q8_K).expect("encode Q8_K");
    let dec_q8_k = decode_ggml_blocks(&enc_q8_k, 256, GgmlType::Q8_K).expect("decode Q8_K");
    assert_close(&dec_q8_k, &vals_256, 0.08, "Q8_K roundtrip");

    let enc_q4_0 = encode_ggml_blocks(&vals_256, GgmlType::Q4_0).expect("encode Q4_0");
    let dec_q4_0 = decode_ggml_blocks(&enc_q4_0, 256, GgmlType::Q4_0).expect("decode Q4_0");
    assert_close(&dec_q4_0, &vals_256, 0.6, "Q4_0 roundtrip");

    let enc_q4_k = encode_ggml_blocks(&vals_256, GgmlType::Q4_K).expect("encode Q4_K");
    let dec_q4_k = decode_ggml_blocks(&enc_q4_k, 256, GgmlType::Q4_K).expect("decode Q4_K");
    assert_close(&dec_q4_k, &vals_256, 0.35, "Q4_K roundtrip");

    let enc_q5_k = encode_ggml_blocks(&vals_256, GgmlType::Q5_K).expect("encode Q5_K");
    let dec_q5_k = decode_ggml_blocks(&enc_q5_k, 256, GgmlType::Q5_K).expect("decode Q5_K");
    assert_close(&dec_q5_k, &vals_256, 0.18, "Q5_K roundtrip");

    let enc_q6_k = encode_ggml_blocks(&vals_256, GgmlType::Q6_K).expect("encode Q6_K");
    let dec_q6_k = decode_ggml_blocks(&enc_q6_k, 256, GgmlType::Q6_K).expect("decode Q6_K");
    assert_close(&dec_q6_k, &vals_256, 0.08, "Q6_K roundtrip");
}

#[test]
fn test_kquant_lazy_file_import_metadata_roundtrip_and_safetensors() {
    let (b_q2_k, e_q2_k) = make_q2_k_block();
    let (b_q3_k, e_q3_k) = make_q3_k_block();
    let (b_q4_k, e_q4_k) = make_q4_k_block();
    let (b_q5_k, e_q5_k) = make_q5_k_block();
    let (b_q6_k, e_q6_k) = make_q6_k_block();
    let (b_q8_k, e_q8_k) = make_q8_k_block();

    let mut src = Module::new(Some("tiny_llama_q4km".to_string()));
    let mut meta = IndexMap::new();
    meta.insert(
        "general.architecture".to_string(),
        GgufMetadataValue::String("llama".to_string()),
    );
    meta.insert(
        "general.name".to_string(),
        GgufMetadataValue::String("tiny_llama_q4km".to_string()),
    );
    meta.insert(
        "general.alignment".to_string(),
        GgufMetadataValue::UInt32(64),
    );
    meta.insert(
        "llama.block_count".to_string(),
        GgufMetadataValue::UInt32(2),
    );
    meta.insert(
        "llama.attention.head_count".to_string(),
        GgufMetadataValue::UInt32(4),
    );
    meta.insert(
        "llama.attention.layer_norm_rms_epsilon".to_string(),
        GgufMetadataValue::Float32(1e-5),
    );
    meta.insert(
        "llama.vocab_size".to_string(),
        GgufMetadataValue::UInt64(32000),
    );
    meta.insert("custom.flag".to_string(), GgufMetadataValue::Bool(true));
    meta.insert("custom.u8".to_string(), GgufMetadataValue::UInt8(7));
    meta.insert("custom.i8".to_string(), GgufMetadataValue::Int8(-3));
    meta.insert("custom.u16".to_string(), GgufMetadataValue::UInt16(512));
    meta.insert("custom.i16".to_string(), GgufMetadataValue::Int16(-256));
    meta.insert("custom.i32".to_string(), GgufMetadataValue::Int32(-42));
    meta.insert("custom.i64".to_string(), GgufMetadataValue::Int64(-99999));
    meta.insert("custom.f64".to_string(), GgufMetadataValue::Float64(0.125));
    meta.insert(
        "tokenizer.ggml.model".to_string(),
        GgufMetadataValue::String("llama".to_string()),
    );
    meta.insert(
        "tokenizer.ggml.tokens".to_string(),
        GgufMetadataValue::Array {
            elem_type: GgufValueType::String,
            values: vec![
                GgufMetadataValue::String("<unk>".to_string()),
                GgufMetadataValue::String("<s>".to_string()),
                GgufMetadataValue::String("</s>".to_string()),
                GgufMetadataValue::String("hello".to_string()),
            ],
        },
    );
    meta.insert(
        "tokenizer.ggml.scores".to_string(),
        GgufMetadataValue::Array {
            elem_type: GgufValueType::Float32,
            values: vec![
                GgufMetadataValue::Float32(0.0),
                GgufMetadataValue::Float32(0.0),
                GgufMetadataValue::Float32(0.0),
                GgufMetadataValue::Float32(-1.5),
            ],
        },
    );
    meta.insert(
        "tokenizer.ggml.merges".to_string(),
        GgufMetadataValue::Array {
            elem_type: GgufValueType::String,
            values: Vec::new(),
        },
    );
    src.gguf_metadata = meta.clone();

    let shape_256 = TensorType::new(vec![Dim::Static(1), Dim::Static(256)], DType::F32);
    let kquant_entries: [(&str, GgmlType, &[u8], &[f32; 256]); 6] = [
        ("blk.0.q2k.weight", GgmlType::Q2_K, &b_q2_k, &e_q2_k),
        ("blk.0.q3k.weight", GgmlType::Q3_K, &b_q3_k, &e_q3_k),
        ("blk.0.attn_q.weight", GgmlType::Q4_K, &b_q4_k, &e_q4_k),
        ("blk.0.attn_k.weight", GgmlType::Q5_K, &b_q5_k, &e_q5_k),
        ("blk.0.ffn_down.weight", GgmlType::Q6_K, &b_q6_k, &e_q6_k),
        ("blk.0.q8k.weight", GgmlType::Q8_K, &b_q8_k, &e_q8_k),
    ];
    for (name, ty, raw, _) in kquant_entries {
        src.tensor_store.insert(TensorEntry {
            name: name.to_string(),
            ty: shape_256.clone(),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: ty,
                storage: GgmlBlockStorage::InMemory(raw.to_vec()),
            },
        });
    }

    let exported = export_gguf_bytes(&src).unwrap();
    let tmp_path = unique_tmp_gguf("kquant_lazy");
    fs::write(&tmp_path, &exported).expect("write temp gguf");

    // 1. Lazy import_gguf_file indexes ExternalFile slices without eager f32 allocation.
    let lazy_mod = import_gguf_file(&tmp_path).expect("lazy import gguf file");
    assert_eq!(lazy_mod.gguf_metadata, meta);
    lazy_mod.verify_strict().expect("lazy_mod verify_strict");

    let mlir_text = print_mlir(&lazy_mod);
    assert!(mlir_text.contains("dense_resource<blk.0.attn_q.weight>"));
    assert!(!mlir_text.contains("dense<["));

    for (name, ty, raw, expected) in kquant_entries {
        let entry = lazy_mod.tensor_store.get(name).expect("entry exists");
        assert!(
            entry.as_f32_slice().is_none(),
            "must not eagerly allocate f32"
        );
        match &entry.backing {
            TensorBacking::QuantizedBlocks {
                ggml_type,
                storage: GgmlBlockStorage::ExternalFile { path, length, .. },
            } => {
                assert_eq!(*ggml_type, ty);
                assert_eq!(path, &tmp_path);
                assert_eq!(*length as usize, raw.len());
            }
            other => panic!("expected ExternalFile QuantizedBlocks for {name}, got {other:?}"),
        }
        let resolved = lazy_mod
            .tensor_store
            .resolve_f32_attr(
                &Attribute::TensorRef {
                    key: name.to_string(),
                    ty: shape_256.clone(),
                },
                256,
            )
            .expect("on-demand resolve_f32_attr");
        assert_close(&resolved, expected, 1e-6, name);
    }

    // 2. Round-trip export from lazy module preserves exact raw K-quant bytes & metadata.
    let reexported = export_gguf_bytes(&lazy_mod).unwrap();
    let rt_mod = import_gguf_bytes(&reexported).expect("re-import exported bytes");
    assert_eq!(rt_mod.gguf_metadata, meta);
    for (name, ty, raw, _) in kquant_entries {
        let entry = rt_mod.tensor_store.get(name).expect("rt entry");
        match &entry.backing {
            TensorBacking::QuantizedBlocks {
                ggml_type,
                storage: GgmlBlockStorage::InMemory(rt_raw),
            } => {
                assert_eq!(*ggml_type, ty);
                assert_eq!(rt_raw.as_slice(), raw, "exact raw bytes for {name}");
            }
            other => panic!("expected InMemory QuantizedBlocks for {name}, got {other:?}"),
        }
    }

    // 3. SafeTensors export cleanly dequantizes QuantizedBlocks entries to F32.
    let st_bytes = lazy_mod
        .tensor_store
        .to_safetensors_bytes()
        .expect("to_safetensors_bytes");
    let st_store = TensorStore::from_safetensors_bytes(&st_bytes).expect("parse safetensors");
    assert_eq!(st_store.len(), 6);
    assert_close(
        st_store
            .get("blk.0.attn_q.weight")
            .and_then(|e| e.as_f32_slice())
            .expect("safetensors f32"),
        &e_q4_k,
        1e-6,
        "safetensors Q4_K",
    );

    // 4. Modifying one tensor to F32Data while leaving others K-quant untouched.
    let mut edited = rt_mod;
    let updated_vals: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 - 1.0).collect();
    let _ = edited.tensor_store.update_f32_constant(
        None,
        &Attribute::TensorRef {
            key: "blk.0.attn_q.weight".to_string(),
            ty: shape_256.clone(),
        },
        shape_256,
        updated_vals,
    );
    // Default passthrough keeps untouched Q6_K verbatim while writing the modified F32 tensor.
    let pt_bytes = export_gguf_bytes(&edited).expect("passthrough export");
    let pt_rt = import_gguf_bytes(&pt_bytes).expect("import passthrough gguf");
    assert_eq!(pt_rt.gguf_metadata, meta);
    assert_eq!(
        pt_rt
            .tensor_store
            .get("blk.0.attn_q.weight")
            .expect("modified")
            .ty
            .dtype,
        DType::F32
    );
    match &pt_rt
        .tensor_store
        .get("blk.0.ffn_down.weight")
        .expect("untouched Q6_K")
        .backing
    {
        TensorBacking::QuantizedBlocks {
            ggml_type,
            storage: GgmlBlockStorage::InMemory(rt_raw),
        } => {
            assert_eq!(*ggml_type, GgmlType::Q6_K);
            assert_eq!(rt_raw.as_slice(), &b_q6_k);
        }
        other => panic!("expected untouched Q6_K bytes, got {other:?}"),
    }

    // Explicit target export encodes modified F32 and re-quantizes differing blocks to Q8_0.
    let mixed_bytes = export_gguf_bytes_with_target(&edited, GgmlType::Q8_0).unwrap();
    let mixed_rt = import_gguf_bytes(&mixed_bytes).expect("import mixed gguf");
    assert_eq!(mixed_rt.gguf_metadata, meta);
    for name in ["blk.0.attn_q.weight", "blk.0.ffn_down.weight"] {
        match &mixed_rt.tensor_store.get(name).expect(name).backing {
            TensorBacking::QuantizedBlocks { ggml_type, .. } => {
                assert_eq!(*ggml_type, GgmlType::Q8_0);
            }
            other => panic!("expected Q8_0 for `{name}`, got {other:?}"),
        }
    }

    let _ = fs::remove_file(&tmp_path);
}

fn write_split_gguf_fixture(tag: &str) -> (PathBuf, PathBuf, PathBuf) {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "castforge_split_e2e_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create split fixture dir");

    let shard1_bytes = build_raw_split_gguf_shard(
        &[
            (
                "general.name",
                GgufMetadataValue::String("SplitE2EModel".to_string()),
            ),
            (
                "general.architecture",
                GgufMetadataValue::String("llama".to_string()),
            ),
            ("split.no", GgufMetadataValue::UInt16(0)),
            ("split.count", GgufMetadataValue::UInt16(2)),
            ("split.tensors.count", GgufMetadataValue::Int32(2)),
        ],
        "blk.0.attn_q.weight",
        &[256],
        GgmlType::TQ2_0,
        &[0x5Au8; 66],
    );
    let mut f32_bytes = Vec::new();
    for v in [1.0f32, 2.0, 3.0, 4.0] {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let shard2_bytes = build_raw_split_gguf_shard(
        &[
            ("split.no", GgufMetadataValue::UInt16(1)),
            ("split.count", GgufMetadataValue::UInt16(2)),
            ("split.tensors.count", GgufMetadataValue::Int32(2)),
        ],
        "blk.1.ffn_norm.weight",
        &[4],
        GgmlType::F32,
        &f32_bytes,
    );

    let shard1 = dir.join("model-00001-of-00002.gguf");
    let shard2 = dir.join("model-00002-of-00002.gguf");
    fs::write(&shard1, &shard1_bytes).expect("write shard1");
    fs::write(&shard2, &shard2_bytes).expect("write shard2");
    (dir, shard1, shard2)
}

fn build_raw_split_gguf_shard(
    metadata: &[(&str, GgufMetadataValue)],
    tensor_name: &str,
    dims: &[u64],
    ggml_type: GgmlType,
    payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (k, v) in metadata {
        out.extend_from_slice(&(k.len() as u64).to_le_bytes());
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(&(v.value_type() as u32).to_le_bytes());
        match v {
            GgufMetadataValue::UInt16(n) => out.extend_from_slice(&n.to_le_bytes()),
            GgufMetadataValue::Int32(n) => out.extend_from_slice(&n.to_le_bytes()),
            GgufMetadataValue::String(s) => {
                out.extend_from_slice(&(s.len() as u64).to_le_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            _ => panic!("unsupported test metadata variant"),
        }
    }
    out.extend_from_slice(&(tensor_name.len() as u64).to_le_bytes());
    out.extend_from_slice(tensor_name.as_bytes());
    out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&(ggml_type as u32).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    let aligned = out.len().div_ceil(32) * 32;
    out.resize(aligned, 0);
    out.extend_from_slice(payload);
    out
}

#[test]
fn split_gguf_ffi_import_from_shard1_and_shard2() {
    use std::ffi::{CStr, CString};
    use std::ptr;

    let (dir, shard1, shard2) = write_split_gguf_fixture("ffi");
    for shard in [&shard1, &shard2] {
        let c_path = CString::new(shard.to_string_lossy().as_ref()).expect("c path");
        let mut out_mlir: *mut std::ffi::c_char = ptr::null_mut();
        let mut out_err: *mut std::ffi::c_char = ptr::null_mut();
        let rc = unsafe {
            castforge::ffi::castforge_import_model(
                c_path.as_ptr(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &raw mut out_mlir,
                &raw mut out_err,
            )
        };
        if !out_err.is_null() {
            let err_msg = unsafe { CStr::from_ptr(out_err).to_string_lossy().into_owned() };
            unsafe { castforge::ffi::castforge_free_string(out_err) };
            panic!(
                "castforge_import_model failed for {}: {err_msg}",
                shard.display()
            );
        }
        assert_eq!(
            rc,
            0,
            "castforge_import_model failed for {}",
            shard.display()
        );
        assert!(!out_mlir.is_null());
        let mlir = unsafe { CStr::from_ptr(out_mlir).to_string_lossy().into_owned() };
        unsafe { castforge::ffi::castforge_free_string(out_mlir) };
        assert!(
            mlir.contains("@SplitE2EModel"),
            "missing model name: {mlir}"
        );
        assert!(
            mlir.contains("blk.0.attn_q.weight"),
            "missing shard 0 tensor: {mlir}"
        );
        assert!(
            mlir.contains("blk.1.ffn_norm.weight"),
            "missing shard 1 tensor: {mlir}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "cli")]
#[test]
fn split_gguf_cli_import_and_inspect_from_shard1_and_shard2() {
    use std::process::Command;

    let (dir, shard1, shard2) = write_split_gguf_fixture("cli");
    let bin = env!("CARGO_BIN_EXE_castforge");

    for shard in [&shard1, &shard2] {
        let import_out = Command::new(bin)
            .args(["import", shard.to_str().expect("utf8 shard path")])
            .output()
            .expect("run castforge import");
        assert!(
            import_out.status.success(),
            "CLI import failed: {}",
            String::from_utf8_lossy(&import_out.stderr)
        );
        let mlir = String::from_utf8_lossy(&import_out.stdout);
        assert!(mlir.contains("@SplitE2EModel"), "missing model name");
        assert!(
            mlir.contains("blk.0.attn_q.weight"),
            "missing shard 0 tensor"
        );
        assert!(
            mlir.contains("blk.1.ffn_norm.weight"),
            "missing shard 1 tensor"
        );

        let inspect_out = Command::new(bin)
            .args([
                "inspect",
                shard.to_str().expect("utf8 shard path"),
                "--json",
            ])
            .output()
            .expect("run castforge inspect");
        assert!(
            inspect_out.status.success(),
            "CLI inspect failed: {}",
            String::from_utf8_lossy(&inspect_out.stderr)
        );
        let inspect_json = String::from_utf8_lossy(&inspect_out.stdout);
        assert!(
            inspect_json.contains("SplitE2EModel"),
            "inspect missing model name: {inspect_json}"
        );
        assert!(
            inspect_json.contains("blk.0.attn_q.weight"),
            "inspect missing shard 0 tensor: {inspect_json}"
        );
        assert!(
            inspect_json.contains("blk.1.ffn_norm.weight"),
            "inspect missing shard 1 tensor: {inspect_json}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}
