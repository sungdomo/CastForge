//! Pure-Rust KV-cache compression, eviction, delta re-RoPE, and fingerprint matching codecs.

use anyhow::Result;
use castforge_ir::{f16_bits_to_f32, f32_to_f16_bits};
use std::collections::{HashMap, HashSet};

/// Sentinel scale used when a V tensor, head, or page is identically zero, keeping
/// `dequant(quant(0)) == 0.0` exact and avoiding `0.0 / 0.0` NaNs.
pub const KV_ZERO_SCALE_SENTINEL: f32 = 1.0;

/// Quantization scale granularity for the V plane in [`AsymK16V8Codec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvScaleScope {
    /// Single FP32 scale across the entire V buffer (`1` scale).
    PerTensor,
    /// One FP32 scale per KV head across all pages (`num_kv_heads` scales).
    PerLayerHead,
    /// One FP32 scale per `(page, kv_head)` pair (`num_pages * num_kv_heads` scales).
    PerPageHead,
}

/// Asymmetric K16/V8 encoded KV-cache payload.
///
/// Keys (`K`) are preserved in 16-bit IEEE-754 half precision (`u16` bits) to protect RoPE phase
/// and softmax logits, while Values (`V`) are quantized to 8-bit signed codes (`i8`) with scoped
/// FP32 scales.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedAsymKvPage {
    pub k_fp16_bits: Vec<u16>,
    pub v_int8_codes: Vec<i8>,
    pub v_scales: Vec<f32>,
    pub scope: KvScaleScope,
    pub num_pages: usize,
    pub page_tokens: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
}

impl EncodedAsymKvPage {
    /// Total compressed byte footprint (`K` in 2B + `V` in 1B + FP32 scale metadata).
    pub fn payload_bytes(&self) -> usize {
        self.k_fp16_bits.len() * 2 + self.v_int8_codes.len() + self.v_scales.len() * 4
    }

    /// Baseline 16-bit (`FP16`/`BF16`) byte footprint for both `K` and `V` (`2B + 2B` per elem).
    pub fn uncompressed_fp16_bytes(&self) -> usize {
        (self.k_fp16_bits.len() + self.v_int8_codes.len()) * 2
    }
}

/// Asymmetric `K16/V8` KV-cache encoder/decoder with `PerTensor`, `PerLayerHead`, and
/// `PerPageHead` scale scopes.
pub struct AsymK16V8Codec;

impl AsymK16V8Codec {
    const QMAX: f32 = 127.0;

    /// Encodes `k` and `v` buffers of shape `[num_pages, page_tokens, num_kv_heads, head_dim]`
    /// into an [`EncodedAsymKvPage`].
    pub fn encode(
        k: &[f32],
        v: &[f32],
        num_pages: usize,
        page_tokens: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scope: KvScaleScope,
    ) -> Result<EncodedAsymKvPage> {
        let expected = num_pages
            .saturating_mul(page_tokens)
            .saturating_mul(num_kv_heads)
            .saturating_mul(head_dim);
        if expected == 0 || k.len() != expected || v.len() != expected {
            anyhow::bail!(
                "AsymK16V8Codec::encode shape mismatch: expected {expected} elems, \
                 got k={} v={}",
                k.len(),
                v.len()
            );
        }

        let k_fp16_bits: Vec<u16> = k.iter().map(|&x| f32_to_f16_bits(x)).collect();
        let v_scales =
            Self::compute_v_scales(v, num_pages, page_tokens, num_kv_heads, head_dim, scope);
        let mut v_int8_codes = vec![0i8; expected];

        let head_stride = head_dim;
        let tok_stride = num_kv_heads * head_stride;
        let page_stride = page_tokens * tok_stride;
        let inv_scales: Vec<f32> = v_scales.iter().map(|&s| 1.0 / s).collect();

        for p in 0..num_pages {
            for t in 0..page_tokens {
                for h in 0..num_kv_heads {
                    let scale_idx = match scope {
                        KvScaleScope::PerTensor => 0,
                        KvScaleScope::PerLayerHead => h,
                        KvScaleScope::PerPageHead => p * num_kv_heads + h,
                    };
                    let inv_scale = inv_scales[scale_idx];
                    let base = p * page_stride + t * tok_stride + h * head_stride;
                    let v_slice = &v[base..base + head_dim];
                    let dst_slice = &mut v_int8_codes[base..base + head_dim];
                    if inv_scale.is_finite() {
                        for (&val, dst) in v_slice.iter().zip(dst_slice) {
                            *dst = (val * inv_scale).round().clamp(-Self::QMAX, Self::QMAX) as i8;
                        }
                    } else {
                        let scale = v_scales[scale_idx];
                        for (&val, dst) in v_slice.iter().zip(dst_slice) {
                            *dst = (val / scale).round().clamp(-Self::QMAX, Self::QMAX) as i8;
                        }
                    }
                }
            }
        }

        Ok(EncodedAsymKvPage {
            k_fp16_bits,
            v_int8_codes,
            v_scales,
            scope,
            num_pages,
            page_tokens,
            num_kv_heads,
            head_dim,
        })
    }

    /// Computes scoped FP32 quantization scales for `v`, substituting [`KV_ZERO_SCALE_SENTINEL`]
    /// whenever the maximum absolute value in a scope is `0.0`.
    pub fn compute_v_scales(
        v: &[f32],
        num_pages: usize,
        page_tokens: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scope: KvScaleScope,
    ) -> Vec<f32> {
        let head_stride = head_dim;
        let tok_stride = num_kv_heads * head_stride;
        let page_stride = page_tokens * tok_stride;

        match scope {
            KvScaleScope::PerTensor => {
                let amax = v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                let s = if amax > 0.0 {
                    amax / Self::QMAX
                } else {
                    KV_ZERO_SCALE_SENTINEL
                };
                vec![s]
            }
            KvScaleScope::PerLayerHead => {
                if head_dim == 0 || num_kv_heads == 0 || num_pages == 0 || page_tokens == 0 {
                    return vec![KV_ZERO_SCALE_SENTINEL; num_kv_heads];
                }
                let mut amaxes = vec![0.0f32; num_kv_heads];
                let expected = num_pages * page_stride;
                for tok_slice in v[..expected].chunks_exact(tok_stride) {
                    for (amax, head_slice) in
                        amaxes.iter_mut().zip(tok_slice.chunks_exact(head_dim))
                    {
                        let head_max = head_slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                        *amax = amax.max(head_max);
                    }
                }
                amaxes
                    .into_iter()
                    .map(|amax| {
                        if amax > 0.0 {
                            amax / Self::QMAX
                        } else {
                            KV_ZERO_SCALE_SENTINEL
                        }
                    })
                    .collect()
            }
            KvScaleScope::PerPageHead => {
                if head_dim == 0 || num_kv_heads == 0 || num_pages == 0 || page_tokens == 0 {
                    return vec![KV_ZERO_SCALE_SENTINEL; num_pages * num_kv_heads];
                }
                let mut scales = vec![0.0f32; num_pages * num_kv_heads];
                let expected = num_pages * page_stride;
                for (page_scales, page_slice) in scales
                    .chunks_exact_mut(num_kv_heads)
                    .zip(v[..expected].chunks_exact(page_stride))
                {
                    for tok_slice in page_slice.chunks_exact(tok_stride) {
                        for (amax, head_slice) in
                            page_scales.iter_mut().zip(tok_slice.chunks_exact(head_dim))
                        {
                            let head_max = head_slice.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                            *amax = amax.max(head_max);
                        }
                    }
                    for slot in page_scales {
                        *slot = if *slot > 0.0 {
                            *slot / Self::QMAX
                        } else {
                            KV_ZERO_SCALE_SENTINEL
                        };
                    }
                }
                scales
            }
        }
    }

    /// Decodes an [`EncodedAsymKvPage`] back into `(k_f32, v_f32)`.
    pub fn decode(encoded: &EncodedAsymKvPage) -> Result<(Vec<f32>, Vec<f32>)> {
        let head_stride = encoded.head_dim;
        let tok_stride = encoded
            .num_kv_heads
            .checked_mul(head_stride)
            .ok_or_else(|| {
                anyhow::anyhow!("AsymK16V8Codec::decode dimension overflow in tok_stride")
            })?;
        let page_stride = encoded.page_tokens.checked_mul(tok_stride).ok_or_else(|| {
            anyhow::anyhow!("AsymK16V8Codec::decode dimension overflow in page_stride")
        })?;
        let expected = encoded.num_pages.checked_mul(page_stride).ok_or_else(|| {
            anyhow::anyhow!("AsymK16V8Codec::decode dimension overflow in total elements")
        })?;
        if expected == 0
            || encoded.k_fp16_bits.len() != expected
            || encoded.v_int8_codes.len() != expected
        {
            anyhow::bail!(
                "AsymK16V8Codec::decode shape mismatch: expected {expected} elems, \
                 got k={} v={}",
                encoded.k_fp16_bits.len(),
                encoded.v_int8_codes.len()
            );
        }

        let expected_scales = match encoded.scope {
            KvScaleScope::PerTensor => 1,
            KvScaleScope::PerLayerHead => encoded.num_kv_heads,
            KvScaleScope::PerPageHead => encoded
                .num_pages
                .checked_mul(encoded.num_kv_heads)
                .ok_or_else(|| {
                    anyhow::anyhow!("AsymK16V8Codec::decode dimension overflow in v_scales")
                })?,
        };
        if encoded.v_scales.len() != expected_scales {
            anyhow::bail!(
                "AsymK16V8Codec::decode v_scales length mismatch for {:?}: \
                 expected {expected_scales}, got {}",
                encoded.scope,
                encoded.v_scales.len()
            );
        }

        let k_f32: Vec<f32> = encoded
            .k_fp16_bits
            .iter()
            .map(|&bits| f16_bits_to_f32(bits))
            .collect();
        let mut v_f32 = vec![0.0f32; expected];

        for p in 0..encoded.num_pages {
            for t in 0..encoded.page_tokens {
                for h in 0..encoded.num_kv_heads {
                    let scale = match encoded.scope {
                        KvScaleScope::PerTensor => encoded.v_scales[0],
                        KvScaleScope::PerLayerHead => encoded.v_scales[h],
                        KvScaleScope::PerPageHead => encoded.v_scales[p * encoded.num_kv_heads + h],
                    };
                    let base = p * page_stride + t * tok_stride + h * head_stride;
                    for d in 0..encoded.head_dim {
                        v_f32[base + d] = f32::from(encoded.v_int8_codes[base + d]) * scale;
                    }
                }
            }
        }
        Ok((k_f32, v_f32))
    }
}

/// Geometry and rotary embedding parameters for in-place delta re-RoPE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CacheBlendRopeSpec {
    pub num_kv_heads: usize,
    pub head_stride: usize,
    pub rope_base_offset: usize,
    pub rot_dim: usize,
    pub rope_theta: f32,
    pub is_neox: bool,
}

/// Rotates cached Key vectors `key_buf` in-place from `old_positions` to `new_positions`.
pub fn re_rope_key_in_place(
    key_buf: &mut [f32],
    old_positions: &[i64],
    new_positions: &[i64],
    spec: &CacheBlendRopeSpec,
) -> Result<()> {
    let num_tokens = old_positions.len();
    if new_positions.len() != num_tokens {
        anyhow::bail!(
            "re_rope_key_in_place position length mismatch: old={} new={}",
            old_positions.len(),
            new_positions.len()
        );
    }
    if spec.rot_dim == 0 || !spec.rot_dim.is_multiple_of(2) {
        anyhow::bail!(
            "re_rope_key_in_place requires positive even rot_dim, got {}",
            spec.rot_dim
        );
    }
    if spec
        .rope_base_offset
        .checked_add(spec.rot_dim)
        .is_none_or(|end| end > spec.head_stride)
    {
        anyhow::bail!(
            "re_rope_key_in_place rope_base_offset ({}) + rot_dim ({}) exceeds head_stride ({})",
            spec.rope_base_offset,
            spec.rot_dim,
            spec.head_stride
        );
    }
    let tok_stride = spec.num_kv_heads.saturating_mul(spec.head_stride);
    let required = num_tokens.saturating_mul(tok_stride);
    if key_buf.len() < required {
        anyhow::bail!(
            "re_rope_key_in_place buffer too small: len={} < required={required}",
            key_buf.len()
        );
    }
    if num_tokens == 0 || spec.num_kv_heads == 0 {
        return Ok(());
    }

    let half = spec.rot_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / spec.rope_theta.powf((2 * i) as f32 / spec.rot_dim as f32))
        .collect();
    let mut sin_cos_table = vec![(0.0f32, 0.0f32); half];
    let mut last_delta: Option<i128> = None;

    for (t, (&old_pos, &new_pos)) in old_positions.iter().zip(new_positions).enumerate() {
        let delta = i128::from(new_pos) - i128::from(old_pos);
        if delta == 0 {
            continue;
        }
        if last_delta != Some(delta) {
            let delta_pos = delta as f32;
            for (slot, &freq) in sin_cos_table.iter_mut().zip(&inv_freq) {
                *slot = (delta_pos * freq).sin_cos();
            }
            last_delta = Some(delta);
        }
        let tok_base = t * tok_stride;
        if spec.is_neox {
            for h in 0..spec.num_kv_heads {
                let base = tok_base + h * spec.head_stride + spec.rope_base_offset;
                let rot_slice = &mut key_buf[base..base + spec.rot_dim];
                let (lo, hi) = rot_slice.split_at_mut(half);
                for ((k0, k1), &(sin_a, cos_a)) in
                    lo.iter_mut().zip(hi.iter_mut()).zip(&sin_cos_table)
                {
                    let v0 = *k0;
                    let v1 = *k1;
                    *k0 = v0 * cos_a - v1 * sin_a;
                    *k1 = v0 * sin_a + v1 * cos_a;
                }
            }
        } else {
            for h in 0..spec.num_kv_heads {
                let base = tok_base + h * spec.head_stride + spec.rope_base_offset;
                let rot_slice = &mut key_buf[base..base + spec.rot_dim];
                let (pairs, _) = rot_slice.as_chunks_mut::<2>();
                for (pair, &(sin_a, cos_a)) in pairs.iter_mut().zip(&sin_cos_table) {
                    let v0 = pair[0];
                    let v1 = pair[1];
                    pair[0] = v0 * cos_a - v1 * sin_a;
                    pair[1] = v0 * sin_a + v1 * cos_a;
                }
            }
        }
    }
    Ok(())
}

/// CacheGen 16-bit strictly monotonic Cumulative Distribution Function (CDF) and lossless
/// arithmetic range codec for quantized KV-cache token streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheGenCdfCodec {
    pub max_bins: usize,
}

fn validate_cdf(cdf: &[u16]) -> Result<()> {
    let max_len = CacheGenCdfCodec::MAX_BINS_SUPPORTED + 1;
    if cdf.len() < 2 || cdf.len() > max_len {
        anyhow::bail!(
            "CacheGenCdfCodec invalid CDF length {}: expected 2..={max_len}",
            cdf.len()
        );
    }
    if cdf[0] != 0 {
        anyhow::bail!(
            "CacheGenCdfCodec invalid CDF: cdf[0] must be 0, got {}",
            cdf[0]
        );
    }
    if !cdf.windows(2).all(|w| w[0] < w[1]) {
        anyhow::bail!("CacheGenCdfCodec invalid CDF: entries must be strictly monotonic");
    }
    Ok(())
}

impl CacheGenCdfCodec {
    pub const MAX_BINS_SUPPORTED: usize = 64;
    pub const PRECISION_BITS: u32 = 16;
    pub const MAX_DECODE_TOKENS: usize = 16 * 1024 * 1024;

    pub fn new(max_bins: usize) -> Self {
        Self {
            max_bins: max_bins.clamp(2, Self::MAX_BINS_SUPPORTED),
        }
    }

    /// Computes a normalized 16-bit strictly monotonic CDF of length `max_bins + 1`.
    pub fn compute_channel_cdf(&self, symbols: &[u8]) -> Vec<u16> {
        let bins = self.max_bins;
        let mut hist = vec![0u32; bins + 1];
        for &sym in symbols {
            let idx = (sym as usize).min(bins - 1);
            hist[idx + 1] += 1;
        }
        let mut local_sum = 0u32;
        for count in hist.iter_mut().skip(1) {
            let v = *count;
            *count += local_sum;
            local_sum += v;
        }
        let max_u16_val = (0xFFFFusize).saturating_sub(bins) as u32;
        let mut cdf = vec![0u16; bins + 1];
        for (i, &cum) in hist.iter().enumerate() {
            let norm = (max_u16_val * cum).checked_div(local_sum).unwrap_or(0) as u16;
            cdf[i] = norm + (i as u16);
        }
        cdf
    }

    /// Encodes `symbols` (`0..max_bins`) into a compact byte stream using 16-bit arithmetic coding.
    pub fn encode_channel(&self, cdf: &[u16], symbols: &[u8]) -> Result<Vec<u8>> {
        validate_cdf(cdf)?;

        struct BitWriter {
            out_bytes: Vec<u8>,
            cur_byte: u8,
            bit_count: u8,
        }
        impl BitWriter {
            fn push_bit(&mut self, bit: u8) {
                self.cur_byte = (self.cur_byte << 1) | (bit & 1);
                self.bit_count += 1;
                if self.bit_count == 8 {
                    self.out_bytes.push(self.cur_byte);
                    self.cur_byte = 0;
                    self.bit_count = 0;
                }
            }
            fn emit_with_pending(&mut self, bit: u8, pending: &mut u64) {
                self.push_bit(bit);
                let inv = 1 - (bit & 1);
                while *pending > 0 {
                    self.push_bit(inv);
                    *pending -= 1;
                }
            }
        }

        let max_sym = cdf.len() - 2;
        let mut low: u32 = 0;
        let mut high: u32 = 0xFFFF_FFFF;
        let mut pending_bits: u64 = 0;
        let mut writer = BitWriter {
            out_bytes: Vec::new(),
            cur_byte: 0,
            bit_count: 0,
        };

        for &raw_sym in symbols {
            let sym = (raw_sym as usize).min(max_sym);
            let span = u64::from(high)
                .checked_sub(u64::from(low))
                .map(|d| d + 1)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "CacheGenCdfCodec::encode_channel arithmetic underflow: \
                         high ({high}) < low ({low})"
                    )
                })?;
            let c_low = u64::from(cdf[sym]);
            let c_high = if sym == max_sym {
                0x10000u64
            } else {
                u64::from(cdf[sym + 1])
            };
            high = low
                .wrapping_sub(1)
                .wrapping_add(((span * c_high) >> Self::PRECISION_BITS) as u32);
            low = low.wrapping_add(((span * c_low) >> Self::PRECISION_BITS) as u32);

            loop {
                if high < 0x8000_0000 {
                    writer.emit_with_pending(0, &mut pending_bits);
                    low <<= 1;
                    high = (high << 1) | 1;
                } else if low >= 0x8000_0000 {
                    writer.emit_with_pending(1, &mut pending_bits);
                    low <<= 1;
                    high = (high << 1) | 1;
                } else if low >= 0x4000_0000 && high < 0xC000_0000 {
                    pending_bits += 1;
                    low = (low << 1) & 0x7FFF_FFFF;
                    high = (high << 1) | 0x8000_0001;
                } else {
                    break;
                }
            }
        }

        pending_bits += 1;
        if low < 0x4000_0000 {
            writer.emit_with_pending(0, &mut pending_bits);
        } else {
            writer.emit_with_pending(1, &mut pending_bits);
        }
        if writer.bit_count > 0 {
            writer.cur_byte <<= 8 - writer.bit_count;
            writer.out_bytes.push(writer.cur_byte);
        }
        Ok(writer.out_bytes)
    }

    /// Decodes `num_tokens` quantized symbols from an arithmetic-coded `bitstream`.
    pub fn decode_channel(
        &self,
        cdf: &[u16],
        bitstream: &[u8],
        num_tokens: usize,
    ) -> Result<Vec<u8>> {
        validate_cdf(cdf)?;
        if num_tokens == 0 {
            return Ok(Vec::new());
        }
        if num_tokens > Self::MAX_DECODE_TOKENS {
            anyhow::bail!(
                "CacheGenCdfCodec::decode_channel num_tokens ({num_tokens}) exceeds maximum ({})",
                Self::MAX_DECODE_TOKENS
            );
        }

        let mut decoded = Vec::new();
        decoded.try_reserve_exact(num_tokens).map_err(|e| {
            anyhow::anyhow!(
                "CacheGenCdfCodec::decode_channel failed to allocate {num_tokens} tokens: {e}"
            )
        })?;

        let max_sym = cdf.len() - 2;
        let mut low: u32 = 0;
        let mut high: u32 = 0xFFFF_FFFF;
        let mut value: u32 = 0;
        let mut bit_cursor: usize = 0;

        let read_bit = |cursor: &mut usize| -> u32 {
            let byte_idx = *cursor / 8;
            let bit_idx = 7 - (*cursor % 8);
            *cursor += 1;
            if byte_idx < bitstream.len() {
                u32::from((bitstream[byte_idx] >> bit_idx) & 1)
            } else {
                0
            }
        };

        for _ in 0..32 {
            value = (value << 1) | read_bit(&mut bit_cursor);
        }

        for tok_idx in 0..num_tokens {
            let range_diff = u64::from(high).checked_sub(u64::from(low)).ok_or_else(|| {
                anyhow::anyhow!(
                    "CacheGenCdfCodec::decode_channel arithmetic underflow: \
                     high ({high}) < low ({low})"
                )
            })?;
            let span = range_diff + 1;
            if span == 0 {
                anyhow::bail!("CacheGenCdfCodec::decode_channel zero range span");
            }
            let val_diff = u64::from(value)
                .checked_sub(u64::from(low))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "CacheGenCdfCodec::decode_channel arithmetic underflow: \
                     value ({value}) < low ({low})"
                    )
                })?;
            if val_diff > range_diff {
                anyhow::bail!(
                    "CacheGenCdfCodec::decode_channel value ({value}) outside [{low}, {high}]"
                );
            }
            let scaled = (val_diff + 1)
                .checked_mul(0x10000u64)
                .and_then(|v| v.checked_sub(1))
                .ok_or_else(|| {
                    anyhow::anyhow!("CacheGenCdfCodec::decode_channel arithmetic overflow")
                })?;
            let count = (scaled / span) as u16;

            let mut left = 0usize;
            let mut right = max_sym + 1;
            while left + 1 < right {
                let mid = usize::midpoint(left, right);
                let v = cdf[mid];
                if v < count {
                    left = mid;
                } else if v > count {
                    right = mid;
                } else {
                    left = mid;
                    break;
                }
            }
            let sym = left;
            decoded.push(sym as u8);
            if tok_idx + 1 == num_tokens {
                break;
            }

            let c_low = u64::from(cdf[sym]);
            let c_high = if sym == max_sym {
                0x10000u64
            } else {
                u64::from(cdf[sym + 1])
            };
            high = low
                .wrapping_sub(1)
                .wrapping_add(((span * c_high) >> Self::PRECISION_BITS) as u32);
            low = low.wrapping_add(((span * c_low) >> Self::PRECISION_BITS) as u32);

            loop {
                if high < 0x8000_0000 || low >= 0x8000_0000 {
                    low <<= 1;
                    high = (high << 1) | 1;
                    value = (value << 1) | read_bit(&mut bit_cursor);
                } else if low >= 0x4000_0000 && high < 0xC000_0000 {
                    low = (low << 1) & 0x7FFF_FFFF;
                    high = (high << 1) | 0x8000_0001;
                    value = (value & 0x8000_0000)
                        | ((value << 1) & 0x7FFF_FFFE)
                        | read_bit(&mut bit_cursor);
                } else {
                    break;
                }
            }
        }
        Ok(decoded)
    }
}

#[derive(Debug, Clone, Copy)]
struct LruNode {
    key: u64,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Safe arena-backed doubly-linked LRU list with O(1) lookup, removal, and head/tail updates.
#[derive(Debug, Clone, Default)]
struct IndexedLruList {
    nodes: Vec<Option<LruNode>>,
    free_list: Vec<usize>,
    index: HashMap<u64, usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl IndexedLruList {
    fn len(&self) -> usize {
        self.index.len()
    }

    fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    fn contains(&self, key: u64) -> bool {
        self.index.contains_key(&key)
    }

    fn push_back(&mut self, key: u64) {
        if self.index.contains_key(&key) {
            self.remove(key);
        }
        let prev = self.tail;
        let node = LruNode {
            key,
            prev,
            next: None,
        };
        let idx = if let Some(free_idx) = self.free_list.pop() {
            if let Some(slot) = self.nodes.get_mut(free_idx) {
                *slot = Some(node);
                free_idx
            } else {
                let new_idx = self.nodes.len();
                self.nodes.push(Some(node));
                new_idx
            }
        } else {
            let new_idx = self.nodes.len();
            self.nodes.push(Some(node));
            new_idx
        };
        if let Some(tail_idx) = prev {
            if let Some(Some(tail_node)) = self.nodes.get_mut(tail_idx) {
                tail_node.next = Some(idx);
            }
        } else {
            self.head = Some(idx);
        }
        self.tail = Some(idx);
        self.index.insert(key, idx);
    }

    fn unlink_node(&mut self, idx: usize) -> Option<u64> {
        let node = self.nodes.get_mut(idx)?.take()?;
        if let Some(prev_idx) = node.prev {
            if let Some(Some(prev_node)) = self.nodes.get_mut(prev_idx) {
                prev_node.next = node.next;
            }
        } else {
            self.head = node.next;
        }
        if let Some(next_idx) = node.next {
            if let Some(Some(next_node)) = self.nodes.get_mut(next_idx) {
                next_node.prev = node.prev;
            }
        } else {
            self.tail = node.prev;
        }
        self.free_list.push(idx);
        Some(node.key)
    }

    fn remove(&mut self, key: u64) -> bool {
        let Some(idx) = self.index.remove(&key) else {
            return false;
        };
        self.unlink_node(idx).is_some()
    }

    fn pop_front(&mut self) -> Option<u64> {
        let head_idx = self.head?;
        let key = self.unlink_node(head_idx)?;
        self.index.remove(&key);
        Some(key)
    }
}

/// Adaptive Replacement Cache (ARC) KV eviction policy with `T1`, `T2`, `B1`, and `B2` lists.
#[derive(Debug, Clone, Default)]
pub struct ArcKvEvictionPolicy {
    t1: IndexedLruList,
    t2: IndexedLruList,
    b1: IndexedLruList,
    b2: IndexedLruList,
    target_t1_size: f64,
    capacity: usize,
}

impl ArcKvEvictionPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn resident_len(&self) -> usize {
        self.t1.len() + self.t2.len()
    }

    pub fn t1_len(&self) -> usize {
        self.t1.len()
    }

    pub fn t2_len(&self) -> usize {
        self.t2.len()
    }

    pub fn b1_len(&self) -> usize {
        self.b1.len()
    }

    pub fn b2_len(&self) -> usize {
        self.b2.len()
    }

    pub fn target_t1_size(&self) -> f64 {
        self.target_t1_size
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    fn adaptation_delta(hit_len: usize, other_len: usize) -> f64 {
        (other_len as f64 / hit_len.max(1) as f64).max(1.0)
    }

    fn trim_ghost_lists(&mut self) {
        if self.capacity == 0 {
            return;
        }
        while self.b1.len() > self.capacity {
            self.b1.pop_front();
        }
        while self.b2.len() > self.capacity {
            self.b2.pop_front();
        }
        while self.b1.len() + self.b2.len() > 2 * self.capacity {
            if !self.b2.is_empty() {
                self.b2.pop_front();
            } else if !self.b1.is_empty() {
                self.b1.pop_front();
            } else {
                break;
            }
        }
    }

    /// Admits newly created KV block keys in reverse request order.
    pub fn on_keys_created(&mut self, keys: &[u64]) {
        for &key in keys.iter().rev() {
            if self.t1.remove(key) || self.t2.remove(key) {
                self.t2.push_back(key);
            } else if self.b1.contains(key) {
                let delta = Self::adaptation_delta(self.b1.len(), self.b2.len());
                self.target_t1_size = (self.target_t1_size + delta).min(self.capacity as f64);
                self.b1.remove(key);
                self.t2.push_back(key);
            } else if self.b2.contains(key) {
                let delta = Self::adaptation_delta(self.b2.len(), self.b1.len());
                self.target_t1_size = (self.target_t1_size - delta).max(0.0);
                self.b2.remove(key);
                self.t2.push_back(key);
            } else {
                self.t1.push_back(key);
            }
            self.capacity = self.capacity.max(self.resident_len());
            self.trim_ghost_lists();
        }
    }

    /// Promotes touched resident keys from `T1` to the MRU tail of `T2`.
    pub fn on_keys_touched(&mut self, keys: &[u64]) {
        for &key in keys.iter().rev() {
            if self.t1.remove(key) || self.t2.remove(key) {
                self.t2.push_back(key);
            }
        }
    }

    /// Selects and evicts `expected_ratio` of resident keys into ghost history.
    pub fn select_and_evict_victims(&mut self, expected_ratio: f64) -> Vec<u64> {
        let resident = self.resident_len();
        if resident == 0 {
            return Vec::new();
        }
        let ratio = expected_ratio.clamp(0.0, 1.0);
        if ratio <= 0.0 {
            return Vec::new();
        }
        let target_count = ((resident as f64 * ratio) as usize).max(1);
        self.capacity = self.capacity.max(resident);
        self.target_t1_size = self.target_t1_size.min(self.capacity as f64);

        let mut victims = Vec::with_capacity(target_count);
        while victims.len() < target_count {
            let prefer_t1 = self.t1.len() >= (self.target_t1_size as usize);
            if prefer_t1 && let Some(k) = self.t1.pop_front() {
                self.b1.push_back(k);
                victims.push(k);
                continue;
            }
            if let Some(k) = self.t2.pop_front() {
                self.b2.push_back(k);
                victims.push(k);
                continue;
            }
            if let Some(k) = self.t1.pop_front() {
                self.b1.push_back(k);
                victims.push(k);
                continue;
            }
            break;
        }
        self.trim_ghost_lists();
        victims
    }
}

/// Fibonacci-hashing polynomial base (`0x9E3779B97F4A7C15`) for token window fingerprints.
pub const BLEND_HASH_BASE: u64 = 0x9E37_79B9_7F4A_7C15;

/// Computes 64-bit polynomial hashes over non-overlapping windows of length `chunk_size`.
pub fn chunk_poly_hash_windows(token_ids: &[u64], chunk_size: usize, base: u64) -> Vec<u64> {
    if chunk_size == 0 || token_ids.len() < chunk_size {
        return Vec::new();
    }
    let num_windows = token_ids.len() / chunk_size;
    let mut out = Vec::with_capacity(num_windows);
    for w in 0..num_windows {
        let start = w * chunk_size;
        let mut h = 0u64;
        for &tok in &token_ids[start..start + chunk_size] {
            h = h.wrapping_mul(base).wrapping_add(tok);
        }
        out.push(h);
    }
    out
}

/// Computes sliding-window 64-bit polynomial hashes across `token_ids`.
pub fn rolling_poly_hash_windows(token_ids: &[u64], window_size: usize, base: u64) -> Vec<u64> {
    if window_size == 0 || token_ids.len() < window_size {
        return Vec::new();
    }
    let num_pos = token_ids.len() - window_size + 1;
    let mut out = Vec::with_capacity(num_pos);
    let mut power = 1u64;
    for _ in 0..window_size.saturating_sub(1) {
        power = power.wrapping_mul(base);
    }
    let mut h = 0u64;
    for &tok in &token_ids[..window_size] {
        h = h.wrapping_mul(base).wrapping_add(tok);
    }
    out.push(h);
    for i in window_size..token_ids.len() {
        let old = token_ids[i - window_size];
        let new = token_ids[i];
        h = h.wrapping_sub(old.wrapping_mul(power));
        h = h.wrapping_mul(base).wrapping_add(new);
        out.push(h);
    }
    out
}

/// A matched sub-sequence chunk span returned by [`BlendTokenRangeMatcher::match_sub_sequence`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlendMatchSpan {
    pub old_st: usize,
    pub old_ed: usize,
    pub cur_st: usize,
    pub cur_ed: usize,
    pub chunk_hash: u64,
}

/// Token-level sliding-window fingerprint matcher over a power-of-two direct-address table.
#[derive(Debug, Clone)]
pub struct BlendTokenRangeMatcher {
    chunk_size: usize,
    dedup_content: bool,
    table_size: usize,
    mask: u64,
    table_id: Vec<i64>,
    chunk_token_hash: Vec<Option<u64>>,
    chunk_poly_hash: Vec<u64>,
    token_hash_to_start: HashMap<u64, usize>,
    compact_id_to_slot: Vec<i64>,
    token_hash_to_compact_id: HashMap<u64, usize>,
}

impl BlendTokenRangeMatcher {
    /// Creates a new matcher with `chunk_size` tokens per chunk and table size `1 << table_bits`.
    #[must_use]
    pub fn new(chunk_size: usize, table_bits: u32, dedup_content: bool) -> Self {
        let bits = table_bits.clamp(4, 20);
        let table_size = 1usize << bits;
        Self {
            chunk_size: chunk_size.max(1),
            dedup_content,
            table_size,
            mask: (table_size - 1) as u64,
            table_id: vec![-1; table_size],
            chunk_token_hash: Vec::new(),
            chunk_poly_hash: Vec::new(),
            token_hash_to_start: HashMap::new(),
            compact_id_to_slot: vec![-1; table_size],
            token_hash_to_compact_id: HashMap::new(),
        }
    }

    fn poly_hash_registered(&self, poly_hash: u64) -> bool {
        let slot = (poly_hash & self.mask) as usize;
        let cid = self.table_id[slot];
        if cid < 0 {
            return false;
        }
        let cid_usize = cid as usize;
        self.chunk_poly_hash.get(cid_usize) == Some(&poly_hash)
            && self
                .chunk_token_hash
                .get(cid_usize)
                .and_then(|h| *h)
                .is_some()
    }

    /// Indexes non-overlapping chunks of `token_ids` and returns newly indexed chunk count.
    pub fn on_new_token_hashes(
        &mut self,
        token_ids: &[u64],
        token_hashes: &[u64],
        position_offset: usize,
    ) -> usize {
        let chunk_hashes = chunk_poly_hash_windows(token_ids, self.chunk_size, BLEND_HASH_BASE);
        let n = chunk_hashes.len().min(token_hashes.len());
        if n == 0 {
            return 0;
        }
        let mut new_idxs = Vec::new();
        let mut batch_poly = HashSet::new();
        for i in 0..n {
            if self.token_hash_to_compact_id.contains_key(&token_hashes[i]) {
                continue;
            }
            if self.dedup_content {
                let poly_hash = chunk_hashes[i];
                if batch_poly.contains(&poly_hash) || self.poly_hash_registered(poly_hash) {
                    continue;
                }
                batch_poly.insert(poly_hash);
            }
            new_idxs.push(i);
        }
        if new_idxs.is_empty() {
            return 0;
        }
        let base_id = self.chunk_token_hash.len();
        if base_id + new_idxs.len() > self.table_size {
            return 0;
        }
        for (k, &orig_i) in new_idxs.iter().enumerate() {
            let cid = base_id + k;
            let th = token_hashes[orig_i];
            let poly_hash = chunk_hashes[orig_i];
            let slot = (poly_hash & self.mask) as usize;
            self.table_id[slot] = cid as i64;
            self.chunk_token_hash.push(Some(th));
            self.chunk_poly_hash.push(poly_hash);
            self.token_hash_to_start
                .insert(th, position_offset + orig_i * self.chunk_size);
            self.compact_id_to_slot[cid] = slot as i64;
            self.token_hash_to_compact_id.insert(th, cid);
        }
        new_idxs.len()
    }

    /// Probes every sliding-window token position of `token_ids` against the direct-address table.
    #[must_use]
    pub fn match_sub_sequence(&self, token_ids: &[u64]) -> Vec<BlendMatchSpan> {
        if token_ids.len() < self.chunk_size || self.chunk_token_hash.is_empty() {
            return Vec::new();
        }
        let rolling = rolling_poly_hash_windows(token_ids, self.chunk_size, BLEND_HASH_BASE);
        let mut seen_cids = HashSet::new();
        let mut results = Vec::new();
        for (pos, &poly) in rolling.iter().enumerate() {
            let slot = (poly & self.mask) as usize;
            let cid_i64 = self.table_id[slot];
            if cid_i64 < 0 {
                continue;
            }
            let cid = cid_i64 as usize;
            if seen_cids.contains(&cid) {
                continue;
            }
            if self.chunk_poly_hash.get(cid) != Some(&poly) {
                continue;
            }
            let Some(Some(th)) = self.chunk_token_hash.get(cid).copied() else {
                continue;
            };
            let Some(&old_st) = self.token_hash_to_start.get(&th) else {
                continue;
            };
            seen_cids.insert(cid);
            results.push(BlendMatchSpan {
                old_st,
                old_ed: old_st + self.chunk_size,
                cur_st: pos,
                cur_ed: pos + self.chunk_size,
                chunk_hash: th,
            });
        }
        results
    }
}

#[cfg(test)]
mod tests {
    use super::{AsymK16V8Codec, IndexedLruList, KV_ZERO_SCALE_SENTINEL, KvScaleScope};

    fn reference_v_scales(
        v: &[f32],
        num_pages: usize,
        page_tokens: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scope: KvScaleScope,
    ) -> Vec<f32> {
        let tok_stride = num_kv_heads * head_dim;
        let page_stride = page_tokens * tok_stride;
        match scope {
            KvScaleScope::PerTensor => {
                let amax = v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                vec![if amax > 0.0 {
                    amax / AsymK16V8Codec::QMAX
                } else {
                    KV_ZERO_SCALE_SENTINEL
                }]
            }
            KvScaleScope::PerLayerHead => (0..num_kv_heads)
                .map(|h| {
                    let mut amax = 0.0f32;
                    for p in 0..num_pages {
                        for t in 0..page_tokens {
                            let base = p * page_stride + t * tok_stride + h * head_dim;
                            for d in 0..head_dim {
                                amax = amax.max(v[base + d].abs());
                            }
                        }
                    }
                    if amax > 0.0 {
                        amax / AsymK16V8Codec::QMAX
                    } else {
                        KV_ZERO_SCALE_SENTINEL
                    }
                })
                .collect(),
            KvScaleScope::PerPageHead => {
                let mut scales = Vec::with_capacity(num_pages * num_kv_heads);
                for p in 0..num_pages {
                    for h in 0..num_kv_heads {
                        let mut amax = 0.0f32;
                        for t in 0..page_tokens {
                            let base = p * page_stride + t * tok_stride + h * head_dim;
                            for d in 0..head_dim {
                                amax = amax.max(v[base + d].abs());
                            }
                        }
                        scales.push(if amax > 0.0 {
                            amax / AsymK16V8Codec::QMAX
                        } else {
                            KV_ZERO_SCALE_SENTINEL
                        });
                    }
                }
                scales
            }
        }
    }

    #[test]
    fn compute_v_scales_matches_reference_across_all_scopes() {
        let (pages, toks, heads, dim) = (3, 5, 4, 8);
        let tok_stride = heads * dim;
        let page_stride = toks * tok_stride;
        let mut v = vec![0.0f32; pages * page_stride];

        for p in 0..pages {
            for t in 0..toks {
                for h in 0..heads {
                    // Leave head 2 identically zero across all pages, and head 1 zero on page 1.
                    if h == 2 || (p == 1 && h == 1) {
                        continue;
                    }
                    let base = p * page_stride + t * tok_stride + h * dim;
                    for d in 0..dim {
                        let sign = if (p + t + h + d).is_multiple_of(2) {
                            1.0
                        } else {
                            -1.0
                        };
                        v[base + d] =
                            sign * ((p + 1) as f32 * 0.7 + (h + 1) as f32 * 1.3 + d as f32 * 0.15);
                    }
                }
            }
        }

        for scope in [
            KvScaleScope::PerTensor,
            KvScaleScope::PerLayerHead,
            KvScaleScope::PerPageHead,
        ] {
            let actual = AsymK16V8Codec::compute_v_scales(&v, pages, toks, heads, dim, scope);
            let expected = reference_v_scales(&v, pages, toks, heads, dim, scope);
            assert_eq!(actual, expected, "scale mismatch for {scope:?}");
        }

        // Verify all-zero head and page-head slots use KV_ZERO_SCALE_SENTINEL.
        let layer_scales = AsymK16V8Codec::compute_v_scales(
            &v,
            pages,
            toks,
            heads,
            dim,
            KvScaleScope::PerLayerHead,
        );
        assert_eq!(layer_scales[2], KV_ZERO_SCALE_SENTINEL);

        let page_scales = AsymK16V8Codec::compute_v_scales(
            &v,
            pages,
            toks,
            heads,
            dim,
            KvScaleScope::PerPageHead,
        );
        assert_eq!(page_scales[heads + 1], KV_ZERO_SCALE_SENTINEL);
        for p in 0..pages {
            assert_eq!(page_scales[p * heads + 2], KV_ZERO_SCALE_SENTINEL);
        }
    }

    #[test]
    fn asym_k16v8_encode_decode_multi_head_and_zero_heads() {
        let (pages, toks, heads, dim) = (2, 4, 4, 16);
        let tok_stride = heads * dim;
        let page_stride = toks * tok_stride;
        let total = pages * page_stride;
        let k: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.05).cos()).collect();
        let mut v = vec![0.0f32; total];

        // Distinct per-head dynamic ranges plus an all-zero head (head 3).
        let head_amps = [0.25f32, 4.0, 32.0, 0.0];
        for p in 0..pages {
            for t in 0..toks {
                for (h, &amp) in head_amps.iter().enumerate() {
                    let base = p * page_stride + t * tok_stride + h * dim;
                    for d in 0..dim {
                        let angle = (p * toks * dim + t * dim + d) as f32 * 0.37;
                        v[base + d] = angle.sin() * amp;
                    }
                }
            }
        }

        for scope in [
            KvScaleScope::PerTensor,
            KvScaleScope::PerLayerHead,
            KvScaleScope::PerPageHead,
        ] {
            let encoded = AsymK16V8Codec::encode(&k, &v, pages, toks, heads, dim, scope)
                .expect("encode multi-head tensor");
            let (_, v_dec) = AsymK16V8Codec::decode(&encoded).expect("decode multi-head tensor");

            for p in 0..pages {
                for t in 0..toks {
                    for h in 0..heads {
                        let scale = match scope {
                            KvScaleScope::PerTensor => encoded.v_scales[0],
                            KvScaleScope::PerLayerHead => encoded.v_scales[h],
                            KvScaleScope::PerPageHead => encoded.v_scales[p * heads + h],
                        };
                        let base = p * page_stride + t * tok_stride + h * dim;
                        for d in 0..dim {
                            let orig = v[base + d];
                            let dec = v_dec[base + d];
                            assert!(dec.is_finite());
                            if h == 3 {
                                assert_eq!(dec, 0.0);
                            } else {
                                // INT8 quantization error is bounded by <= 0.5 * scale (+1 ULP).
                                assert!(
                                    (orig - dec).abs() <= scale * 0.51 + 1e-6,
                                    "scope={scope:?} h={h} orig={orig} dec={dec} scale={scale}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn asym_k16v8_encode_handles_subnormal_scales_without_inf_or_nan() {
        let (pages, toks, heads, dim) = (1, 2, 2, 4);
        let total = pages * toks * heads * dim;
        let k = vec![0.0f32; total];
        let mut v = vec![0.0f32; total];

        // Subnormal values whose scale (amax / 127.0) produces an infinite reciprocal 1.0 / scale.
        let subnormal = 1.0e-40_f32;
        assert!(!(1.0 / (subnormal / AsymK16V8Codec::QMAX)).is_finite());
        // Head 0 mixes subnormal values and exact zeros; head 1 uses normal values.
        v[0] = subnormal;
        v[1] = -subnormal;
        v[2] = 0.0;
        v[3] = subnormal * 0.5;
        v[4] = 1.0;
        v[5] = -0.5;
        v[8] = -subnormal * 0.25;
        v[12] = 0.25;

        for scope in [KvScaleScope::PerLayerHead, KvScaleScope::PerPageHead] {
            let encoded = AsymK16V8Codec::encode(&k, &v, pages, toks, heads, dim, scope)
                .expect("encode subnormal scales");
            assert_eq!(encoded.v_int8_codes[0], 127);
            assert_eq!(encoded.v_int8_codes[1], -127);
            assert_eq!(encoded.v_int8_codes[2], 0);
            assert_eq!(encoded.v_int8_codes[4], 127);

            let (_, v_dec) = AsymK16V8Codec::decode(&encoded).expect("decode subnormal scales");
            assert!(v_dec.iter().all(|x| x.is_finite()));
            assert_eq!(v_dec[2], 0.0);
            assert!((v_dec[0] - subnormal).abs() <= subnormal * 0.02);
            assert!((v_dec[1] + subnormal).abs() <= subnormal * 0.02);
        }
    }

    #[test]
    fn indexed_lru_list_handles_head_tail_middle_and_sole_removals() {
        let mut list = IndexedLruList::default();
        assert!(list.is_empty());
        assert_eq!(list.pop_front(), None);
        assert!(!list.remove(42));

        // Sole node removal.
        list.push_back(10);
        assert_eq!(list.len(), 1);
        assert!(list.contains(10));
        assert!(list.remove(10));
        assert!(list.is_empty());
        assert_eq!(list.head, None);
        assert_eq!(list.tail, None);
        assert_eq!(list.pop_front(), None);

        // Head, middle, and tail removals.
        for k in [1, 2, 3, 4, 5] {
            list.push_back(k);
        }
        assert!(list.remove(1)); // head
        assert!(list.remove(3)); // middle
        assert!(list.remove(5)); // tail
        assert!(!list.remove(3)); // already removed
        assert_eq!(list.len(), 2);
        assert_eq!(list.pop_front(), Some(2));
        assert_eq!(list.pop_front(), Some(4));
        assert_eq!(list.pop_front(), None);
        assert!(list.is_empty());
    }

    #[test]
    fn indexed_lru_list_reuses_free_slots_and_handles_duplicates() {
        let mut list = IndexedLruList::default();
        for round in 0..50u64 {
            for i in 0..10u64 {
                list.push_back(round * 10 + i);
            }
            for _ in 0..10 {
                assert!(list.pop_front().is_some());
            }
        }
        assert!(list.is_empty());
        assert_eq!(list.nodes.len(), 10);

        // Duplicate push_back moves existing key to the tail without leaking slots.
        list.push_back(1);
        list.push_back(2);
        list.push_back(1);
        assert_eq!(list.len(), 2);
        assert_eq!(list.pop_front(), Some(2));
        assert_eq!(list.pop_front(), Some(1));
        assert_eq!(list.nodes.len(), 10);
    }
}
