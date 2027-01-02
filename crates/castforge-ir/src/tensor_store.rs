//! Weight Plane (`TensorStore`), `TensorEntry`, `TensorBacking`, IEEE `f16`/`bf16` conversion
//! helpers, N-D dense literal formatting, and binary `.safetensors` serialization
//! (`castforge::ir::tensor_store`).

use crate::{Attribute, DType, Dim, TensorType};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;
use thiserror::Error;

/// Raw byte storage for GGML block-quantized tensors (in-memory or lazy file slice).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GgmlBlockStorage {
    /// Raw GGML block bytes held in memory without eager dequantization.
    InMemory(Vec<u8>),
    /// Lazy byte slice inside an external `.gguf` file on disk.
    ExternalFile {
        path: PathBuf,
        offset: u64,
        length: u64,
    },
}

/// Backing storage for a weight/constant tensor in the Weight Plane (`TensorStore`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TensorBacking {
    /// In-memory raw byte buffer.
    InMemory(Vec<u8>),
    /// In-memory typed F32 values (convenient for pruning, merging, and PTQ quantization).
    F32Data(Vec<f32>),
    /// Lazy scalar F32 splat stored in O(1) memory regardless of tensor shape.
    SplatF32(f32),
    /// In-memory quantized I8 values with scale and zero_point.
    QuantizedI8 {
        data: Vec<i8>,
        scale: f32,
        zero_point: i64,
    },
    /// GGML block-quantized tensor payload (`Q4_0`..`Q8_K`, `IQ1_S`..`IQ4_XS`, `TQ1_0`, `TQ2_0`),
    /// stored compressed in memory or as a lazy external file slice.
    QuantizedBlocks {
        ggml_type: crate::GgmlType,
        storage: GgmlBlockStorage,
    },
    /// External file slice (e.g., Safetensors, GGUF, or MLIR external resource).
    ExternalFile {
        path: PathBuf,
        offset: u64,
        length: u64,
    },
    /// Unallocated symbolic placeholder (graph-only mode).
    Symbolic,
}

impl TensorBacking {
    /// Returns the number of materialized heap bytes held by this backing.
    /// Lazy backings (`SplatF32`, `ExternalFile`, `Symbolic`) consume `0` budget bytes.
    pub fn materialized_bytes(&self) -> usize {
        match self {
            Self::InMemory(bytes) => bytes.len(),
            Self::F32Data(vals) => vals.len().saturating_mul(size_of::<f32>()),
            Self::SplatF32(_) => 0,
            Self::QuantizedI8 { data, .. } => data.len(),
            Self::QuantizedBlocks { storage, .. } => match storage {
                GgmlBlockStorage::InMemory(bytes) => bytes.len(),
                GgmlBlockStorage::ExternalFile { .. } => 0,
            },
            Self::ExternalFile { .. } | Self::Symbolic => 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub ty: TensorType,
    pub backing: TensorBacking,
}

impl TensorEntry {
    pub fn from_f32(name: impl Into<String>, ty: TensorType, values: Vec<f32>) -> Self {
        Self {
            name: name.into(),
            ty,
            backing: TensorBacking::F32Data(values),
        }
    }

    pub fn from_splat_f32(name: impl Into<String>, ty: TensorType, value: f32) -> Self {
        Self {
            name: name.into(),
            ty,
            backing: TensorBacking::SplatF32(value),
        }
    }

    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match &self.backing {
            TensorBacking::F32Data(v) => Some(v.as_slice()),
            TensorBacking::SplatF32(v) if self.ty.num_elements() == Some(1) => {
                Some(std::slice::from_ref(v))
            }
            _ => None,
        }
    }

    pub fn as_f32_splat(&self) -> Option<f32> {
        match &self.backing {
            TensorBacking::SplatF32(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the actual storage byte length of this tensor according to its backing.
    pub fn storage_bytes(&self) -> usize {
        match &self.backing {
            TensorBacking::QuantizedBlocks { storage, .. } => match storage {
                GgmlBlockStorage::InMemory(bytes) => bytes.len(),
                GgmlBlockStorage::ExternalFile { length, .. } => {
                    usize::try_from(*length).unwrap_or(usize::MAX)
                }
            },
            TensorBacking::QuantizedI8 { data, .. } => data.len(),
            TensorBacking::ExternalFile { length, .. } => {
                usize::try_from(*length).unwrap_or(usize::MAX)
            }
            TensorBacking::InMemory(bytes) => bytes.len(),
            TensorBacking::F32Data(vals) => vals.len().saturating_mul(size_of::<f32>()),
            TensorBacking::SplatF32(_) | TensorBacking::Symbolic => {
                let elems = self.ty.num_elements().unwrap_or(1).max(1) as u64;
                usize::try_from(
                    elems
                        .saturating_mul(self.ty.dtype.bit_width() as u64)
                        .div_ceil(8),
                )
                .unwrap_or(usize::MAX)
            }
        }
    }

    /// Returns a human-readable storage dtype label reflecting the tensor's actual backing
    /// encoding (e.g., `"Q4_K"` for block-quantized GGML weights instead of logical `"f32"`).
    pub fn storage_dtype_label(&self) -> String {
        match &self.backing {
            TensorBacking::QuantizedBlocks { ggml_type, .. } => format!("{ggml_type:?}"),
            TensorBacking::QuantizedI8 { .. }
                if !matches!(self.ty.dtype, DType::I8 | DType::QuantUniform { .. }) =>
            {
                "i8".to_string()
            }
            TensorBacking::QuantizedI8 { .. }
            | TensorBacking::InMemory(_)
            | TensorBacking::F32Data(_)
            | TensorBacking::SplatF32(_)
            | TensorBacking::ExternalFile { .. }
            | TensorBacking::Symbolic => self.ty.dtype.to_string(),
        }
    }

    /// Decode this tensor entry into a flat `Vec<f32>` according to its backing and dtype.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>, std::io::Error> {
        use std::io;
        let mut expected_len = 1usize;
        for dim in &self.ty.shape {
            match dim {
                Dim::Static(n) if *n >= 0 => {
                    expected_len = expected_len.checked_mul(*n as usize).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("Element count overflow for tensor `{}`", self.name),
                        )
                    })?;
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Dynamic or negative shape in tensor `{}`", self.name),
                    ));
                }
            }
        }
        match &self.backing {
            TensorBacking::SplatF32(v) => {
                let max_elems = TensorType::max_tensor_elements().max(0) as usize;
                if expected_len > max_elems {
                    return Err(io::Error::new(
                        io::ErrorKind::OutOfMemory,
                        format!(
                            "Splat tensor `{}` ({expected_len} elements) exceeds limit \
                             ({max_elems})",
                            self.name
                        ),
                    ));
                }
                Ok(vec![*v; expected_len])
            }
            TensorBacking::QuantizedBlocks { ggml_type, storage } => {
                let max_elems = TensorType::max_tensor_elements().max(0) as usize;
                if expected_len > max_elems {
                    return Err(io::Error::new(
                        io::ErrorKind::OutOfMemory,
                        format!(
                            "Quantized tensor `{}` ({expected_len} elements) exceeds limit \
                             ({max_elems})",
                            self.name
                        ),
                    ));
                }
                let owned;
                let raw = match storage {
                    GgmlBlockStorage::InMemory(bytes) => bytes.as_slice(),
                    GgmlBlockStorage::ExternalFile {
                        path,
                        offset,
                        length,
                    } => {
                        owned = TensorStore::read_external_slice(path, *offset, *length).map_err(
                            |e| {
                                io::Error::new(
                                    e.kind(),
                                    format!(
                                        "Failed to read external tensor `{}` from `{}`: {e}",
                                        self.name,
                                        path.display()
                                    ),
                                )
                            },
                        )?;
                        owned.as_slice()
                    }
                };
                crate::formats::gguf::decode_ggml_blocks(raw, expected_len, *ggml_type).map_err(
                    |e| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "Failed to decode tensor `{}` ({ggml_type:?}): {e}",
                                self.name
                            ),
                        )
                    },
                )
            }
            TensorBacking::F32Data(vals) => Ok(vals.clone()),
            TensorBacking::QuantizedI8 {
                data,
                scale,
                zero_point,
            } => Ok(data
                .iter()
                .map(|&q| (i64::from(q) - *zero_point) as f32 * *scale)
                .collect()),
            TensorBacking::InMemory(bytes) => {
                TensorStore::decode_raw_bytes_to_f32(bytes, &self.ty.dtype, expected_len)
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "Failed to decode tensor `{}` ({:?}, {} bytes) to f32",
                                self.name,
                                self.ty.dtype,
                                bytes.len()
                            ),
                        )
                    })
            }
            TensorBacking::ExternalFile {
                path,
                offset,
                length,
            } => {
                let slice =
                    TensorStore::read_external_slice(path, *offset, *length).map_err(|e| {
                        io::Error::new(
                            e.kind(),
                            format!(
                                "Failed to read external tensor `{}` from `{}`: {e}",
                                self.name,
                                path.display()
                            ),
                        )
                    })?;
                TensorStore::decode_raw_bytes_to_f32(&slice, &self.ty.dtype, expected_len)
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "Failed to decode external tensor `{}` ({:?}) to f32",
                                self.name, self.ty.dtype
                            ),
                        )
                    })
            }
            TensorBacking::Symbolic => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Cannot decode symbolic tensor `{}` to f32", self.name),
            )),
        }
    }
}

/// Converts an IEEE 754 `f16` 16-bit pattern to `f32`.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            (sign << 31) | (e << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f80_0000 | (mant << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Converts an `f32` value to an IEEE 754 `f16` 16-bit pattern using round-to-nearest-even.
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let round_bit = 1u32 << (shift - 1);
        let mut sub = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        if rem > round_bit || (rem == round_bit && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }
    let round_bit = 0x1000u32;
    let rem = mant & 0x1fff;
    let mut rounded = ((new_exp as u32) << 10) | (mant >> 13);
    if rem > round_bit || (rem == round_bit && (rounded & 1) != 0) {
        rounded += 1;
    }
    sign | (rounded as u16)
}

/// Converts a `bf16` 16-bit pattern to `f32`.
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Converts an `f32` value to a `bf16` 16-bit pattern using round-to-nearest-even.
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding_bias = 0x7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Converts an OCP `f8E4M3FN` 8-bit pattern to `f32`.
///
/// `f8E4M3FN` has 1 sign bit, 4 exponent bits (bias 7), and 3 mantissa bits,
/// with no infinity encoding (`0x7F` and `0xFF` represent NaN; max finite is `±448.0`).
pub fn f8e4m3fn_bits_to_f32(bits: u8) -> f32 {
    let sign = u32::from((bits >> 7) & 1);
    let exp = u32::from((bits >> 3) & 0x0f);
    let mant = u32::from(bits & 0x07);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = 127 - 6;
            while (m & 0x08) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x07;
            (sign << 31) | (e << 23) | (m << 20)
        }
    } else if exp == 0x0f && mant == 0x07 {
        (sign << 31) | 0x7fc0_0000
    } else {
        (sign << 31) | ((exp + 127 - 7) << 23) | (mant << 20)
    };
    f32::from_bits(f32_bits)
}

/// Converts an `f32` value to an OCP `f8E4M3FN` 8-bit pattern using round-to-nearest-even.
///
/// NaN maps to `0x7F`/`0xFF` (preserving sign). Because `f8E4M3FN` has no infinity
/// representation, values exceeding `±448.0` (including infinities) saturate to `0x7E`/`0xFE`.
pub fn f32_to_f8e4m3fn_bits(val: f32) -> u8 {
    let bits = val.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | if mant != 0 { 0x7f } else { 0x7e };
    }
    let new_exp = exp - 127 + 7;
    if new_exp > 15 {
        return sign | 0x7e;
    }
    if new_exp <= 0 {
        if new_exp < -3 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (21 - new_exp) as u32;
        let round_bit = 1u32 << (shift - 1);
        let mut sub = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        if rem > round_bit || (rem == round_bit && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u8);
    }
    let round_bit = 0x0008_0000u32;
    let rem = mant & 0x000f_ffff;
    let mut rounded = ((new_exp as u32) << 3) | (mant >> 20);
    if rem > round_bit || (rem == round_bit && (rounded & 1) != 0) {
        rounded += 1;
    }
    if rounded >= 0x7f {
        return sign | 0x7e;
    }
    sign | (rounded as u8)
}

/// Converts an OCP/IEEE `f8E5M2` 8-bit pattern to `f32`.
///
/// `f8E5M2` has 1 sign bit, 5 exponent bits (bias 15), and 2 mantissa bits,
/// following IEEE 754 infinity (`0x7C`/`0xFC`) and NaN (`0x7D..=0x7F`, `0xFD..=0xFF`) rules.
pub fn f8e5m2_bits_to_f32(bits: u8) -> f32 {
    let sign = u32::from((bits >> 7) & 1);
    let exp = u32::from((bits >> 2) & 0x1f);
    let mant = u32::from(bits & 0x03);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x04) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03;
            (sign << 31) | (e << 23) | (m << 21)
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f80_0000 | (mant << 21)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 21)
    };
    f32::from_bits(f32_bits)
}

/// Converts an `f32` value to an OCP/IEEE `f8E5M2` 8-bit pattern using round-to-nearest-even.
pub fn f32_to_f8e5m2_bits(val: f32) -> u8 {
    let bits = val.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c | if mant != 0 { 0x02 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c;
    }
    if new_exp <= 0 {
        if new_exp < -2 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (22 - new_exp) as u32;
        let round_bit = 1u32 << (shift - 1);
        let mut sub = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        if rem > round_bit || (rem == round_bit && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u8);
    }
    let round_bit = 0x0010_0000u32;
    let rem = mant & 0x001f_ffff;
    let mut rounded = ((new_exp as u32) << 2) | (mant >> 21);
    if rem > round_bit || (rem == round_bit && (rounded & 1) != 0) {
        rounded += 1;
    }
    sign | (rounded as u8)
}

/// Maximum number of elements allowed when materializing an inline dense literal.
pub const MAX_INLINE_DENSE_ELEMENTS: usize = 16_777_216;

/// Element-count threshold above which weight-transforming passes promote transformed `f32`
/// constants to binary [`Attribute::TensorRef`] entries in [`TensorStore`] instead of
/// serializing them to ASCII [`Attribute::DenseElements`] literals.
pub const INLINE_WEIGHT_PROMOTION_THRESHOLD: usize = 64;

/// Default cumulative materialized byte budget across all in-memory tensors in a [`TensorStore`]
/// (256 MiB). Lazy backings (`SplatF32`, `ExternalFile`, `Symbolic`) consume 0 budget bytes.
pub const DEFAULT_MAX_TENSOR_STORE_BYTES: usize = 256 * 1024 * 1024;

/// Error returned when a [`TensorStore`] insertion would exceed its materialized byte budget.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error(
    "TensorStore memory budget exceeded while inserting `{name}`: \
     requested {requested_bytes} bytes with {current_bytes} bytes used \
     (limit: {max_bytes} bytes)"
)]
pub struct TensorStoreBudgetError {
    pub name: String,
    pub current_bytes: usize,
    pub requested_bytes: usize,
    pub max_bytes: usize,
}

/// Error returned when resolving or decoding a tensor attribute from [`TensorStore`] fails.
#[derive(Debug, Error)]
pub enum TensorResolveError {
    /// Reading a lazy external file slice failed with an OS I/O error.
    #[error(
        "Failed to read external tensor `{key}` from `{}` (offset {offset}, length {length}): \
         {source}",
        path.display()
    )]
    ExternalIo {
        key: String,
        path: PathBuf,
        offset: u64,
        length: u64,
        #[source]
        source: std::io::Error,
    },
    /// Decoding GGML block-quantized data failed (for example, unsupported IQ/TQ f32
    /// dequantization or truncated block payloads).
    #[error("Failed to decode GGML tensor `{key}` ({ggml_type:?}): {message}")]
    GgmlDecode {
        key: String,
        ggml_type: crate::GgmlType,
        message: String,
    },
    /// Raw bytes could not be decoded into the requested element type and length.
    #[error(
        "Failed to decode raw tensor `{key}` ({dtype}, {actual_bytes} bytes) \
         for {expected_len} elements: {reason}"
    )]
    RawDecodeMismatch {
        key: String,
        dtype: String,
        expected_len: usize,
        actual_bytes: usize,
        reason: String,
    },
    /// Materializing the tensor would exceed [`MAX_INLINE_DENSE_ELEMENTS`] or the store's byte
    /// budget (`max_bytes`).
    #[error(
        "Tensor `{key}` materialization ({requested_bytes} bytes, {expected_len} elements) \
         exceeds limit ({max_bytes} bytes, max {max_elements} elements)"
    )]
    BudgetExceeded {
        key: String,
        expected_len: usize,
        requested_bytes: usize,
        max_bytes: usize,
        max_elements: usize,
    },
}

/// Result of parsing an inline MLIR `dense<...>` literal without eagerly expanding splats.
#[derive(Debug, Clone, PartialEq)]
pub enum ParsedDenseF32 {
    /// A scalar or single-element splat literal (e.g., `0.0` or `[0.0]`), stored in O(1) memory.
    Splat(f32),
    /// An explicit multi-element dense literal.
    Dense(Vec<f32>),
}

/// Returns `Some(val)` if `raw_literal` is a scalar splat (`0.0`) or a single-element
/// bracketed splat (`[0.0]`, `[[0.0]]`).
pub fn parse_splat_f32_literal(raw_literal: &str) -> Option<f32> {
    let trimmed = raw_literal.trim();
    if trimmed.is_empty() {
        return None;
    }
    if !trimmed.starts_with('[') {
        return trimmed.parse::<f32>().ok();
    }
    if trimmed.contains(',') {
        return None;
    }
    let inner = trimmed.trim_matches(|c: char| c == '[' || c == ']' || c.is_whitespace());
    if inner.is_empty() {
        return None;
    }
    inner.parse::<f32>().ok()
}

/// Trims surrounding `[`, `]`, and whitespace from a comma-separated dense literal slice without
/// allocating.
#[inline]
pub(crate) fn trim_dense_element(tok: &str) -> &str {
    let bytes = tok.as_bytes();
    let mut start = 0;
    let mut end = bytes.len();
    while start < end
        && (bytes[start].is_ascii_whitespace() || matches!(bytes[start], b'[' | b']' | 0x0b))
    {
        start += 1;
    }
    while end > start
        && (bytes[end - 1].is_ascii_whitespace() || matches!(bytes[end - 1], b'[' | b']' | 0x0b))
    {
        end -= 1;
    }
    let slice = &tok[start..end];
    if start < end && (bytes[start] >= 0x80 || bytes[end - 1] >= 0x80) {
        slice.trim_matches(|c: char| c == '[' || c == ']' || c.is_whitespace())
    } else {
        slice
    }
}

/// Parse a flat or nested MLIR dense literal without eagerly expanding splats.
///
/// Returns `ParsedDenseF32::Splat(val)` for scalar literals (`0.0`) or single-element
/// bracketed literals (`[0.0]`), and `ParsedDenseF32::Dense(vals)` for explicit multi-element
/// literals. Returns `None` if `expected_len > MAX_INLINE_DENSE_ELEMENTS` or parsing fails.
pub fn parse_dense_f32_literal_lazy(
    raw_literal: &str,
    expected_len: usize,
) -> Option<ParsedDenseF32> {
    if expected_len > MAX_INLINE_DENSE_ELEMENTS {
        return None;
    }
    if let Some(val) = parse_splat_f32_literal(raw_literal) {
        return Some(ParsedDenseF32::Splat(val));
    }
    let trimmed = raw_literal.trim();
    let cap = expected_len
        .min(MAX_INLINE_DENSE_ELEMENTS)
        .min(trimmed.len() / 2 + 1);
    let mut vals = Vec::with_capacity(cap);
    for tok in trimmed.split(',') {
        let tok = trim_dense_element(tok);
        if !tok.is_empty() {
            if vals.len() >= MAX_INLINE_DENSE_ELEMENTS {
                return None;
            }
            vals.push(tok.parse::<f32>().ok()?);
        }
    }
    if vals.len() == 1 {
        return Some(ParsedDenseF32::Splat(vals[0]));
    }
    Some(ParsedDenseF32::Dense(vals))
}

/// Parse a flat or nested MLIR dense literal (e.g., `[[1.0, 2.0], [3.0, 4.0]]` or `0.5`)
/// into a vector of `f32` of length `expected_len` (expanding splats automatically).
pub fn parse_dense_f32_literal(raw_literal: &str, expected_len: usize) -> Option<Vec<f32>> {
    match parse_dense_f32_literal_lazy(raw_literal, expected_len)? {
        ParsedDenseF32::Splat(val) => Some(vec![val; expected_len.max(1)]),
        ParsedDenseF32::Dense(vals) => Some(vals),
    }
}

#[inline]
pub(crate) fn write_mlir_f32(out: &mut String, buf: &mut zmij::Buffer, v: f32) {
    if v.is_finite() {
        let s = buf.format_finite(v);
        out.push_str(s);
        if !s
            .as_bytes()
            .iter()
            .any(|&b| matches!(b, b'.' | b'e' | b'E'))
        {
            out.push_str(".0");
        }
    } else if v.is_nan() {
        out.push_str("NaN");
    } else if v.is_sign_negative() {
        out.push_str("-inf");
    } else {
        out.push_str("inf");
    }
}

#[inline]
pub(crate) fn write_mlir_f64(out: &mut String, buf: &mut zmij::Buffer, v: f64) {
    if v.is_finite() {
        let s = buf.format_finite(v);
        out.push_str(s);
        if !s
            .as_bytes()
            .iter()
            .any(|&b| matches!(b, b'.' | b'e' | b'E'))
        {
            out.push_str(".0");
        }
    } else if v.is_nan() {
        out.push_str("NaN");
    } else if v.is_sign_negative() {
        out.push_str("-inf");
    } else {
        out.push_str("inf");
    }
}

enum NdLayout {
    Scalar,
    Flat1D,
    Empty,
    Static(Vec<usize>),
}

fn compute_nd_layout(shape: &[Dim], total_len: usize) -> NdLayout {
    let rank = shape.len();
    if rank == 0 {
        return NdLayout::Scalar;
    }
    if rank == 1 {
        return NdLayout::Flat1D;
    }
    let mut static_dims = Vec::with_capacity(rank);
    for d in shape {
        let Dim::Static(n) = *d else {
            return NdLayout::Flat1D;
        };
        let Ok(dim) = usize::try_from(n) else {
            return NdLayout::Flat1D;
        };
        static_dims.push(dim);
    }
    let mut block_sizes = vec![0usize; rank];
    let mut prod: usize = 1;
    for (k, &d) in static_dims.iter().enumerate().rev() {
        let Some(next) = prod.checked_mul(d) else {
            return NdLayout::Flat1D;
        };
        prod = next;
        block_sizes[k] = prod;
    }
    if prod == 0 {
        return NdLayout::Empty;
    }
    if prod != total_len {
        return NdLayout::Flat1D;
    }
    NdLayout::Static(block_sizes)
}

#[inline]
fn write_1d_slice<T, F>(out: &mut String, values: &[T], write_elem: &mut F)
where
    F: FnMut(&mut String, &T),
{
    out.push('[');
    for (idx, val) in values.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        write_elem(out, val);
    }
    out.push(']');
}

#[inline]
fn write_nd_static_brackets(
    out: &mut String,
    total: usize,
    block_sizes: &[usize],
    mut write_at: impl FnMut(&mut String, usize),
) {
    let rank = block_sizes.len();
    for _ in 0..rank {
        out.push('[');
    }
    for i in 0..total {
        write_at(out, i);
        let next = i + 1;
        if next < total {
            let mut closed = 0usize;
            for &bs in block_sizes[1..].iter().rev() {
                if next.is_multiple_of(bs) {
                    out.push(']');
                    closed += 1;
                } else {
                    break;
                }
            }
            out.push_str(", ");
            for _ in 0..closed {
                out.push('[');
            }
        } else {
            for _ in 0..rank {
                out.push(']');
            }
        }
    }
}

/// Streams nested MLIR dense literal brackets matching `dims` in a single linear pass using
/// O(1) call stack depth.
pub(crate) fn write_nd_slice<T, F>(out: &mut String, values: &[T], dims: &[Dim], write_elem: &mut F)
where
    F: FnMut(&mut String, &T),
{
    write_nd_indexed(out, values.len(), dims, 0, &mut |out, i| {
        write_elem(out, &values[i]);
    });
}

/// Streams nested MLIR dense literal brackets by element index in a single linear pass using
/// O(1) call stack depth.
pub(crate) fn write_nd_indexed<F>(
    out: &mut String,
    total_len: usize,
    dims: &[Dim],
    offset: usize,
    write_elem: &mut F,
) where
    F: FnMut(&mut String, usize),
{
    match compute_nd_layout(dims, total_len) {
        NdLayout::Scalar => {
            if total_len > 0 {
                write_elem(out, offset);
            }
        }
        NdLayout::Flat1D => {
            out.push('[');
            for i in 0..total_len {
                if i > 0 {
                    out.push_str(", ");
                }
                write_elem(out, offset + i);
            }
            out.push(']');
        }
        NdLayout::Empty => out.push_str("[]"),
        NdLayout::Static(block_sizes) => {
            write_nd_static_brackets(out, total_len, &block_sizes, |out, i| {
                write_elem(out, offset + i);
            });
        }
    }
}

/// Format a slice of `f32` or `i8` values as an MLIR `dense<...>` literal matching `shape`.
pub fn format_dense_f32_literal(values: &[f32], shape: &[Dim]) -> String {
    let Some(&first) = values.first() else {
        return "0.0".to_string();
    };
    let mut zbuf = zmij::Buffer::new();
    // Check if all elements are identical (splat)
    if values.len() > 1 && values.iter().all(|&v| (v - first).abs() < 1e-7) {
        let mut out = String::with_capacity(16);
        write_mlir_f32(&mut out, &mut zbuf, first);
        return out;
    }
    let cap = values
        .len()
        .saturating_mul(16)
        .saturating_add(shape.len().saturating_mul(2))
        .saturating_add(16);
    let mut out = String::with_capacity(cap);
    let mut write_elem = |out: &mut String, v: &f32| write_mlir_f32(out, &mut zbuf, *v);
    if shape.len() >= 2 {
        write_nd_slice(&mut out, values, shape, &mut write_elem);
    } else {
        write_1d_slice(&mut out, values, &mut write_elem);
    }
    out
}

pub fn format_dense_i8_literal(values: &[i8], shape: &[Dim]) -> String {
    let Some(&first) = values.first() else {
        return "0".to_string();
    };
    let mut ibuf = itoa::Buffer::new();
    if values.len() > 1 && values.iter().all(|&v| v == first) {
        return ibuf.format(first).to_string();
    }
    let cap = values
        .len()
        .saturating_mul(6)
        .saturating_add(shape.len().saturating_mul(2))
        .saturating_add(16);
    let mut out = String::with_capacity(cap);
    let mut write_elem = |out: &mut String, v: &i8| out.push_str(ibuf.format(*v));
    if shape.len() >= 2 {
        write_nd_slice(&mut out, values, shape, &mut write_elem);
    } else {
        write_1d_slice(&mut out, values, &mut write_elem);
    }
    out
}

fn default_max_tensor_store_bytes() -> usize {
    DEFAULT_MAX_TENSOR_STORE_BYTES
}

fn is_default_max_tensor_store_bytes(val: &usize) -> bool {
    *val == DEFAULT_MAX_TENSOR_STORE_BYTES
}

fn default_bytes_dirty() -> bool {
    true
}

/// The Weight Plane of CastForge's Dual-Plane IR.
/// Holds weight buffers or lazy external file references alongside the SSA Compute Graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorStore {
    pub(crate) entries: Arc<IndexMap<String, TensorEntry>>,
    #[serde(
        default = "default_max_tensor_store_bytes",
        skip_serializing_if = "is_default_max_tensor_store_bytes"
    )]
    max_bytes: usize,
    #[serde(skip)]
    materialized_bytes: usize,
    #[serde(skip, default = "default_bytes_dirty")]
    bytes_dirty: bool,
}

impl Default for TensorStore {
    fn default() -> Self {
        Self::with_max_bytes(DEFAULT_MAX_TENSOR_STORE_BYTES)
    }
}

impl PartialEq for TensorStore {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries && self.max_bytes == other.max_bytes
    }
}

/// Policy controlling how [`TensorStore::write_f32_constant`] and
/// [`TensorStore::write_quantized_i8_constant`] update or promote constant weights.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConstantWriteOptions {
    /// Force storing as [`Attribute::TensorRef`] even when the element count is at or below
    /// [`INLINE_WEIGHT_PROMOTION_THRESHOLD`].
    pub force_tensor_ref: bool,
    /// Allow overwriting an existing mutable in-memory [`Attribute::TensorRef`] entry in place.
    /// `ExternalFile` and `QuantizedBlocks` entries are never overwritten in place.
    pub allow_overwrite_existing: bool,
}

impl TensorStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty [`TensorStore`] with a custom aggregate materialized byte budget.
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            entries: Arc::new(IndexMap::new()),
            max_bytes,
            materialized_bytes: 0,
            bytes_dirty: false,
        }
    }

    /// Returns the configured aggregate materialized byte budget.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Updates the aggregate materialized byte budget.
    pub fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes;
    }

    fn compute_materialized_bytes(&self) -> usize {
        self.entries
            .values()
            .map(|e| e.backing.materialized_bytes())
            .fold(0usize, usize::saturating_add)
    }

    fn refresh_materialized_bytes(&mut self) {
        if self.bytes_dirty {
            self.materialized_bytes = self.compute_materialized_bytes();
            self.bytes_dirty = false;
        }
    }

    /// Returns the total materialized heap bytes currently stored across all entries.
    pub fn materialized_bytes(&self) -> usize {
        if self.bytes_dirty {
            self.compute_materialized_bytes()
        } else {
            self.materialized_bytes
        }
    }

    /// Returns the remaining materialized byte budget before insertions fail.
    pub fn remaining_bytes(&self) -> usize {
        self.max_bytes.saturating_sub(self.materialized_bytes())
    }

    /// Inserts `entry` if doing so stays within [`Self::max_bytes`], returning a
    /// [`TensorStoreBudgetError`] without mutating the store if the budget would be exceeded.
    pub fn try_insert(&mut self, entry: TensorEntry) -> Result<(), TensorStoreBudgetError> {
        self.refresh_materialized_bytes();
        let old_bytes = self
            .entries
            .get(&entry.name)
            .map_or(0, |e| e.backing.materialized_bytes());
        let new_bytes = entry.backing.materialized_bytes();
        let projected = self
            .materialized_bytes
            .saturating_sub(old_bytes)
            .checked_add(new_bytes);
        let Some(next_total) = projected.filter(|&total| total <= self.max_bytes) else {
            return Err(TensorStoreBudgetError {
                name: entry.name,
                current_bytes: self.materialized_bytes,
                requested_bytes: new_bytes,
                max_bytes: self.max_bytes,
            });
        };
        Arc::make_mut(&mut self.entries).insert(entry.name.clone(), entry);
        self.materialized_bytes = next_total;
        Ok(())
    }

    pub fn insert(&mut self, entry: TensorEntry) {
        let new_bytes = entry.backing.materialized_bytes();
        let old = Arc::make_mut(&mut self.entries).insert(entry.name.clone(), entry);
        if !self.bytes_dirty {
            let old_bytes = old.map_or(0, |e| e.backing.materialized_bytes());
            self.materialized_bytes = self
                .materialized_bytes
                .saturating_sub(old_bytes)
                .saturating_add(new_bytes);
        }
    }

    pub fn get(&self, name: &str) -> Option<&TensorEntry> {
        self.entries.get(name)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut TensorEntry> {
        self.bytes_dirty = true;
        Arc::make_mut(&mut self.entries).get_mut(name)
    }

    pub fn remove(&mut self, name: &str) -> Option<TensorEntry> {
        let removed = Arc::make_mut(&mut self.entries).shift_remove(name);
        if !self.bytes_dirty
            && let Some(ref entry) = removed
        {
            self.materialized_bytes = self
                .materialized_bytes
                .saturating_sub(entry.backing.materialized_bytes());
        }
        removed
    }

    pub fn rename_key(&mut self, old_name: &str, new_name: String) {
        if old_name == new_name {
            return;
        }
        let entries = Arc::make_mut(&mut self.entries);
        if let Some(mut entry) = entries.shift_remove(old_name) {
            entry.name.clone_from(&new_name);
            let replaced = entries.insert(new_name, entry);
            if !self.bytes_dirty
                && let Some(old_target) = replaced
            {
                self.materialized_bytes = self
                    .materialized_bytes
                    .saturating_sub(old_target.backing.materialized_bytes());
            }
        }
    }

    /// Allocates a unique key in this `TensorStore` starting from `base`.
    pub fn unique_key(&self, base: &str) -> String {
        if self.get(base).is_none() {
            return base.to_string();
        }
        let mut idx = self.len();
        loop {
            let candidate = format!("{base}_{idx}");
            if self.get(&candidate).is_none() {
                return candidate;
            }
            idx += 1;
        }
    }

    /// Constructs a scalar splat `Attribute::DenseElements` directly from a single `f32` value
    /// without allocating or formatting a dense element vector.
    pub fn splat_f32_attr(ty: TensorType, value: f32) -> Attribute {
        Attribute::splat_f32(ty, value)
    }

    fn normalize_key_stem<'a>(key_hint: &'a str, fallback: &'a str) -> &'a str {
        let stem = key_hint.trim_start_matches('%');
        if stem.is_empty() { fallback } else { stem }
    }

    pub fn can_overwrite_in_place(&self, key: &str) -> bool {
        self.get(key).is_some_and(|e| {
            !matches!(
                e.backing,
                TensorBacking::ExternalFile { .. } | TensorBacking::QuantizedBlocks { .. }
            )
        })
    }

    /// Inserts `values` as `TensorBacking::F32Data` under a unique key derived from `base_key`
    /// and returns an `Attribute::TensorRef` referencing the new entry, enforcing the store's
    /// materialized byte budget.
    pub fn insert_f32_tensor_ref(
        &mut self,
        base_key: &str,
        ty: TensorType,
        values: Vec<f32>,
    ) -> Result<Attribute, TensorStoreBudgetError> {
        let key = self.unique_key(base_key);
        self.try_insert(TensorEntry::from_f32(key.clone(), ty.clone(), values))?;
        Ok(Attribute::TensorRef { key, ty })
    }

    /// Writes `f32` constant values using CastForge's unified dual-plane policy:
    ///
    /// - Existing [`Attribute::TensorRef`] attributes (or `options.force_tensor_ref`) stay binary
    ///   `TensorRef` entries without formatting dense ASCII text, enforcing the store byte budget
    ///   and copy-on-write safety for `ExternalFile` and `QuantizedBlocks` entries.
    /// - Inline constants exceeding [`INLINE_WEIGHT_PROMOTION_THRESHOLD`] (64 elements) are
    ///   promoted to [`Attribute::TensorRef`] when [`Self::remaining_bytes`] allows; if the byte
    ///   budget would be exceeded, they fall back to inline [`Attribute::DenseElements`] when
    ///   within [`MAX_INLINE_DENSE_ELEMENTS`] or return [`TensorStoreBudgetError`] otherwise.
    /// - Small inline constants (`<= INLINE_WEIGHT_PROMOTION_THRESHOLD`) are formatted as
    ///   [`Attribute::DenseElements`] (also updating any existing in-store entry matching
    ///   `key_hint`).
    pub fn write_f32_constant(
        &mut self,
        key_hint: &str,
        old_attr: Option<&Attribute>,
        new_ty: TensorType,
        new_vals: Vec<f32>,
        options: ConstantWriteOptions,
    ) -> Result<Attribute, TensorStoreBudgetError> {
        if let Some(Attribute::TensorRef { key, .. }) = old_attr {
            if options.allow_overwrite_existing && self.can_overwrite_in_place(key) {
                self.try_insert(TensorEntry::from_f32(key.clone(), new_ty.clone(), new_vals))?;
                return Ok(Attribute::TensorRef {
                    key: key.clone(),
                    ty: new_ty,
                });
            }
            let stem = Self::normalize_key_stem(key_hint, key);
            return self.insert_f32_tensor_ref(stem, new_ty, new_vals);
        }

        let stem = Self::normalize_key_stem(key_hint, "weight");
        if options.force_tensor_ref {
            return self.insert_f32_tensor_ref(stem, new_ty, new_vals);
        }

        if new_vals.len() > INLINE_WEIGHT_PROMOTION_THRESHOLD {
            let needed_bytes = new_vals.len().checked_mul(size_of::<f32>());
            if let Some(bytes) = needed_bytes
                && bytes <= self.remaining_bytes()
            {
                return self.insert_f32_tensor_ref(stem, new_ty, new_vals);
            }
            if new_vals.len() > MAX_INLINE_DENSE_ELEMENTS {
                return Err(TensorStoreBudgetError {
                    name: self.unique_key(stem),
                    current_bytes: self.materialized_bytes(),
                    requested_bytes: needed_bytes.unwrap_or(usize::MAX),
                    max_bytes: self.max_bytes,
                });
            }
        }

        let raw_literal = format_dense_f32_literal(&new_vals, &new_ty.shape);
        if old_attr.is_some() && options.allow_overwrite_existing {
            let existing_key = if !key_hint.is_empty() && self.entries.contains_key(key_hint) {
                Some(key_hint.to_string())
            } else if self.entries.contains_key(stem) {
                Some(stem.to_string())
            } else {
                None
            };
            if let Some(existing) = existing_key
                && self.can_overwrite_in_place(&existing)
            {
                let _ = self.try_insert(TensorEntry::from_f32(existing, new_ty.clone(), new_vals));
            }
        }
        Ok(Attribute::DenseElements {
            ty: new_ty,
            raw_literal: Arc::from(raw_literal),
        })
    }

    /// Writes `QuantizedI8` constant values using CastForge's unified dual-plane policy:
    ///
    /// - Existing [`Attribute::TensorRef`] attributes (or `options.force_tensor_ref`) stay binary
    ///   `TensorRef` entries backed by [`TensorBacking::QuantizedI8`] without formatting dense
    ///   ASCII text, enforcing the store byte budget and copy-on-write safety for `ExternalFile`
    ///   and `QuantizedBlocks` entries.
    /// - Inline constants exceeding [`INLINE_WEIGHT_PROMOTION_THRESHOLD`] (64 elements) are
    ///   promoted to [`Attribute::TensorRef`] when [`Self::remaining_bytes`] allows; if the byte
    ///   budget would be exceeded, they fall back to inline [`Attribute::DenseElements`] when
    ///   within [`MAX_INLINE_DENSE_ELEMENTS`] or return [`TensorStoreBudgetError`] otherwise.
    /// - Small inline constants (`<= INLINE_WEIGHT_PROMOTION_THRESHOLD`) are formatted as
    ///   [`Attribute::DenseElements`].
    #[expect(clippy::too_many_arguments)]
    pub fn write_quantized_i8_constant(
        &mut self,
        key_hint: &str,
        old_attr: Option<&Attribute>,
        new_ty: TensorType,
        data: Vec<i8>,
        scale: f32,
        zero_point: i64,
        options: ConstantWriteOptions,
    ) -> Result<Attribute, TensorStoreBudgetError> {
        let make_entry = |name: String, ty: TensorType, q_data: Vec<i8>| TensorEntry {
            name,
            ty,
            backing: TensorBacking::QuantizedI8 {
                data: q_data,
                scale,
                zero_point,
            },
        };

        if let Some(Attribute::TensorRef { key, .. }) = old_attr {
            if options.allow_overwrite_existing && self.can_overwrite_in_place(key) {
                self.try_insert(make_entry(key.clone(), new_ty.clone(), data))?;
                return Ok(Attribute::TensorRef {
                    key: key.clone(),
                    ty: new_ty,
                });
            }
            let stem = Self::normalize_key_stem(key_hint, key);
            let fresh_key = self.unique_key(stem);
            self.try_insert(make_entry(fresh_key.clone(), new_ty.clone(), data))?;
            return Ok(Attribute::TensorRef {
                key: fresh_key,
                ty: new_ty,
            });
        }

        let stem = Self::normalize_key_stem(key_hint, "q_weight");
        if options.force_tensor_ref {
            let fresh_key = self.unique_key(stem);
            self.try_insert(make_entry(fresh_key.clone(), new_ty.clone(), data))?;
            return Ok(Attribute::TensorRef {
                key: fresh_key,
                ty: new_ty,
            });
        }

        if data.len() > INLINE_WEIGHT_PROMOTION_THRESHOLD {
            let needed_bytes = data.len();
            if needed_bytes <= self.remaining_bytes() {
                let fresh_key = self.unique_key(stem);
                self.try_insert(make_entry(fresh_key.clone(), new_ty.clone(), data))?;
                return Ok(Attribute::TensorRef {
                    key: fresh_key,
                    ty: new_ty,
                });
            }
            if data.len() > MAX_INLINE_DENSE_ELEMENTS {
                return Err(TensorStoreBudgetError {
                    name: self.unique_key(stem),
                    current_bytes: self.materialized_bytes(),
                    requested_bytes: needed_bytes,
                    max_bytes: self.max_bytes,
                });
            }
        }

        let raw_literal = format_dense_i8_literal(&data, &new_ty.shape);
        if old_attr.is_some() && options.allow_overwrite_existing {
            let existing_key = if !key_hint.is_empty() && self.entries.contains_key(key_hint) {
                Some(key_hint.to_string())
            } else if self.entries.contains_key(stem) {
                Some(stem.to_string())
            } else {
                None
            };
            if let Some(existing) = existing_key
                && self.can_overwrite_in_place(&existing)
            {
                let _ = self.try_insert(make_entry(existing, new_ty.clone(), data));
            }
        }
        Ok(Attribute::DenseElements {
            ty: new_ty,
            raw_literal: Arc::from(raw_literal),
        })
    }

    /// Stores `new_vals` in `TensorStore` as `TensorBacking::F32Data` and returns an
    /// `Attribute::TensorRef`, avoiding ASCII serialization of `Attribute::DenseElements`.
    ///
    /// Overwrites `existing_ref_key` in place only when `allow_overwrite_existing` is `true` and
    /// the existing entry is neither `ExternalFile`-backed nor `QuantizedBlocks`-backed;
    /// otherwise allocates a fresh unique key. Enforces the store's materialized byte budget.
    pub fn promote_f32_constant(
        &mut self,
        ssa_name: Option<&str>,
        existing_ref_key: Option<&str>,
        new_ty: TensorType,
        new_vals: Vec<f32>,
        allow_overwrite_existing: bool,
    ) -> Result<Attribute, TensorStoreBudgetError> {
        if allow_overwrite_existing
            && let Some(key) = existing_ref_key
            && self.can_overwrite_in_place(key)
        {
            self.try_insert(TensorEntry::from_f32(
                key.to_string(),
                new_ty.clone(),
                new_vals,
            ))?;
            return Ok(Attribute::TensorRef {
                key: key.to_string(),
                ty: new_ty,
            });
        }
        let raw_base = ssa_name
            .map(|s| s.trim_start_matches('%'))
            .filter(|s| !s.is_empty())
            .unwrap_or("packed_weight");
        let base_key = format!("{raw_base}_packed");
        self.insert_f32_tensor_ref(&base_key, new_ty, new_vals)
    }

    /// Updates a constant's `f32` data in both its operation `Attribute` (`TensorRef` or
    /// `DenseElements`) and any corresponding `TensorStore` entry (keyed by `TensorRef` or
    /// `ssa_name`).
    pub fn update_f32_constant(
        &mut self,
        ssa_name: Option<&str>,
        old_attr: &Attribute,
        new_ty: TensorType,
        new_vals: Vec<f32>,
    ) -> Attribute {
        match old_attr {
            Attribute::TensorRef { key, .. } => {
                if let Some(entry) = Arc::make_mut(&mut self.entries).get_mut(key) {
                    let old_bytes = entry.backing.materialized_bytes();
                    entry.ty = new_ty.clone();
                    entry.backing = TensorBacking::F32Data(new_vals);
                    let new_bytes = entry.backing.materialized_bytes();
                    if !self.bytes_dirty {
                        self.materialized_bytes = self
                            .materialized_bytes
                            .saturating_sub(old_bytes)
                            .saturating_add(new_bytes);
                    }
                }
                Attribute::TensorRef {
                    key: key.clone(),
                    ty: new_ty,
                }
            }
            _ => {
                let raw_literal = format_dense_f32_literal(&new_vals, &new_ty.shape);
                if let Some(name) = ssa_name
                    && let Some(entry) = Arc::make_mut(&mut self.entries).get_mut(name)
                {
                    let old_bytes = entry.backing.materialized_bytes();
                    entry.ty = new_ty.clone();
                    entry.backing = TensorBacking::F32Data(new_vals);
                    let new_bytes = entry.backing.materialized_bytes();
                    if !self.bytes_dirty {
                        self.materialized_bytes = self
                            .materialized_bytes
                            .saturating_sub(old_bytes)
                            .saturating_add(new_bytes);
                    }
                }
                Attribute::DenseElements {
                    ty: new_ty,
                    raw_literal: Arc::from(raw_literal),
                }
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &TensorEntry)> {
        self.entries.iter()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SafeTensorEntryHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scale: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    zero_point: Option<i64>,
}

struct SafetensorsCountingWriter<'a, W: std::io::Write + ?Sized> {
    inner: &'a mut W,
    written: u64,
}

impl<W: std::io::Write + ?Sized> std::io::Write for SafetensorsCountingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written = self.written.saturating_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Default maximum payload byte size per SafeTensors shard (`5 GB`, matching HuggingFace).
pub const DEFAULT_SAFETENSORS_MAX_SHARD_SIZE: u64 = 5_000_000_000;

/// Configuration for streaming sharded SafeTensors export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SafetensorsShardOptions {
    /// Maximum tensor payload bytes per shard before starting a new shard.
    ///
    /// A single tensor larger than `max_shard_size` is placed in its own dedicated shard file.
    /// Defaults to [`DEFAULT_SAFETENSORS_MAX_SHARD_SIZE`] (`5 GB`).
    pub max_shard_size: u64,
}

impl Default for SafetensorsShardOptions {
    fn default() -> Self {
        Self {
            max_shard_size: DEFAULT_SAFETENSORS_MAX_SHARD_SIZE,
        }
    }
}

/// Summary of files written by [`TensorStore::save_safetensors_sharded`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsSaveReport {
    /// Paths of all `.safetensors` files written (1 file for single-file fallback, or `N`
    /// numbered shard files when sharded).
    pub shard_files: Vec<PathBuf>,
    /// Path of the `*.safetensors.index.json` manifest when sharded, or `None` when a single
    /// `.safetensors` file was written without sharding.
    pub index_file: Option<PathBuf>,
    /// Total serialized tensor payload bytes across all written shards (`metadata.total_size`).
    pub total_size: u64,
    /// Number of non-symbolic tensors written.
    pub tensor_count: usize,
    /// Stale sibling SafeTensors checkpoint files removed after committing the new output.
    pub removed_stale_files: Vec<PathBuf>,
    /// Stale sibling files that could not be removed after commit, paired with the error message.
    pub stale_removal_errors: Vec<(PathBuf, String)>,
}

/// Parses a shard size specification as a positive byte count.
///
/// Accepts plain integer byte counts (e.g. `1048576`) as well as case-insensitive decimal
/// (`B`, `K`/`KB`, `M`/`MB`, `G`/`GB`, `T`/`TB`) and binary (`KiB`, `MiB`, `GiB`, `TiB`) units,
/// including fractional values such as `1.5GB` or `0.5GiB`.
pub fn parse_safetensors_shard_size(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(
            "Invalid shard size: value must not be empty (examples: `5GB`, `2GiB`, `500MB`, `1024`)"
                .to_string(),
        );
    }
    if trimmed.starts_with('-') || trimmed.starts_with('+') {
        return Err(format!(
            "Invalid shard size `{raw}`: expected a positive byte count or unit \
             (examples: `5GB`, `2GiB`, `500MB`, `1024`)"
        ));
    }

    let unit_start = trimmed
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(trimmed.len());
    let num_part = trimmed[..unit_start].trim();
    let unit_part = trimmed[unit_start..].trim();

    if num_part.is_empty() {
        return Err(format!(
            "Invalid shard size `{raw}`: missing numeric value \
             (examples: `5GB`, `2GiB`, `500MB`, `1024`)"
        ));
    }

    let multiplier: u64 = match unit_part.to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "k" | "kb" => 1_000,
        "kib" => 1_024,
        "m" | "mb" => 1_000_000,
        "mib" => 1_024 * 1_024,
        "g" | "gb" => 1_000_000_000,
        "gib" => 1_024 * 1_024 * 1_024,
        "t" | "tb" => 1_000_000_000_000,
        "tib" => 1_024 * 1_024 * 1_024 * 1_024,
        other => {
            return Err(format!(
                "Invalid shard size unit `{other}` in `{raw}`: supported units are \
                 B, KB, KiB, MB, MiB, GB, GiB, TB, TiB"
            ));
        }
    };

    let bytes = if num_part.contains('.') {
        let dot_count = num_part.bytes().filter(|&b| b == b'.').count();
        if dot_count > 1 || !num_part.bytes().any(|b| b.is_ascii_digit()) {
            return Err(format!(
                "Invalid shard size `{raw}`: malformed decimal number `{num_part}`"
            ));
        }
        let val: f64 = num_part.parse().map_err(|_| {
            format!("Invalid shard size `{raw}`: malformed decimal number `{num_part}`")
        })?;
        if !val.is_finite() || val <= 0.0 {
            return Err(format!(
                "Invalid shard size `{raw}`: size must be greater than zero"
            ));
        }
        let scaled = val * (multiplier as f64);
        if !scaled.is_finite() || scaled >= (u64::MAX as f64) {
            return Err(format!(
                "Invalid shard size `{raw}`: byte count overflows u64"
            ));
        }
        scaled.floor() as u64
    } else {
        let val: u64 = num_part.parse().map_err(|_| {
            format!(
                "Invalid shard size `{raw}`: expected a positive integer or decimal \
                 (examples: `5GB`, `2GiB`, `500MB`, `1024`)"
            )
        })?;
        val.checked_mul(multiplier)
            .ok_or_else(|| format!("Invalid shard size `{raw}`: byte count overflows u64"))?
    };

    if bytes == 0 {
        return Err(format!(
            "Invalid shard size `{raw}`: size must be at least 1 byte"
        ));
    }
    Ok(bytes)
}

struct PlannedSafetensorsEntry<'a> {
    name: &'a str,
    entry: &'a TensorEntry,
    dtype_str: &'static str,
    shape: Vec<usize>,
    byte_len: usize,
    scale: Option<f32>,
    zero_point: Option<i64>,
}

struct SafetensorsTensorPlan<'a> {
    name: &'a str,
    entry: &'a TensorEntry,
    expected_bytes: usize,
}

struct SafetensorsLayoutPlan<'a> {
    header_json: Vec<u8>,
    total_bytes: usize,
    tensors: Vec<SafetensorsTensorPlan<'a>>,
}

fn build_safetensors_layout_plan<'a>(
    entries: Vec<PlannedSafetensorsEntry<'a>>,
) -> Result<SafetensorsLayoutPlan<'a>, std::io::Error> {
    use std::io;
    let mut headers: IndexMap<String, SafeTensorEntryHeader> =
        IndexMap::with_capacity(entries.len());
    let mut tensors: Vec<SafetensorsTensorPlan<'a>> = Vec::with_capacity(entries.len());
    let mut current_offset = 0usize;

    for planned in entries {
        let start = current_offset;
        let end = start.checked_add(planned.byte_len).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "SafeTensors data offset overflow at tensor `{}`",
                    planned.name
                ),
            )
        })?;
        headers.insert(
            planned.name.to_string(),
            SafeTensorEntryHeader {
                dtype: planned.dtype_str.to_string(),
                shape: planned.shape,
                data_offsets: [start, end],
                scale: planned.scale,
                zero_point: planned.zero_point,
            },
        );
        tensors.push(SafetensorsTensorPlan {
            name: planned.name,
            entry: planned.entry,
            expected_bytes: planned.byte_len,
        });
        current_offset = end;
    }

    let mut header_json =
        serde_json::to_vec(&headers).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    while !header_json.len().is_multiple_of(8) {
        header_json.push(b' ');
    }

    let total_bytes = 8usize
        .checked_add(header_json.len())
        .and_then(|v| v.checked_add(current_offset))
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "SafeTensors total byte size overflow",
            )
        })?;

    Ok(SafetensorsLayoutPlan {
        header_json,
        total_bytes,
        tensors,
    })
}

fn write_f32_slice_as_dtype<W: std::io::Write>(
    vals: &[f32],
    dtype: &DType,
    writer: &mut W,
) -> std::io::Result<()> {
    const BUF_BYTES: usize = 4096;
    let mut buf = [0u8; BUF_BYTES];
    match dtype {
        DType::F16 => {
            for chunk in vals.chunks(BUF_BYTES / 2) {
                let mut pos = 0usize;
                for &v in chunk {
                    let b = f32_to_f16_bits(v).to_le_bytes();
                    buf[pos..pos + 2].copy_from_slice(&b);
                    pos += 2;
                }
                writer.write_all(&buf[..pos])?;
            }
        }
        DType::BF16 => {
            for chunk in vals.chunks(BUF_BYTES / 2) {
                let mut pos = 0usize;
                for &v in chunk {
                    let b = f32_to_bf16_bits(v).to_le_bytes();
                    buf[pos..pos + 2].copy_from_slice(&b);
                    pos += 2;
                }
                writer.write_all(&buf[..pos])?;
            }
        }
        _ => {
            for chunk in vals.chunks(BUF_BYTES / 4) {
                let mut pos = 0usize;
                for &v in chunk {
                    let b = v.to_le_bytes();
                    buf[pos..pos + 4].copy_from_slice(&b);
                    pos += 4;
                }
                writer.write_all(&buf[..pos])?;
            }
        }
    }
    Ok(())
}

fn write_i8_slice_bytes<W: std::io::Write>(data: &[i8], writer: &mut W) -> std::io::Result<()> {
    const BUF_BYTES: usize = 4096;
    let mut buf = [0u8; BUF_BYTES];
    for chunk in data.chunks(BUF_BYTES) {
        for (dst, &src) in buf.iter_mut().zip(chunk.iter()) {
            *dst = src as u8;
        }
        writer.write_all(&buf[..chunk.len()])?;
    }
    Ok(())
}

fn write_splat_f32_bytes<W: std::io::Write>(
    val: f32,
    dtype: &DType,
    count: usize,
    writer: &mut W,
) -> std::io::Result<()> {
    const BUF_BYTES: usize = 4096;
    let mut buf = [0u8; BUF_BYTES];
    match dtype {
        DType::F16 | DType::BF16 => {
            let pattern = if matches!(dtype, DType::F16) {
                f32_to_f16_bits(val).to_le_bytes()
            } else {
                f32_to_bf16_bits(val).to_le_bytes()
            };
            let chunk_elems = BUF_BYTES / 2;
            let fill_elems = count.min(chunk_elems);
            for i in 0..fill_elems {
                buf[i * 2..i * 2 + 2].copy_from_slice(&pattern);
            }
            let mut remaining = count;
            while remaining > 0 {
                let n = remaining.min(chunk_elems);
                writer.write_all(&buf[..n * 2])?;
                remaining -= n;
            }
        }
        _ => {
            let pattern = val.to_le_bytes();
            let chunk_elems = BUF_BYTES / 4;
            let fill_elems = count.min(chunk_elems);
            for i in 0..fill_elems {
                buf[i * 4..i * 4 + 4].copy_from_slice(&pattern);
            }
            let mut remaining = count;
            while remaining > 0 {
                let n = remaining.min(chunk_elems);
                writer.write_all(&buf[..n * 4])?;
                remaining -= n;
            }
        }
    }
    Ok(())
}

impl TensorStore {
    /// Returns `Some(val)` if `attr` resolves to a scalar/lazy splat `f32` without materializing
    /// a dense vector.
    pub fn resolve_f32_splat(&self, attr: &Attribute) -> Option<f32> {
        match attr {
            Attribute::DenseElements { raw_literal, .. } => parse_splat_f32_literal(raw_literal),
            Attribute::TensorRef { key, .. } => self.get(key).and_then(TensorEntry::as_f32_splat),
            Attribute::Float(f) => Some(*f as f32),
            Attribute::Int(i) => Some(*i as f32),
            _ => None,
        }
    }

    /// Resolve `f32` values from an inline `DenseElements` literal or `TensorRef`.
    ///
    /// Keeps `Attribute::DenseElements` authoritative (never overridden by `TensorStore` keys
    /// matching `ssa_name`) and borrows `TensorBacking::F32Data` slices only for
    /// `Attribute::TensorRef` entries whose length equals `expected_len`.
    pub fn resolve_f32_constant_cow<'a>(
        &'a self,
        _ssa_name: Option<&str>,
        attr: &Attribute,
        expected_len: usize,
    ) -> Option<Cow<'a, [f32]>> {
        match attr {
            Attribute::DenseElements { raw_literal, .. } => {
                let byte_len = expected_len.saturating_mul(size_of::<f32>());
                if byte_len > self.max_bytes {
                    return None;
                }
                parse_dense_f32_literal(raw_literal, expected_len).map(Cow::Owned)
            }
            Attribute::TensorRef { key, .. } => {
                let entry = self.get(key)?;
                if let TensorBacking::F32Data(vals) = &entry.backing
                    && vals.len() == expected_len
                {
                    return Some(Cow::Borrowed(vals.as_slice()));
                }
                self.resolve_f32_attr(attr, expected_len).map(Cow::Owned)
            }
            _ => None,
        }
    }

    /// Resolve owned `f32` values from a constant's `Attribute`.
    pub fn resolve_f32_constant(
        &self,
        ssa_name: Option<&str>,
        attr: &Attribute,
        expected_len: usize,
    ) -> Option<Vec<f32>> {
        self.resolve_f32_constant_cow(ssa_name, attr, expected_len)
            .map(Cow::into_owned)
    }
    /// Resolve `f32` values from either an inline `DenseElements` literal or a `TensorRef`
    /// (`dense_resource<key>`) stored inside this `TensorStore`, borrowing
    /// [`TensorBacking::F32Data`] slices without cloning and returning a typed error if external
    /// file I/O, GGML dequantization, raw byte decoding, or budget checks fail.
    ///
    /// Returns `Ok(None)` when the attribute is not a resolvable tensor literal, the `TensorRef`
    /// key is absent from this store, or its backing is [`TensorBacking::Symbolic`].
    pub fn try_resolve_f32_attr_cow<'a>(
        &'a self,
        attr: &Attribute,
        expected_len: usize,
    ) -> Result<Option<Cow<'a, [f32]>>, TensorResolveError> {
        match attr {
            Attribute::DenseElements { raw_literal, .. } => {
                let byte_len = expected_len.saturating_mul(size_of::<f32>());
                if byte_len > self.max_bytes {
                    return Err(TensorResolveError::BudgetExceeded {
                        key: "<inline>".to_string(),
                        expected_len,
                        requested_bytes: byte_len,
                        max_bytes: self.max_bytes,
                        max_elements: MAX_INLINE_DENSE_ELEMENTS,
                    });
                }
                Ok(parse_dense_f32_literal(raw_literal, expected_len).map(Cow::Owned))
            }
            Attribute::TensorRef { key, .. } => {
                let Some(entry) = self.get(key) else {
                    return Ok(None);
                };
                Self::try_resolve_entry_f32_cow(key, entry, expected_len, self.max_bytes)
            }
            _ => Ok(None),
        }
    }

    pub(crate) fn try_resolve_entry_f32_cow<'a>(
        key: &str,
        entry: &'a TensorEntry,
        expected_len: usize,
        max_bytes: usize,
    ) -> Result<Option<Cow<'a, [f32]>>, TensorResolveError> {
        match &entry.backing {
            TensorBacking::F32Data(vals) => Ok(Some(Cow::Borrowed(vals.as_slice()))),
            TensorBacking::SplatF32(val) => {
                let byte_len = expected_len.saturating_mul(size_of::<f32>());
                if expected_len > MAX_INLINE_DENSE_ELEMENTS || byte_len > max_bytes {
                    return Err(TensorResolveError::BudgetExceeded {
                        key: key.to_string(),
                        expected_len,
                        requested_bytes: byte_len,
                        max_bytes,
                        max_elements: MAX_INLINE_DENSE_ELEMENTS,
                    });
                }
                Ok(Some(Cow::Owned(vec![*val; expected_len.max(1)])))
            }
            TensorBacking::QuantizedI8 {
                data,
                scale,
                zero_point,
            } => Ok(Some(Cow::Owned(
                data.iter()
                    .map(|&q| (i64::from(q) - *zero_point) as f32 * *scale)
                    .collect(),
            ))),
            TensorBacking::QuantizedBlocks { ggml_type, storage } => match storage {
                GgmlBlockStorage::InMemory(bytes) => {
                    crate::formats::gguf::decode_ggml_blocks(bytes, expected_len, *ggml_type)
                        .map(|vals| Some(Cow::Owned(vals)))
                        .map_err(|e| TensorResolveError::GgmlDecode {
                            key: key.to_string(),
                            ggml_type: *ggml_type,
                            message: e.to_string(),
                        })
                }
                GgmlBlockStorage::ExternalFile {
                    path,
                    offset,
                    length,
                } => {
                    let slice =
                        Self::read_external_slice(path, *offset, *length).map_err(|source| {
                            TensorResolveError::ExternalIo {
                                key: key.to_string(),
                                path: path.clone(),
                                offset: *offset,
                                length: *length,
                                source,
                            }
                        })?;
                    crate::formats::gguf::decode_ggml_blocks(&slice, expected_len, *ggml_type)
                        .map(|vals| Some(Cow::Owned(vals)))
                        .map_err(|e| TensorResolveError::GgmlDecode {
                            key: key.to_string(),
                            ggml_type: *ggml_type,
                            message: e.to_string(),
                        })
                }
            },
            TensorBacking::InMemory(bytes) => {
                Self::decode_raw_bytes_to_f32(bytes, &entry.ty.dtype, expected_len)
                    .map(|vals| Some(Cow::Owned(vals)))
                    .ok_or_else(|| TensorResolveError::RawDecodeMismatch {
                        key: key.to_string(),
                        dtype: entry.ty.dtype.to_string(),
                        expected_len,
                        actual_bytes: bytes.len(),
                        reason: "byte length or dtype is incompatible with f32 decoding"
                            .to_string(),
                    })
            }
            TensorBacking::ExternalFile {
                path,
                offset,
                length,
            } => {
                let slice =
                    Self::read_external_slice(path, *offset, *length).map_err(|source| {
                        TensorResolveError::ExternalIo {
                            key: key.to_string(),
                            path: path.clone(),
                            offset: *offset,
                            length: *length,
                            source,
                        }
                    })?;
                Self::decode_raw_bytes_to_f32(&slice, &entry.ty.dtype, expected_len)
                    .map(|vals| Some(Cow::Owned(vals)))
                    .ok_or_else(|| TensorResolveError::RawDecodeMismatch {
                        key: key.to_string(),
                        dtype: entry.ty.dtype.to_string(),
                        expected_len,
                        actual_bytes: slice.len(),
                        reason: "byte length or dtype is incompatible with f32 decoding"
                            .to_string(),
                    })
            }
            TensorBacking::Symbolic => Ok(None),
        }
    }

    /// Resolve `f32` values from either an inline `DenseElements` literal or a `TensorRef`
    /// (`dense_resource<key>`) stored inside this `TensorStore`, returning a typed error if
    /// external file I/O, GGML dequantization, raw byte decoding, or budget checks fail.
    ///
    /// Returns `Ok(None)` when the attribute is not a resolvable tensor literal, the `TensorRef`
    /// key is absent from this store, or its backing is [`TensorBacking::Symbolic`].
    pub fn try_resolve_f32_attr(
        &self,
        attr: &Attribute,
        expected_len: usize,
    ) -> Result<Option<Vec<f32>>, TensorResolveError> {
        self.try_resolve_f32_attr_cow(attr, expected_len)
            .map(|opt| opt.map(Cow::into_owned))
    }

    /// Resolve `f32` values from either an inline `DenseElements` literal or a `TensorRef`
    /// (`dense_resource<key>`) stored inside this `TensorStore`.
    ///
    /// Thin wrapper around [`Self::try_resolve_f32_attr`] for opportunistic pass callers that
    /// treat resolution errors as absent data.
    pub fn resolve_f32_attr(&self, attr: &Attribute, expected_len: usize) -> Option<Vec<f32>> {
        self.try_resolve_f32_attr(attr, expected_len).ok().flatten()
    }
}

const EXTERNAL_SLICE_CHUNK_BYTES: usize = 64 * 1024;
const DEFAULT_EXTERNAL_HANDLE_CACHE_CAPACITY: usize = 32;

/// Export-scoped cache of open external shard [`std::fs::File`] handles and a single reusable
/// 64 KiB streaming buffer.
///
/// Handles are bounded to `max_handles` with LRU eviction and are dropped automatically when the
/// reader goes out of scope at the end of an export session.
pub(crate) struct ExternalSliceReader {
    handles: IndexMap<PathBuf, std::fs::File>,
    max_handles: usize,
    buf: Vec<u8>,
    open_count: usize,
}

impl ExternalSliceReader {
    pub(crate) fn new() -> Self {
        Self::with_max_handles(DEFAULT_EXTERNAL_HANDLE_CACHE_CAPACITY)
    }

    pub(crate) fn with_max_handles(max_handles: usize) -> Self {
        let max_handles = max_handles.max(1);
        Self {
            handles: IndexMap::with_capacity(max_handles),
            max_handles,
            buf: Vec::new(),
            open_count: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn open_count(&self) -> usize {
        self.open_count
    }

    #[cfg(test)]
    pub(crate) fn cached_handles(&self) -> usize {
        self.handles.len()
    }

    #[cfg(test)]
    pub(crate) fn buffer_ptr(&self) -> Option<*const u8> {
        (!self.buf.is_empty()).then_some(self.buf.as_ptr())
    }

    fn open_or_get_handle<'a>(
        handles: &'a mut IndexMap<PathBuf, std::fs::File>,
        max_handles: usize,
        open_count: &mut usize,
        path: &std::path::Path,
    ) -> std::io::Result<&'a mut std::fs::File> {
        if let Some(idx) = handles.get_index_of(path) {
            let last = handles.len() - 1;
            if idx != last {
                handles.move_index(idx, last);
            }
            return handles
                .get_index_mut(last)
                .map(|(_, file)| file)
                .ok_or_else(|| {
                    std::io::Error::other("internal error: cached external file handle missing")
                });
        }

        let file = std::fs::File::open(path)?;
        *open_count += 1;
        if handles.len() >= max_handles {
            handles.shift_remove_index(0);
        }
        let (idx, _) = handles.insert_full(path.to_path_buf(), file);
        handles
            .get_index_mut(idx)
            .map(|(_, file)| file)
            .ok_or_else(|| {
                std::io::Error::other("internal error: inserted external file handle missing")
            })
    }

    pub(crate) fn read_slice(
        &mut self,
        path: &std::path::Path,
        offset: u64,
        length: u64,
    ) -> std::io::Result<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};
        let len = usize::try_from(length).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("external slice length {length} overflows usize"),
            )
        })?;
        let file = Self::open_or_get_handle(
            &mut self.handles,
            self.max_handles,
            &mut self.open_count,
            path,
        )?;
        file.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0u8; len];
        file.read_exact(&mut buf)?;
        Ok(buf)
    }

    pub(crate) fn stream_slice<W: std::io::Write>(
        &mut self,
        path: &std::path::Path,
        offset: u64,
        length: u64,
        writer: &mut W,
    ) -> std::io::Result<u64> {
        use std::io::{Read, Seek, SeekFrom};
        let file = Self::open_or_get_handle(
            &mut self.handles,
            self.max_handles,
            &mut self.open_count,
            path,
        )?;
        file.seek(SeekFrom::Start(offset))?;
        if length > 0 && self.buf.len() < EXTERNAL_SLICE_CHUNK_BYTES {
            self.buf.resize(EXTERNAL_SLICE_CHUNK_BYTES, 0);
        }
        let mut remaining = length;
        let mut written = 0u64;
        while remaining > 0 {
            let to_read = remaining.min(EXTERNAL_SLICE_CHUNK_BYTES as u64) as usize;
            file.read_exact(&mut self.buf[..to_read])?;
            writer.write_all(&self.buf[..to_read])?;
            remaining -= to_read as u64;
            written += to_read as u64;
        }
        Ok(written)
    }
}

impl TensorStore {
    pub(crate) fn read_external_slice(
        path: &std::path::Path,
        offset: u64,
        length: u64,
    ) -> std::io::Result<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = std::fs::File::open(path)?;
        file.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0u8; length as usize];
        file.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Streams `[offset .. offset + length)` from an external weight file into `writer` in
    /// fixed-size chunks without allocating a full-tensor buffer.
    ///
    /// Retained for isolated one-off callers outside export loops; export loops should reuse an
    /// [`ExternalSliceReader`] to avoid reopening files and reallocating the 64 KiB buffer.
    #[cfg_attr(not(test), expect(dead_code))]
    pub(crate) fn stream_external_slice<W: std::io::Write>(
        path: &std::path::Path,
        offset: u64,
        length: u64,
        writer: &mut W,
    ) -> std::io::Result<u64> {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = std::fs::File::open(path)?;
        file.seek(SeekFrom::Start(offset))?;
        let mut buf = vec![0u8; EXTERNAL_SLICE_CHUNK_BYTES];
        let mut remaining = length;
        let mut written = 0u64;
        while remaining > 0 {
            let to_read = remaining.min(EXTERNAL_SLICE_CHUNK_BYTES as u64) as usize;
            file.read_exact(&mut buf[..to_read])?;
            writer.write_all(&buf[..to_read])?;
            remaining -= to_read as u64;
            written += to_read as u64;
        }
        Ok(written)
    }

    pub(crate) fn decode_raw_bytes_to_f32(
        bytes: &[u8],
        dtype: &DType,
        expected_len: usize,
    ) -> Option<Vec<f32>> {
        match dtype {
            DType::F32 if bytes.len() == expected_len * 4 => Some(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            ),
            DType::F64 if bytes.len() == expected_len * 8 => Some(
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| f64::from_le_bytes(*c) as f32)
                    .collect(),
            ),
            DType::F16 if bytes.len() == expected_len * 2 => Some(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16_bits_to_f32(u16::from_le_bytes(*c)))
                    .collect(),
            ),
            DType::BF16 if bytes.len() == expected_len * 2 => Some(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
                    .collect(),
            ),
            DType::I32 if bytes.len() == expected_len * 4 => Some(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(*c) as f32)
                    .collect(),
            ),
            DType::U32 if bytes.len() == expected_len * 4 => Some(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c) as f32)
                    .collect(),
            ),
            DType::I64 if bytes.len() == expected_len * 8 => Some(
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| i64::from_le_bytes(*c) as f32)
                    .collect(),
            ),
            DType::U64 if bytes.len() == expected_len * 8 => Some(
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| u64::from_le_bytes(*c) as f32)
                    .collect(),
            ),
            DType::I16 if bytes.len() == expected_len * 2 => Some(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f32::from(i16::from_le_bytes(*c)))
                    .collect(),
            ),
            DType::U16 if bytes.len() == expected_len * 2 => Some(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f32::from(u16::from_le_bytes(*c)))
                    .collect(),
            ),
            DType::I8 | DType::I4 if bytes.len() == expected_len => {
                Some(bytes.iter().map(|&b| f32::from(b as i8)).collect())
            }
            DType::U8 | DType::U4 | DType::I1 if bytes.len() == expected_len => {
                Some(bytes.iter().map(|&b| f32::from(b)).collect())
            }
            DType::QuantUniform {
                storage_type,
                scale,
                zero_point,
                ..
            } => {
                let sc = scale.parse::<f32>().ok()?;
                let zp = *zero_point as f32;
                let raw = Self::decode_raw_bytes_to_f32(bytes, storage_type, expected_len)?;
                Some(raw.into_iter().map(|v| (v - zp) * sc).collect())
            }
            _ => None,
        }
    }

    /// Resolve quantized `i8` values from a `TensorRef` or `DenseElements`, returning a typed
    /// error if external file I/O, raw byte length/type matching, or budget checks fail.
    ///
    /// Returns `Ok(None)` when the attribute is not a resolvable tensor literal, the `TensorRef`
    /// key is absent from this store, or its backing is [`TensorBacking::Symbolic`].
    pub fn try_resolve_i8_attr(
        &self,
        attr: &Attribute,
        expected_len: usize,
    ) -> Result<Option<Vec<i8>>, TensorResolveError> {
        match attr {
            Attribute::TensorRef { key, .. } => {
                let Some(entry) = self.get(key) else {
                    return Ok(None);
                };
                match &entry.backing {
                    TensorBacking::QuantizedI8 { data, .. } => Ok(Some(data.clone())),
                    TensorBacking::SplatF32(val) => {
                        if expected_len > MAX_INLINE_DENSE_ELEMENTS || expected_len > self.max_bytes
                        {
                            return Err(TensorResolveError::BudgetExceeded {
                                key: key.clone(),
                                expected_len,
                                requested_bytes: expected_len,
                                max_bytes: self.max_bytes,
                                max_elements: MAX_INLINE_DENSE_ELEMENTS,
                            });
                        }
                        Ok(Some(vec![*val as i8; expected_len.max(1)]))
                    }
                    TensorBacking::InMemory(bytes) => {
                        if bytes.len() == expected_len {
                            Ok(Some(bytes.iter().map(|&b| b as i8).collect()))
                        } else {
                            Err(TensorResolveError::RawDecodeMismatch {
                                key: key.clone(),
                                dtype: entry.ty.dtype.to_string(),
                                expected_len,
                                actual_bytes: bytes.len(),
                                reason: format!(
                                    "expected {expected_len} i8 bytes, found {}",
                                    bytes.len()
                                ),
                            })
                        }
                    }
                    TensorBacking::ExternalFile {
                        path,
                        offset,
                        length,
                    } => {
                        if usize::try_from(*length).ok() != Some(expected_len) {
                            return Err(TensorResolveError::RawDecodeMismatch {
                                key: key.clone(),
                                dtype: entry.ty.dtype.to_string(),
                                expected_len,
                                actual_bytes: usize::try_from(*length).unwrap_or(usize::MAX),
                                reason: format!(
                                    "expected {expected_len} i8 bytes, external slice length is \
                                     {length}"
                                ),
                            });
                        }
                        let bytes = Self::read_external_slice(path, *offset, *length).map_err(
                            |source| TensorResolveError::ExternalIo {
                                key: key.clone(),
                                path: path.clone(),
                                offset: *offset,
                                length: *length,
                                source,
                            },
                        )?;
                        Ok(Some(bytes.into_iter().map(|b| b as i8).collect()))
                    }
                    TensorBacking::QuantizedBlocks { ggml_type, .. } => {
                        Err(TensorResolveError::GgmlDecode {
                            key: key.clone(),
                            ggml_type: *ggml_type,
                            message: format!(
                                "i8 resolution is not supported for GGML block type {ggml_type:?}"
                            ),
                        })
                    }
                    TensorBacking::F32Data(vals) => Err(TensorResolveError::RawDecodeMismatch {
                        key: key.clone(),
                        dtype: entry.ty.dtype.to_string(),
                        expected_len,
                        actual_bytes: vals.len().saturating_mul(size_of::<f32>()),
                        reason: "cannot resolve F32Data tensor backing as i8".to_string(),
                    }),
                    TensorBacking::Symbolic => Ok(None),
                }
            }
            Attribute::DenseElements { raw_literal, .. } => {
                if expected_len > self.max_bytes {
                    return Err(TensorResolveError::BudgetExceeded {
                        key: "<inline>".to_string(),
                        expected_len,
                        requested_bytes: expected_len,
                        max_bytes: self.max_bytes,
                        max_elements: MAX_INLINE_DENSE_ELEMENTS,
                    });
                }
                Ok(parse_dense_f32_literal(raw_literal, expected_len)
                    .map(|v| v.into_iter().map(|x| x as i8).collect()))
            }
            _ => Ok(None),
        }
    }

    /// Resolve quantized `i8` values from a `TensorRef` or `DenseElements`.
    ///
    /// Thin wrapper around [`Self::try_resolve_i8_attr`] for opportunistic pass callers that
    /// treat resolution errors as absent data.
    pub fn resolve_i8_attr(&self, attr: &Attribute, expected_len: usize) -> Option<Vec<i8>> {
        self.try_resolve_i8_attr(attr, expected_len).ok().flatten()
    }

    fn plan_safetensors_entry<'a>(
        name: &'a str,
        entry: &'a TensorEntry,
        accumulated_bytes: usize,
        max_bytes: usize,
    ) -> Result<Option<PlannedSafetensorsEntry<'a>>, std::io::Error> {
        use std::io;
        let shape: Vec<usize> = entry
            .ty
            .shape
            .iter()
            .map(|d| match d {
                Dim::Static(n) if *n >= 0 => *n as usize,
                _ => 1,
            })
            .collect();

        let (dtype_str, byte_len, scale, zero_point) = match &entry.backing {
            TensorBacking::F32Data(vals) => {
                let (dtype_str, elem_bytes) = match entry.ty.dtype {
                    DType::F16 => ("F16", 2usize),
                    DType::BF16 => ("BF16", 2usize),
                    _ => ("F32", 4usize),
                };
                let byte_len = vals.len().checked_mul(elem_bytes).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("Tensor `{name}` byte size overflow"),
                    )
                })?;
                (dtype_str, byte_len, None, None)
            }
            TensorBacking::QuantizedI8 {
                data,
                scale,
                zero_point,
            } => ("I8", data.len(), Some(*scale), Some(*zero_point)),
            TensorBacking::InMemory(raw) => {
                let dtype_str = dtype_to_safetensors_str(&entry.ty.dtype);
                let (scale, zero_point) = match &entry.ty.dtype {
                    DType::QuantUniform {
                        scale, zero_point, ..
                    } => (scale.parse::<f32>().ok(), Some(*zero_point)),
                    _ => (None, None),
                };
                (dtype_str, raw.len(), scale, zero_point)
            }
            TensorBacking::ExternalFile { length, .. } => {
                let byte_len = usize::try_from(*length).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("External tensor `{name}` byte length {length} overflows usize"),
                    )
                })?;
                let dtype_str = dtype_to_safetensors_str(&entry.ty.dtype);
                let (scale, zero_point) = match &entry.ty.dtype {
                    DType::QuantUniform {
                        scale, zero_point, ..
                    } => (scale.parse::<f32>().ok(), Some(*zero_point)),
                    _ => (None, None),
                };
                (dtype_str, byte_len, scale, zero_point)
            }
            TensorBacking::SplatF32(_) => {
                let count = shape
                    .iter()
                    .copied()
                    .try_fold(1usize, usize::checked_mul)
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("Splat tensor `{name}` shape overflows element count"),
                        )
                    })?;
                let (dtype_str, elem_bytes) = match entry.ty.dtype {
                    DType::F16 => ("F16", 2usize),
                    DType::BF16 => ("BF16", 2usize),
                    _ => ("F32", 4usize),
                };
                let needed_bytes = count.checked_mul(elem_bytes).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("Splat tensor `{name}` byte size overflow"),
                    )
                })?;
                if count > MAX_INLINE_DENSE_ELEMENTS
                    || accumulated_bytes.saturating_add(needed_bytes) > max_bytes
                {
                    return Err(io::Error::new(
                        io::ErrorKind::OutOfMemory,
                        format!(
                            "Splat tensor `{name}` ({needed_bytes} bytes) exceeds \
                             TensorStore serialization budget ({max_bytes} bytes)"
                        ),
                    ));
                }
                (dtype_str, needed_bytes, None, None)
            }
            TensorBacking::QuantizedBlocks { .. } => {
                let num_elems = entry
                    .ty
                    .num_elements()
                    .map(|n| n as usize)
                    .unwrap_or(1)
                    .max(1);
                let byte_len = num_elems.checked_mul(4).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("Quantized tensor `{name}` decoded byte size overflow"),
                    )
                })?;
                ("F32", byte_len, None, None)
            }
            TensorBacking::Symbolic => return Ok(None),
        };

        Ok(Some(PlannedSafetensorsEntry {
            name,
            entry,
            dtype_str,
            shape,
            byte_len,
            scale,
            zero_point,
        }))
    }

    fn plan_safetensors_layout_from_iter<'a>(
        entries: impl Iterator<Item = (&'a String, &'a TensorEntry)>,
        len_hint: usize,
        max_bytes: usize,
    ) -> Result<SafetensorsLayoutPlan<'a>, std::io::Error> {
        let mut planned = Vec::with_capacity(len_hint);
        let mut accumulated = 0usize;
        for (name, entry) in entries {
            if let Some(item) = Self::plan_safetensors_entry(name, entry, accumulated, max_bytes)? {
                accumulated = accumulated.saturating_add(item.byte_len);
                planned.push(item);
            }
        }
        build_safetensors_layout_plan(planned)
    }

    fn plan_safetensors_shards_from_iter<'a>(
        entries: impl Iterator<Item = (&'a String, &'a TensorEntry)>,
        max_bytes: usize,
        max_shard_size: u64,
    ) -> Result<(Vec<SafetensorsLayoutPlan<'a>>, u64, usize), std::io::Error> {
        use std::io;
        if max_shard_size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "SafeTensors max_shard_size must be at least 1 byte",
            ));
        }

        let mut shard_groups: Vec<Vec<PlannedSafetensorsEntry<'_>>> = Vec::new();
        let mut current_group: Vec<PlannedSafetensorsEntry<'_>> = Vec::new();
        let mut current_shard_bytes = 0u64;
        let mut total_size = 0u64;
        let mut accumulated = 0usize;
        let mut tensor_count = 0usize;

        for (name, entry) in entries {
            let Some(item) = Self::plan_safetensors_entry(name, entry, accumulated, max_bytes)?
            else {
                continue;
            };
            let item_bytes = item.byte_len as u64;
            accumulated = accumulated.saturating_add(item.byte_len);
            total_size = total_size.checked_add(item_bytes).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "SafeTensors total tensor payload size overflows u64",
                )
            })?;
            tensor_count += 1;

            if item_bytes > max_shard_size {
                if !current_group.is_empty() {
                    shard_groups.push(std::mem::take(&mut current_group));
                    current_shard_bytes = 0;
                }
                shard_groups.push(vec![item]);
            } else {
                if !current_group.is_empty()
                    && current_shard_bytes.saturating_add(item_bytes) > max_shard_size
                {
                    shard_groups.push(std::mem::take(&mut current_group));
                    current_shard_bytes = 0;
                }
                current_shard_bytes = current_shard_bytes.saturating_add(item_bytes);
                current_group.push(item);
            }
        }
        if !current_group.is_empty() {
            shard_groups.push(current_group);
        }

        let mut plans = Vec::with_capacity(shard_groups.len());
        for group in shard_groups {
            plans.push(build_safetensors_layout_plan(group)?);
        }
        Ok((plans, total_size, tensor_count))
    }

    fn write_safetensors_plan<W: std::io::Write>(
        plan: &SafetensorsLayoutPlan<'_>,
        writer: &mut W,
    ) -> Result<(), std::io::Error> {
        let mut ext_reader = ExternalSliceReader::new();
        Self::write_safetensors_plan_with_reader(plan, writer, &mut ext_reader)
    }

    fn write_safetensors_plan_with_reader<W: std::io::Write>(
        plan: &SafetensorsLayoutPlan<'_>,
        writer: &mut W,
        ext_reader: &mut ExternalSliceReader,
    ) -> Result<(), std::io::Error> {
        use std::io::{self, Write};
        let header_len = plan.header_json.len() as u64;
        writer.write_all(&header_len.to_le_bytes())?;
        writer.write_all(&plan.header_json)?;

        for item in &plan.tensors {
            let mut cw = SafetensorsCountingWriter {
                inner: writer,
                written: 0,
            };
            match &item.entry.backing {
                TensorBacking::F32Data(vals) => {
                    write_f32_slice_as_dtype(vals, &item.entry.ty.dtype, &mut cw)?;
                }
                TensorBacking::QuantizedI8 { data, .. } => {
                    write_i8_slice_bytes(data, &mut cw)?;
                }
                TensorBacking::InMemory(raw) => {
                    cw.write_all(raw)?;
                }
                TensorBacking::ExternalFile {
                    path,
                    offset,
                    length,
                } => {
                    ext_reader.stream_slice(path, *offset, *length, &mut cw)?;
                }
                TensorBacking::SplatF32(val) => {
                    let elem_bytes = match item.entry.ty.dtype {
                        DType::F16 | DType::BF16 => 2usize,
                        _ => 4usize,
                    };
                    let count = item.expected_bytes / elem_bytes;
                    write_splat_f32_bytes(*val, &item.entry.ty.dtype, count, &mut cw)?;
                }
                TensorBacking::QuantizedBlocks { ggml_type, storage } => {
                    let num_elems = item
                        .entry
                        .ty
                        .num_elements()
                        .map(|n| n as usize)
                        .unwrap_or(1)
                        .max(1);
                    let raw_owned;
                    let raw: &[u8] = match storage {
                        GgmlBlockStorage::InMemory(bytes) => bytes.as_slice(),
                        GgmlBlockStorage::ExternalFile {
                            path,
                            offset,
                            length,
                        } => {
                            raw_owned = ext_reader.read_slice(path, *offset, *length)?;
                            raw_owned.as_slice()
                        }
                    };
                    let vals = crate::formats::gguf::decode_ggml_blocks(raw, num_elems, *ggml_type)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    write_f32_slice_as_dtype(&vals, &DType::F32, &mut cw)?;
                }
                TensorBacking::Symbolic => {}
            }
            if cw.written != item.expected_bytes as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "SafeTensors tensor `{}` wrote {} bytes, expected {} bytes",
                        item.name, cw.written, item.expected_bytes
                    ),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn write_safetensors_from_iter<'a, W: std::io::Write>(
        entries: impl Iterator<Item = (&'a String, &'a TensorEntry)>,
        len_hint: usize,
        max_bytes: usize,
        writer: &mut W,
    ) -> Result<(), std::io::Error> {
        let plan = Self::plan_safetensors_layout_from_iter(entries, len_hint, max_bytes)?;
        Self::write_safetensors_plan(&plan, writer)
    }

    pub(crate) fn to_safetensors_bytes_from_iter<'a>(
        entries: impl Iterator<Item = (&'a String, &'a TensorEntry)>,
        len_hint: usize,
        max_bytes: usize,
    ) -> Result<Vec<u8>, std::io::Error> {
        let plan = Self::plan_safetensors_layout_from_iter(entries, len_hint, max_bytes)?;
        let mut out = Vec::with_capacity(plan.total_bytes);
        Self::write_safetensors_plan(&plan, &mut out)?;
        Ok(out)
    }

    /// Stream all non-symbolic tensors in `TensorStore` directly into `writer` in binary
    /// `.safetensors` format using a two-pass layout-then-stream pipeline.
    pub fn write_safetensors<W: std::io::Write>(
        &self,
        writer: &mut W,
    ) -> Result<(), std::io::Error> {
        Self::write_safetensors_from_iter(self.iter(), self.entries.len(), self.max_bytes, writer)
    }

    /// Serialize all non-symbolic tensors in `TensorStore` into the binary `.safetensors` format
    /// using a single pre-sized output allocation.
    pub fn to_safetensors_bytes(&self) -> Result<Vec<u8>, std::io::Error> {
        Self::to_safetensors_bytes_from_iter(self.iter(), self.entries.len(), self.max_bytes)
    }

    /// Construct a `TensorStore` from a `.safetensors` byte slice.
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self, std::io::Error> {
        let mut store = Self::new();
        store.load_safetensors_bytes(bytes)?;
        Ok(store)
    }

    fn load_safetensors_f16_like(
        &mut self,
        name: String,
        shape: Vec<Dim>,
        slice: &[u8],
        dtype: DType,
        dtype_label: &str,
        decode_bits: fn(u16) -> f32,
    ) -> Result<(), std::io::Error> {
        use std::io;
        let out_bytes = (slice.len() / 2).checked_mul(4).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("Decoded {dtype_label} tensor `{name}` size overflows usize"),
            )
        })?;
        let old_bytes = self
            .entries
            .get(&name)
            .map_or(0, |e| e.backing.materialized_bytes());
        let used = self.materialized_bytes();
        if used.saturating_sub(old_bytes).saturating_add(out_bytes) > self.max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!(
                    "TensorStore memory budget exceeded loading {dtype_label} `{name}` \
                     ({out_bytes} B > {} B remaining)",
                    self.remaining_bytes().saturating_add(old_bytes)
                ),
            ));
        }
        let vals: Vec<f32> = slice
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| decode_bits(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let ty = TensorType::new(shape, dtype);
        self.try_insert(TensorEntry::from_f32(name, ty, vals))
            .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e))?;
        Ok(())
    }

    /// Load tensors from a `.safetensors` byte slice into this `TensorStore`.
    pub fn load_safetensors_bytes(&mut self, bytes: &[u8]) -> Result<usize, std::io::Error> {
        use std::io;
        let (header_slice, body_slice) = split_safetensors_buffer(bytes)?;
        let pending = parse_validated_safetensors_entries(header_slice, body_slice.len() as u64)?;
        let mut loaded = 0usize;
        for ValidatedSafeTensorEntry {
            name,
            header: hdr,
            shape,
            start,
            end,
        } in pending
        {
            let slice = &body_slice[start..end];

            match hdr.dtype.as_str() {
                "F32" => {
                    let vals: Vec<f32> = slice
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let ty = TensorType::new(shape, DType::F32);
                    self.try_insert(TensorEntry::from_f32(name, ty, vals))
                        .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e))?;
                    loaded += 1;
                }
                "F16" => {
                    self.load_safetensors_f16_like(
                        name,
                        shape,
                        slice,
                        DType::F16,
                        "F16",
                        f16_bits_to_f32,
                    )?;
                    loaded += 1;
                }
                "BF16" => {
                    self.load_safetensors_f16_like(
                        name,
                        shape,
                        slice,
                        DType::BF16,
                        "BF16",
                        bf16_bits_to_f32,
                    )?;
                    loaded += 1;
                }
                "I8" => {
                    let q_data: Vec<i8> = slice.iter().map(|&b| b as i8).collect();
                    let scale = hdr.scale.unwrap_or(1.0);
                    let zp = hdr.zero_point.unwrap_or(0);
                    let dtype = resolve_safetensors_dtype(&hdr)?;
                    let ty = TensorType::new(shape, dtype);
                    self.try_insert(TensorEntry {
                        name,
                        ty,
                        backing: TensorBacking::QuantizedI8 {
                            data: q_data,
                            scale,
                            zero_point: zp,
                        },
                    })
                    .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e))?;
                    loaded += 1;
                }
                _ => {
                    let parsed_dtype = resolve_safetensors_dtype(&hdr)?;
                    let ty = TensorType::new(shape, parsed_dtype);
                    self.try_insert(TensorEntry {
                        name,
                        ty,
                        backing: TensorBacking::InMemory(slice.to_vec()),
                    })
                    .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e))?;
                    loaded += 1;
                }
            }
        }
        Ok(loaded)
    }

    pub(crate) fn save_safetensors_file_from_iter<'a>(
        entries: impl Iterator<Item = (&'a String, &'a TensorEntry)>,
        len_hint: usize,
        max_bytes: usize,
        path: impl AsRef<std::path::Path>,
    ) -> Result<(), std::io::Error> {
        use std::io::Write;
        let path_ref = path.as_ref();
        let plan = Self::plan_safetensors_layout_from_iter(entries, len_hint, max_bytes)?;
        let (tmp_file, mut guard) = SiblingTempFile::create(path_ref)?;
        let mut writer = std::io::BufWriter::with_capacity(64 * 1024, tmp_file);
        Self::write_safetensors_plan(&plan, &mut writer)?;
        writer.flush()?;
        let inner_file = writer
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        drop(inner_file);
        guard.commit(path_ref)
    }

    /// Save this `TensorStore` to a `.safetensors` file on disk by streaming directly through a
    /// buffered sibling temp file and atomically renaming into place so in-place overwrites of
    /// lazy-backed files and Pass 2 errors never truncate or corrupt `path`.
    pub fn save_safetensors_file(
        &self,
        path: impl AsRef<std::path::Path>,
    ) -> Result<(), std::io::Error> {
        Self::save_safetensors_file_from_iter(self.iter(), self.entries.len(), self.max_bytes, path)
    }

    pub(crate) fn save_safetensors_sharded_from_iter<'a>(
        entries: impl Iterator<Item = (&'a String, &'a TensorEntry)>,
        max_bytes: usize,
        path: impl AsRef<std::path::Path>,
        options: SafetensorsShardOptions,
    ) -> Result<SafetensorsSaveReport, std::io::Error> {
        use std::io::{self, Write};
        let path_ref = path.as_ref();
        let is_index_output = Self::is_safetensors_index_path(path_ref);
        let (shard_plans, total_size, tensor_count) =
            Self::plan_safetensors_shards_from_iter(entries, max_bytes, options.max_shard_size)?;

        if !is_index_output && shard_plans.len() <= 1 {
            let single_plan = match shard_plans.into_iter().next() {
                Some(plan) => plan,
                None => build_safetensors_layout_plan(Vec::new())?,
            };
            let (tmp_file, mut guard) = SiblingTempFile::create(path_ref)?;
            let mut writer = io::BufWriter::with_capacity(64 * 1024, tmp_file);
            Self::write_safetensors_plan(&single_plan, &mut writer)?;
            writer.flush()?;
            let inner_file = writer
                .into_inner()
                .map_err(io::IntoInnerError::into_error)?;
            drop(inner_file);
            guard.commit(path_ref)?;
            let mut committed_names = std::collections::HashSet::with_capacity(1);
            if let Some(name) = path_ref.file_name().and_then(|n| n.to_str()) {
                committed_names.insert(name.to_string());
            }
            let (removed_stale_files, stale_removal_errors) =
                match derive_safetensors_raw_stem_and_parent(path_ref) {
                    Ok((parent, raw_stem)) if !raw_stem.is_empty() => {
                        cleanup_stale_safetensors_siblings(
                            parent,
                            raw_stem,
                            &committed_names,
                            false,
                        )
                    }
                    _ => (Vec::new(), Vec::new()),
                };
            return Ok(SafetensorsSaveReport {
                shard_files: vec![path_ref.to_path_buf()],
                index_file: None,
                total_size,
                tensor_count,
                removed_stale_files,
                stale_removal_errors,
            });
        }

        if is_index_output && shard_plans.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Cannot write sharded SafeTensors index with 0 non-symbolic tensors",
            ));
        }

        let (parent_dir, stem) = derive_safetensors_stem_and_parent(path_ref)?;
        let (index_path, shard_entries) =
            derive_safetensors_shard_paths(path_ref, shard_plans.len())?;

        let mut weight_map: IndexMap<String, String> = IndexMap::with_capacity(tensor_count);
        let mut staged_shards: Vec<(PathBuf, SiblingTempFile, bool)> =
            Vec::with_capacity(shard_plans.len());
        let mut shard_files: Vec<PathBuf> = Vec::with_capacity(shard_plans.len());
        let mut committed_names: std::collections::HashSet<String> =
            std::collections::HashSet::with_capacity(shard_plans.len() + 1);
        if let Some(idx_name) = index_path.file_name().and_then(|n| n.to_str()) {
            committed_names.insert(idx_name.to_string());
        }

        let mut ext_reader = ExternalSliceReader::new();
        for (plan, (shard_name, shard_path)) in shard_plans.iter().zip(shard_entries) {
            committed_names.insert(shard_name.clone());
            for item in &plan.tensors {
                weight_map.insert(item.name.to_string(), shard_name.clone());
            }
            let existed_before = shard_path.exists();
            let (tmp_file, guard) = SiblingTempFile::create(&shard_path)?;
            let mut writer = io::BufWriter::with_capacity(64 * 1024, tmp_file);
            Self::write_safetensors_plan_with_reader(plan, &mut writer, &mut ext_reader)?;
            writer.flush()?;
            let inner_file = writer
                .into_inner()
                .map_err(io::IntoInnerError::into_error)?;
            drop(inner_file);
            shard_files.push(shard_path.clone());
            staged_shards.push((shard_path, guard, existed_before));
        }

        let manifest = SafeTensorsIndexFile {
            metadata: Some(SafeTensorsIndexMetadata {
                total_size: Some(total_size),
            }),
            weight_map,
        };
        let mut manifest_bytes = serde_json::to_vec_pretty(&manifest)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        manifest_bytes.push(b'\n');

        // Stage the index manifest before committing any shard files so serialization,
        // disk-full, or permission errors leave no destination files behind.
        let (mut index_tmp, mut index_guard) = SiblingTempFile::create(&index_path)?;
        index_tmp.write_all(&manifest_bytes)?;
        index_tmp.flush()?;
        drop(index_tmp);

        let mut newly_committed: Vec<PathBuf> = Vec::new();
        for (shard_path, mut guard, existed_before) in staged_shards {
            if let Err(err) = guard.commit(&shard_path) {
                for p in newly_committed {
                    let _ = std::fs::remove_file(p);
                }
                return Err(err);
            }
            if !existed_before {
                newly_committed.push(shard_path);
            }
        }

        if let Err(err) = index_guard.commit(&index_path) {
            for p in newly_committed {
                let _ = std::fs::remove_file(p);
            }
            return Err(err);
        }

        let (removed_stale_files, stale_removal_errors) =
            cleanup_stale_safetensors_siblings(parent_dir, &stem, &committed_names, true);

        Ok(SafetensorsSaveReport {
            shard_files,
            index_file: Some(index_path),
            total_size,
            tensor_count,
            removed_stale_files,
            stale_removal_errors,
        })
    }

    /// Save this `TensorStore` to disk as either a single `.safetensors` file or a sharded
    /// HuggingFace SafeTensors checkpoint (`<stem>-00001-of-NNNNN.safetensors` plus
    /// `<stem>.safetensors.index.json`).
    ///
    /// When `path` is an index manifest path (`*.safetensors.index.json`), numbered shard file(s)
    /// and the index manifest are always written. Otherwise, when all non-symbolic tensors fit in
    /// one shard under `options.max_shard_size`, a single `.safetensors` file is written directly
    /// to `path` without unnecessary sharding; when tensors exceed `options.max_shard_size`,
    /// numbered shard files and a sibling `<stem>.safetensors.index.json` manifest are written.
    ///
    /// All shard files are streamed through sibling temporary files and committed before the index
    /// manifest is committed, keeping peak RAM bounded for lazy `TensorBacking::ExternalFile`
    /// weights and ensuring a failed write never leaves a manifest pointing to missing shards.
    pub fn save_safetensors_sharded(
        &self,
        path: impl AsRef<std::path::Path>,
        options: SafetensorsShardOptions,
    ) -> Result<SafetensorsSaveReport, std::io::Error> {
        Self::save_safetensors_sharded_from_iter(self.iter(), self.max_bytes, path, options)
    }

    /// Load a `.safetensors` file from disk into this `TensorStore`.
    pub fn load_safetensors_file(
        &mut self,
        path: impl AsRef<std::path::Path>,
    ) -> Result<usize, std::io::Error> {
        let bytes = std::fs::read(path)?;
        self.load_safetensors_bytes(&bytes)
    }

    /// Lazily index a `.safetensors` file on disk by reading ONLY its JSON header and registering
    /// `TensorBacking::ExternalFile` slice descriptors without loading weight payloads into RAM.
    pub fn load_safetensors_lazy_file(
        &mut self,
        path: impl AsRef<std::path::Path>,
    ) -> Result<usize, std::io::Error> {
        use std::io::{self, Read};
        let path_ref = path.as_ref();
        let mut file = std::fs::File::open(path_ref)?;
        let file_len = file.metadata()?.len();
        if file_len < 8 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Safetensors file shorter than 8-byte header",
            ));
        }
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len > MAX_SAFETENSORS_HEADER_LEN as u64 || 8 + header_len > file_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid or truncated Safetensors header length",
            ));
        }
        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes)?;
        let data_base = 8u64.checked_add(header_len).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Safetensors header offset overflow",
            )
        })?;
        let entries = parse_validated_safetensors_entries(&header_bytes, file_len - data_base)?;
        let mut pending = Vec::with_capacity(entries.len());
        for ValidatedSafeTensorEntry {
            name,
            header: hdr,
            shape,
            start,
            end,
        } in entries
        {
            let abs_start = data_base.checked_add(start as u64).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Offset overflow for tensor `{name}`"),
                )
            })?;
            let abs_end = data_base.checked_add(end as u64).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Offset overflow for tensor `{name}`"),
                )
            })?;
            if abs_end > file_len {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("Out-of-bounds data_offsets for tensor `{name}`"),
                ));
            }
            let dtype = resolve_safetensors_dtype(&hdr)?;
            pending.push((name, shape, dtype, abs_start, (end - start) as u64));
        }
        let count = pending.len();
        for (name, shape, dtype, abs_start, len) in pending {
            self.insert(TensorEntry {
                name,
                ty: TensorType::new(shape, dtype),
                backing: TensorBacking::ExternalFile {
                    path: path_ref.to_path_buf(),
                    offset: abs_start,
                    length: len,
                },
            });
        }
        Ok(count)
    }

    /// Returns `true` if `path` refers to a HuggingFace sharded SafeTensors index manifest
    /// (`*.safetensors.index.json`, case-insensitive).
    pub fn is_safetensors_index_path(path: impl AsRef<std::path::Path>) -> bool {
        path.as_ref()
            .to_string_lossy()
            .to_ascii_lowercase()
            .ends_with(".safetensors.index.json")
    }

    /// Lazily registers weights from either a single `.safetensors` file or a sharded
    /// `.safetensors.index.json` manifest as `TensorBacking::ExternalFile` descriptors,
    /// dispatching automatically via [`TensorStore::is_safetensors_index_path`].
    pub fn load_safetensors_path(
        &mut self,
        path: impl AsRef<std::path::Path>,
    ) -> Result<usize, std::io::Error> {
        let path_ref = path.as_ref();
        if Self::is_safetensors_index_path(path_ref) {
            self.load_safetensors_index_lazy_file(path_ref)
        } else {
            self.load_safetensors_lazy_file(path_ref)
        }
    }

    /// Lazily indexes a HuggingFace `model.safetensors.index.json` manifest by deduplicating
    /// shard filenames from `weight_map`, validating every shard resolves inside the checkpoint
    /// directory, verifying every mapped tensor key exists in its declared shard header, and
    /// registering `TensorBacking::ExternalFile` descriptors without reading weight payloads.
    pub fn load_safetensors_index_lazy_file(
        &mut self,
        index_path: impl AsRef<std::path::Path>,
    ) -> Result<usize, std::io::Error> {
        use std::io;
        let index_ref = index_path.as_ref();
        let raw_json = std::fs::read_to_string(index_ref).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "Failed to read SafeTensors index `{}`: {e}",
                    index_ref.display()
                ),
            )
        })?;
        let manifest: SafeTensorsIndexFile = serde_json::from_str(&raw_json).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Failed to parse SafeTensors index `{}`: {e}",
                    index_ref.display()
                ),
            )
        })?;

        let raw_base = index_ref
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let canonical_base = std::fs::canonicalize(raw_base).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "Failed to resolve checkpoint directory `{}`: {e}",
                    raw_base.display()
                ),
            )
        })?;

        if manifest.weight_map.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "SafeTensors index `{}` has an empty `weight_map`",
                    index_ref.display()
                ),
            ));
        }

        let mut shards: IndexMap<String, (PathBuf, Vec<String>)> = IndexMap::new();
        for (tensor_key, shard_name) in manifest.weight_map {
            if let Some((_, keys)) = shards.get_mut(&shard_name) {
                keys.push(tensor_key);
            } else {
                let resolved = resolve_shard_path(&canonical_base, &shard_name)?;
                shards.insert(shard_name, (resolved, vec![tensor_key]));
            }
        }

        let mut staged: Vec<TensorEntry> = Vec::new();
        let mut seen_keys: std::collections::HashSet<String> = std::collections::HashSet::new();
        for (shard_name, (shard_path, expected_keys)) in shards {
            let mut shard_store = Self::new();
            shard_store
                .load_safetensors_lazy_file(&shard_path)
                .map_err(|e| {
                    io::Error::new(
                        e.kind(),
                        format!("Failed to index SafeTensors shard `{shard_name}`: {e}"),
                    )
                })?;
            for key in expected_keys {
                if !seen_keys.insert(key.clone()) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "Duplicate tensor `{key}` mapped across multiple SafeTensors shards"
                        ),
                    ));
                }
                let Some(entry) = shard_store.get(&key) else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "Tensor `{key}` mapped to shard `{shard_name}` \
                             was not found in shard header"
                        ),
                    ));
                };
                staged.push(entry.clone());
            }
        }

        let count = staged.len();
        for entry in staged {
            self.insert(entry);
        }
        Ok(count)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SafeTensorsIndexMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    total_size: Option<u64>,
}

#[derive(Debug, Serialize, Deserialize)]
struct SafeTensorsIndexFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    metadata: Option<SafeTensorsIndexMetadata>,
    weight_map: IndexMap<String, String>,
}

fn derive_safetensors_raw_stem_and_parent(
    output_path: &std::path::Path,
) -> std::io::Result<(Option<&std::path::Path>, &str)> {
    use std::io;
    if output_path.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "SafeTensors output path `{}` is an existing directory",
                output_path.display()
            ),
        ));
    }
    let file_name = output_path
        .file_name()
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "SafeTensors output path `{}` must end with a valid file name",
                    output_path.display()
                ),
            )
        })?
        .to_str()
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "SafeTensors output file name in `{}` must be valid UTF-8",
                    output_path.display()
                ),
            )
        })?;
    let parent = output_path.parent().filter(|p| !p.as_os_str().is_empty());
    let lower = file_name.to_ascii_lowercase();
    let raw_stem = if lower.ends_with(".safetensors.index.json") {
        &file_name[..file_name.len() - ".safetensors.index.json".len()]
    } else if lower.ends_with(".safetensors") {
        &file_name[..file_name.len() - ".safetensors".len()]
    } else if lower.ends_with(".st") {
        &file_name[..file_name.len() - ".st".len()]
    } else {
        file_name
    };
    Ok((parent, raw_stem))
}

fn derive_safetensors_stem_and_parent(
    output_path: &std::path::Path,
) -> std::io::Result<(Option<&std::path::Path>, String)> {
    let (parent, raw_stem) = derive_safetensors_raw_stem_and_parent(output_path)?;
    let stem = if raw_stem.is_empty() {
        "model"
    } else {
        raw_stem
    };
    Ok((parent, stem.to_string()))
}

fn is_matching_safetensors_shard_filename(file_name: &str, stem: &str) -> bool {
    let Some(rest) = file_name.strip_prefix(stem) else {
        return false;
    };
    let Some(rest) = rest.strip_prefix('-') else {
        return false;
    };
    let Some(rest) = rest.strip_suffix(".safetensors") else {
        return false;
    };
    let bytes = rest.as_bytes();
    bytes.len() == 14
        && bytes[0..5].iter().all(u8::is_ascii_digit)
        && &bytes[5..9] == b"-of-"
        && bytes[9..14].iter().all(u8::is_ascii_digit)
}

fn cleanup_stale_safetensors_siblings(
    parent: Option<&std::path::Path>,
    stem: &str,
    committed_filenames: &std::collections::HashSet<String>,
    is_sharded: bool,
) -> (Vec<PathBuf>, Vec<(PathBuf, String)>) {
    let scan_dir = parent.unwrap_or_else(|| std::path::Path::new("."));
    let entries = match std::fs::read_dir(scan_dir) {
        Ok(rd) => rd,
        Err(err) => {
            return (Vec::new(), vec![(scan_dir.to_path_buf(), err.to_string())]);
        }
    };

    let single_name = format!("{stem}.safetensors");
    let index_name = format!("{stem}.safetensors.index.json");
    let mut candidates: Vec<PathBuf> = Vec::new();

    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            continue;
        }
        let os_name = entry.file_name();
        let Some(name) = os_name.to_str() else {
            continue;
        };
        if committed_filenames.contains(name) {
            continue;
        }
        let is_stale = if is_sharded {
            name == single_name || is_matching_safetensors_shard_filename(name, stem)
        } else {
            name == index_name || is_matching_safetensors_shard_filename(name, stem)
        };
        if is_stale {
            let path = match parent {
                Some(dir) => dir.join(name),
                None => PathBuf::from(name),
            };
            candidates.push(path);
        }
    }

    candidates.sort();
    let mut removed = Vec::new();
    let mut errors = Vec::new();
    for path in candidates {
        match std::fs::remove_file(&path) {
            Ok(()) => removed.push(path),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => errors.push((path, err.to_string())),
        }
    }
    (removed, errors)
}

fn derive_safetensors_shard_paths(
    output_path: &std::path::Path,
    num_shards: usize,
) -> std::io::Result<(PathBuf, Vec<(String, PathBuf)>)> {
    let (parent, stem) = derive_safetensors_stem_and_parent(output_path)?;
    let index_path = if TensorStore::is_safetensors_index_path(output_path) {
        output_path.to_path_buf()
    } else {
        let index_name = format!("{stem}.safetensors.index.json");
        match parent {
            Some(dir) => dir.join(index_name),
            None => PathBuf::from(index_name),
        }
    };

    let mut shards = Vec::with_capacity(num_shards);
    for idx in 0..num_shards {
        let shard_name = format!("{stem}-{:05}-of-{:05}.safetensors", idx + 1, num_shards);
        let shard_path = match parent {
            Some(dir) => dir.join(&shard_name),
            None => PathBuf::from(&shard_name),
        };
        shards.push((shard_name, shard_path));
    }
    Ok((index_path, shards))
}

pub(crate) fn resolve_relative_file_in_dir(
    canonical_base: &std::path::Path,
    rel_path: &str,
    label: &str,
) -> std::io::Result<PathBuf> {
    use std::io;
    use std::path::{Component, Path};

    if rel_path.is_empty() || rel_path.contains('\\') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Invalid {label} path `{rel_path}`"),
        ));
    }
    let rel = Path::new(rel_path);
    if rel.is_absolute() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{label} path `{rel_path}` must be relative to the base directory"),
        ));
    }
    let mut has_normal = false;
    for comp in rel.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{label} path `{rel_path}` escapes base directory via traversal"),
                ));
            }
        }
    }
    if !has_normal {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Invalid {label} path `{rel_path}`"),
        ));
    }
    let candidate = canonical_base.join(rel);
    let canonical_target = std::fs::canonicalize(&candidate).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("Missing or unreadable {label} `{rel_path}`: {e}"),
        )
    })?;
    if !canonical_target.starts_with(canonical_base) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{label} path `{rel_path}` resolves outside base directory"),
        ));
    }
    if !canonical_target.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{label} path `{rel_path}` is not a regular file"),
        ));
    }
    Ok(canonical_target)
}

fn resolve_shard_path(
    canonical_base: &std::path::Path,
    shard_name: &str,
) -> std::io::Result<PathBuf> {
    resolve_relative_file_in_dir(canonical_base, shard_name, "SafeTensors shard")
}

fn check_no_overlapping_ranges(ranges: &mut [(usize, usize, String)]) -> std::io::Result<()> {
    ranges.sort_unstable_by_key(|(s, e, _)| (*s, *e));
    for pair in ranges.windows(2) {
        let (_, prev_end, _) = &pair[0];
        let (curr_start, curr_end, curr_name) = &pair[1];
        if *prev_end > *curr_start {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "Overlapping data_offsets [{curr_start}, {curr_end}] for tensor `{curr_name}`"
                ),
            ));
        }
    }
    Ok(())
}

fn validate_safetensors_shape_and_bytes(
    name: &str,
    raw_shape: &[usize],
    dtype_str: &str,
    byte_len: usize,
) -> std::io::Result<Vec<Dim>> {
    use std::io;
    if raw_shape.len() > TensorType::MAX_TENSOR_RANK {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Tensor `{name}` rank ({}) exceeds MAX_TENSOR_RANK ({})",
                raw_shape.len(),
                TensorType::MAX_TENSOR_RANK
            ),
        ));
    }
    let mut shape = Vec::with_capacity(raw_shape.len());
    let mut elem_prod = 1i64;
    let mut actual_elems: usize = 1;
    for &d in raw_shape {
        let di = i64::try_from(d).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Dimension {d} overflows i64 for tensor `{name}`"),
            )
        })?;
        elem_prod = elem_prod.checked_mul(di.max(1)).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Dimension product overflow for tensor `{name}`"),
            )
        })?;
        if elem_prod > TensorType::max_tensor_elements() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Tensor `{name}` exceeds max element limit"),
            ));
        }
        actual_elems = actual_elems.checked_mul(d).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Element count overflow for tensor `{name}`"),
            )
        })?;
        shape.push(Dim::Static(di));
    }
    let elem_bytes = match dtype_str {
        "F32" | "I32" | "U32" => Some(4usize),
        "F16" | "BF16" | "I16" | "U16" => Some(2usize),
        "I8" | "U8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => Some(1usize),
        "F64" | "I64" | "U64" => Some(8usize),
        _ => None,
    };
    if let Some(eb) = elem_bytes {
        let expected_bytes = actual_elems.checked_mul(eb).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Byte length overflow for tensor `{name}`"),
            )
        })?;
        if byte_len != expected_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{dtype_str} tensor `{name}` byte length {byte_len} does not match expected \
                     {expected_bytes}"
                ),
            ));
        }
    }
    Ok(shape)
}

fn dtype_to_safetensors_str(dtype: &DType) -> &'static str {
    match dtype {
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::F64 => "F64",
        DType::I8 => "I8",
        DType::U8 => "U8",
        DType::I16 => "I16",
        DType::U16 => "U16",
        DType::I32 => "I32",
        DType::U32 => "U32",
        DType::I64 => "I64",
        DType::U64 => "U64",
        DType::I1 => "BOOL",
        DType::F8E4M3FN => "F8_E4M3",
        DType::F8E5M2 => "F8_E5M2",
        DType::QuantUniform { storage_type, .. } => dtype_to_safetensors_str(storage_type),
        _ => "F32",
    }
}

fn parse_safetensors_dtype(dtype: &str) -> std::io::Result<DType> {
    match dtype {
        "F32" => Ok(DType::F32),
        "F64" => Ok(DType::F64),
        "F16" => Ok(DType::F16),
        "BF16" => Ok(DType::BF16),
        "I8" => Ok(DType::I8),
        "U8" => Ok(DType::U8),
        "I16" => Ok(DType::I16),
        "U16" => Ok(DType::U16),
        "I32" => Ok(DType::I32),
        "U32" => Ok(DType::U32),
        "I64" => Ok(DType::I64),
        "U64" => Ok(DType::U64),
        "BOOL" => Ok(DType::I1),
        "F8_E4M3" => Ok(DType::F8E4M3FN),
        "F8_E5M2" => Ok(DType::F8E5M2),
        other => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Unsupported SafeTensors dtype `{other}`"),
        )),
    }
}

fn parse_safetensors_header_map(
    header_slice: &[u8],
) -> Result<IndexMap<String, serde_json::Value>, std::io::Error> {
    use serde::de::{Deserializer, Error as DeError, MapAccess, Visitor};
    use std::{fmt, io};

    struct UniqueMapVisitor;

    impl<'de> Visitor<'de> for UniqueMapVisitor {
        type Value = IndexMap<String, serde_json::Value>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a JSON object with unique tensor keys")
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut out = IndexMap::new();
            while let Some((k, v)) = map.next_entry::<String, serde_json::Value>()? {
                if out.insert(k.clone(), v).is_some() {
                    return Err(A::Error::custom(format!(
                        "Duplicate tensor key `{k}` in Safetensors header"
                    )));
                }
            }
            Ok(out)
        }
    }

    let mut de = serde_json::Deserializer::from_slice(header_slice);
    de.deserialize_map(UniqueMapVisitor)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Decoded numeric tensor `(name, shape, values)` loaded from a `.safetensors` container.
pub type NamedF32Tensor = (String, Vec<usize>, Vec<f32>);

/// Decoded tensor loaded from a `.npy` or `.safetensors` container with native little-endian
/// element bytes preserved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedTypedTensor {
    /// Tensor name (SafeTensors key, or empty string for unnamed `.npy` arrays).
    pub name: String,
    /// Static tensor dimensions.
    pub shape: Vec<usize>,
    /// Native element data type.
    pub dtype: DType,
    /// Contiguous little-endian element bytes.
    pub bytes: Vec<u8>,
}

const MAX_SAFETENSORS_HEADER_LEN: usize = 100 * 1024 * 1024;

struct ValidatedSafeTensorEntry {
    name: String,
    header: SafeTensorEntryHeader,
    shape: Vec<Dim>,
    start: usize,
    end: usize,
}

fn split_safetensors_buffer(bytes: &[u8]) -> std::io::Result<(&[u8], &[u8])> {
    use std::io;
    if bytes.len() < 8 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Safetensors buffer shorter than 8-byte header length",
        ));
    }
    let header_len_u64 = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let header_len = usize::try_from(header_len_u64).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "Safetensors header length overflows usize",
        )
    })?;
    if header_len > MAX_SAFETENSORS_HEADER_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Safetensors header length {header_len} exceeds 100 MiB limit"),
        ));
    }
    let data_start = 8usize.checked_add(header_len).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "Safetensors header offset overflow",
        )
    })?;
    if bytes.len() < data_start {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Safetensors buffer truncated inside JSON header",
        ));
    }
    Ok((&bytes[8..data_start], &bytes[data_start..]))
}

fn parse_validated_safetensors_entries(
    header_slice: &[u8],
    payload_len: u64,
) -> std::io::Result<Vec<ValidatedSafeTensorEntry>> {
    use std::io;
    let raw_map = parse_safetensors_header_map(header_slice)?;
    let mut seen_ranges: Vec<(usize, usize, String)> = Vec::new();
    let mut pending = Vec::new();
    for (name, val) in raw_map {
        if name == "__metadata__" {
            continue;
        }
        let header: SafeTensorEntryHeader = serde_json::from_value(val)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let [start, end] = header.data_offsets;
        if end as u64 > payload_len || start > end {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("Invalid data_offsets [{start}, {end}] for tensor `{name}`"),
            ));
        }
        if start < end {
            seen_ranges.push((start, end, name.clone()));
        }
        let shape =
            validate_safetensors_shape_and_bytes(&name, &header.shape, &header.dtype, end - start)?;
        pending.push(ValidatedSafeTensorEntry {
            name,
            header,
            shape,
            start,
            end,
        });
    }
    check_no_overlapping_ranges(&mut seen_ranges)?;
    Ok(pending)
}

fn resolve_safetensors_dtype(hdr: &SafeTensorEntryHeader) -> std::io::Result<DType> {
    if hdr.dtype == "I8"
        && let Some(scale) = hdr.scale
    {
        Ok(DType::QuantUniform {
            storage_type: Box::new(DType::I8),
            expressed_type: Box::new(DType::F32),
            scale: format!("{scale:.6}")
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string(),
            zero_point: hdr.zero_point.unwrap_or(0),
        })
    } else {
        parse_safetensors_dtype(&hdr.dtype)
    }
}

fn read_bounded_tensor_file(
    path: &std::path::Path,
    max_file_bytes: u64,
    format_label: &str,
) -> Result<Vec<u8>, std::io::Error> {
    use std::io::{self, Read};
    let file = std::fs::File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{format_label} path `{}` is not a regular file",
                path.display()
            ),
        ));
    }
    let file_len = meta.len();
    if file_len > max_file_bytes {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!(
                "{format_label} file `{}` ({file_len} B) exceeds maximum allowed size \
                 ({max_file_bytes} B)",
                path.display()
            ),
        ));
    }
    let mut bytes = Vec::with_capacity(file_len as usize);
    file.take(max_file_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max_file_bytes {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!(
                "{format_label} file `{}` exceeds maximum allowed size ({max_file_bytes} B)",
                path.display()
            ),
        ));
    }
    Ok(bytes)
}

/// Decodes all tensors from raw `.safetensors` bytes into [`LoadedTypedTensor`] entries in header
/// order, preserving exact native little-endian element bytes.
pub fn load_safetensors_typed_bytes(
    bytes: &[u8],
) -> Result<Vec<LoadedTypedTensor>, std::io::Error> {
    use std::io;
    let (header_slice, body_slice) = split_safetensors_buffer(bytes)?;
    let entries = parse_validated_safetensors_entries(header_slice, body_slice.len() as u64)?;
    let mut pending = Vec::with_capacity(entries.len());
    let mut total_payload_bytes: usize = 0;

    for ValidatedSafeTensorEntry {
        name,
        header: hdr,
        start,
        end,
        ..
    } in entries
    {
        let byte_len = end - start;
        let dtype = resolve_safetensors_dtype(&hdr)?;
        total_payload_bytes = total_payload_bytes.checked_add(byte_len).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("SafeTensors payload byte count overflow on `{name}`"),
            )
        })?;
        if total_payload_bytes > DEFAULT_MAX_TENSOR_STORE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!(
                    "SafeTensors payload ({total_payload_bytes} B) exceeds maximum allowed size \
                     ({DEFAULT_MAX_TENSOR_STORE_BYTES} B)"
                ),
            ));
        }
        pending.push((name, hdr.shape, dtype, start, end));
    }

    let mut out = Vec::with_capacity(pending.len());
    for (name, shape, dtype, start, end) in pending {
        let slice = &body_slice[start..end];
        let raw_bytes = if dtype == DType::I1 {
            slice.iter().map(|&b| u8::from(b != 0)).collect()
        } else {
            slice.to_vec()
        };
        out.push(LoadedTypedTensor {
            name,
            shape,
            dtype,
            bytes: raw_bytes,
        });
    }
    Ok(out)
}

/// Loads a `.safetensors` file from disk and returns [`LoadedTypedTensor`] entries in header
/// order, preserving exact native little-endian element bytes.
pub fn load_safetensors_typed_file(
    path: impl AsRef<std::path::Path>,
) -> Result<Vec<LoadedTypedTensor>, std::io::Error> {
    let max_file_bytes = (DEFAULT_MAX_TENSOR_STORE_BYTES as u64)
        .saturating_add(MAX_SAFETENSORS_HEADER_LEN as u64 + 8);
    let bytes = read_bounded_tensor_file(path.as_ref(), max_file_bytes, ".safetensors")?;
    load_safetensors_typed_bytes(&bytes)
}

/// Decodes all tensors from raw `.safetensors` bytes into `(name, shape, values)` tuples in
/// header order.
pub fn load_safetensors_f32_bytes(bytes: &[u8]) -> Result<Vec<NamedF32Tensor>, std::io::Error> {
    let store = TensorStore::from_safetensors_bytes(bytes)?;
    extract_safetensors_inputs(&store)
}

/// Loads a `.safetensors` file via [`TensorStore::load_safetensors_file`] and decodes each
/// tensor into `(name, shape, values)` tuples in header order.
pub fn load_safetensors_f32_file(
    path: impl AsRef<std::path::Path>,
) -> Result<Vec<NamedF32Tensor>, std::io::Error> {
    let mut store = TensorStore::new();
    store.load_safetensors_file(path)?;
    extract_safetensors_inputs(&store)
}

fn extract_safetensors_inputs(store: &TensorStore) -> Result<Vec<NamedF32Tensor>, std::io::Error> {
    let mut out = Vec::with_capacity(store.len());
    for (name, entry) in store.iter() {
        let mut shape = Vec::with_capacity(entry.ty.shape.len());
        for dim in &entry.ty.shape {
            match dim {
                Dim::Static(n) if *n >= 0 => shape.push(*n as usize),
                _ => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("Non-static shape in SafeTensors tensor `{name}`"),
                    ));
                }
            }
        }
        let vals = entry.to_f32_vec()?;
        out.push((name.clone(), shape, vals));
    }
    Ok(out)
}

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";
const MAX_NPY_HEADER_LEN: usize = 10 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NpyEndian {
    Little,
    Big,
    Native,
    NotApplicable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NpyScalarKind {
    F16,
    F32,
    F64,
    I8,
    U8,
    Bool,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
}

impl NpyScalarKind {
    fn elem_bytes(self) -> usize {
        match self {
            Self::I8 | Self::U8 | Self::Bool => 1,
            Self::F16 | Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    fn to_dtype(self) -> DType {
        match self {
            Self::F16 => DType::F16,
            Self::F32 => DType::F32,
            Self::F64 => DType::F64,
            Self::I8 => DType::I8,
            Self::U8 => DType::U8,
            Self::Bool => DType::I1,
            Self::I16 => DType::I16,
            Self::U16 => DType::U16,
            Self::I32 => DType::I32,
            Self::U32 => DType::U32,
            Self::I64 => DType::I64,
            Self::U64 => DType::U64,
        }
    }
}

struct NpyHeader {
    endian: NpyEndian,
    kind: NpyScalarKind,
    fortran_order: bool,
    shape: Vec<usize>,
}

/// Loads a NumPy `.npy` (v1.0 or v2.0) file from disk and preserves native little-endian element
/// bytes in a [`LoadedTypedTensor`].
pub fn load_npy_typed_file(
    path: impl AsRef<std::path::Path>,
) -> Result<LoadedTypedTensor, std::io::Error> {
    let max_file_bytes =
        (DEFAULT_MAX_TENSOR_STORE_BYTES as u64).saturating_add(MAX_NPY_HEADER_LEN as u64 + 16);
    let bytes = read_bounded_tensor_file(path.as_ref(), max_file_bytes, ".npy")?;
    load_npy_typed_bytes(&bytes)
}

/// Parses a NumPy `.npy` (v1.0 or v2.0) byte buffer and returns a [`LoadedTypedTensor`] with
/// normalized little-endian element bytes (byte-swapping big-endian payloads).
pub fn load_npy_typed_bytes(bytes: &[u8]) -> Result<LoadedTypedTensor, std::io::Error> {
    let (header, payload) = parse_npy_bytes(bytes)?;
    let le_bytes = normalize_npy_payload_le(payload, header.kind, header.endian);
    Ok(LoadedTypedTensor {
        name: String::new(),
        shape: header.shape,
        dtype: header.kind.to_dtype(),
        bytes: le_bytes,
    })
}

/// Loads a NumPy `.npy` (v1.0 or v2.0) file from disk and decodes numeric elements to `Vec<f32>`.
pub fn load_npy_f32_file(
    path: impl AsRef<std::path::Path>,
) -> Result<(Vec<usize>, Vec<f32>), std::io::Error> {
    let max_file_bytes =
        (DEFAULT_MAX_TENSOR_STORE_BYTES as u64).saturating_add(MAX_NPY_HEADER_LEN as u64 + 16);
    let bytes = read_bounded_tensor_file(path.as_ref(), max_file_bytes, ".npy")?;
    load_npy_f32_bytes(&bytes)
}

/// Parses a NumPy `.npy` (v1.0 or v2.0) byte buffer and decodes numeric elements to `Vec<f32>`.
///
/// Rejects unsupported `.npy` versions, malformed headers, Fortran-order arrays, unsupported
/// dtypes, oversized shapes, and payload length mismatches.
pub fn load_npy_f32_bytes(bytes: &[u8]) -> Result<(Vec<usize>, Vec<f32>), std::io::Error> {
    let (header, payload) = parse_npy_bytes(bytes)?;
    let vals = decode_npy_payload(payload, header.kind, header.endian);
    Ok((header.shape, vals))
}

fn parse_npy_bytes(bytes: &[u8]) -> Result<(NpyHeader, &[u8]), std::io::Error> {
    use std::io;
    if bytes.len() < 10 || &bytes[0..6] != NPY_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid .npy file: missing \\x93NUMPY magic header",
        ));
    }
    let major = bytes[6];
    let minor = bytes[7];
    let (header_start, header_len) = match (major, minor) {
        (1, 0) => {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (10usize, len)
        }
        (2, 0) => {
            if bytes.len() < 12 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Truncated .npy v2.0 header",
                ));
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (12usize, len)
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported .npy version {major}.{minor} (expected 1.0 or 2.0)"),
            ));
        }
    };
    if header_len == 0 || header_len > MAX_NPY_HEADER_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid .npy header length {header_len}"),
        ));
    }
    let data_start = header_start
        .checked_add(header_len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, ".npy header length overflow"))?;
    if data_start > bytes.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Truncated .npy header payload",
        ));
    }
    let header_str = std::str::from_utf8(&bytes[header_start..data_start]).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid UTF-8 in .npy header: {e}"),
        )
    })?;
    let header = parse_npy_header_dict(header_str)?;
    if header.fortran_order {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Fortran-order .npy arrays are not supported",
        ));
    }
    if header.shape.len() > TensorType::MAX_TENSOR_RANK {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                ".npy tensor rank ({}) exceeds MAX_TENSOR_RANK ({})",
                header.shape.len(),
                TensorType::MAX_TENSOR_RANK
            ),
        ));
    }
    let mut elem_prod_i64 = 1i64;
    let mut total_elems = 1usize;
    for &d in &header.shape {
        let di = i64::try_from(d).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Dimension {d} overflows i64 in .npy header"),
            )
        })?;
        elem_prod_i64 = elem_prod_i64.checked_mul(di.max(1)).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, ".npy shape product overflow")
        })?;
        if elem_prod_i64 > TensorType::max_tensor_elements() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".npy tensor exceeds max element limit",
            ));
        }
        total_elems = total_elems.checked_mul(d).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, ".npy element count overflow")
        })?;
    }
    let expected_bytes = total_elems
        .checked_mul(header.kind.elem_bytes())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, ".npy byte length overflow"))?;
    let payload = &bytes[data_start..];
    if payload.len() != expected_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                ".npy payload byte length {} does not match expected {}",
                payload.len(),
                expected_bytes
            ),
        ));
    }
    Ok((header, payload))
}

fn normalize_npy_payload_le(bytes: &[u8], kind: NpyScalarKind, endian: NpyEndian) -> Vec<u8> {
    if kind == NpyScalarKind::Bool {
        return bytes.iter().map(|&b| u8::from(b != 0)).collect();
    }
    let is_be = match endian {
        NpyEndian::Big => true,
        NpyEndian::Little | NpyEndian::NotApplicable => false,
        NpyEndian::Native => cfg!(target_endian = "big"),
    };
    let elem_bytes = kind.elem_bytes();
    if !is_be || elem_bytes == 1 {
        return bytes.to_vec();
    }
    let mut out = Vec::with_capacity(bytes.len());
    match elem_bytes {
        2 => {
            for chunk in bytes.as_chunks::<2>().0 {
                out.extend_from_slice(&[chunk[1], chunk[0]]);
            }
        }
        4 => {
            for chunk in bytes.as_chunks::<4>().0 {
                out.extend_from_slice(&[chunk[3], chunk[2], chunk[1], chunk[0]]);
            }
        }
        8 => {
            for chunk in bytes.as_chunks::<8>().0 {
                out.extend_from_slice(&[
                    chunk[7], chunk[6], chunk[5], chunk[4], chunk[3], chunk[2], chunk[1], chunk[0],
                ]);
            }
        }
        _ => out.extend_from_slice(bytes),
    }
    out
}

fn parse_npy_header_dict(raw: &str) -> Result<NpyHeader, std::io::Error> {
    use std::io;
    let s = raw.trim();
    if !s.starts_with('{') || !s.ends_with('}') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Malformed .npy header: expected Python dict literal",
        ));
    }
    let mut cur = &s[1..s.len() - 1];
    let mut descr: Option<String> = None;
    let mut fortran_order: Option<bool> = None;
    let mut shape: Option<Vec<usize>> = None;

    loop {
        cur = cur.trim_start();
        if cur.is_empty() {
            break;
        }
        let (key, rest) = parse_py_quoted_str(cur)?;
        cur = rest.trim_start();
        cur = cur.strip_prefix(':').ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Malformed .npy header: missing `:` after key `{key}`"),
            )
        })?;
        cur = cur.trim_start();
        match key.as_str() {
            "descr" => {
                if descr.is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Duplicate `descr` key in .npy header",
                    ));
                }
                let (val, rest) = parse_py_quoted_str(cur)?;
                descr = Some(val);
                cur = rest;
            }
            "fortran_order" => {
                if fortran_order.is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Duplicate `fortran_order` key in .npy header",
                    ));
                }
                if let Some(rest) = cur.strip_prefix("True") {
                    fortran_order = Some(true);
                    cur = rest;
                } else if let Some(rest) = cur.strip_prefix("False") {
                    fortran_order = Some(false);
                    cur = rest;
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Malformed .npy header: expected True/False for `fortran_order`",
                    ));
                }
            }
            "shape" => {
                if shape.is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Duplicate `shape` key in .npy header",
                    ));
                }
                let (dims, rest) = parse_py_shape_tuple(cur)?;
                shape = Some(dims);
                cur = rest;
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Unsupported key `{other}` in .npy header"),
                ));
            }
        }
        cur = cur.trim_start();
        if let Some(rest) = cur.strip_prefix(',') {
            cur = rest;
        } else if !cur.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Malformed .npy header: expected `,` between dict entries",
            ));
        }
    }

    let descr_str = descr.ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "Missing `descr` in .npy header")
    })?;
    let fortran_val = fortran_order.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "Missing `fortran_order` in .npy header",
        )
    })?;
    let shape_val = shape.ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "Missing `shape` in .npy header")
    })?;
    let (endian, kind) = parse_npy_descr(&descr_str)?;
    Ok(NpyHeader {
        endian,
        kind,
        fortran_order: fortran_val,
        shape: shape_val,
    })
}

fn parse_py_quoted_str(s: &str) -> Result<(String, &str), std::io::Error> {
    use std::io;
    let mut chars = s.char_indices();
    let Some((_, quote)) = chars.next() else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Malformed .npy header: expected quoted string",
        ));
    };
    if quote != '\'' && quote != '"' {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Malformed .npy header: expected single or double quote",
        ));
    }
    let start = quote.len_utf8();
    for (idx, ch) in chars {
        if ch == quote {
            return Ok((s[start..idx].to_string(), &s[idx + ch.len_utf8()..]));
        }
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "Malformed .npy header: unterminated string literal",
    ))
}

fn parse_py_shape_tuple(s: &str) -> Result<(Vec<usize>, &str), std::io::Error> {
    use std::io;
    let Some(mut cur) = s.strip_prefix('(') else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Malformed .npy header: `shape` must be a tuple",
        ));
    };
    let mut dims = Vec::new();
    loop {
        cur = cur.trim_start();
        if let Some(rest) = cur.strip_prefix(')') {
            return Ok((dims, rest));
        }
        let end = cur.find(|c: char| !c.is_ascii_digit()).unwrap_or(cur.len());
        if end == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Malformed .npy header: expected non-negative integer in `shape`",
            ));
        }
        let dim: usize = cur[..end].parse().map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid dimension in .npy `shape`: {e}"),
            )
        })?;
        dims.push(dim);
        cur = cur[end..].trim_start();
        if let Some(rest) = cur.strip_prefix(',') {
            cur = rest;
        } else if let Some(rest) = cur.strip_prefix(')') {
            return Ok((dims, rest));
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Malformed .npy header: expected `,` or `)` in `shape`",
            ));
        }
    }
}

fn parse_npy_descr(descr: &str) -> Result<(NpyEndian, NpyScalarKind), std::io::Error> {
    use std::io;
    let mut chars = descr.chars();
    let first = chars
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Empty .npy `descr` string"))?;
    let (endian, type_str) = match first {
        '<' => (NpyEndian::Little, chars.as_str()),
        '>' => (NpyEndian::Big, chars.as_str()),
        '=' => (NpyEndian::Native, chars.as_str()),
        '|' => (NpyEndian::NotApplicable, chars.as_str()),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported .npy dtype descriptor `{descr}`"),
            ));
        }
    };
    let kind = match type_str {
        "f2" => NpyScalarKind::F16,
        "f4" => NpyScalarKind::F32,
        "f8" => NpyScalarKind::F64,
        "i1" => NpyScalarKind::I8,
        "u1" => NpyScalarKind::U8,
        "b1" => NpyScalarKind::Bool,
        "i2" => NpyScalarKind::I16,
        "u2" => NpyScalarKind::U16,
        "i4" => NpyScalarKind::I32,
        "u4" => NpyScalarKind::U32,
        "i8" => NpyScalarKind::I64,
        "u8" => NpyScalarKind::U64,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported .npy numeric dtype `{descr}`"),
            ));
        }
    };
    if endian == NpyEndian::NotApplicable && kind.elem_bytes() > 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid byte order `|` for multi-byte .npy dtype `{descr}`"),
        ));
    }
    Ok((endian, kind))
}

fn decode_npy_payload(bytes: &[u8], kind: NpyScalarKind, endian: NpyEndian) -> Vec<f32> {
    let is_be = match endian {
        NpyEndian::Big => true,
        NpyEndian::Little | NpyEndian::NotApplicable => false,
        NpyEndian::Native => cfg!(target_endian = "big"),
    };
    match kind {
        NpyScalarKind::I8 => bytes.iter().map(|&b| f32::from(b as i8)).collect(),
        NpyScalarKind::U8 => bytes.iter().map(|&b| f32::from(b)).collect(),
        NpyScalarKind::Bool => bytes
            .iter()
            .map(|&b| if b != 0 { 1.0 } else { 0.0 })
            .collect(),
        NpyScalarKind::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let bits = if is_be {
                    u16::from_be_bytes(*c)
                } else {
                    u16::from_le_bytes(*c)
                };
                f16_bits_to_f32(bits)
            })
            .collect(),
        NpyScalarKind::I16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let v = if is_be {
                    i16::from_be_bytes(*c)
                } else {
                    i16::from_le_bytes(*c)
                };
                f32::from(v)
            })
            .collect(),
        NpyScalarKind::U16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let v = if is_be {
                    u16::from_be_bytes(*c)
                } else {
                    u16::from_le_bytes(*c)
                };
                f32::from(v)
            })
            .collect(),
        NpyScalarKind::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                if is_be {
                    f32::from_be_bytes(*c)
                } else {
                    f32::from_le_bytes(*c)
                }
            })
            .collect(),
        NpyScalarKind::I32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                let v = if is_be {
                    i32::from_be_bytes(*c)
                } else {
                    i32::from_le_bytes(*c)
                };
                v as f32
            })
            .collect(),
        NpyScalarKind::U32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                let v = if is_be {
                    u32::from_be_bytes(*c)
                } else {
                    u32::from_le_bytes(*c)
                };
                v as f32
            })
            .collect(),
        NpyScalarKind::F64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                let v = if is_be {
                    f64::from_be_bytes(*c)
                } else {
                    f64::from_le_bytes(*c)
                };
                v as f32
            })
            .collect(),
        NpyScalarKind::I64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                let v = if is_be {
                    i64::from_be_bytes(*c)
                } else {
                    i64::from_le_bytes(*c)
                };
                v as f32
            })
            .collect(),
        NpyScalarKind::U64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                let v = if is_be {
                    u64::from_be_bytes(*c)
                } else {
                    u64::from_le_bytes(*c)
                };
                v as f32
            })
            .collect(),
    }
}

/// Unique sibling temporary file that is removed on `Drop` unless committed via `rename`.
pub(crate) struct SiblingTempFile {
    path: Option<PathBuf>,
}

impl SiblingTempFile {
    pub(crate) fn create(dest: &std::path::Path) -> std::io::Result<(std::fs::File, Self)> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);

        let parent = dest
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let stem = dest
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("output");
        let pid = std::process::id();

        for _ in 0..128 {
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let tmp_path = parent.join(format!(".{stem}.{pid}.{seq}.tmp"));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)
            {
                Ok(file) => {
                    return Ok((
                        file,
                        Self {
                            path: Some(tmp_path),
                        },
                    ));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique sibling temporary file",
        ))
    }

    pub(crate) fn commit(&mut self, dest: &std::path::Path) -> std::io::Result<()> {
        let Some(tmp_path) = self.path.as_ref() else {
            return Err(std::io::Error::other("temporary file already committed"));
        };
        std::fs::rename(tmp_path, dest)?;
        self.path = None;
        Ok(())
    }
}

impl Drop for SiblingTempFile {
    fn drop(&mut self) {
        if let Some(tmp_path) = self.path.take() {
            let _ = std::fs::remove_file(tmp_path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safetensors_roundtrip_dtypes_and_header_validation() {
        let mut store = TensorStore::new();
        store.insert(TensorEntry::from_f32(
            "w_f32",
            TensorType::new(vec![Dim::Static(2)], DType::F32),
            vec![1.25, -3.5],
        ));
        store.insert(TensorEntry {
            name: "w_f16".to_string(),
            ty: TensorType::new(vec![Dim::Static(2)], DType::F16),
            backing: TensorBacking::InMemory(
                [f32_to_f16_bits(2.0), f32_to_f16_bits(-0.5)]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect(),
            ),
        });
        store.insert(TensorEntry {
            name: "w_bf16".to_string(),
            ty: TensorType::new(vec![Dim::Static(2)], DType::BF16),
            backing: TensorBacking::InMemory(
                [f32_to_bf16_bits(4.0), f32_to_bf16_bits(-1.0)]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect(),
            ),
        });
        store.insert(TensorEntry {
            name: "w_i8".to_string(),
            ty: TensorType::new(vec![Dim::Static(2)], DType::I8),
            backing: TensorBacking::InMemory(vec![(-4i8) as u8, 7u8]),
        });
        store.insert(TensorEntry {
            name: "w_u8".to_string(),
            ty: TensorType::new(vec![Dim::Static(2)], DType::U8),
            backing: TensorBacking::InMemory(vec![10u8, 250u8]),
        });

        let bytes = store.to_safetensors_bytes().expect("serialize safetensors");
        let rt = TensorStore::from_safetensors_bytes(&bytes).expect("parse safetensors");
        assert_eq!(rt.len(), 5);
        assert_eq!(
            rt.get("w_f32")
                .expect("w_f32")
                .as_f32_slice()
                .expect("f32 slice"),
            &[1.25, -3.5]
        );
        assert!(matches!(
            rt.get("w_f16").expect("w_f16").ty.dtype,
            DType::F16
        ));
        assert!(matches!(
            rt.get("w_bf16").expect("w_bf16").ty.dtype,
            DType::BF16
        ));

        // Truncated header rejected
        assert!(TensorStore::from_safetensors_bytes(&[8, 0, 0, 0]).is_err());

        // Unsupported dtype rejected strictly
        let hdr = br#"{"x":{"dtype":"COMPLEX128","shape":[1],"data_offsets":[0,16]}}"#;
        let mut bad = Vec::new();
        bad.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        bad.extend_from_slice(hdr);
        bad.extend_from_slice(&[0u8; 16]);
        assert!(TensorStore::from_safetensors_bytes(&bad).is_err());
    }

    #[test]
    fn test_f16_bf16_rne_subnormals_and_quant_uniform_decode() {
        // Subnormal f16 smallest positive value: 2^-24
        let tiny = 2.0_f32.powi(-24);
        let tiny_bits = f32_to_f16_bits(tiny);
        assert_eq!(tiny_bits, 0x0001);
        assert!((f16_bits_to_f32(tiny_bits) - tiny).abs() < 1e-10);

        // f16 RNE tie-to-even at 1.0 + 2^-11 (ties between 1.0 and 1.0 + 2^-10 -> 1.0)
        assert_eq!(f32_to_f16_bits(1.0 + 2.0_f32.powi(-11)), 0x3c00);
        // 1.0 + 3 * 2^-11 rounds up to 1.0 + 2 * 2^-10
        assert_eq!(f32_to_f16_bits(1.0 + 3.0 * 2.0_f32.powi(-11)), 0x3c02);

        // bf16 RNE preserves NaN and rounds upward past midpoint
        let bf_nan = f32_to_bf16_bits(f32::NAN);
        assert!(bf16_bits_to_f32(bf_nan).is_nan());
        let near_two = f32::from_bits(0x3fff_c000);
        assert_eq!(bf16_bits_to_f32(f32_to_bf16_bits(near_two)), 2.0);

        // QuantUniform InMemory decoding applies (q - zero_point) * scale
        let mut store = TensorStore::new();
        let q_dt = DType::QuantUniform {
            storage_type: Box::new(DType::I8),
            expressed_type: Box::new(DType::F32),
            scale: "0.25".to_string(),
            zero_point: 2,
        };
        store.insert(TensorEntry {
            name: "q".to_string(),
            ty: TensorType::new(vec![Dim::Static(4)], q_dt.clone()),
            backing: TensorBacking::InMemory(vec![2u8, 6u8, (-2i8) as u8, 10u8]),
        });
        let vals = store
            .resolve_f32_attr(
                &Attribute::TensorRef {
                    key: "q".to_string(),
                    ty: TensorType::new(vec![Dim::Static(4)], q_dt),
                },
                4,
            )
            .expect("resolve quantized");
        assert_eq!(vals, vec![0.0, 1.0, -1.0, 2.0]);
    }

    #[test]
    fn test_lazy_splat_backing_and_budget_enforcement() {
        let big_ty = TensorType::new(
            vec![Dim::Static(MAX_INLINE_DENSE_ELEMENTS as i64)],
            DType::F32,
        );
        let scalar_ty = TensorType::new(vec![Dim::Static(1)], DType::F32);
        let small_ty = TensorType::new(vec![Dim::Static(4)], DType::F32);

        let big_splat = TensorEntry::from_splat_f32("big", big_ty.clone(), 0.25);
        assert_eq!(big_splat.backing.materialized_bytes(), 0);
        assert_eq!(big_splat.as_f32_splat(), Some(0.25));
        assert!(big_splat.as_f32_slice().is_none());

        let scalar_splat = TensorEntry::from_splat_f32("one", scalar_ty, 3.5);
        assert_eq!(scalar_splat.as_f32_slice(), Some(&[3.5][..]));
        assert_eq!(scalar_splat.as_f32_splat(), Some(3.5));

        let mut store = TensorStore::with_max_bytes(16);
        for i in 0..16 {
            store
                .try_insert(TensorEntry::from_splat_f32(
                    format!("s{i}"),
                    big_ty.clone(),
                    0.0,
                ))
                .expect("lazy splats consume 0 budget bytes");
        }
        assert_eq!(store.materialized_bytes(), 0);

        let small_pair_ty = TensorType::new(vec![Dim::Static(2)], DType::F32);
        store
            .try_insert(TensorEntry::from_f32(
                "d0",
                small_pair_ty.clone(),
                vec![1.0, 2.0],
            ))
            .expect("first 8 bytes fit");
        store
            .try_insert(TensorEntry::from_f32(
                "d1",
                small_pair_ty.clone(),
                vec![3.0, 4.0],
            ))
            .expect("second 8 bytes fill 16-byte budget");
        assert_eq!(store.materialized_bytes(), 16);
        assert_eq!(store.remaining_bytes(), 0);

        let err = store
            .try_insert(TensorEntry::from_f32(
                "d2",
                small_pair_ty.clone(),
                vec![5.0, 6.0],
            ))
            .expect_err("exceeding 16-byte cap must fail");
        assert_eq!(err.name, "d2");
        assert_eq!(err.current_bytes, 16);
        assert_eq!(err.requested_bytes, 8);
        assert_eq!(err.max_bytes, 16);
        assert!(store.get("d2").is_none());

        // Replacing an existing key accounts for its prior bytes.
        store
            .try_insert(TensorEntry::from_f32(
                "d1",
                small_pair_ty.clone(),
                vec![7.0, 8.0],
            ))
            .expect("in-place replacement stays at 16 bytes");
        assert_eq!(store.materialized_bytes(), 16);

        // Removing frees budget for a new insertion.
        assert!(store.remove("d0").is_some());
        assert_eq!(store.materialized_bytes(), 8);
        store
            .try_insert(TensorEntry::from_f32("d2", small_pair_ty, vec![5.0, 6.0]))
            .expect("insert succeeds after freeing bytes");
        assert_eq!(store.materialized_bytes(), 16);

        // Splat resolution respects budget bounds.
        let big_ref = Attribute::TensorRef {
            key: "s0".to_string(),
            ty: big_ty,
        };
        assert_eq!(store.resolve_f32_splat(&big_ref), Some(0.0));
        assert!(
            store
                .resolve_f32_attr(&big_ref, MAX_INLINE_DENSE_ELEMENTS)
                .is_none()
        );
        // Oversized splat cannot be serialized into safetensors beyond budget.
        assert!(store.to_safetensors_bytes().is_err());

        // Small splat resolves and roundtrips cleanly through safetensors and serde.
        let mut small_store = TensorStore::with_max_bytes(64);
        small_store
            .try_insert(TensorEntry::from_splat_f32("sp", small_ty.clone(), -1.25))
            .expect("insert small splat");
        let sp_ref = Attribute::TensorRef {
            key: "sp".to_string(),
            ty: small_ty,
        };
        assert_eq!(small_store.resolve_f32_splat(&sp_ref), Some(-1.25));
        assert_eq!(
            small_store.resolve_f32_attr(&sp_ref, 4),
            Some(vec![-1.25; 4])
        );
        let st_bytes = small_store
            .to_safetensors_bytes()
            .expect("serialize small splat");
        let st_rt = TensorStore::from_safetensors_bytes(&st_bytes).expect("reload small splat");
        assert_eq!(
            st_rt
                .get("sp")
                .expect("sp")
                .as_f32_slice()
                .expect("f32 slice"),
            &[-1.25; 4]
        );

        let json = serde_json::to_string(&small_store).expect("serialize store");
        let de: TensorStore = serde_json::from_str(&json).expect("deserialize store");
        assert_eq!(de.materialized_bytes(), 0);
        assert_eq!(
            de.get("sp").and_then(TensorEntry::as_f32_splat),
            Some(-1.25)
        );
    }

    fn build_npy_bytes(version: (u8, u8), header: &str, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(NPY_MAGIC);
        out.push(version.0);
        out.push(version.1);
        let hdr_bytes = header.as_bytes();
        if version == (1, 0) {
            out.extend_from_slice(&(hdr_bytes.len() as u16).to_le_bytes());
        } else {
            out.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
        }
        out.extend_from_slice(hdr_bytes);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn test_npy_v1_v2_dtypes_and_validation() {
        // v1.0 little-endian f32 2x2
        let f32_payload: Vec<u8> = [1.5_f32, -2.25, 0.0, 4.5]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let npy_v1 = build_npy_bytes(
            (1, 0),
            "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2), }\n",
            &f32_payload,
        );
        let (shape, vals) = load_npy_f32_bytes(&npy_v1).expect("load npy v1 f32");
        assert_eq!(shape, vec![2, 2]);
        assert_eq!(vals, vec![1.5, -2.25, 0.0, 4.5]);

        // v2.0 big-endian f64 1D
        let f64_payload: Vec<u8> = [3.25_f64, -7.5]
            .into_iter()
            .flat_map(f64::to_be_bytes)
            .collect();
        let npy_v2 = build_npy_bytes(
            (2, 0),
            "{\"shape\": (2,), \"fortran_order\": False, \"descr\": \">f8\"}\n",
            &f64_payload,
        );
        let (shape2, vals2) = load_npy_f32_bytes(&npy_v2).expect("load npy v2 f64");
        assert_eq!(shape2, vec![2]);
        assert_eq!(vals2, vec![3.25, -7.5]);

        // f16, i32, i8, bool, 0D scalar
        let f16_payload: Vec<u8> = [f32_to_f16_bits(2.0), f32_to_f16_bits(-0.5)]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let npy_f16 = build_npy_bytes(
            (1, 0),
            "{'descr': '<f2', 'fortran_order': False, 'shape': (2,)}\n",
            &f16_payload,
        );
        let (_, vals_f16) = load_npy_f32_bytes(&npy_f16).expect("load npy f16");
        assert_eq!(vals_f16, vec![2.0, -0.5]);

        let i32_payload: Vec<u8> = [-5_i32, 42]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let npy_i32 = build_npy_bytes(
            (1, 0),
            "{'descr': '<i4', 'fortran_order': False, 'shape': (2,)}\n",
            &i32_payload,
        );
        let (_, vals_i32) = load_npy_f32_bytes(&npy_i32).expect("load npy i32");
        assert_eq!(vals_i32, vec![-5.0, 42.0]);

        let npy_scalar = build_npy_bytes(
            (1, 0),
            "{'descr': '|i1', 'fortran_order': False, 'shape': ()}\n",
            &[(-9_i8) as u8],
        );
        let (sc_shape, sc_vals) = load_npy_f32_bytes(&npy_scalar).expect("load npy scalar");
        assert!(sc_shape.is_empty());
        assert_eq!(sc_vals, vec![-9.0]);

        let npy_bool = build_npy_bytes(
            (1, 0),
            "{'descr': '|b1', 'fortran_order': False, 'shape': (3,)}\n",
            &[0, 1, 2],
        );
        let (_, bool_vals) = load_npy_f32_bytes(&npy_bool).expect("load npy bool");
        assert_eq!(bool_vals, vec![0.0, 1.0, 1.0]);

        // Reject Fortran-order arrays
        let npy_fortran = build_npy_bytes(
            (1, 0),
            "{'descr': '<f4', 'fortran_order': True, 'shape': (2, 2)}\n",
            &f32_payload,
        );
        assert!(load_npy_f32_bytes(&npy_fortran).is_err());

        // Reject unsupported version, payload mismatch, and unsupported dtype
        let npy_v3 = build_npy_bytes(
            (3, 0),
            "{'descr': '<f4', 'fortran_order': False, 'shape': (1,)}\n",
            &[0u8; 4],
        );
        assert!(load_npy_f32_bytes(&npy_v3).is_err());

        let npy_short = build_npy_bytes(
            (1, 0),
            "{'descr': '<f4', 'fortran_order': False, 'shape': (2,)}\n",
            &[0u8; 4],
        );
        assert!(load_npy_f32_bytes(&npy_short).is_err());

        let npy_complex = build_npy_bytes(
            (1, 0),
            "{'descr': '<c8', 'fortran_order': False, 'shape': (1,)}\n",
            &[0u8; 8],
        );
        assert!(load_npy_f32_bytes(&npy_complex).is_err());
    }

    #[test]
    fn test_load_safetensors_f32_inputs_multi_dtype() {
        let mut store = TensorStore::new();
        store.insert(TensorEntry::from_f32(
            "a_f32",
            TensorType::new(vec![Dim::Static(2)], DType::F32),
            vec![1.0, -2.5],
        ));
        store.insert(TensorEntry {
            name: "b_i32".to_string(),
            ty: TensorType::new(vec![Dim::Static(3)], DType::I32),
            backing: TensorBacking::InMemory(
                [10_i32, -20, 30]
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect(),
            ),
        });
        store.insert(TensorEntry {
            name: "c_f16".to_string(),
            ty: TensorType::new(vec![Dim::Static(2)], DType::F16),
            backing: TensorBacking::InMemory(
                [f32_to_f16_bits(0.5), f32_to_f16_bits(3.0)]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect(),
            ),
        });
        let bytes = store.to_safetensors_bytes().expect("serialize safetensors");
        let extracted = load_safetensors_f32_bytes(&bytes).expect("extract safetensors inputs");
        assert_eq!(extracted.len(), 3);
        assert_eq!(
            extracted[0],
            ("a_f32".to_string(), vec![2], vec![1.0, -2.5])
        );
        assert_eq!(
            extracted[1],
            ("b_i32".to_string(), vec![3], vec![10.0, -20.0, 30.0])
        );
        assert_eq!(extracted[2], ("c_f16".to_string(), vec![2], vec![0.5, 3.0]));
    }

    fn make_temp_test_dir(tag: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("castforge_ts_{tag}_{}_{id}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn test_load_safetensors_index_lazy_file_valid_and_on_demand_resolve() {
        let dir = make_temp_test_dir("sharded_ok");
        let mut s1 = TensorStore::new();
        s1.insert(TensorEntry::from_f32(
            "layer0.w1",
            TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        ));
        s1.insert(TensorEntry::from_f32(
            "layer0.w2",
            TensorType::new(vec![Dim::Static(2)], DType::F32),
            vec![5.0, 6.0],
        ));
        let shard1_path = dir.join("model-00001-of-00002.safetensors");
        s1.save_safetensors_file(&shard1_path)
            .expect("write shard1");

        let mut s2 = TensorStore::new();
        s2.insert(TensorEntry::from_f32(
            "layer1.w1",
            TensorType::new(vec![Dim::Static(3)], DType::F32),
            vec![-1.5, 0.25, 2.5],
        ));
        let shard2_path = dir.join("model-00002-of-00002.safetensors");
        s2.save_safetensors_file(&shard2_path)
            .expect("write shard2");

        let index_json = r#"{
            "metadata": { "total_size": 36 },
            "weight_map": {
                "layer0.w1": "model-00001-of-00002.safetensors",
                "layer0.w2": "model-00001-of-00002.safetensors",
                "layer1.w1": "model-00002-of-00002.safetensors"
            }
        }"#;
        let index_path = dir.join("model.safetensors.index.json");
        std::fs::write(&index_path, index_json).expect("write index");
        assert!(TensorStore::is_safetensors_index_path(&index_path));

        let mut loaded = TensorStore::new();
        let count = loaded
            .load_safetensors_index_lazy_file(&index_path)
            .expect("load sharded index lazily");
        assert_eq!(count, 3);
        assert_eq!(loaded.len(), 3);
        for (_, entry) in loaded.iter() {
            assert!(
                matches!(entry.backing, TensorBacking::ExternalFile { .. }),
                "expected ExternalFile backing for {}",
                entry.name
            );
        }

        let w1_vals = loaded
            .resolve_f32_attr(
                &Attribute::TensorRef {
                    key: "layer0.w1".to_string(),
                    ty: TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
                },
                4,
            )
            .expect("resolve layer0.w1");
        assert_eq!(w1_vals, vec![1.0, 2.0, 3.0, 4.0]);

        let w3_vals = loaded
            .resolve_f32_attr(
                &Attribute::TensorRef {
                    key: "layer1.w1".to_string(),
                    ty: TensorType::new(vec![Dim::Static(3)], DType::F32),
                },
                3,
            )
            .expect("resolve layer1.w1");
        assert_eq!(w3_vals, vec![-1.5, 0.25, 2.5]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_safetensors_index_lazy_file_error_cases() {
        let dir = make_temp_test_dir("sharded_err");
        let mut s1 = TensorStore::new();
        s1.insert(TensorEntry::from_f32(
            "present.weight",
            TensorType::new(vec![Dim::Static(2)], DType::F32),
            vec![1.0, 2.0],
        ));
        let shard1_path = dir.join("model-00001-of-00002.safetensors");
        s1.save_safetensors_file(&shard1_path)
            .expect("write shard1");

        // 1. Parent directory traversal rejected
        let trav_idx = dir.join("trav.safetensors.index.json");
        std::fs::write(
            &trav_idx,
            r#"{"weight_map":{"w":"../outside.safetensors"}}"#,
        )
        .expect("write trav index");
        let err = TensorStore::new()
            .load_safetensors_index_lazy_file(&trav_idx)
            .expect_err("parent traversal must fail");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

        // 2. Absolute path outside checkpoint dir rejected
        let abs_idx = dir.join("abs.safetensors.index.json");
        std::fs::write(
            &abs_idx,
            r#"{"weight_map":{"w":"/tmp/outside.safetensors"}}"#,
        )
        .expect("write abs index");
        let err = TensorStore::new()
            .load_safetensors_index_lazy_file(&abs_idx)
            .expect_err("absolute shard path must fail");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

        // 3. Missing shard names the missing file
        let missing_shard_idx = dir.join("missing_shard.safetensors.index.json");
        std::fs::write(
            &missing_shard_idx,
            r#"{"weight_map":{"w":"model-00002-of-00002.safetensors"}}"#,
        )
        .expect("write missing shard index");
        let err = TensorStore::new()
            .load_safetensors_index_lazy_file(&missing_shard_idx)
            .expect_err("missing shard must fail");
        assert!(
            err.to_string().contains("model-00002-of-00002.safetensors"),
            "unexpected error: {err}"
        );

        // 4. Missing tensor key in declared shard names the key
        let missing_key_idx = dir.join("missing_key.safetensors.index.json");
        std::fs::write(
            &missing_key_idx,
            r#"{"weight_map":{"absent.weight":"model-00001-of-00002.safetensors"}}"#,
        )
        .expect("write missing key index");
        let err = TensorStore::new()
            .load_safetensors_index_lazy_file(&missing_key_idx)
            .expect_err("missing key in shard must fail");
        assert!(
            err.to_string().contains("absent.weight"),
            "unexpected error: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_parse_dense_f32_literal_nested_splats_and_errors() {
        assert_eq!(
            parse_dense_f32_literal("[[1.0, -2.5], [3.25e1, 0.0]]", 4),
            Some(vec![1.0, -2.5, 32.5, 0.0])
        );
        assert_eq!(
            parse_dense_f32_literal("  [\n  [ 1.0 , 2.0 ] ,\n  [ 3.0 , 4.0 ]\n]  ", 4),
            Some(vec![1.0, 2.0, 3.0, 4.0])
        );
        assert_eq!(
            parse_dense_f32_literal("0.5", 4),
            Some(vec![0.5, 0.5, 0.5, 0.5])
        );
        assert_eq!(parse_dense_f32_literal("[2.0]", 3), Some(vec![2.0; 3]));
        assert_eq!(parse_dense_f32_literal("[]", 0), Some(Vec::new()));
        assert_eq!(parse_dense_f32_literal("[[1.0, bad]]", 2), None);
        assert_eq!(
            parse_dense_f32_literal("0.0", MAX_INLINE_DENSE_ELEMENTS + 1),
            None
        );

        let splat_attr = Attribute::DenseElements {
            ty: TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
            raw_literal: Arc::from("[[1.5, 1.5], [1.5, 1.5]]"),
        };
        assert_eq!(splat_attr.as_splat_f64(), Some(1.5));

        let non_splat_attr = Attribute::DenseElements {
            ty: TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
            raw_literal: Arc::from("[[1.5, 2.5], [1.5, 1.5]]"),
        };
        assert_eq!(non_splat_attr.as_splat_f64(), None);
    }

    #[test]
    fn test_promote_f32_constant_and_resolve_f32_constant_cow_authoritative() {
        let mut store = TensorStore::new();
        let ty = TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32);
        store.insert(TensorEntry::from_f32(
            "%w0",
            ty.clone(),
            vec![1.0, 2.0, 3.0, 4.0],
        ));

        // Attribute::DenseElements stays authoritative; ssa_name must not override it.
        let dense_attr = Attribute::DenseElements {
            ty: ty.clone(),
            raw_literal: Arc::from("NOT_A_FLOAT_LITERAL"),
        };
        assert!(
            store
                .resolve_f32_constant_cow(Some("%w0"), &dense_attr, 4)
                .is_none()
        );

        // Promoting allocates unique TensorRef keys without colliding.
        let promoted_1 = store
            .promote_f32_constant(
                Some("%w0"),
                None,
                ty.clone(),
                vec![1.0, 3.0, 2.0, 4.0],
                false,
            )
            .expect("promote 1");
        let promoted_2 = store
            .promote_f32_constant(
                Some("%w0"),
                None,
                ty.clone(),
                vec![5.0, 6.0, 7.0, 8.0],
                false,
            )
            .expect("promote 2");
        let (Attribute::TensorRef { key: k1, .. }, Attribute::TensorRef { key: k2, .. }) =
            (&promoted_1, &promoted_2)
        else {
            panic!("expected TensorRef attributes");
        };
        assert_ne!(k1, k2);
        // TensorRef with matching length borrows directly without copying.
        let borrowed = store
            .resolve_f32_constant_cow(None, &promoted_1, 4)
            .expect("borrow k1");
        assert!(matches!(borrowed, Cow::Borrowed(_)));
        assert_eq!(borrowed.as_ref(), &[1.0, 3.0, 2.0, 4.0]);

        // Shared TensorRef (allow_overwrite_existing = false) must allocate a fresh key.
        let forked = store
            .promote_f32_constant(
                Some("%w0"),
                Some(k1.as_str()),
                ty.clone(),
                vec![0.0, 1.0, 2.0, 3.0],
                false,
            )
            .expect("fork shared");
        if let Attribute::TensorRef { key, .. } = &forked {
            assert_ne!(key, k1);
        } else {
            panic!("expected TensorRef");
        }
        assert_eq!(
            store
                .resolve_f32_constant(None, &promoted_1, 4)
                .expect("k1 intact"),
            vec![1.0, 3.0, 2.0, 4.0]
        );

        // Unique in-memory F32Data TensorRef may be updated in place.
        let updated = store
            .promote_f32_constant(
                Some("%w0"),
                Some(k1.as_str()),
                ty.clone(),
                vec![9.0, 8.0, 7.0, 6.0],
                true,
            )
            .expect("update unique");
        assert_eq!(
            store.resolve_f32_constant(None, &updated, 4).expect("upd"),
            vec![9.0, 8.0, 7.0, 6.0]
        );
        if let Attribute::TensorRef { key, .. } = updated {
            assert_eq!(&key, k1);
        } else {
            panic!("expected TensorRef");
        }

        // ExternalFile-backed TensorRef must never be overwritten in place.
        store.insert(TensorEntry {
            name: "ext_w".to_string(),
            ty: ty.clone(),
            backing: TensorBacking::ExternalFile {
                path: PathBuf::from("weights.safetensors"),
                offset: 0,
                length: 16,
            },
        });
        let ext_promoted = store
            .promote_f32_constant(
                Some("ext_w"),
                Some("ext_w"),
                ty.clone(),
                vec![4.0, 3.0, 2.0, 1.0],
                true,
            )
            .expect("promote ext");
        if let Attribute::TensorRef { key, .. } = ext_promoted {
            assert_ne!(key, "ext_w");
        } else {
            panic!("expected TensorRef");
        }
        assert!(matches!(
            store.get("ext_w").map(|e| &e.backing),
            Some(TensorBacking::ExternalFile { .. })
        ));

        // Budget enforcement rejects oversized insertion.
        let mut tiny = TensorStore::with_max_bytes(8);
        assert!(tiny.insert_f32_tensor_ref("big", ty, vec![1.0; 4]).is_err());
    }

    #[test]
    fn test_write_f32_constant_threshold_cow_and_budget_fallback() {
        let mut store = TensorStore::new();
        let small_ty = TensorType::static_shape(&[8, 8], DType::F32);
        let large_ty = TensorType::static_shape(&[65], DType::F32);

        // 1. <= 64 elements stays inline DenseElements.
        let small_vals: Vec<f32> = (0..INLINE_WEIGHT_PROMOTION_THRESHOLD)
            .map(|i| i as f32 * 0.25)
            .collect();
        let small_attr = store
            .write_f32_constant(
                "small_w",
                None,
                small_ty.clone(),
                small_vals.clone(),
                ConstantWriteOptions::default(),
            )
            .expect("small inline");
        assert!(matches!(small_attr, Attribute::DenseElements { .. }));
        assert_eq!(
            store
                .resolve_f32_attr(&small_attr, INLINE_WEIGHT_PROMOTION_THRESHOLD)
                .expect("resolve small"),
            small_vals
        );

        // 2. > 64 elements promotes to TensorRef.
        let large_vals: Vec<f32> = (0..65).map(|i| i as f32 * 0.5).collect();
        let promoted = store
            .write_f32_constant(
                "%large_w",
                None,
                large_ty.clone(),
                large_vals.clone(),
                ConstantWriteOptions::default(),
            )
            .expect("promote large");
        let promoted_key = match &promoted {
            Attribute::TensorRef { key, .. } => {
                assert_eq!(key, "large_w");
                key.clone()
            }
            other => panic!("expected TensorRef, got {other:?}"),
        };
        assert_eq!(
            store
                .resolve_f32_attr(&promoted, 65)
                .expect("resolve large"),
            large_vals
        );

        // 3. Existing mutable TensorRef updates in place when allow_overwrite_existing = true.
        let updated_vals = vec![2.0_f32; 65];
        let in_place = store
            .write_f32_constant(
                "large_w",
                Some(&promoted),
                large_ty.clone(),
                updated_vals.clone(),
                ConstantWriteOptions {
                    force_tensor_ref: false,
                    allow_overwrite_existing: true,
                },
            )
            .expect("in-place update");
        assert_eq!(
            in_place,
            Attribute::TensorRef {
                key: promoted_key.clone(),
                ty: large_ty.clone(),
            }
        );
        assert_eq!(
            store.resolve_f32_attr(&in_place, 65).expect("resolve upd"),
            updated_vals
        );

        // 4. Shared TensorRef (allow_overwrite_existing = false) forks a unique key.
        let forked = store
            .write_f32_constant(
                "large_w",
                Some(&promoted),
                large_ty.clone(),
                vec![3.0_f32; 65],
                ConstantWriteOptions {
                    force_tensor_ref: false,
                    allow_overwrite_existing: false,
                },
            )
            .expect("fork shared");
        match &forked {
            Attribute::TensorRef { key, .. } => assert_ne!(key, &promoted_key),
            other => panic!("expected TensorRef, got {other:?}"),
        }
        assert_eq!(
            store.resolve_f32_attr(&promoted, 65).expect("orig intact"),
            updated_vals
        );

        // 5. ExternalFile and QuantizedBlocks entries are never overwritten in place.
        let ext_attr = Attribute::TensorRef {
            key: "ext_f32".to_string(),
            ty: small_ty.clone(),
        };
        store.insert(TensorEntry {
            name: "ext_f32".to_string(),
            ty: small_ty.clone(),
            backing: TensorBacking::ExternalFile {
                path: PathBuf::from("ext.safetensors"),
                offset: 0,
                length: 256,
            },
        });
        let ext_cow = store
            .write_f32_constant(
                "ext_f32",
                Some(&ext_attr),
                small_ty.clone(),
                small_vals.clone(),
                ConstantWriteOptions {
                    force_tensor_ref: false,
                    allow_overwrite_existing: true,
                },
            )
            .expect("cow ext");
        match &ext_cow {
            Attribute::TensorRef { key, .. } => assert_ne!(key, "ext_f32"),
            other => panic!("expected TensorRef, got {other:?}"),
        }
        assert!(matches!(
            store.get("ext_f32").map(|e| &e.backing),
            Some(TensorBacking::ExternalFile { .. })
        ));

        let qblk_attr = Attribute::TensorRef {
            key: "qblk_f32".to_string(),
            ty: small_ty.clone(),
        };
        store.insert(TensorEntry {
            name: "qblk_f32".to_string(),
            ty: small_ty.clone(),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: crate::GgmlType::Q4_0,
                storage: GgmlBlockStorage::InMemory(vec![0u8; 36]),
            },
        });
        let qblk_cow = store
            .write_f32_constant(
                "qblk_f32",
                Some(&qblk_attr),
                small_ty,
                small_vals,
                ConstantWriteOptions {
                    force_tensor_ref: false,
                    allow_overwrite_existing: true,
                },
            )
            .expect("cow qblk");
        match &qblk_cow {
            Attribute::TensorRef { key, .. } => assert_ne!(key, "qblk_f32"),
            other => panic!("expected TensorRef, got {other:?}"),
        }
        assert!(matches!(
            store.get("qblk_f32").map(|e| &e.backing),
            Some(TensorBacking::QuantizedBlocks { .. })
        ));

        // 6. Tight budget falls back to inline DenseElements for inline promotion,
        //    and returns TensorStoreBudgetError when force_tensor_ref is true.
        let mut tight = TensorStore::with_max_bytes(16);
        let fallback = tight
            .write_f32_constant(
                "budget_inline",
                None,
                large_ty.clone(),
                large_vals.clone(),
                ConstantWriteOptions::default(),
            )
            .expect("budget fallback");
        assert!(matches!(fallback, Attribute::DenseElements { .. }));
        assert!(
            tight
                .write_f32_constant(
                    "budget_forced",
                    None,
                    large_ty,
                    large_vals,
                    ConstantWriteOptions {
                        force_tensor_ref: true,
                        allow_overwrite_existing: false,
                    },
                )
                .is_err()
        );
    }

    #[test]
    fn test_write_quantized_i8_constant_and_splat_f32_attr() {
        let mut store = TensorStore::new();
        let q_dtype = DType::QuantUniform {
            storage_type: Box::new(DType::I8),
            expressed_type: Box::new(DType::F32),
            scale: "0.1".to_string(),
            zero_point: 0,
        };
        let small_ty = TensorType::static_shape(&[4], q_dtype.clone());
        let large_ty = TensorType::static_shape(&[80], q_dtype);

        // Small inline QuantizedI8 stays DenseElements.
        let small_q = store
            .write_quantized_i8_constant(
                "small_q",
                None,
                small_ty.clone(),
                vec![1, -2, 3, -4],
                0.1,
                0,
                ConstantWriteOptions::default(),
            )
            .expect("small q");
        assert!(matches!(small_q, Attribute::DenseElements { .. }));

        // Large inline QuantizedI8 promotes to TensorRef with QuantizedI8 backing.
        let large_data: Vec<i8> = (0..80).map(|i| (i % 17) as i8 - 8).collect();
        let promoted_q = store
            .write_quantized_i8_constant(
                "large_q",
                None,
                large_ty.clone(),
                large_data.clone(),
                0.1,
                0,
                ConstantWriteOptions::default(),
            )
            .expect("promote q");
        let q_key = match &promoted_q {
            Attribute::TensorRef { key, .. } => key.clone(),
            other => panic!("expected TensorRef, got {other:?}"),
        };
        assert!(matches!(
            store.get(&q_key).map(|e| &e.backing),
            Some(TensorBacking::QuantizedI8 { .. })
        ));
        assert_eq!(
            store.resolve_i8_attr(&promoted_q, 80).expect("resolve q"),
            large_data
        );

        // ExternalFile TensorRef is not overwritten in place by QuantizedI8 writeback.
        let ext_ref = Attribute::TensorRef {
            key: "ext_q".to_string(),
            ty: small_ty.clone(),
        };
        store.insert(TensorEntry {
            name: "ext_q".to_string(),
            ty: small_ty.clone(),
            backing: TensorBacking::ExternalFile {
                path: PathBuf::from("ext_q.safetensors"),
                offset: 0,
                length: 16,
            },
        });
        let ext_q = store
            .write_quantized_i8_constant(
                "ext_q",
                Some(&ext_ref),
                small_ty,
                vec![5, 6, 7, 8],
                0.1,
                0,
                ConstantWriteOptions {
                    force_tensor_ref: false,
                    allow_overwrite_existing: true,
                },
            )
            .expect("cow ext q");
        match &ext_q {
            Attribute::TensorRef { key, .. } => assert_ne!(key, "ext_q"),
            other => panic!("expected TensorRef, got {other:?}"),
        }
        assert!(matches!(
            store.get("ext_q").map(|e| &e.backing),
            Some(TensorBacking::ExternalFile { .. })
        ));

        // Budget fallback for inline QuantizedI8 promotion, error on forced TensorRef.
        let mut tiny = TensorStore::with_max_bytes(16);
        let fallback_q = tiny
            .write_quantized_i8_constant(
                "tiny_q",
                None,
                large_ty.clone(),
                large_data.clone(),
                0.1,
                0,
                ConstantWriteOptions::default(),
            )
            .expect("tiny fallback q");
        assert!(matches!(fallback_q, Attribute::DenseElements { .. }));
        assert!(
            tiny.write_quantized_i8_constant(
                "tiny_q_ref",
                None,
                large_ty,
                large_data,
                0.1,
                0,
                ConstantWriteOptions {
                    force_tensor_ref: true,
                    allow_overwrite_existing: false,
                },
            )
            .is_err()
        );

        // Scalar splat helper emits compact MLIR syntax and round-trips through parse_mlir.
        let big_ty = TensorType::static_shape(&[1024, 1024], DType::F32);
        let splat = TensorStore::splat_f32_attr(big_ty, 0.375);
        assert_eq!(splat.as_splat_f64(), Some(0.375));
        match &splat {
            Attribute::DenseElements { raw_literal, .. } => {
                assert_eq!(raw_literal.as_ref(), "0.375");
            }
            other => panic!("expected DenseElements splat, got {other:?}"),
        }
        let mlir = "module @splat_rt {\n  func.func @main() -> tensor<1024x1024xf32> {\n    \
                    %c = stablehlo.constant dense<0.375> : tensor<1024x1024xf32>\n    \
                    func.return %c : tensor<1024x1024xf32>\n  }\n}";
        let parsed = crate::parse_mlir(mlir).expect("parse splat mlir");
        let const_op = parsed
            .ops
            .values()
            .find(|op| op.is_op("stablehlo", "constant"))
            .expect("constant op");
        assert_eq!(
            const_op.attributes.get("value"),
            Some(&splat),
            "splat attribute must round-trip identically through parse_mlir"
        );
    }

    #[test]
    fn test_load_safetensors_path_dispatches_single_and_sharded() {
        let dir =
            std::env::temp_dir().join(format!("castforge_ts_load_path_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let ty = TensorType::static_shape(&[2], DType::F32);
        let mut s1 = TensorStore::new();
        s1.insert(TensorEntry::from_f32("w0", ty.clone(), vec![1.0, 2.0]));
        let shard0 = dir.join("model-00001-of-00002.safetensors");
        s1.save_safetensors_file(&shard0).expect("save shard0");

        let mut s2 = TensorStore::new();
        s2.insert(TensorEntry::from_f32("w1", ty, vec![3.0, 4.0]));
        let shard1 = dir.join("model-00002-of-00002.safetensors");
        s2.save_safetensors_file(&shard1).expect("save shard1");

        let index_path = dir.join("model.safetensors.index.json");
        std::fs::write(
            &index_path,
            concat!(
                r#"{"metadata":{},"weight_map":{"#,
                r#""w0":"model-00001-of-00002.safetensors","#,
                r#""w1":"model-00002-of-00002.safetensors"}}"#,
            ),
        )
        .expect("write index");

        let mut single = TensorStore::new();
        assert_eq!(single.load_safetensors_path(&shard0).expect("single"), 1);
        assert_eq!(
            single.get("w0").expect("w0").to_f32_vec().expect("w0 f32"),
            vec![1.0, 2.0]
        );

        let mut sharded = TensorStore::new();
        assert_eq!(
            sharded.load_safetensors_path(&index_path).expect("sharded"),
            2
        );
        assert_eq!(
            sharded.get("w0").expect("w0").to_f32_vec().expect("w0 f32"),
            vec![1.0, 2.0]
        );
        assert_eq!(
            sharded.get("w1").expect("w1").to_f32_vec().expect("w1 f32"),
            vec![3.0, 4.0]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_load_safetensors_lazy_file_quantized_i8_and_resolve_i8_parity() {
        let mut src = TensorStore::new();
        let q_ty = TensorType::new(
            vec![Dim::Static(2), Dim::Static(2)],
            DType::QuantUniform {
                storage_type: Box::new(DType::I8),
                expressed_type: Box::new(DType::F32),
                scale: "0.25".to_string(),
                zero_point: -2,
            },
        );
        src.insert(TensorEntry {
            name: "w_q".to_string(),
            ty: q_ty.clone(),
            backing: TensorBacking::QuantizedI8 {
                data: vec![-4, 0, 2, 6],
                scale: 0.25,
                zero_point: -2,
            },
        });
        let plain_ty = TensorType::new(vec![Dim::Static(2)], DType::I8);
        src.insert(TensorEntry {
            name: "w_plain".to_string(),
            ty: plain_ty.clone(),
            backing: TensorBacking::InMemory(vec![(-3i8) as u8, 5u8]),
        });

        let path = std::env::temp_dir().join(format!(
            "castforge_lazy_q_i8_{}.safetensors",
            std::process::id()
        ));
        src.save_safetensors_file(&path).expect("save safetensors");

        let mut eager = TensorStore::new();
        assert_eq!(eager.load_safetensors_file(&path).expect("eager load"), 2);
        let mut lazy = TensorStore::new();
        assert_eq!(
            lazy.load_safetensors_lazy_file(&path).expect("lazy load"),
            2
        );

        assert_eq!(lazy.materialized_bytes(), 0);
        assert!(matches!(
            lazy.get("w_q").expect("lazy w_q").backing,
            TensorBacking::ExternalFile { .. }
        ));
        assert!(matches!(
            lazy.get("w_plain").expect("lazy w_plain").backing,
            TensorBacking::ExternalFile { .. }
        ));
        assert_eq!(
            lazy.get("w_q").expect("lazy w_q").ty,
            eager.get("w_q").expect("eager w_q").ty
        );
        assert_eq!(
            lazy.get("w_plain").expect("lazy w_plain").ty,
            eager.get("w_plain").expect("eager w_plain").ty
        );

        let q_attr = Attribute::TensorRef {
            key: "w_q".to_string(),
            ty: q_ty,
        };
        assert_eq!(
            lazy.resolve_i8_attr(&q_attr, 4),
            eager.resolve_i8_attr(&q_attr, 4)
        );
        assert_eq!(lazy.resolve_i8_attr(&q_attr, 4), Some(vec![-4, 0, 2, 6]));
        assert_eq!(lazy.resolve_i8_attr(&q_attr, 3), None);
        assert_eq!(
            lazy.resolve_f32_attr(&q_attr, 4),
            eager.resolve_f32_attr(&q_attr, 4)
        );
        assert_eq!(
            lazy.get("w_q")
                .expect("lazy w_q")
                .to_f32_vec()
                .expect("lazy to_f32_vec"),
            eager
                .get("w_q")
                .expect("eager w_q")
                .to_f32_vec()
                .expect("eager to_f32_vec")
        );

        let plain_attr = Attribute::TensorRef {
            key: "w_plain".to_string(),
            ty: plain_ty,
        };
        assert_eq!(
            lazy.resolve_i8_attr(&plain_attr, 2),
            eager.resolve_i8_attr(&plain_attr, 2)
        );
        assert_eq!(lazy.resolve_i8_attr(&plain_attr, 2), Some(vec![-3, 5]));

        let roundtrip_bytes = lazy.to_safetensors_bytes().expect("lazy export");
        let reloaded =
            TensorStore::from_safetensors_bytes(&roundtrip_bytes).expect("reload export");
        assert_eq!(
            reloaded.get("w_q").expect("reloaded w_q").ty,
            eager.get("w_q").expect("eager w_q").ty
        );
        assert_eq!(
            reloaded.resolve_i8_attr(&q_attr, 4),
            Some(vec![-4, 0, 2, 6])
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn tensor_entry_storage_helpers_cover_all_backings() {
        let q4_ty = TensorType::new(vec![Dim::Static(1), Dim::Static(256)], DType::F32);
        let q4_mem = TensorEntry {
            name: "q4_mem".to_string(),
            ty: q4_ty.clone(),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: crate::GgmlType::Q4_K,
                storage: GgmlBlockStorage::InMemory(vec![0u8; 144]),
            },
        };
        assert_eq!(q4_mem.storage_bytes(), 144);
        assert_eq!(q4_mem.storage_dtype_label(), "Q4_K");

        let q4_ext = TensorEntry {
            name: "q4_ext".to_string(),
            ty: q4_ty,
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: crate::GgmlType::Q4_K,
                storage: GgmlBlockStorage::ExternalFile {
                    path: PathBuf::from("model.gguf"),
                    offset: 64,
                    length: 144,
                },
            },
        };
        assert_eq!(q4_ext.storage_bytes(), 144);
        assert_eq!(q4_ext.storage_dtype_label(), "Q4_K");

        let qi8 = TensorEntry {
            name: "qi8".to_string(),
            ty: TensorType::new(vec![Dim::Static(8)], DType::I8),
            backing: TensorBacking::QuantizedI8 {
                data: vec![1i8; 8],
                scale: 0.25,
                zero_point: 0,
            },
        };
        assert_eq!(qi8.storage_bytes(), 8);
        assert_eq!(qi8.storage_dtype_label(), "i8");

        let ext_f16 = TensorEntry {
            name: "ext_f16".to_string(),
            ty: TensorType::new(vec![Dim::Static(4)], DType::F16),
            backing: TensorBacking::ExternalFile {
                path: PathBuf::from("weights.safetensors"),
                offset: 128,
                length: 8,
            },
        };
        assert_eq!(ext_f16.storage_bytes(), 8);
        assert_eq!(ext_f16.storage_dtype_label(), "f16");

        let f32_entry = TensorEntry::from_f32(
            "f32_w",
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        );
        assert_eq!(f32_entry.storage_bytes(), 16);
        assert_eq!(f32_entry.storage_dtype_label(), "f32");

        let splat_entry = TensorEntry::from_splat_f32(
            "splat_w",
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            1.0,
        );
        assert_eq!(splat_entry.storage_bytes(), 16);
        assert_eq!(splat_entry.storage_dtype_label(), "f32");
    }

    #[test]
    fn load_safetensors_path_indexes_single_and_sharded_files() {
        let dir =
            std::env::temp_dir().join(format!("castforge_auto_lazy_st_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let single_path = dir.join("single.safetensors");
        let mut src = TensorStore::new();
        src.insert(TensorEntry::from_f32(
            "w0",
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        ));
        src.save_safetensors_file(&single_path)
            .expect("save single safetensors");

        let mut single_store = TensorStore::new();
        let count = single_store
            .load_safetensors_path(&single_path)
            .expect("auto lazy single");
        assert_eq!(count, 1);
        assert_eq!(single_store.materialized_bytes(), 0);
        assert!(matches!(
            single_store.get("w0").map(|e| &e.backing),
            Some(TensorBacking::ExternalFile { length: 16, .. })
        ));

        let index_path = dir.join("model.safetensors.index.json");
        std::fs::write(&index_path, r#"{"weight_map":{"w0":"single.safetensors"}}"#)
            .expect("write sharded index");
        let mut sharded_store = TensorStore::new();
        let sharded_count = sharded_store
            .load_safetensors_path(&index_path)
            .expect("auto lazy sharded");
        assert_eq!(sharded_count, 1);
        assert_eq!(sharded_store.materialized_bytes(), 0);
        assert!(matches!(
            sharded_store.get("w0").map(|e| &e.backing),
            Some(TensorBacking::ExternalFile { length: 16, .. })
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn try_resolve_attr_surfaces_ggml_io_mismatch_and_budget_errors() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_try_resolve_errors_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let missing_path = dir.join("missing_weights.bin");
        let truncated_path = dir.join("truncated_weights.bin");
        std::fs::write(&truncated_path, [1u8, 2u8]).expect("write truncated file");

        let f32_ty = TensorType::new(vec![Dim::Static(4)], DType::F32);
        let i8_ty = TensorType::new(vec![Dim::Static(4)], DType::I8);
        let q256_ty = TensorType::new(vec![Dim::Static(256)], DType::F32);

        let mut store = TensorStore::with_max_bytes(64);
        store.insert(TensorEntry {
            name: "w_iq4_xs".to_string(),
            ty: q256_ty.clone(),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: crate::GgmlType::IQ4_XS,
                storage: GgmlBlockStorage::InMemory(vec![0u8; 136]),
            },
        });
        store.insert(TensorEntry {
            name: "w_tq1_0".to_string(),
            ty: q256_ty.clone(),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: crate::GgmlType::TQ1_0,
                storage: GgmlBlockStorage::InMemory(vec![0u8; 54]),
            },
        });
        store.insert(TensorEntry {
            name: "w_iq4_xs_trunc".to_string(),
            ty: q256_ty.clone(),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: crate::GgmlType::IQ4_XS,
                storage: GgmlBlockStorage::InMemory(vec![0u8; 135]),
            },
        });
        store.insert(TensorEntry {
            name: "w_tq1_0_trunc".to_string(),
            ty: q256_ty.clone(),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: crate::GgmlType::TQ1_0,
                storage: GgmlBlockStorage::InMemory(vec![0u8; 53]),
            },
        });
        store.insert(TensorEntry {
            name: "w_missing_f32".to_string(),
            ty: f32_ty.clone(),
            backing: TensorBacking::ExternalFile {
                path: missing_path.clone(),
                offset: 0,
                length: 16,
            },
        });
        store.insert(TensorEntry {
            name: "w_trunc_f32".to_string(),
            ty: f32_ty.clone(),
            backing: TensorBacking::ExternalFile {
                path: truncated_path.clone(),
                offset: 0,
                length: 16,
            },
        });
        store.insert(TensorEntry {
            name: "w_missing_i8".to_string(),
            ty: i8_ty.clone(),
            backing: TensorBacking::ExternalFile {
                path: missing_path.clone(),
                offset: 0,
                length: 4,
            },
        });
        store.insert(TensorEntry {
            name: "w_trunc_i8".to_string(),
            ty: i8_ty.clone(),
            backing: TensorBacking::ExternalFile {
                path: truncated_path.clone(),
                offset: 0,
                length: 4,
            },
        });
        store.insert(TensorEntry {
            name: "w_bad_raw".to_string(),
            ty: f32_ty.clone(),
            backing: TensorBacking::InMemory(vec![0u8; 3]),
        });
        store.insert(TensorEntry {
            name: "w_symbolic".to_string(),
            ty: f32_ty.clone(),
            backing: TensorBacking::Symbolic,
        });
        store.insert(TensorEntry::from_splat_f32(
            "w_big_splat",
            q256_ty.clone(),
            1.0,
        ));

        // 1a. Valid IQ4_XS and TQ1_0 blocks resolve cleanly to f32.
        for key in ["w_iq4_xs", "w_tq1_0"] {
            let attr = Attribute::TensorRef {
                key: key.to_string(),
                ty: q256_ty.clone(),
            };
            let vals = store
                .try_resolve_f32_attr(&attr, 256)
                .expect("valid IQ/TQ must resolve")
                .expect("valid IQ/TQ must return Some");
            assert_eq!(vals.len(), 256);
        }

        // 1b. Truncated IQ4_XS and TQ1_0 payloads still return GgmlDecode with key and type.
        for (key, expected_ty) in [("w_iq4_xs_trunc", "IQ4_XS"), ("w_tq1_0_trunc", "TQ1_0")] {
            let attr = Attribute::TensorRef {
                key: key.to_string(),
                ty: q256_ty.clone(),
            };
            let err = store
                .try_resolve_f32_attr(&attr, 256)
                .expect_err("truncated IQ/TQ must return Err");
            assert!(matches!(err, TensorResolveError::GgmlDecode { .. }));
            let msg = err.to_string();
            assert!(msg.contains(key), "missing key in: {msg}");
            assert!(msg.contains(expected_ty), "missing GGML type in: {msg}");
            assert!(store.resolve_f32_attr(&attr, 256).is_none());
        }

        // 2. Missing and truncated external files return ExternalIo with path and OS error.
        for (key, expected_path, is_i8) in [
            ("w_missing_f32", &missing_path, false),
            ("w_trunc_f32", &truncated_path, false),
            ("w_missing_i8", &missing_path, true),
            ("w_trunc_i8", &truncated_path, true),
        ] {
            let attr = Attribute::TensorRef {
                key: key.to_string(),
                ty: if is_i8 { i8_ty.clone() } else { f32_ty.clone() },
            };
            let err = if is_i8 {
                store
                    .try_resolve_i8_attr(&attr, 4)
                    .expect_err("broken i8 external file must fail")
            } else {
                store
                    .try_resolve_f32_attr(&attr, 4)
                    .expect_err("broken f32 external file must fail")
            };
            assert!(matches!(err, TensorResolveError::ExternalIo { .. }));
            let msg = err.to_string();
            let path_s = expected_path.display().to_string();
            assert!(msg.contains(key), "missing key in: {msg}");
            assert!(msg.contains(&path_s), "missing path in: {msg}");
        }

        // 3. Raw byte decode mismatch returns RawDecodeMismatch.
        let bad_raw_attr = Attribute::TensorRef {
            key: "w_bad_raw".to_string(),
            ty: f32_ty.clone(),
        };
        assert!(matches!(
            store.try_resolve_f32_attr(&bad_raw_attr, 4),
            Err(TensorResolveError::RawDecodeMismatch { .. })
        ));
        assert!(matches!(
            store.try_resolve_i8_attr(&bad_raw_attr, 4),
            Err(TensorResolveError::RawDecodeMismatch { .. })
        ));

        // 4. Budget exceeded returns BudgetExceeded for both f32 and i8.
        let big_splat_attr = Attribute::TensorRef {
            key: "w_big_splat".to_string(),
            ty: q256_ty,
        };
        assert!(matches!(
            store.try_resolve_f32_attr(&big_splat_attr, 256),
            Err(TensorResolveError::BudgetExceeded { .. })
        ));
        assert!(matches!(
            store.try_resolve_i8_attr(&big_splat_attr, 256),
            Err(TensorResolveError::BudgetExceeded { .. })
        ));

        // 5. Absent key and Symbolic return Ok(None).
        let absent_attr = Attribute::TensorRef {
            key: "does_not_exist".to_string(),
            ty: f32_ty.clone(),
        };
        assert_eq!(
            store
                .try_resolve_f32_attr(&absent_attr, 4)
                .expect("absent key is Ok(None)"),
            None
        );
        assert_eq!(
            store
                .try_resolve_i8_attr(&absent_attr, 4)
                .expect("absent i8 key is Ok(None)"),
            None
        );
        let sym_attr = Attribute::TensorRef {
            key: "w_symbolic".to_string(),
            ty: f32_ty,
        };
        assert_eq!(
            store
                .try_resolve_f32_attr(&sym_attr, 4)
                .expect("symbolic is Ok(None)"),
            None
        );

        // 6. GGUF export preserves external I/O errors when resolving float tensors for encoding.
        let mut ext_mod = crate::Module::new(Some("ext_export".to_string()));
        ext_mod.tensor_store.insert(TensorEntry {
            name: "w_missing_gguf".to_string(),
            ty: TensorType::new(vec![Dim::Static(32)], DType::F32),
            backing: TensorBacking::ExternalFile {
                path: missing_path.clone(),
                offset: 0,
                length: 128,
            },
        });
        let export_err =
            crate::formats::gguf::export_gguf_bytes_with_target(&ext_mod, crate::GgmlType::Q8_0)
                .expect_err("GGUF export of missing external file must surface I/O error");
        let export_msg = export_err.to_string();
        assert!(export_msg.contains("w_missing_gguf"), "got: {export_msg}");
        assert!(
            export_msg.contains(&missing_path.display().to_string()),
            "got: {export_msg}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tensor_store_resolves_iq_and_tq_and_exports_safetensors() {
        let specs: [(&str, crate::GgmlType, usize, usize); 5] = [
            ("w_iq4_xs", crate::GgmlType::IQ4_XS, 256, 136),
            ("w_iq4_nl", crate::GgmlType::IQ4_NL, 32, 18),
            ("w_iq3_s", crate::GgmlType::IQ3_S, 256, 110),
            ("w_tq1_0", crate::GgmlType::TQ1_0, 256, 54),
            ("w_tq2_0", crate::GgmlType::TQ2_0, 256, 66),
        ];

        let mut store = TensorStore::new();
        let mut expected_map = std::collections::HashMap::new();
        for (idx, &(name, ggml_type, num_elems, byte_len)) in specs.iter().enumerate() {
            let mut raw = vec![0u8; byte_len];
            for (i, slot) in raw.iter_mut().enumerate() {
                *slot = ((i * 13 + idx * 29 + 7) & 0xff) as u8;
            }
            let d_le = 0x3800u16.to_le_bytes(); // 0.5f32
            match ggml_type {
                crate::GgmlType::TQ1_0 => {
                    for b in &mut raw[0..48] {
                        *b %= 243;
                    }
                    for b in &mut raw[48..52] {
                        *b %= 81;
                    }
                    raw[52..54].copy_from_slice(&d_le);
                }
                crate::GgmlType::TQ2_0 => {
                    raw[64..66].copy_from_slice(&d_le);
                }
                _ => {
                    raw[0..2].copy_from_slice(&d_le);
                }
            }
            let decoded = crate::formats::gguf::decode_ggml_blocks(&raw, num_elems, ggml_type)
                .expect("decode reference");
            expected_map.insert(name, decoded);

            let ty = TensorType::new(vec![Dim::Static(num_elems as i64)], DType::F32);
            store.insert(TensorEntry {
                name: name.to_string(),
                ty,
                backing: TensorBacking::QuantizedBlocks {
                    ggml_type,
                    storage: GgmlBlockStorage::InMemory(raw),
                },
            });
        }

        // Resolve each tensor directly via TensorStore.
        for &(name, _, num_elems, _) in &specs {
            let ty = TensorType::new(vec![Dim::Static(num_elems as i64)], DType::F32);
            let attr = Attribute::TensorRef {
                key: name.to_string(),
                ty,
            };
            let resolved = store
                .try_resolve_f32_attr(&attr, num_elems)
                .expect("resolve IQ/TQ attr")
                .expect("IQ/TQ attr present");
            assert_eq!(resolved, expected_map[name]);
        }

        // Export all 5 IQ/TQ tensors to SafeTensors and reload as F32.
        let st_bytes = store
            .to_safetensors_bytes()
            .expect("export IQ/TQ store to SafeTensors");
        let reloaded =
            TensorStore::from_safetensors_bytes(&st_bytes).expect("reload exported SafeTensors");
        for &(name, _, _, _) in &specs {
            let entry = reloaded.get(name).expect("reloaded tensor present");
            let vals = entry.to_f32_vec().expect("reloaded f32 values");
            assert_eq!(vals, expected_map[name]);
        }
    }

    #[test]
    fn test_stream_external_slice_chunked() {
        struct RecordingWriter {
            buf: Vec<u8>,
            max_write_len: usize,
            write_calls: usize,
        }
        impl std::io::Write for RecordingWriter {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.max_write_len = self.max_write_len.max(data.len());
                self.write_calls += 1;
                self.buf.extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "castforge_stream_ext_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let src_path = dir.join("weights.bin");

        // 200 KiB payload (> 3 chunks of 64 KiB) with a 137-byte leading prefix.
        let prefix_len = 137usize;
        let payload_len = 200 * 1024usize;
        let mut full = vec![0xAAu8; prefix_len];
        for i in 0..payload_len {
            full.push(((i * 31 + 7) & 0xFF) as u8);
        }
        std::fs::write(&src_path, &full).expect("write source file");

        let mut recorder = RecordingWriter {
            buf: Vec::new(),
            max_write_len: 0,
            write_calls: 0,
        };
        let copied = TensorStore::stream_external_slice(
            &src_path,
            prefix_len as u64,
            payload_len as u64,
            &mut recorder,
        )
        .expect("stream external slice");
        assert_eq!(copied, payload_len as u64);
        assert_eq!(recorder.buf.len(), payload_len);
        assert_eq!(recorder.buf, full[prefix_len..]);
        assert!(
            recorder.max_write_len <= 64 * 1024,
            "expected chunked writes <= 64 KiB, got {}",
            recorder.max_write_len
        );
        assert!(
            recorder.write_calls >= 4,
            "expected multiple chunked writes, got {}",
            recorder.write_calls
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_write_constant_inline_collision_and_budget_safety() {
        let ty4 = TensorType::new(vec![Dim::Static(4)], DType::F32);
        let ty4_i8 = TensorType::new(vec![Dim::Static(4)], DType::I8);
        let inline_old = Attribute::DenseElements {
            ty: ty4.clone(),
            raw_literal: Arc::from("dense<1.0>"),
        };
        let inline_old_i8 = Attribute::DenseElements {
            ty: ty4_i8.clone(),
            raw_literal: Arc::from("dense<1>"),
        };

        // 1. ExternalFile, QuantizedBlocks, and F32Data collision checks.
        let mut store = TensorStore::new();
        let ext_entry = TensorEntry {
            name: "ext_w".to_string(),
            ty: ty4.clone(),
            backing: TensorBacking::ExternalFile {
                path: PathBuf::from("weights.safetensors"),
                offset: 0,
                length: 16,
            },
        };
        store.insert(ext_entry.clone());

        let qblk_entry = TensorEntry {
            name: "qblk_w".to_string(),
            ty: ty4.clone(),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: crate::GgmlType::Q4_0,
                storage: GgmlBlockStorage::InMemory(vec![0u8; 18]),
            },
        };
        store.insert(qblk_entry.clone());

        let f32_entry = TensorEntry::from_f32("shared_w".to_string(), ty4.clone(), vec![1.0; 4]);
        store.insert(f32_entry.clone());

        let overwrite = ConstantWriteOptions {
            force_tensor_ref: false,
            allow_overwrite_existing: true,
        };
        let no_overwrite = ConstantWriteOptions {
            force_tensor_ref: false,
            allow_overwrite_existing: false,
        };

        // Inline write_f32_constant must never clobber ExternalFile or QuantizedBlocks.
        for key in ["ext_w", "qblk_w"] {
            let attr = store
                .write_f32_constant(key, Some(&inline_old), ty4.clone(), vec![2.0; 4], overwrite)
                .expect("inline f32 fallback");
            assert!(matches!(attr, Attribute::DenseElements { .. }));
        }
        assert_eq!(store.get("ext_w"), Some(&ext_entry));
        assert_eq!(store.get("qblk_w"), Some(&qblk_entry));

        // Inline write_f32_constant must not clobber F32Data when old_attr is None or
        // allow_overwrite_existing is false.
        store
            .write_f32_constant("shared_w", None, ty4.clone(), vec![9.0; 4], overwrite)
            .expect("old_attr None");
        assert_eq!(store.get("shared_w"), Some(&f32_entry));
        store
            .write_f32_constant(
                "shared_w",
                Some(&inline_old),
                ty4.clone(),
                vec![9.0; 4],
                no_overwrite,
            )
            .expect("allow_overwrite false");
        assert_eq!(store.get("shared_w"), Some(&f32_entry));

        // Same guarantees for write_quantized_i8_constant.
        for key in ["ext_w", "qblk_w"] {
            let attr = store
                .write_quantized_i8_constant(
                    key,
                    Some(&inline_old_i8),
                    ty4_i8.clone(),
                    vec![7; 4],
                    0.5,
                    0,
                    overwrite,
                )
                .expect("inline i8 fallback");
            assert!(matches!(attr, Attribute::DenseElements { .. }));
        }
        assert_eq!(store.get("ext_w"), Some(&ext_entry));
        assert_eq!(store.get("qblk_w"), Some(&qblk_entry));
        store
            .write_quantized_i8_constant(
                "shared_w",
                None,
                ty4_i8.clone(),
                vec![7; 4],
                0.5,
                0,
                overwrite,
            )
            .expect("i8 old_attr None");
        assert_eq!(store.get("shared_w"), Some(&f32_entry));
        store
            .write_quantized_i8_constant(
                "shared_w",
                Some(&inline_old_i8),
                ty4_i8,
                vec![7; 4],
                0.5,
                0,
                no_overwrite,
            )
            .expect("i8 allow_overwrite false");
        assert_eq!(store.get("shared_w"), Some(&f32_entry));

        // Explicit inline update with old_attr + allow_overwrite_existing updates F32Data in place.
        store
            .write_f32_constant(
                "shared_w",
                Some(&inline_old),
                ty4.clone(),
                vec![3.0; 4],
                overwrite,
            )
            .expect("explicit overwrite");
        assert_eq!(
            store.get("shared_w").map(|e| &e.backing),
            Some(&TensorBacking::F32Data(vec![3.0; 4]))
        );

        // 2. Budget fallback: small max_bytes prevents inline mirror from exceeding budget.
        let mut budget_store = TensorStore::with_max_bytes(16);
        budget_store
            .try_insert(TensorEntry::from_f32("k".to_string(), ty4, vec![1.0; 4]))
            .expect("fits in 16 bytes");
        let ty8 = TensorType::new(vec![Dim::Static(8)], DType::F32);
        let attr = budget_store
            .write_f32_constant("k", Some(&inline_old), ty8, vec![5.0; 8], overwrite)
            .expect("falls back to inline DenseElements");
        assert!(matches!(attr, Attribute::DenseElements { .. }));
        assert!(budget_store.materialized_bytes() <= 16);
        assert_eq!(
            budget_store.get("k").map(|e| &e.backing),
            Some(&TensorBacking::F32Data(vec![1.0; 4]))
        );
    }

    #[test]
    fn test_try_resolve_f32_attr_cow_borrows_f32_and_covers_variants() {
        let mut store = TensorStore::with_max_bytes(128);
        let f32_ty = TensorType::new(vec![Dim::Static(4)], DType::F32);
        let big_ty = TensorType::new(vec![Dim::Static(64)], DType::F32);

        store.insert(TensorEntry::from_f32(
            "w_dense",
            f32_ty.clone(),
            vec![1.0, -2.5, 0.0, 3.25],
        ));
        store.insert(TensorEntry::from_splat_f32("w_splat", f32_ty.clone(), 0.75));
        store.insert(TensorEntry::from_splat_f32(
            "w_big_splat",
            big_ty.clone(),
            1.0,
        ));
        store.insert(TensorEntry {
            name: "w_q8".to_string(),
            ty: f32_ty.clone(),
            backing: TensorBacking::QuantizedI8 {
                data: vec![-2, 0, 4, 8],
                scale: 0.5,
                zero_point: 0,
            },
        });
        store.insert(TensorEntry {
            name: "w_sym".to_string(),
            ty: f32_ty.clone(),
            backing: TensorBacking::Symbolic,
        });

        // 1. F32Data returns Cow::Borrowed pointing to the exact backing slice.
        let dense_attr = Attribute::TensorRef {
            key: "w_dense".to_string(),
            ty: f32_ty.clone(),
        };
        let resolved = store
            .try_resolve_f32_attr_cow(&dense_attr, 4)
            .expect("resolve F32Data")
            .expect("present");
        assert!(
            matches!(resolved, Cow::Borrowed(_)),
            "expected Cow::Borrowed for TensorBacking::F32Data"
        );
        let backing_ptr = store
            .get("w_dense")
            .and_then(TensorEntry::as_f32_slice)
            .expect("backing slice")
            .as_ptr();
        assert_eq!(resolved.as_ptr(), backing_ptr);
        assert_eq!(resolved.as_ref(), &[1.0, -2.5, 0.0, 3.25]);

        // 2. Inline DenseElements returns Cow::Owned and enforces budget.
        let inline_attr = Attribute::DenseElements {
            raw_literal: Arc::from("[1.0, 2.0, 3.0, 4.0]"),
            ty: f32_ty.clone(),
        };
        let inline = store
            .try_resolve_f32_attr_cow(&inline_attr, 4)
            .expect("resolve inline")
            .expect("present");
        assert!(matches!(inline, Cow::Owned(_)));
        assert_eq!(inline.as_ref(), &[1.0, 2.0, 3.0, 4.0]);
        assert!(matches!(
            store.try_resolve_f32_attr_cow(&inline_attr, 64),
            Err(TensorResolveError::BudgetExceeded { .. })
        ));

        // 3. SplatF32 returns Cow::Owned within budget and BudgetExceeded above budget.
        let splat_attr = Attribute::TensorRef {
            key: "w_splat".to_string(),
            ty: f32_ty.clone(),
        };
        let splat = store
            .try_resolve_f32_attr_cow(&splat_attr, 4)
            .expect("resolve splat")
            .expect("present");
        assert!(matches!(splat, Cow::Owned(_)));
        assert_eq!(splat.as_ref(), &[0.75, 0.75, 0.75, 0.75]);

        let big_splat_attr = Attribute::TensorRef {
            key: "w_big_splat".to_string(),
            ty: big_ty,
        };
        assert!(matches!(
            store.try_resolve_f32_attr_cow(&big_splat_attr, 64),
            Err(TensorResolveError::BudgetExceeded { .. })
        ));

        // 4. QuantizedI8 dequantizes into Cow::Owned.
        let q8_attr = Attribute::TensorRef {
            key: "w_q8".to_string(),
            ty: f32_ty.clone(),
        };
        let q8 = store
            .try_resolve_f32_attr_cow(&q8_attr, 4)
            .expect("resolve quantized")
            .expect("present");
        assert!(matches!(q8, Cow::Owned(_)));
        assert_eq!(q8.as_ref(), &[-1.0, 0.0, 2.0, 4.0]);

        // 5. Symbolic and absent keys return Ok(None).
        let sym_attr = Attribute::TensorRef {
            key: "w_sym".to_string(),
            ty: f32_ty.clone(),
        };
        assert_eq!(
            store
                .try_resolve_f32_attr_cow(&sym_attr, 4)
                .expect("symbolic"),
            None
        );
        let absent_attr = Attribute::TensorRef {
            key: "missing".to_string(),
            ty: f32_ty,
        };
        assert_eq!(
            store
                .try_resolve_f32_attr_cow(&absent_attr, 4)
                .expect("absent"),
            None
        );
    }

    #[test]
    fn test_iterative_write_nd_indexed_and_high_rank() {
        // 0-D / empty / splat / 1-D / 2-D / 3-D / unit-dim cases
        assert_eq!(format_dense_f32_literal(&[], &[]), "0.0");
        assert_eq!(format_dense_f32_literal(&[1.5], &[]), "[1.5]");
        assert_eq!(
            format_dense_f32_literal(&[2.0, 2.0, 2.0], &[Dim::Static(3)]),
            "2.0"
        );
        assert_eq!(
            format_dense_f32_literal(&[1.0, 2.0, 3.0], &[Dim::Static(3)]),
            "[1.0, 2.0, 3.0]"
        );
        assert_eq!(
            format_dense_f32_literal(&[1.0, 2.0, 3.0, 4.0], &[Dim::Static(2), Dim::Static(2)]),
            "[[1.0, 2.0], [3.0, 4.0]]"
        );
        assert_eq!(
            format_dense_f32_literal(
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                &[
                    Dim::Static(1),
                    Dim::Static(2),
                    Dim::Static(1),
                    Dim::Static(3)
                ]
            ),
            "[[[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]]]"
        );
        assert_eq!(
            format_dense_i8_literal(&[1, 2], &[Dim::Static(2), Dim::Static(1)]),
            "[[1], [2]]"
        );
        assert_eq!(format_dense_i8_literal(&[5, 5], &[Dim::Static(2)]), "5");

        // Zero-sized dimensions and overflow must not panic.
        let mut out = String::new();
        write_nd_indexed(
            &mut out,
            0,
            &[Dim::Static(2), Dim::Static(0), Dim::Static(3)],
            0,
            &mut |o, idx| o.push_str(&idx.to_string()),
        );
        assert_eq!(out, "[]");

        out.clear();
        write_nd_indexed(
            &mut out,
            0,
            &[Dim::Static(0), Dim::Static(3)],
            0,
            &mut |o, idx| o.push_str(&idx.to_string()),
        );
        assert_eq!(out, "[]");

        out.clear();
        write_nd_indexed(
            &mut out,
            2,
            &[Dim::Static(i64::MAX), Dim::Static(3)],
            0,
            &mut |o, idx| o.push_str(if idx == 0 { "1" } else { "2" }),
        );
        assert_eq!(out, "[1, 2]");

        // High-rank tensor (rank 50_001) must format iteratively without stack overflow.
        let mut high_dim_enums = vec![Dim::Static(1); 50_000];
        high_dim_enums.push(Dim::Static(2));
        let mut streamed = String::new();
        write_nd_indexed(&mut streamed, 2, &high_dim_enums, 0, &mut |out, idx| {
            out.push_str(if idx == 0 { "1" } else { "2" });
        });
        assert!(streamed.starts_with(&"[".repeat(50_001)));
        assert!(streamed.ends_with(&"]".repeat(50_001)));
        assert!(streamed.contains("1, 2"));
    }

    #[test]
    fn test_format_dense_f32_and_i8_literals_all_ranks_and_specials() {
        // Empty
        assert_eq!(format_dense_f32_literal(&[], &[Dim::Static(0)]), "0.0");
        assert_eq!(format_dense_i8_literal(&[], &[Dim::Static(0)]), "0");

        // 0D & 1D
        assert_eq!(format_dense_f32_literal(&[3.5], &[]), "[3.5]");
        assert_eq!(format_dense_i8_literal(&[-7], &[]), "[-7]");
        assert_eq!(
            format_dense_f32_literal(&[1.0, 2.5, -3.0], &[Dim::Static(3)]),
            "[1.0, 2.5, -3.0]"
        );
        assert_eq!(
            format_dense_i8_literal(&[i8::MIN, 0, i8::MAX], &[Dim::Static(3)]),
            "[-128, 0, 127]"
        );

        // 2D & 3D
        assert_eq!(
            format_dense_f32_literal(
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                &[Dim::Static(2), Dim::Static(3)],
            ),
            "[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]"
        );
        assert_eq!(
            format_dense_f32_literal(
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                &[Dim::Static(2), Dim::Static(2), Dim::Static(2)],
            ),
            "[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]"
        );
        assert_eq!(
            format_dense_i8_literal(
                &[1, -2, 3, -4, 5, -6, 7, -8],
                &[Dim::Static(2), Dim::Static(2), Dim::Static(2)],
            ),
            "[[[1, -2], [3, -4]], [[5, -6], [7, -8]]]"
        );

        // Dynamic shape falls back to flat 1D brackets
        assert_eq!(
            format_dense_f32_literal(&[1.0, 2.0, 3.0, 4.0], &[Dim::Dynamic, Dim::Static(2)],),
            "[1.0, 2.0, 3.0, 4.0]"
        );
        assert_eq!(
            format_dense_i8_literal(&[1, 2, 3, 4], &[Dim::Dynamic, Dim::Static(2)]),
            "[1, 2, 3, 4]"
        );

        // Splat detection
        assert_eq!(
            format_dense_f32_literal(&[2.0, 2.0, 2.0, 2.0], &[Dim::Static(2), Dim::Static(2)]),
            "2.0"
        );
        assert_eq!(
            format_dense_i8_literal(&[-5, -5, -5, -5], &[Dim::Static(2), Dim::Static(2)]),
            "-5"
        );

        // Special floats and round-trip accuracy
        let specials = [
            0.0_f32,
            -0.0_f32,
            1.0_f32,
            -42.0_f32,
            1e-5_f32,
            1e20_f32,
            f32::MIN_POSITIVE,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        let lit = format_dense_f32_literal(&specials, &[Dim::Static(specials.len() as i64)]);
        assert!(lit.contains("inf"));
        assert!(lit.contains("-inf"));
        assert!(lit.contains("NaN"));
        // Every finite formatted token must have a decimal point or exponent
        for tok in lit.trim_matches(['[', ']']).split(", ") {
            if !matches!(tok, "NaN" | "inf" | "-inf") {
                assert!(
                    tok.contains('.') || tok.contains('e') || tok.contains('E'),
                    "MLIR float literal `{tok}` missing decimal point or exponent"
                );
            }
        }
        let parsed = parse_dense_f32_literal(&lit, specials.len()).expect("round-trip parse");
        assert_eq!(parsed.len(), specials.len());
        for (a, b) in parsed.iter().zip(specials.iter()) {
            if b.is_nan() {
                assert!(a.is_nan());
            } else {
                assert_eq!(a.to_bits(), b.to_bits(), "bit mismatch for {b:?} vs {a:?}");
            }
        }
    }

    #[test]
    fn test_f8e4m3fn_exhaustive_all_256_patterns() {
        for bits in 0u8..=255u8 {
            let f = f8e4m3fn_bits_to_f32(bits);
            if bits == 0x7f || bits == 0xff {
                assert!(f.is_nan(), "expected NaN for f8E4M3FN 0x{bits:02x}");
                let enc = f32_to_f8e4m3fn_bits(f);
                assert_eq!(enc, bits, "NaN sign/encoding mismatch for 0x{bits:02x}");
            } else {
                assert!(f.is_finite(), "expected finite for f8E4M3FN 0x{bits:02x}");
                let enc = f32_to_f8e4m3fn_bits(f);
                assert_eq!(
                    enc, bits,
                    "roundtrip mismatch for f8E4M3FN 0x{bits:02x} (f32={f})"
                );
            }
        }

        // Known OCP f8E4M3FN bit patterns
        assert_eq!(f8e4m3fn_bits_to_f32(0x00).to_bits(), 0.0_f32.to_bits());
        assert_eq!(f8e4m3fn_bits_to_f32(0x80).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(f8e4m3fn_bits_to_f32(0x01), 2.0_f32.powi(-9));
        assert_eq!(f8e4m3fn_bits_to_f32(0x07), 7.0 * 2.0_f32.powi(-9));
        assert_eq!(f8e4m3fn_bits_to_f32(0x08), 2.0_f32.powi(-6));
        assert_eq!(f8e4m3fn_bits_to_f32(0x38), 1.0);
        assert_eq!(f8e4m3fn_bits_to_f32(0x3c), 1.5);
        assert_eq!(f8e4m3fn_bits_to_f32(0xbc), -1.5);
        assert_eq!(f8e4m3fn_bits_to_f32(0x7e), 448.0);
        assert_eq!(f8e4m3fn_bits_to_f32(0xfe), -448.0);

        // Round-to-nearest-even ties (normal & subnormal)
        assert_eq!(f32_to_f8e4m3fn_bits(1.0625), 0x38); // tie -> even (1.0)
        assert_eq!(f32_to_f8e4m3fn_bits(1.1875), 0x3a); // tie -> even (1.25)
        assert_eq!(f32_to_f8e4m3fn_bits(2.0_f32.powi(-10)), 0x00); // tie -> even (0.0)
        assert_eq!(f32_to_f8e4m3fn_bits(7.5 * 2.0_f32.powi(-9)), 0x08); // subnormal -> normal

        // Saturation for overflow and infinities; NaN -> 0x7F/0xFF
        assert_eq!(f32_to_f8e4m3fn_bits(464.0), 0x7e);
        assert_eq!(f32_to_f8e4m3fn_bits(500.0), 0x7e);
        assert_eq!(f32_to_f8e4m3fn_bits(-1000.0), 0xfe);
        assert_eq!(f32_to_f8e4m3fn_bits(f32::INFINITY), 0x7e);
        assert_eq!(f32_to_f8e4m3fn_bits(f32::NEG_INFINITY), 0xfe);
        assert_eq!(f32_to_f8e4m3fn_bits(f32::NAN) & 0x7f, 0x7f);
    }

    #[test]
    fn test_f8e5m2_exhaustive_all_256_patterns() {
        for bits in 0u8..=255u8 {
            let f = f8e5m2_bits_to_f32(bits);
            let exp = (bits >> 2) & 0x1f;
            let mant = bits & 0x03;
            if exp == 0x1f && mant == 0 {
                assert!(f.is_infinite(), "expected Inf for f8E5M2 0x{bits:02x}");
                assert_eq!(f.is_sign_negative(), (bits & 0x80) != 0);
                assert_eq!(f32_to_f8e5m2_bits(f), bits);
            } else if exp == 0x1f {
                assert!(f.is_nan(), "expected NaN for f8E5M2 0x{bits:02x}");
                let enc = f32_to_f8e5m2_bits(f);
                assert_eq!(enc & 0x7c, 0x7c);
                assert_ne!(enc & 0x03, 0);
            } else {
                assert!(f.is_finite(), "expected finite for f8E5M2 0x{bits:02x}");
                let enc = f32_to_f8e5m2_bits(f);
                assert_eq!(
                    enc, bits,
                    "roundtrip mismatch for f8E5M2 0x{bits:02x} (f32={f})"
                );
            }
        }

        // Known OCP/IEEE f8E5M2 bit patterns
        assert_eq!(f8e5m2_bits_to_f32(0x00).to_bits(), 0.0_f32.to_bits());
        assert_eq!(f8e5m2_bits_to_f32(0x80).to_bits(), (-0.0_f32).to_bits());
        assert_eq!(f8e5m2_bits_to_f32(0x01), 2.0_f32.powi(-16));
        assert_eq!(f8e5m2_bits_to_f32(0x03), 3.0 * 2.0_f32.powi(-16));
        assert_eq!(f8e5m2_bits_to_f32(0x04), 2.0_f32.powi(-14));
        assert_eq!(f8e5m2_bits_to_f32(0x3c), 1.0);
        assert_eq!(f8e5m2_bits_to_f32(0x3e), 1.5);
        assert_eq!(f8e5m2_bits_to_f32(0xbe), -1.5);
        assert_eq!(f8e5m2_bits_to_f32(0x7b), 57344.0);
        assert_eq!(f8e5m2_bits_to_f32(0xfb), -57344.0);

        // Round-to-nearest-even ties and overflow to IEEE infinity
        assert_eq!(f32_to_f8e5m2_bits(1.125), 0x3c); // tie -> even (1.0)
        assert_eq!(f32_to_f8e5m2_bits(1.375), 0x3e); // tie -> even (1.5)
        assert_eq!(f32_to_f8e5m2_bits(2.0_f32.powi(-17)), 0x00); // tie -> even (0.0)
        assert_eq!(f32_to_f8e5m2_bits(3.5 * 2.0_f32.powi(-16)), 0x04); // subnormal -> normal
        assert_eq!(f32_to_f8e5m2_bits(61440.0), 0x7c); // tie -> +inf
        assert_eq!(f32_to_f8e5m2_bits(100_000.0), 0x7c);
        assert_eq!(f32_to_f8e5m2_bits(-100_000.0), 0xfc);
    }

    #[test]
    fn test_streaming_safetensors_writer_parity_exact_alloc_and_errors() {
        let tmp_dir =
            std::env::temp_dir().join(format!("castforge_st_stream_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");

        // External file > 64 KiB to exercise multi-chunk stream_external_slice.
        let ext_elems = 20_000usize; // 80_000 bytes (> 64 KiB)
        let mut ext_raw = Vec::with_capacity(ext_elems * 4);
        for i in 0..ext_elems {
            ext_raw.extend_from_slice(&((i as f32) * 0.25).to_le_bytes());
        }
        let ext_path = tmp_dir.join("external_weights.bin");
        std::fs::write(&ext_path, &ext_raw).expect("write ext file");

        let q8_vals: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
        let q8_blocks = crate::formats::gguf::encode_ggml_blocks(&q8_vals, crate::GgmlType::Q8_0)
            .expect("encode Q8_0");

        let mut store = TensorStore::new();
        store.insert(TensorEntry::from_f32(
            "t_f32",
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vec![1.0, -2.5, 3.25, 0.0],
        ));
        store.insert(TensorEntry::from_f32(
            "t_f16",
            TensorType::new(vec![Dim::Static(4)], DType::F16),
            vec![0.5, -1.0, 2.0, 4.0],
        ));
        store.insert(TensorEntry::from_f32(
            "t_bf16",
            TensorType::new(vec![Dim::Static(4)], DType::BF16),
            vec![1.5, -3.0, 0.25, 8.0],
        ));
        store.insert(TensorEntry {
            name: "t_i8".to_string(),
            ty: TensorType::new(vec![Dim::Static(4)], DType::I8),
            backing: TensorBacking::QuantizedI8 {
                data: vec![-12, 0, 7, 127],
                scale: 0.05,
                zero_point: 3,
            },
        });
        store.insert(TensorEntry {
            name: "t_inmem".to_string(),
            ty: TensorType::new(
                vec![Dim::Static(4)],
                DType::QuantUniform {
                    storage_type: Box::new(DType::I8),
                    expressed_type: Box::new(DType::F32),
                    scale: "0.125".to_string(),
                    zero_point: -2,
                },
            ),
            backing: TensorBacking::InMemory(vec![1, 2, 3, 4]),
        });
        store.insert(TensorEntry {
            name: "t_ext".to_string(),
            ty: TensorType::new(vec![Dim::Static(ext_elems as i64)], DType::F32),
            backing: TensorBacking::ExternalFile {
                path: ext_path.clone(),
                offset: 0,
                length: ext_raw.len() as u64,
            },
        });
        store.insert(TensorEntry::from_splat_f32(
            "t_splat_f16",
            TensorType::new(vec![Dim::Static(1024)], DType::F16),
            1.5,
        ));
        store.insert(TensorEntry {
            name: "t_qblocks".to_string(),
            ty: TensorType::new(vec![Dim::Static(64)], DType::F32),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: crate::GgmlType::Q8_0,
                storage: GgmlBlockStorage::InMemory(q8_blocks),
            },
        });
        store.insert(TensorEntry {
            name: "t_sym".to_string(),
            ty: TensorType::new(vec![Dim::Static(4)], DType::F32),
            backing: TensorBacking::Symbolic,
        });

        let bytes = store.to_safetensors_bytes().expect("to_safetensors_bytes");
        assert_eq!(
            bytes.len(),
            bytes.capacity(),
            "to_safetensors_bytes must allocate exact single-pass capacity"
        );

        let mut streamed = Vec::new();
        store
            .write_safetensors(&mut streamed)
            .expect("write_safetensors");
        assert_eq!(bytes, streamed);

        let out_path = tmp_dir.join("streamed.safetensors");
        store
            .save_safetensors_file(&out_path)
            .expect("save_safetensors_file");
        let file_bytes = std::fs::read(&out_path).expect("read saved safetensors");
        assert_eq!(bytes, file_bytes);

        let reloaded = TensorStore::from_safetensors_bytes(&bytes).expect("reload safetensors");
        assert_eq!(reloaded.len(), 8); // Symbolic omitted
        assert!(reloaded.get("t_sym").is_none());
        let ext_reloaded = reloaded
            .get("t_ext")
            .expect("t_ext")
            .to_f32_vec()
            .expect("decode t_ext");
        assert_eq!(ext_reloaded.len(), ext_elems);
        assert_eq!(ext_reloaded[0], 0.0);
        assert_eq!(ext_reloaded[ext_elems - 1], ((ext_elems - 1) as f32) * 0.25);

        // Truncated external file must fail during streaming.
        let mut bad_store = TensorStore::new();
        bad_store.insert(TensorEntry {
            name: "t_trunc".to_string(),
            ty: TensorType::new(vec![Dim::Static(ext_elems as i64)], DType::F32),
            backing: TensorBacking::ExternalFile {
                path: ext_path,
                offset: 0,
                length: (ext_raw.len() as u64) + 16,
            },
        });
        assert!(bad_store.to_safetensors_bytes().is_err());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn save_safetensors_file_inplace_overwrite_and_error_cleanup() {
        let tmp_dir =
            std::env::temp_dir().join(format!("castforge_st_atomic_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let path = tmp_dir.join("model.safetensors");

        let mut store = TensorStore::new();
        let ty = TensorType::new(vec![Dim::Static(4), Dim::Static(4)], DType::F32);
        let vals: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
        store.insert(TensorEntry::from_f32("w", ty.clone(), vals.clone()));
        store.save_safetensors_file(&path).expect("initial save");

        // Lazy load from `path`, add a tensor, and overwrite `path` in place.
        let mut lazy = TensorStore::new();
        lazy.load_safetensors_lazy_file(&path).expect("lazy load");
        lazy.insert(TensorEntry::from_f32("b", ty.clone(), vec![1.0; 16]));
        lazy.save_safetensors_file(&path)
            .expect("in-place overwrite save");

        let bytes = std::fs::read(&path).expect("read overwritten");
        let reloaded = TensorStore::from_safetensors_bytes(&bytes).expect("reload");
        assert_eq!(
            reloaded.get("w").expect("w").to_f32_vec().expect("vals"),
            vals
        );
        assert_eq!(
            reloaded.get("b").expect("b").to_f32_vec().expect("vals"),
            vec![1.0; 16]
        );

        // Pass 2 error must preserve original file and leave no sibling temp files behind.
        let orig_bytes = bytes;
        let mut bad = TensorStore::new();
        bad.insert(TensorEntry {
            name: "bad".to_string(),
            ty,
            backing: TensorBacking::ExternalFile {
                path: tmp_dir.join("missing.bin"),
                offset: 0,
                length: 64,
            },
        });
        assert!(bad.save_safetensors_file(&path).is_err());
        assert_eq!(std::fs::read(&path).expect("read preserved"), orig_bytes);
        let leftover: Vec<_> = std::fs::read_dir(&tmp_dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .map(|e| e.file_name())
            .collect();
        assert_eq!(leftover.len(), 1);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    fn make_npy_v1(descr: &str, shape: &[usize], payload: &[u8]) -> Vec<u8> {
        let shape_str = match shape.len() {
            0 => "()".to_string(),
            1 => format!("({},)", shape[0]),
            _ => format!(
                "({})",
                shape
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        };
        let mut dict =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
        while (10 + dict.len() + 1) % 16 != 0 {
            dict.push(' ');
        }
        dict.push('\n');
        let mut out = Vec::with_capacity(10 + dict.len() + payload.len());
        out.extend_from_slice(b"\x93NUMPY");
        out.push(1);
        out.push(0);
        out.extend_from_slice(&(dict.len() as u16).to_le_bytes());
        out.extend_from_slice(dict.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn load_npy_typed_preserves_native_bits_and_swaps_big_endian() {
        let i64_vals: [i64; 2] = [9_007_199_254_740_993_i64, -1_000_000_000_000_003_i64];
        let mut i64_be = Vec::new();
        let mut i64_le = Vec::new();
        for v in i64_vals {
            i64_be.extend_from_slice(&v.to_be_bytes());
            i64_le.extend_from_slice(&v.to_le_bytes());
        }
        let npy_i64 = make_npy_v1(">i8", &[2], &i64_be);
        let loaded_i64 = load_npy_typed_bytes(&npy_i64).expect("load >i8 npy");
        assert_eq!(loaded_i64.dtype, DType::I64);
        assert_eq!(loaded_i64.shape, vec![2]);
        assert_eq!(loaded_i64.bytes, i64_le);

        let u64_vals: [u64; 2] = [18_014_398_509_481_985_u64, 16_777_217_u64];
        let mut u64_le = Vec::new();
        for v in u64_vals {
            u64_le.extend_from_slice(&v.to_le_bytes());
        }
        let npy_u64 = make_npy_v1("<u8", &[1, 2], &u64_le);
        let loaded_u64 = load_npy_typed_bytes(&npy_u64).expect("load <u8 npy");
        assert_eq!(loaded_u64.dtype, DType::U64);
        assert_eq!(loaded_u64.shape, vec![1, 2]);
        assert_eq!(loaded_u64.bytes, u64_le);

        let f64_vals: [f64; 2] = [16_777_217.125_f64, -9_007_199_254_740_991.0_f64];
        let mut f64_be = Vec::new();
        let mut f64_le = Vec::new();
        for v in f64_vals {
            f64_be.extend_from_slice(&v.to_be_bytes());
            f64_le.extend_from_slice(&v.to_le_bytes());
        }
        let npy_f64 = make_npy_v1(">f8", &[2], &f64_be);
        let loaded_f64 = load_npy_typed_bytes(&npy_f64).expect("load >f8 npy");
        assert_eq!(loaded_f64.dtype, DType::F64);
        assert_eq!(loaded_f64.bytes, f64_le);

        let i32_vals: [i32; 2] = [16_777_217_i32, -2_000_000_003_i32];
        let mut i32_be = Vec::new();
        let mut i32_le = Vec::new();
        for v in i32_vals {
            i32_be.extend_from_slice(&v.to_be_bytes());
            i32_le.extend_from_slice(&v.to_le_bytes());
        }
        let npy_i32 = make_npy_v1(">i4", &[2], &i32_be);
        let loaded_i32 = load_npy_typed_bytes(&npy_i32).expect("load >i4 npy");
        assert_eq!(loaded_i32.dtype, DType::I32);
        assert_eq!(loaded_i32.bytes, i32_le);

        let u16_be = [0x12_u8, 0x34_u8, 0xab_u8, 0xcd_u8];
        let npy_u16 = make_npy_v1(">u2", &[2], &u16_be);
        let loaded_u16 = load_npy_typed_bytes(&npy_u16).expect("load >u2 npy");
        assert_eq!(loaded_u16.dtype, DType::U16);
        assert_eq!(loaded_u16.bytes, vec![0x34, 0x12, 0xcd, 0xab]);

        let npy_bool = make_npy_v1("|b1", &[3], &[0, 7, 255]);
        let loaded_bool = load_npy_typed_bytes(&npy_bool).expect("load |b1 npy");
        assert_eq!(loaded_bool.dtype, DType::I1);
        assert_eq!(loaded_bool.bytes, vec![0, 1, 1]);
    }

    #[test]
    fn load_safetensors_typed_preserves_exact_bytes_across_dtypes() {
        let mut store = TensorStore::new();
        let i64_bytes: Vec<u8> = [9_007_199_254_740_993_i64, -16_777_219_i64]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        let u64_bytes: Vec<u8> = [18_014_398_509_481_987_u64, 16_777_217_u64]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        let f64_bytes: Vec<u8> = [16_777_217.25_f64, -0.0_f64]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();
        let u32_bytes: Vec<u8> = [16_777_217_u32, 4_000_000_001_u32]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let f16_bytes: Vec<u8> = [0x3c00_u16, 0xbc00_u16]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let bf16_bytes: Vec<u8> = [0x3f80_u16, 0xbf80_u16]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();

        store.insert(TensorEntry {
            name: "a_i64".to_string(),
            ty: TensorType::new(vec![Dim::Static(2)], DType::I64),
            backing: TensorBacking::InMemory(i64_bytes.clone()),
        });
        store.insert(TensorEntry {
            name: "b_u64".to_string(),
            ty: TensorType::new(vec![Dim::Static(2)], DType::U64),
            backing: TensorBacking::InMemory(u64_bytes.clone()),
        });
        store.insert(TensorEntry {
            name: "c_f64".to_string(),
            ty: TensorType::new(vec![Dim::Static(2)], DType::F64),
            backing: TensorBacking::InMemory(f64_bytes.clone()),
        });
        store.insert(TensorEntry {
            name: "d_u32".to_string(),
            ty: TensorType::new(vec![Dim::Static(2)], DType::U32),
            backing: TensorBacking::InMemory(u32_bytes.clone()),
        });
        store.insert(TensorEntry {
            name: "e_f16".to_string(),
            ty: TensorType::new(vec![Dim::Static(2)], DType::F16),
            backing: TensorBacking::InMemory(f16_bytes.clone()),
        });
        store.insert(TensorEntry {
            name: "f_bf16".to_string(),
            ty: TensorType::new(vec![Dim::Static(2)], DType::BF16),
            backing: TensorBacking::InMemory(bf16_bytes.clone()),
        });

        let st_bytes = store.to_safetensors_bytes().expect("serialize safetensors");
        let loaded = load_safetensors_typed_bytes(&st_bytes).expect("load typed safetensors");
        assert_eq!(loaded.len(), 6);
        assert_eq!(loaded[0].name, "a_i64");
        assert_eq!(loaded[0].dtype, DType::I64);
        assert_eq!(loaded[0].bytes, i64_bytes);
        assert_eq!(loaded[1].dtype, DType::U64);
        assert_eq!(loaded[1].bytes, u64_bytes);
        assert_eq!(loaded[2].dtype, DType::F64);
        assert_eq!(loaded[2].bytes, f64_bytes);
        assert_eq!(loaded[3].dtype, DType::U32);
        assert_eq!(loaded[3].bytes, u32_bytes);
        assert_eq!(loaded[4].dtype, DType::F16);
        assert_eq!(loaded[4].bytes, f16_bytes);
        assert_eq!(loaded[5].dtype, DType::BF16);
        assert_eq!(loaded[5].bytes, bf16_bytes);
    }

    #[test]
    fn test_parse_safetensors_shard_size_units_and_errors() {
        assert_eq!(parse_safetensors_shard_size("1024").expect("bytes"), 1024);
        assert_eq!(parse_safetensors_shard_size("1024B").expect("B"), 1024);
        assert_eq!(parse_safetensors_shard_size("5KB").expect("KB"), 5_000);
        assert_eq!(parse_safetensors_shard_size("5KiB").expect("KiB"), 5_120);
        assert_eq!(
            parse_safetensors_shard_size("500MB").expect("MB"),
            500_000_000
        );
        assert_eq!(
            parse_safetensors_shard_size("2MiB").expect("MiB"),
            2 * 1024 * 1024
        );
        assert_eq!(
            parse_safetensors_shard_size("5GB").expect("GB"),
            5_000_000_000
        );
        assert_eq!(
            parse_safetensors_shard_size("2GiB").expect("GiB"),
            2 * 1024 * 1024 * 1024
        );
        assert_eq!(
            parse_safetensors_shard_size("1.5GB").expect("1.5GB"),
            1_500_000_000
        );
        assert_eq!(
            parse_safetensors_shard_size(" 2 gb ").expect("whitespace"),
            2_000_000_000
        );
        assert_eq!(
            parse_safetensors_shard_size("1TB").expect("TB"),
            1_000_000_000_000
        );
        assert_eq!(
            parse_safetensors_shard_size("1TiB").expect("TiB"),
            1_099_511_627_776
        );

        assert!(parse_safetensors_shard_size("").is_err());
        assert!(parse_safetensors_shard_size("0").is_err());
        assert!(parse_safetensors_shard_size("0GB").is_err());
        assert!(parse_safetensors_shard_size("-5GB").is_err());
        assert!(parse_safetensors_shard_size("5XB").is_err());
        assert!(parse_safetensors_shard_size("GB").is_err());
        assert!(parse_safetensors_shard_size("1.2.3GB").is_err());
    }

    #[test]
    fn test_save_safetensors_sharded_multi_shard_and_roundtrip() {
        let dir =
            std::env::temp_dir().join(format!("castforge_sharded_multi_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let mut store = TensorStore::new();
        // Each f32 tensor is 16 bytes (4 floats).
        store.insert(TensorEntry::from_f32(
            "layer.0.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        ));
        store.insert(TensorEntry::from_f32(
            "layer.1.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
            vec![5.0, 6.0, 7.0, 8.0],
        ));
        store.insert(TensorEntry {
            name: "symbolic.skip".to_string(),
            ty: TensorType::new(vec![Dim::Static(4)], DType::F32),
            backing: TensorBacking::Symbolic,
        });
        store.insert(TensorEntry::from_f32(
            "layer.2.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(2)], DType::F32),
            vec![9.0, 10.0, 11.0, 12.0],
        ));

        let index_path = dir.join("model.safetensors.index.json");
        let report = store
            .save_safetensors_sharded(&index_path, SafetensorsShardOptions { max_shard_size: 32 })
            .expect("save sharded safetensors");

        assert_eq!(report.shard_files.len(), 2);
        assert_eq!(
            report.shard_files[0],
            dir.join("model-00001-of-00002.safetensors")
        );
        assert_eq!(
            report.shard_files[1],
            dir.join("model-00002-of-00002.safetensors")
        );
        assert_eq!(report.index_file.as_deref(), Some(index_path.as_path()));
        assert_eq!(report.total_size, 48);
        assert_eq!(report.tensor_count, 3);

        let manifest_text = std::fs::read_to_string(&index_path).expect("read manifest");
        let manifest_json: serde_json::Value =
            serde_json::from_str(&manifest_text).expect("parse manifest json");
        assert_eq!(manifest_json["metadata"]["total_size"].as_u64(), Some(48));
        assert_eq!(
            manifest_json["weight_map"]["layer.0.weight"].as_str(),
            Some("model-00001-of-00002.safetensors")
        );
        assert_eq!(
            manifest_json["weight_map"]["layer.1.weight"].as_str(),
            Some("model-00001-of-00002.safetensors")
        );
        assert_eq!(
            manifest_json["weight_map"]["layer.2.weight"].as_str(),
            Some("model-00002-of-00002.safetensors")
        );
        assert!(manifest_json["weight_map"].get("symbolic.skip").is_none());

        let mut loaded = TensorStore::new();
        let count = loaded
            .load_safetensors_path(&index_path)
            .expect("lazy load sharded index");
        assert_eq!(count, 3);
        assert_eq!(
            loaded
                .get("layer.0.weight")
                .expect("layer 0")
                .to_f32_vec()
                .expect("f32 0"),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            loaded
                .get("layer.1.weight")
                .expect("layer 1")
                .to_f32_vec()
                .expect("f32 1"),
            vec![5.0, 6.0, 7.0, 8.0]
        );
        assert_eq!(
            loaded
                .get("layer.2.weight")
                .expect("layer 2")
                .to_f32_vec()
                .expect("f32 2"),
            vec![9.0, 10.0, 11.0, 12.0]
        );

        // Verify lazy ExternalFile streaming + in-place re-sharding with smaller shard limit.
        let reshard_report = loaded
            .save_safetensors_sharded(&index_path, SafetensorsShardOptions { max_shard_size: 16 })
            .expect("in-place lazy reshard");
        assert_eq!(reshard_report.shard_files.len(), 3);
        assert_eq!(reshard_report.total_size, 48);

        let mut reloaded = TensorStore::new();
        assert_eq!(
            reloaded
                .load_safetensors_index_lazy_file(&index_path)
                .expect("reload resharded"),
            3
        );
        assert_eq!(
            reloaded
                .get("layer.2.weight")
                .expect("layer 2")
                .to_f32_vec()
                .expect("f32 2"),
            vec![9.0, 10.0, 11.0, 12.0]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_save_safetensors_sharded_single_file_fallback_and_oversized_tensor() {
        let dir =
            std::env::temp_dir().join(format!("castforge_sharded_edge_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let mut store = TensorStore::new();
        store.insert(TensorEntry::from_f32(
            "small_a",
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        ));
        store.insert(TensorEntry::from_f32(
            "oversized_embed",
            TensorType::new(vec![Dim::Static(16)], DType::F32),
            (0..16).map(|i| i as f32).collect(),
        ));
        store.insert(TensorEntry::from_f32(
            "small_b",
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vec![5.0, 6.0, 7.0, 8.0],
        ));

        // 1. Single-file fallback when total (96 bytes) fits in max_shard_size for `.safetensors`.
        let single_path = dir.join("small.safetensors");
        let single_report = store
            .save_safetensors_sharded(
                &single_path,
                SafetensorsShardOptions {
                    max_shard_size: 256,
                },
            )
            .expect("single file fallback");
        assert_eq!(single_report.shard_files, vec![single_path.clone()]);
        assert!(single_report.index_file.is_none());
        assert!(single_path.exists());
        assert!(!dir.join("small.safetensors.index.json").exists());

        // 2. Oversized single tensor (64 bytes > 32 bytes) gets its own dedicated shard.
        let split_path = dir.join("oversized.safetensors");
        let split_report = store
            .save_safetensors_sharded(&split_path, SafetensorsShardOptions { max_shard_size: 32 })
            .expect("oversized tensor sharding");
        assert_eq!(split_report.shard_files.len(), 3);
        let expected_index = dir.join("oversized.safetensors.index.json");
        assert_eq!(split_report.index_file.as_ref(), Some(&expected_index));
        assert_eq!(split_report.total_size, 96);

        let manifest: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&expected_index).expect("read oversized manifest"),
        )
        .expect("parse oversized manifest");
        assert_eq!(
            manifest["weight_map"]["small_a"].as_str(),
            Some("oversized-00001-of-00003.safetensors")
        );
        assert_eq!(
            manifest["weight_map"]["oversized_embed"].as_str(),
            Some("oversized-00002-of-00003.safetensors")
        );
        assert_eq!(
            manifest["weight_map"]["small_b"].as_str(),
            Some("oversized-00003-of-00003.safetensors")
        );

        let mut loaded = TensorStore::new();
        assert_eq!(
            loaded
                .load_safetensors_path(&expected_index)
                .expect("load oversized index"),
            3
        );
        assert_eq!(
            loaded
                .get("oversized_embed")
                .expect("embed")
                .to_f32_vec()
                .expect("embed f32"),
            (0..16).map(|i| i as f32).collect::<Vec<_>>()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_safetensors_sharded_edge_cases_and_overflow_guards() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_st_shard_edge_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");

        // 1. Empty and symbolic-only stores must reject `.safetensors.index.json` output.
        let empty = TensorStore::new();
        let idx_path = dir.join("empty.safetensors.index.json");
        let err = empty
            .save_safetensors_sharded(&idx_path, SafetensorsShardOptions::default())
            .expect_err("empty store must reject index.json export");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(!idx_path.exists());

        // 2. Invalid / directory output paths must fail instead of falling back to CWD.
        for bad_path in [
            PathBuf::from("/"),
            PathBuf::from("."),
            PathBuf::from(".."),
            dir.clone(),
        ] {
            let err = derive_safetensors_shard_paths(&bad_path, 2)
                .expect_err("invalid output path must fail");
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        }

        // 3. Fractional shard size at 2^64 must reject overflow instead of saturating.
        for overflow in ["18446744073709551616.0", "16777216.0TiB"] {
            let err = parse_safetensors_shard_size(overflow)
                .expect_err("2^64 fractional shard size must overflow");
            assert!(
                err.contains("overflow"),
                "unexpected error for {overflow}: {err}"
            );
        }

        // 4. Zero-element shaped tensor roundtrips accurately.
        let mut zero_store = TensorStore::new();
        zero_store.insert(TensorEntry::from_f32(
            "empty_mat",
            TensorType::new(vec![Dim::Static(0), Dim::Static(4)], DType::F32),
            Vec::new(),
        ));
        let zero_path = dir.join("zero_elem.safetensors");
        zero_store
            .save_safetensors_file(&zero_path)
            .expect("save zero-element tensor");
        let mut reloaded = TensorStore::new();
        assert_eq!(
            reloaded
                .load_safetensors_path(&zero_path)
                .expect("reload zero-element tensor"),
            1
        );
        let entry = reloaded.get("empty_mat").expect("empty_mat present");
        assert_eq!(entry.ty.shape, vec![Dim::Static(0), Dim::Static(4)]);
        assert_eq!(
            entry.to_f32_vec().expect("empty f32 vec"),
            Vec::<f32>::new()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_is_matching_safetensors_shard_filename_strict() {
        assert!(is_matching_safetensors_shard_filename(
            "model-00001-of-00004.safetensors",
            "model"
        ));
        assert!(is_matching_safetensors_shard_filename(
            "my-llm.v1-00012-of-00099.safetensors",
            "my-llm.v1"
        ));
        // Reject wrong digit counts, non-digits, wrong casing, extra suffixes, and other stems.
        for bad in [
            "model.safetensors",
            "model-0001-of-00004.safetensors",
            "model-000001-of-00004.safetensors",
            "model-00001-of-0004.safetensors",
            "model-abcde-of-00004.safetensors",
            "model-00001-OF-00004.safetensors",
            "model-00001-of-00004.safetensors.bak",
            "model-v2-00001-of-00004.safetensors",
            "other-00001-of-00004.safetensors",
        ] {
            assert!(
                !is_matching_safetensors_shard_filename(bad, "model"),
                "expected `{bad}` not to match stem `model`"
            );
        }
    }

    #[test]
    fn test_save_safetensors_sharded_cleans_stale_siblings_and_preserves_unrelated() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_st_stale_cleanup_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let mut store = TensorStore::new();
        for idx in 0..4 {
            store.insert(TensorEntry::from_f32(
                format!("layer.{idx}.weight"),
                TensorType::new(vec![Dim::Static(4)], DType::F32),
                vec![idx as f32; 4],
            ));
        }

        // Unrelated files in the same directory must never be touched.
        let unrelated_a = dir.join("other.safetensors");
        let unrelated_b = dir.join("model-v2-00001-of-00002.safetensors");
        let unrelated_c = dir.join("model-00001-of-00004.safetensors.bak");
        let unrelated_d = dir.join("notes.txt");
        for p in [&unrelated_a, &unrelated_b, &unrelated_c, &unrelated_d] {
            std::fs::write(p, b"keep").expect("write unrelated file");
        }

        // 1. Write 4 shards first (16 bytes each).
        let index_path = dir.join("model.safetensors.index.json");
        let r4 = store
            .save_safetensors_sharded(&index_path, SafetensorsShardOptions { max_shard_size: 16 })
            .expect("save 4 shards");
        assert_eq!(r4.shard_files.len(), 4);
        assert!(r4.removed_stale_files.is_empty());
        assert!(r4.stale_removal_errors.is_empty());

        // 2. Re-export as 2 shards (32 bytes each): all 4 prior shards must be removed.
        let r2 = store
            .save_safetensors_sharded(&index_path, SafetensorsShardOptions { max_shard_size: 32 })
            .expect("re-export as 2 shards");
        assert_eq!(r2.shard_files.len(), 2);
        assert_eq!(
            r2.removed_stale_files,
            vec![
                dir.join("model-00001-of-00004.safetensors"),
                dir.join("model-00002-of-00004.safetensors"),
                dir.join("model-00003-of-00004.safetensors"),
                dir.join("model-00004-of-00004.safetensors"),
            ]
        );
        assert!(r2.stale_removal_errors.is_empty());
        for i in 1..=4 {
            assert!(
                !dir.join(format!("model-{i:05}-of-00004.safetensors"))
                    .exists()
            );
        }
        assert!(dir.join("model-00001-of-00002.safetensors").is_file());
        assert!(dir.join("model-00002-of-00002.safetensors").is_file());
        assert!(index_path.is_file());

        // 3. Re-export as single-file fallback: index manifest and 2 prior shards must be removed.
        let single_path = dir.join("model.safetensors");
        let r1 = store
            .save_safetensors_sharded(
                &single_path,
                SafetensorsShardOptions {
                    max_shard_size: 1024,
                },
            )
            .expect("fallback to single file");
        assert_eq!(r1.shard_files, vec![single_path.clone()]);
        assert!(r1.index_file.is_none());
        assert_eq!(
            r1.removed_stale_files,
            vec![
                dir.join("model-00001-of-00002.safetensors"),
                dir.join("model-00002-of-00002.safetensors"),
                index_path.clone(),
            ]
        );
        assert!(single_path.is_file());
        assert!(!index_path.exists());
        assert!(!dir.join("model-00001-of-00002.safetensors").exists());
        assert!(!dir.join("model-00002-of-00002.safetensors").exists());

        // 4. Re-export from single `.safetensors` to 2 shards via `-o model.safetensors`:
        //    stale `model.safetensors` must be removed after committing shards and manifest.
        let r2_from_single = store
            .save_safetensors_sharded(&single_path, SafetensorsShardOptions { max_shard_size: 32 })
            .expect("re-export single to 2 shards");
        assert_eq!(r2_from_single.shard_files.len(), 2);
        assert_eq!(r2_from_single.index_file.as_ref(), Some(&index_path));
        assert_eq!(
            r2_from_single.removed_stale_files,
            vec![single_path.clone()]
        );
        assert!(!single_path.exists());
        assert!(index_path.is_file());

        // 5. All unrelated files must still exist untouched.
        for p in [&unrelated_a, &unrelated_b, &unrelated_c, &unrelated_d] {
            assert!(p.is_file(), "unrelated file {} was removed", p.display());
            assert_eq!(
                std::fs::read(p).expect("read unrelated"),
                b"keep",
                "unrelated file {} was modified",
                p.display()
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_single_file_empty_stem_skips_stale_model_cleanup() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_st_empty_stem_cleanup_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");

        let unrelated_idx = dir.join("model.safetensors.index.json");
        let unrelated_shard = dir.join("model-00001-of-00001.safetensors");
        std::fs::write(&unrelated_idx, b"keep-idx").expect("write unrelated idx");
        std::fs::write(&unrelated_shard, b"keep-shard").expect("write unrelated shard");

        let mut store = TensorStore::new();
        store.insert(TensorEntry::from_f32(
            "w",
            TensorType::new(vec![Dim::Static(4)], DType::F32),
            vec![1.0, 2.0, 3.0, 4.0],
        ));

        let dot_st = dir.join(".safetensors");
        let report = store
            .save_safetensors_sharded(
                &dot_st,
                SafetensorsShardOptions {
                    max_shard_size: 4096,
                },
            )
            .expect("save .safetensors");
        assert!(dot_st.is_file());
        assert!(report.removed_stale_files.is_empty());
        assert!(report.stale_removal_errors.is_empty());
        assert_eq!(
            std::fs::read(&unrelated_idx).expect("read idx"),
            b"keep-idx"
        );
        assert_eq!(
            std::fs::read(&unrelated_shard).expect("read shard"),
            b"keep-shard"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn build_raw_safetensors(header_json: &str, payload: &[u8]) -> Vec<u8> {
        let header_bytes = header_json.as_bytes();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(header_bytes);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn test_safetensors_oversized_header_rejected_across_all_loaders() {
        let oversized_len = (MAX_SAFETENSORS_HEADER_LEN as u64) + 1;
        let mut bytes = Vec::with_capacity(16);
        bytes.extend_from_slice(&oversized_len.to_le_bytes());
        bytes.extend_from_slice(b"{}");

        let mut eager = TensorStore::new();
        let err_eager = eager
            .load_safetensors_bytes(&bytes)
            .expect_err("eager loader must reject >100 MiB header");
        assert_eq!(err_eager.kind(), std::io::ErrorKind::InvalidData);

        let err_typed = load_safetensors_typed_bytes(&bytes)
            .expect_err("typed loader must reject >100 MiB header");
        assert_eq!(err_typed.kind(), std::io::ErrorKind::InvalidData);

        let path = std::env::temp_dir().join(format!(
            "castforge_st_oversized_hdr_{}_{}.safetensors",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::write(&path, &bytes).expect("write oversized header file");
        let mut lazy = TensorStore::new();
        let err_lazy = lazy
            .load_safetensors_lazy_file(&path)
            .expect_err("lazy loader must reject >100 MiB header");
        assert_eq!(err_lazy.kind(), std::io::ErrorKind::InvalidData);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_safetensors_overlapping_ranges_and_zero_len_across_all_loaders() {
        let overlap_header = r#"{
            "__metadata__": {"format": "pt"},
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}
        }"#;
        let overlap_bytes = build_raw_safetensors(overlap_header, &[0u8; 12]);

        let mut eager = TensorStore::new();
        let err_eager = eager
            .load_safetensors_bytes(&overlap_bytes)
            .expect_err("eager loader must reject overlapping ranges");
        assert_eq!(err_eager.kind(), std::io::ErrorKind::InvalidData);

        let err_typed = load_safetensors_typed_bytes(&overlap_bytes)
            .expect_err("typed loader must reject overlapping ranges");
        assert_eq!(err_typed.kind(), std::io::ErrorKind::InvalidData);

        let path = std::env::temp_dir().join(format!(
            "castforge_st_overlap_{}_{}.safetensors",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::write(&path, &overlap_bytes).expect("write overlap file");
        let mut lazy = TensorStore::new();
        let err_lazy = lazy
            .load_safetensors_lazy_file(&path)
            .expect_err("lazy loader must reject overlapping ranges");
        assert_eq!(err_lazy.kind(), std::io::ErrorKind::InvalidData);

        // Zero-length tensors sharing offset 0 must not trigger overlap errors.
        let zero_header = r#"{
            "__metadata__": {"format": "pt"},
            "z1": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
            "z2": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]},
            "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
        }"#;
        let zero_bytes = build_raw_safetensors(zero_header, &1.0f32.to_le_bytes());

        let mut eager_ok = TensorStore::new();
        assert_eq!(
            eager_ok
                .load_safetensors_bytes(&zero_bytes)
                .expect("eager zero-len"),
            3
        );
        let typed_ok = load_safetensors_typed_bytes(&zero_bytes).expect("typed zero-len");
        assert_eq!(typed_ok.len(), 3);

        std::fs::write(&path, &zero_bytes).expect("write zero-len file");
        let mut lazy_ok = TensorStore::new();
        assert_eq!(
            lazy_ok
                .load_safetensors_lazy_file(&path)
                .expect("lazy zero-len"),
            3
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_safetensors_i8_quant_scale_formatting_parity_across_all_loaders() {
        let header = r#"{
            "q_trim": {
                "dtype": "I8",
                "shape": [2],
                "data_offsets": [0, 2],
                "scale": 0.25,
                "zero_point": -3
            },
            "q_int": {
                "dtype": "I8",
                "shape": [2],
                "data_offsets": [2, 4],
                "scale": 2.0
            },
            "plain_i8": {
                "dtype": "I8",
                "shape": [2],
                "data_offsets": [4, 6]
            }
        }"#;
        let bytes = build_raw_safetensors(header, &[1, 2, 3, 4, 5, 6]);

        let expected_trim = DType::QuantUniform {
            storage_type: Box::new(DType::I8),
            expressed_type: Box::new(DType::F32),
            scale: "0.25".to_string(),
            zero_point: -3,
        };
        let expected_int = DType::QuantUniform {
            storage_type: Box::new(DType::I8),
            expressed_type: Box::new(DType::F32),
            scale: "2".to_string(),
            zero_point: 0,
        };

        let mut eager = TensorStore::new();
        assert_eq!(
            eager.load_safetensors_bytes(&bytes).expect("eager quant"),
            3
        );
        assert_eq!(
            eager.get("q_trim").expect("eager q_trim").ty.dtype,
            expected_trim
        );
        assert_eq!(
            eager.get("q_int").expect("eager q_int").ty.dtype,
            expected_int
        );
        assert_eq!(
            eager.get("plain_i8").expect("eager plain_i8").ty.dtype,
            DType::I8
        );

        let typed = load_safetensors_typed_bytes(&bytes).expect("typed quant");
        assert_eq!(typed.len(), 3);
        assert_eq!(typed[0].dtype, expected_trim);
        assert_eq!(typed[1].dtype, expected_int);
        assert_eq!(typed[2].dtype, DType::I8);

        let path = std::env::temp_dir().join(format!(
            "castforge_st_quant_fmt_{}_{}.safetensors",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::write(&path, &bytes).expect("write quant file");
        let mut lazy = TensorStore::new();
        assert_eq!(
            lazy.load_safetensors_lazy_file(&path).expect("lazy quant"),
            3
        );
        assert_eq!(
            lazy.get("q_trim").expect("lazy q_trim").ty.dtype,
            expected_trim
        );
        assert_eq!(
            lazy.get("q_int").expect("lazy q_int").ty.dtype,
            expected_int
        );
        assert_eq!(
            lazy.get("plain_i8").expect("lazy plain_i8").ty.dtype,
            DType::I8
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_safetensors_f16_and_bf16_memory_budget_rejection() {
        // 4 elements of F16/BF16 decode to 4 * 4 = 16 bytes in TensorStore.
        let payload = [0u8; 8];
        for dtype in ["F16", "BF16"] {
            let header =
                format!(r#"{{"w": {{"dtype": "{dtype}", "shape": [4], "data_offsets": [0, 8]}}}}"#);
            let bytes = build_raw_safetensors(&header, &payload);

            // Budget of 12 B must reject 16 B decoded tensor with OutOfMemory.
            let mut tight = TensorStore::with_max_bytes(12);
            let err = tight
                .load_safetensors_bytes(&bytes)
                .expect_err("tight budget must reject decoded 16-bit float tensor");
            assert_eq!(err.kind(), std::io::ErrorKind::OutOfMemory);
            assert!(
                err.to_string().contains(dtype),
                "error message should mention {dtype}: {err}"
            );

            // Exact budget of 16 B must accept initial load and overwrite of same tensor.
            let mut exact = TensorStore::with_max_bytes(16);
            assert_eq!(
                exact
                    .load_safetensors_bytes(&bytes)
                    .expect("exact budget initial load"),
                1
            );
            assert_eq!(
                exact
                    .load_safetensors_bytes(&bytes)
                    .expect("exact budget overwrite"),
                1
            );
        }
    }

    #[test]
    fn test_external_slice_reader_reuses_handles_and_buffer() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_ext_reader_reuse_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let shard = dir.join("shard_0.bin");

        // 160 KiB file (> 2 * 64 KiB chunks) with deterministic bytes.
        let total_len = 160 * 1024usize;
        let data: Vec<u8> = (0..total_len)
            .map(|i| ((i.wrapping_mul(37) + 13) & 0xFF) as u8)
            .collect();
        std::fs::write(&shard, &data).expect("write shard");

        let mut reader = ExternalSliceReader::new();
        assert_eq!(reader.open_count(), 0);
        assert_eq!(reader.cached_handles(), 0);
        assert!(reader.buffer_ptr().is_none());

        // Repeated read_slice calls at different offsets reuse the single open handle.
        let s1 = reader
            .read_slice(&shard, 100, 256)
            .expect("first read_slice");
        assert_eq!(s1, &data[100..356]);
        assert_eq!(reader.open_count(), 1);
        assert_eq!(reader.cached_handles(), 1);
        assert!(reader.buffer_ptr().is_none());

        let s2 = reader
            .read_slice(&shard, 4096, 512)
            .expect("second read_slice");
        assert_eq!(s2, &data[4096..4608]);
        assert_eq!(reader.open_count(), 1);

        // Zero-length stream_slice reuses the handle and writes 0 bytes.
        let mut out0 = Vec::new();
        let w0 = reader
            .stream_slice(&shard, 0, 0, &mut out0)
            .expect("zero-length stream_slice");
        assert_eq!(w0, 0);
        assert!(out0.is_empty());
        assert_eq!(reader.open_count(), 1);

        // Multi-chunk stream_slice allocates the 64 KiB buffer once and reuses it.
        let mut out1 = Vec::new();
        let w1 = reader
            .stream_slice(&shard, 137, (140 * 1024) as u64, &mut out1)
            .expect("first stream_slice");
        assert_eq!(w1, (140 * 1024) as u64);
        assert_eq!(out1, &data[137..137 + 140 * 1024]);
        assert_eq!(reader.open_count(), 1);
        let first_buf_ptr = reader.buffer_ptr().expect("buffer allocated after stream");

        let mut out2 = Vec::new();
        let w2 = reader
            .stream_slice(&shard, 1024, (70 * 1024) as u64, &mut out2)
            .expect("second stream_slice");
        assert_eq!(w2, (70 * 1024) as u64);
        assert_eq!(out2, &data[1024..1024 + 70 * 1024]);
        assert_eq!(reader.open_count(), 1);
        assert_eq!(
            reader.buffer_ptr(),
            Some(first_buf_ptr),
            "reusable 64 KiB streaming buffer must not reallocate across slices"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_external_slice_reader_lru_eviction_and_error_propagation() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_ext_reader_lru_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let mut shards = Vec::new();
        for idx in 0..3u8 {
            let p = dir.join(format!("shard_{idx}.bin"));
            std::fs::write(&p, [idx; 32]).expect("write shard");
            shards.push(p);
        }

        let mut reader = ExternalSliceReader::with_max_handles(2);

        // Open shard 0 and shard 1 -> cache = [0, 1].
        assert_eq!(
            reader.read_slice(&shards[0], 0, 4).expect("read shard 0"),
            vec![0u8; 4]
        );
        assert_eq!(
            reader.read_slice(&shards[1], 0, 4).expect("read shard 1"),
            vec![1u8; 4]
        );
        assert_eq!(reader.open_count(), 2);
        assert_eq!(reader.cached_handles(), 2);

        // Touch shard 0 so shard 1 becomes LRU -> cache = [1, 0].
        assert_eq!(
            reader
                .read_slice(&shards[0], 4, 4)
                .expect("re-read shard 0"),
            vec![0u8; 4]
        );
        assert_eq!(reader.open_count(), 2);

        // Open shard 2 -> evicts LRU shard 1, cache = [0, 2].
        assert_eq!(
            reader.read_slice(&shards[2], 0, 4).expect("read shard 2"),
            vec![2u8; 4]
        );
        assert_eq!(reader.open_count(), 3);
        assert_eq!(reader.cached_handles(), 2);

        // Shard 0 must still be cached (no new open).
        assert_eq!(
            reader
                .read_slice(&shards[0], 8, 4)
                .expect("shard 0 still cached"),
            vec![0u8; 4]
        );
        assert_eq!(reader.open_count(), 3);

        // Missing file returns NotFound without evicting cached handles or bumping open_count.
        let missing = dir.join("does_not_exist.bin");
        let missing_err = reader
            .read_slice(&missing, 0, 4)
            .expect_err("missing file must error");
        assert_eq!(missing_err.kind(), std::io::ErrorKind::NotFound);
        assert_eq!(reader.open_count(), 3);
        assert_eq!(reader.cached_handles(), 2);

        // Shard 2 and shard 0 must both still be cached after the failed open.
        assert_eq!(
            reader
                .read_slice(&shards[2], 4, 4)
                .expect("shard 2 still cached"),
            vec![2u8; 4]
        );
        assert_eq!(reader.open_count(), 3);

        // Re-reading evicted shard 1 reopens it -> open_count becomes 4.
        assert_eq!(
            reader.read_slice(&shards[1], 0, 4).expect("reopen shard 1"),
            vec![1u8; 4]
        );
        assert_eq!(reader.open_count(), 4);
        assert_eq!(reader.cached_handles(), 2);

        // Short read propagates UnexpectedEof for both read_slice and stream_slice.
        let short_read = reader
            .read_slice(&shards[1], 24, 16)
            .expect_err("short read_slice must return UnexpectedEof");
        assert_eq!(short_read.kind(), std::io::ErrorKind::UnexpectedEof);

        let mut sink = Vec::new();
        let short_stream = reader
            .stream_slice(&shards[1], 24, 16, &mut sink)
            .expect_err("short stream_slice must return UnexpectedEof");
        assert_eq!(short_stream.kind(), std::io::ErrorKind::UnexpectedEof);

        // Capacity 0 clamps cleanly to 1.
        let mut clamped = ExternalSliceReader::with_max_handles(0);
        assert_eq!(
            clamped
                .read_slice(&shards[0], 0, 4)
                .expect("clamped read 0"),
            vec![0u8; 4]
        );
        assert_eq!(clamped.cached_handles(), 1);
        assert_eq!(
            clamped
                .read_slice(&shards[1], 0, 4)
                .expect("clamped read 1"),
            vec![1u8; 4]
        );
        assert_eq!(clamped.cached_handles(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_safetensors_export_reuses_shard_handles_and_matches_uncached() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_st_cache_export_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");

        const NUM_SHARDS: usize = 4;
        const TENSORS_PER_SHARD: usize = 250;
        const ELEMS_PER_TENSOR: usize = 64;
        const BYTES_PER_TENSOR: usize = ELEMS_PER_TENSOR * 4;

        let mut store = TensorStore::new();
        let mut shard_paths = Vec::with_capacity(NUM_SHARDS);

        for shard_idx in 0..NUM_SHARDS {
            let path = dir.join(format!("shard_{shard_idx}.bin"));
            let mut shard_bytes = Vec::with_capacity(TENSORS_PER_SHARD * BYTES_PER_TENSOR);
            for t_idx in 0..TENSORS_PER_SHARD {
                let offset = shard_bytes.len() as u64;
                for elem in 0..ELEMS_PER_TENSOR {
                    let val = (shard_idx * 1000 + t_idx * 10 + elem) as f32 * 0.25;
                    shard_bytes.extend_from_slice(&val.to_le_bytes());
                }
                store.insert(TensorEntry {
                    name: format!("layer_{shard_idx:02}_w_{t_idx:03}"),
                    ty: TensorType::new(vec![Dim::Static(ELEMS_PER_TENSOR as i64)], DType::F32),
                    backing: TensorBacking::ExternalFile {
                        path: path.clone(),
                        offset,
                        length: BYTES_PER_TENSOR as u64,
                    },
                });
            }
            std::fs::write(&path, &shard_bytes).expect("write shard file");
            shard_paths.push(path);
        }

        let plan = TensorStore::plan_safetensors_layout_from_iter(
            store.iter(),
            store.len(),
            store.max_bytes(),
        )
        .expect("plan safetensors");

        // Export with instrumented ExternalSliceReader.
        let cached_start = std::time::Instant::now();
        let mut cached_bytes = Vec::new();
        let mut ext_reader = ExternalSliceReader::new();
        TensorStore::write_safetensors_plan_with_reader(&plan, &mut cached_bytes, &mut ext_reader)
            .expect("cached safetensors export");
        let cached_elapsed = cached_start.elapsed();

        assert_eq!(
            ext_reader.open_count(),
            NUM_SHARDS,
            "1000 external tensors across 4 shards must open only 4 file handles"
        );
        assert_eq!(ext_reader.cached_handles(), NUM_SHARDS);

        // Build uncached reference byte-for-byte via stream_external_slice.
        let uncached_start = std::time::Instant::now();
        let mut uncached_bytes = Vec::with_capacity(cached_bytes.len());
        uncached_bytes.extend_from_slice(&(plan.header_json.len() as u64).to_le_bytes());
        uncached_bytes.extend_from_slice(&plan.header_json);
        for item in &plan.tensors {
            if let TensorBacking::ExternalFile {
                path,
                offset,
                length,
            } = &item.entry.backing
            {
                TensorStore::stream_external_slice(path, *offset, *length, &mut uncached_bytes)
                    .expect("uncached stream");
            }
        }
        let uncached_elapsed = uncached_start.elapsed();
        println!(
            "SafeTensors export ({} tensors / {} shards): cached={:?} ({} opens) vs \
             uncached={:?} ({} opens)",
            NUM_SHARDS * TENSORS_PER_SHARD,
            NUM_SHARDS,
            cached_elapsed,
            ext_reader.open_count(),
            uncached_elapsed,
            NUM_SHARDS * TENSORS_PER_SHARD,
        );
        assert_eq!(
            cached_bytes, uncached_bytes,
            "cached SafeTensors export must be byte-for-byte identical to uncached export"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
