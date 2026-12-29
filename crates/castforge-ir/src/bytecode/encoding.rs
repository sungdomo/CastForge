//! MLIR bytecode binary format constants, prefix-varint/ZigZag codecs, and structured errors
//! (`castforge_ir::bytecode::encoding`).

use crate::{DEFAULT_MAX_INLINE_RESOURCE_BYTES, ResourceEmitPolicy};
use thiserror::Error;

/// Standard 4-byte MLIR bytecode magic header (`ML\xefR`).
pub const MLIR_BYTECODE_MAGIC: [u8; 4] = [b'M', b'L', 0xEF, b'R'];

/// Minimum MLIR bytecode format version supported by CastForge.
pub const MIN_BYTECODE_VERSION: u64 = 0;

/// Maximum MLIR bytecode format version supported by CastForge.
pub const MAX_BYTECODE_VERSION: u64 = 6;

/// Default MLIR bytecode format version emitted by CastForge.
pub const DEFAULT_BYTECODE_VERSION: u64 = 6;

/// Alignment padding byte used by the MLIR bytecode specification (`0xCB`).
pub const ALIGNMENT_BYTE: u8 = 0xCB;

/// Maximum nesting depth allowed when decoding recursive types or attributes.
pub const MAX_TYPE_ATTR_DEPTH: usize = 64;

/// Maximum cumulative expanded attribute and type nodes decoded by a single bytecode reader.
pub const MAX_EXPANDED_ATTR_TYPE_NODES: usize = 1_048_576;

/// Maximum cumulative estimated heap bytes for expanded attributes and types in a single reader.
pub const MAX_EXPANDED_ATTR_TYPE_BYTES: usize = 128 * 1024 * 1024;

/// Maximum initial `Vec::with_capacity` pre-allocation for untrusted bytecode counts.
pub(crate) const MAX_PREALLOC_CAPACITY: usize = 1024;

/// Returns `true` if `bytes` starts with the 4-byte `ML\xefR` MLIR bytecode magic header.
#[inline]
pub fn is_mlir_bytecode(bytes: &[u8]) -> bool {
    bytes.len() >= MLIR_BYTECODE_MAGIC.len() && bytes[..4] == MLIR_BYTECODE_MAGIC
}

/// Top-level and nested section identifiers in the MLIR bytecode format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SectionId {
    String = 0,
    Dialect = 1,
    AttrType = 2,
    AttrTypeOffset = 3,
    Ir = 4,
    Resource = 5,
    ResourceOffset = 6,
    DialectVersions = 7,
    Properties = 8,
}

impl SectionId {
    pub fn from_u8(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::String),
            1 => Some(Self::Dialect),
            2 => Some(Self::AttrType),
            3 => Some(Self::AttrTypeOffset),
            4 => Some(Self::Ir),
            5 => Some(Self::Resource),
            6 => Some(Self::ResourceOffset),
            7 => Some(Self::DialectVersions),
            8 => Some(Self::Properties),
            _ => None,
        }
    }
}

/// Bitflags in the operation encoding mask byte (`OpEncodingMask`).
pub mod op_mask {
    pub const HAS_ATTRS: u8 = 1 << 0;
    pub const HAS_RESULTS: u8 = 1 << 1;
    pub const HAS_OPERANDS: u8 = 1 << 2;
    pub const HAS_SUCCESSORS: u8 = 1 << 3;
    pub const HAS_INLINE_REGIONS: u8 = 1 << 4;
    pub const HAS_USE_LIST_ORDERS: u8 = 1 << 5;
    pub const HAS_PROPERTIES: u8 = 1 << 6;
}

/// Resource entry kinds in the MLIR `ResourceOffset` section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ResourceKind {
    Empty = 0,
    Bool = 1,
    String = 2,
    Blob = 3,
}

impl ResourceKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Empty),
            1 => Some(Self::Bool),
            2 => Some(Self::String),
            3 => Some(Self::Blob),
            _ => None,
        }
    }
}

/// Builtin dialect custom attribute bytecode tags (`BuiltinDialectBytecode`).
pub mod builtin_attr {
    pub const ARRAY: u64 = 0;
    pub const DICTIONARY: u64 = 1;
    pub const STRING: u64 = 2;
    pub const STRING_WITH_TYPE: u64 = 3;
    pub const FLAT_SYMBOL_REF: u64 = 4;
    pub const SYMBOL_REF: u64 = 5;
    pub const TYPE: u64 = 6;
    pub const UNIT: u64 = 7;
    pub const INTEGER: u64 = 8;
    pub const FLOAT: u64 = 9;
    pub const CALL_SITE_LOC: u64 = 10;
    pub const FILE_LINE_COL_LOC: u64 = 11;
    pub const FUSED_LOC: u64 = 12;
    pub const FUSED_LOC_WITH_METADATA: u64 = 13;
    pub const NAME_LOC: u64 = 14;
    pub const UNKNOWN_LOC: u64 = 15;
    pub const DENSE_RESOURCE_ELEMENTS: u64 = 16;
    pub const DENSE_ARRAY: u64 = 17;
    pub const DENSE_INT_OR_FP_ELEMENTS: u64 = 18;
    pub const DENSE_STRING_ELEMENTS: u64 = 19;
    pub const SPARSE_ELEMENTS: u64 = 20;
    pub const DISTINCT: u64 = 21;
    pub const FILE_LINE_COL_RANGE: u64 = 22;
}

/// Builtin dialect custom type bytecode tags (`BuiltinDialectBytecode`).
pub mod builtin_type {
    pub const INTEGER: u64 = 0;
    pub const INDEX: u64 = 1;
    pub const FUNCTION: u64 = 2;
    pub const BF16: u64 = 3;
    pub const F16: u64 = 4;
    pub const F32: u64 = 5;
    pub const F64: u64 = 6;
    pub const F80: u64 = 7;
    pub const F128: u64 = 8;
    pub const COMPLEX: u64 = 9;
    pub const MEMREF: u64 = 10;
    pub const MEMREF_WITH_LAYOUT: u64 = 11;
    pub const NONE: u64 = 12;
    pub const RANKED_TENSOR: u64 = 13;
    pub const RANKED_TENSOR_WITH_ENCODING: u64 = 14;
    pub const TUPLE: u64 = 15;
    pub const UNRANKED_MEMREF: u64 = 16;
    pub const UNRANKED_MEMREF_WITH_MEMORY_SPACE: u64 = 17;
    pub const UNRANKED_TENSOR: u64 = 18;
    pub const VECTOR: u64 = 19;
    pub const VECTOR_WITH_SCALABLE_DIMS: u64 = 20;
    pub const F8E5M2: u64 = 21;
    pub const F8E4M3FN: u64 = 22;
}

/// StableHLO dialect custom attribute bytecode tags (`StablehloBytecode`).
pub mod stablehlo_attr {
    pub const SCATTER_DIMENSION_NUMBERS: u64 = 0;
    pub const GATHER_DIMENSION_NUMBERS: u64 = 1;
    pub const DOT_DIMENSION_NUMBERS: u64 = 2;
    pub const CONV_DIMENSION_NUMBERS: u64 = 3;
    pub const COMPARISON_DIRECTION: u64 = 4;
    pub const COMPARISON_TYPE: u64 = 5;
    pub const PRECISION: u64 = 6;
    pub const FFT_TYPE: u64 = 7;
    pub const TRANSPOSE: u64 = 8;
    pub const CHANNEL_HANDLE: u64 = 9;
    pub const TYPE_EXTENSIONS: u64 = 10;
    pub const RNG_DISTRIBUTION: u64 = 11;
    pub const RNG_ALGORITHM: u64 = 12;
    pub const OUTPUT_OPERAND_ALIAS: u64 = 13;
    pub const CUSTOM_CALL_API_VERSION: u64 = 14;
}

/// StableHLO dialect custom type bytecode tags (`StablehloBytecode`).
pub mod stablehlo_type {
    pub const TOKEN: u64 = 0;
}

/// Configuration options for MLIR bytecode serialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BytecodeWriteOptions {
    /// Target MLIR bytecode format version (`0..=6`, default: `6`).
    pub version: u64,
    /// Producer string stored in the bytecode header (default: `"CastForge"`).
    pub producer: String,
    /// Policy controlling emission of `TensorStore` resources into the `Resource` section.
    pub emit_resources: ResourceEmitPolicy,
    /// Maximum cumulative raw payload bytes emitted under [`ResourceEmitPolicy::Auto`].
    pub max_inline_resource_bytes: usize,
}

impl Default for BytecodeWriteOptions {
    fn default() -> Self {
        Self {
            version: DEFAULT_BYTECODE_VERSION,
            producer: "CastForge".to_string(),
            emit_resources: ResourceEmitPolicy::Auto,
            max_inline_resource_bytes: DEFAULT_MAX_INLINE_RESOURCE_BYTES,
        }
    }
}

/// Structured error returned by the MLIR bytecode reader or writer.
#[derive(Debug, Error)]
pub enum BytecodeError {
    #[error("Byte offset {offset}: invalid MLIR bytecode magic header (expected `ML\\xefR`)")]
    InvalidMagic { offset: usize },

    #[error(
        "Byte offset {offset} (bytecode v{}): unexpected end of input while reading {context}",
        version.map(|v| v.to_string()).unwrap_or_else(|| "?".to_string())
    )]
    UnexpectedEof {
        offset: usize,
        version: Option<u64>,
        context: &'static str,
    },

    #[error(
        "Byte offset {offset}: unsupported MLIR bytecode version {version} \
         (supported versions: {min}..={max})"
    )]
    UnsupportedVersion {
        offset: usize,
        version: u64,
        min: u64,
        max: u64,
    },

    #[error("Byte offset {offset} (bytecode v{version}): invalid section {section_id}: {message}")]
    InvalidSection {
        offset: usize,
        version: u64,
        section_id: u8,
        message: String,
    },

    #[error("Byte offset {offset} (bytecode v{version}): invalid UTF-8 in {context}")]
    InvalidUtf8 {
        offset: usize,
        version: u64,
        context: &'static str,
    },

    #[error(
        "Byte offset {offset} (bytecode v{version}): invalid alignment {alignment} \
         (must be a non-zero power of two)"
    )]
    InvalidAlignment {
        offset: usize,
        version: u64,
        alignment: u64,
    },

    #[error(
        "Byte offset {offset} (bytecode v{version}): {kind} index {index} out of bounds \
         (table length {count})"
    )]
    IndexOutOfBounds {
        offset: usize,
        version: u64,
        kind: &'static str,
        index: u64,
        count: usize,
    },

    #[error(
        "Byte offset {offset} (bytecode v{version}): nesting depth exceeds maximum ({max_depth})"
    )]
    NestingDepthExceeded {
        offset: usize,
        version: u64,
        max_depth: usize,
    },

    #[error(
        "Byte offset {offset} (bytecode v{version}): tensor element count {elements} \
         exceeds limit ({limit})"
    )]
    TensorElementLimitExceeded {
        offset: usize,
        version: u64,
        elements: i64,
        limit: i64,
    },

    #[error("Byte offset {offset} (bytecode v{version}): {message}")]
    MemoryBudgetExceeded {
        offset: usize,
        version: u64,
        message: String,
    },

    #[error(
        "Byte offset {offset} (bytecode v{version}): unsupported custom {kind} encoding \
         code {code} for dialect `{dialect}`"
    )]
    UnsupportedDialectEncoding {
        offset: usize,
        version: u64,
        dialect: String,
        code: u64,
        kind: &'static str,
    },

    #[error("Byte offset {offset} (bytecode v{version}): invalid IR structure: {message}")]
    InvalidIr {
        offset: usize,
        version: u64,
        message: String,
    },

    #[error("MLIR bytecode encoding error: {message}")]
    EncodeError { message: String },
}

/// Encodes an unsigned 64-bit integer using MLIR's prefix-varint representation.
pub fn encode_varint(mut value: u64, out: &mut Vec<u8>) {
    if value < (1u64 << 7) {
        out.push(((value as u8) << 1) | 0x01);
        return;
    }
    if value >= (1u64 << 56) {
        out.push(0x00);
        out.extend_from_slice(&value.to_le_bytes());
        return;
    }
    // Determine how many extra bytes (1..=7) are needed.
    let mut num_extra = 1u32;
    while num_extra < 7 && value >= (1u64 << (7 * (num_extra + 1))) {
        num_extra += 1;
    }
    let low_bits = 7 - num_extra;
    let first_byte = if low_bits == 0 {
        1u8 << num_extra
    } else {
        let low_mask = (1u64 << low_bits) - 1;
        (((value & low_mask) as u8) << (num_extra + 1)) | (1u8 << num_extra)
    };
    out.push(first_byte);
    value >>= low_bits;
    for _ in 0..num_extra {
        out.push((value & 0xFF) as u8);
        value >>= 8;
    }
}

/// Encodes a signed 64-bit integer using ZigZag + MLIR prefix-varint representation.
#[inline]
pub fn encode_signed_varint(value: i64, out: &mut Vec<u8>) {
    let zigzag = ((value << 1) ^ (value >> 63)) as u64;
    encode_varint(zigzag, out);
}

/// Decodes an MLIR prefix-varint from `bytes` starting at `pos`, advancing `pos`.
pub fn decode_varint(
    bytes: &[u8],
    pos: &mut usize,
    base_offset: usize,
    version: Option<u64>,
    context: &'static str,
) -> Result<u64, BytecodeError> {
    let start = *pos;
    let Some(&first) = bytes.get(start) else {
        return Err(BytecodeError::UnexpectedEof {
            offset: base_offset + start,
            version,
            context,
        });
    };
    *pos = start + 1;
    if first == 0 {
        let end = *pos + 8;
        if end > bytes.len() {
            return Err(BytecodeError::UnexpectedEof {
                offset: base_offset + start,
                version,
                context,
            });
        }
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&bytes[*pos..end]);
        *pos = end;
        return Ok(u64::from_le_bytes(raw));
    }
    let num_extra = first.trailing_zeros() as usize;
    let end = *pos + num_extra;
    if end > bytes.len() {
        return Err(BytecodeError::UnexpectedEof {
            offset: base_offset + start,
            version,
            context,
        });
    }
    let mut value = if num_extra < 7 {
        u64::from(first >> (num_extra + 1))
    } else {
        0u64
    };
    let low_bits = 7 - num_extra;
    for i in 0..num_extra {
        value |= u64::from(bytes[*pos + i]) << (low_bits + 8 * i);
    }
    *pos = end;
    Ok(value)
}

/// Decodes a ZigZag-encoded signed MLIR prefix-varint from `bytes` starting at `pos`.
#[inline]
pub fn decode_signed_varint(
    bytes: &[u8],
    pos: &mut usize,
    base_offset: usize,
    version: Option<u64>,
    context: &'static str,
) -> Result<i64, BytecodeError> {
    let raw = decode_varint(bytes, pos, base_offset, version, context)?;
    let decoded = ((raw >> 1) as i64) ^ -((raw & 1) as i64);
    Ok(decoded)
}

/// Emits a framed MLIR bytecode section (with optional alignment) into `out`.
pub fn emit_section(out: &mut Vec<u8>, id: SectionId, data: &[u8], alignment: Option<u64>) {
    let has_align = alignment.is_some_and(|a| a > 1);
    let id_byte = (id as u8) | if has_align { 0x80 } else { 0x00 };
    out.push(id_byte);
    encode_varint(data.len() as u64, out);
    if let Some(align) = alignment
        && align > 1
    {
        encode_varint(align, out);
        let align_usize = align as usize;
        let rem = out.len() % align_usize;
        if rem != 0 {
            let pad = align_usize - rem;
            out.resize(out.len() + pad, ALIGNMENT_BYTE);
        }
    }
    out.extend_from_slice(data);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_varint_roundtrip_boundaries() {
        let cases: &[u64] = &[
            0,
            1,
            2,
            6,
            127,
            128,
            129,
            16_383,
            16_384,
            (1u64 << 21) - 1,
            1u64 << 21,
            (1u64 << 28) - 1,
            1u64 << 28,
            (1u64 << 35) - 1,
            1u64 << 35,
            (1u64 << 42) - 1,
            1u64 << 42,
            (1u64 << 49) - 1,
            1u64 << 49,
            (1u64 << 56) - 1,
            1u64 << 56,
            u64::MAX - 1,
            u64::MAX,
        ];
        for &v in cases {
            let mut buf = Vec::new();
            encode_varint(v, &mut buf);
            let mut pos = 0;
            let got = decode_varint(&buf, &mut pos, 0, Some(6), "test").expect("decode varint");
            assert_eq!(got, v, "roundtrip mismatch for {v}");
            assert_eq!(pos, buf.len());
        }
    }

    #[test]
    fn test_signed_varint_roundtrip() {
        let cases: &[i64] = &[0, 1, -1, 2, -2, 63, -64, 127, -128, i64::MIN, i64::MAX];
        for &v in cases {
            let mut buf = Vec::new();
            encode_signed_varint(v, &mut buf);
            let mut pos = 0;
            let got = decode_signed_varint(&buf, &mut pos, 0, Some(6), "test")
                .expect("decode signed varint");
            assert_eq!(got, v, "signed roundtrip mismatch for {v}");
            assert_eq!(pos, buf.len());
        }
    }

    #[test]
    fn test_bytecode_error_size_under_clippy_threshold() {
        assert!(
            size_of::<BytecodeError>() < 128,
            "BytecodeError should stay under 128 bytes"
        );
    }
}
