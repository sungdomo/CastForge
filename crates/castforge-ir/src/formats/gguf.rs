//! Binary GGUF v2/v3 importer and exporter with native K-quant storage, lazy `TensorStore`
//! indexing, on-demand block dequantization, and lossless typed metadata round-trip.

use super::{collect_module_tensors, sanitize_name};
use crate::{
    Attribute, DType, Dim, GgmlBlockStorage, Location, Module, OpName, TensorBacking, TensorEntry,
    TensorStore, TensorType, Type, bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits,
    f32_to_f16_bits,
};
use anyhow::{Context, Result, anyhow, bail};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::fs::{self, File};
use std::io::{BufReader, Cursor, Read};
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: usize = 32;
const MAX_GGUF_ALIGNMENT: usize = 1 << 20;
const MAX_GGUF_HEADER_COUNTS: u64 = 65_536;
const MAX_GGUF_ARRAY_DEPTH: usize = 32;
const MAX_GGUF_ARRAY_LEN: usize = 1_000_000;
const QK_K: usize = 256;

/// Maximum aggregate decoded elements allowed across all tensors in a single GGUF import.
pub const MAX_GGUF_TOTAL_ELEMENTS: usize = crate::MAX_INLINE_DENSE_ELEMENTS;

/// GGML tensor element encoding supported by the GGUF reader/writer.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    BF16 = 30,
}

impl GgmlType {
    /// Parses a GGML tensor type ID from the GGUF binary header.
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            10 => Ok(Self::Q2_K),
            11 => Ok(Self::Q3_K),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            15 => Ok(Self::Q8_K),
            30 => Ok(Self::BF16),
            other => bail!("Unsupported GGML tensor type id: {other}"),
        }
    }

    /// Number of scalar elements encoded per GGML block.
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 => 32,
            Self::Q2_K | Self::Q3_K | Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::Q8_K => QK_K,
        }
    }

    /// Byte size of a single GGML block.
    pub const fn block_byte_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2_K => 84,
            Self::Q3_K => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::Q8_K => 292,
        }
    }

    /// Returns `true` if this encoding is a block-quantized GGML format.
    pub const fn is_block_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    /// Computes the exact byte length for `num_elems` elements in this GGML format.
    pub fn tensor_byte_size(self, num_elems: usize) -> Result<usize> {
        let blocks = num_elems.div_ceil(self.block_elements());
        blocks
            .checked_mul(self.block_byte_size())
            .ok_or_else(|| anyhow!("GGUF {self:?} tensor byte length overflow"))
    }
}

/// GGUF v2/v3 metadata value type tag (`gguf_metadata_value_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum GgufValueType {
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    /// Parses a GGUF metadata value type ID.
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::UInt8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::UInt16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::UInt32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::UInt64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            other => bail!("Unsupported GGUF metadata value type: {other}"),
        }
    }
}

/// Typed GGUF v2/v3 metadata value preserving all scalar, string, and array KV types.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GgufMetadataValue {
    UInt8(u8),
    Int8(i8),
    UInt16(u16),
    Int16(i16),
    UInt32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array {
        elem_type: GgufValueType,
        values: Vec<GgufMetadataValue>,
    },
    UInt64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufMetadataValue {
    /// Returns the GGUF type tag corresponding to this metadata value.
    pub const fn value_type(&self) -> GgufValueType {
        match self {
            Self::UInt8(_) => GgufValueType::UInt8,
            Self::Int8(_) => GgufValueType::Int8,
            Self::UInt16(_) => GgufValueType::UInt16,
            Self::Int16(_) => GgufValueType::Int16,
            Self::UInt32(_) => GgufValueType::UInt32,
            Self::Int32(_) => GgufValueType::Int32,
            Self::Float32(_) => GgufValueType::Float32,
            Self::Bool(_) => GgufValueType::Bool,
            Self::String(_) => GgufValueType::String,
            Self::Array { .. } => GgufValueType::Array,
            Self::UInt64(_) => GgufValueType::UInt64,
            Self::Int64(_) => GgufValueType::Int64,
            Self::Float64(_) => GgufValueType::Float64,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_alignment_usize(&self) -> Option<usize> {
        match self {
            Self::UInt8(v) => Some(*v as usize),
            Self::UInt16(v) => Some(*v as usize),
            Self::UInt32(v) => usize::try_from(*v).ok(),
            Self::UInt64(v) => usize::try_from(*v).ok(),
            Self::Int8(v) => usize::try_from(*v).ok(),
            Self::Int16(v) => usize::try_from(*v).ok(),
            Self::Int32(v) => usize::try_from(*v).ok(),
            Self::Int64(v) => usize::try_from(*v).ok(),
            Self::String(s) => s.parse::<usize>().ok(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct GgufTensorInfo {
    name: String,
    shape: Vec<i64>,
    num_elems: usize,
    ggml_type: GgmlType,
    abs_offset: u64,
    byte_len: usize,
}

struct ParsedGgufHeader {
    model_name: String,
    metadata: IndexMap<String, GgufMetadataValue>,
    tensors: Vec<GgufTensorInfo>,
}

struct CountingReader<R> {
    inner: R,
    bytes_read: u64,
    total_len: u64,
}

impl<R: Read> CountingReader<R> {
    fn new(inner: R, total_len: u64) -> Self {
        Self {
            inner,
            bytes_read: 0,
            total_len,
        }
    }

    fn remaining(&self) -> u64 {
        self.total_len.saturating_sub(self.bytes_read)
    }

    fn read_exact_bytes(&mut self, buf: &mut [u8], ctx: &str) -> Result<()> {
        if (buf.len() as u64) > self.remaining() {
            bail!("Unexpected EOF reading {ctx}");
        }
        self.inner
            .read_exact(buf)
            .with_context(|| format!("Unexpected EOF reading {ctx}"))?;
        self.bytes_read = self
            .bytes_read
            .checked_add(buf.len() as u64)
            .ok_or_else(|| anyhow!("GGUF stream offset overflow"))?;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8> {
        let mut buf = [0u8; 1];
        self.read_exact_bytes(&mut buf, "u8")?;
        Ok(buf[0])
    }

    fn read_u16(&mut self) -> Result<u16> {
        let mut buf = [0u8; 2];
        self.read_exact_bytes(&mut buf, "u16")?;
        Ok(u16::from_le_bytes(buf))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let mut buf = [0u8; 4];
        self.read_exact_bytes(&mut buf, "u32")?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let mut buf = [0u8; 8];
        self.read_exact_bytes(&mut buf, "u64")?;
        Ok(u64::from_le_bytes(buf))
    }

    fn read_gguf_string(&mut self) -> Result<String> {
        let len_u64 = self.read_u64()?;
        if len_u64 > self.remaining() {
            bail!("Unexpected EOF reading GGUF string");
        }
        let len = usize::try_from(len_u64).context("GGUF string length overflow")?;
        let mut buf = vec![0u8; len];
        self.read_exact_bytes(&mut buf, "GGUF string")?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }
}

fn read_gguf_value<R: Read>(
    reader: &mut CountingReader<R>,
    val_ty: GgufValueType,
    depth: usize,
) -> Result<GgufMetadataValue> {
    if depth > MAX_GGUF_ARRAY_DEPTH {
        bail!("GGUF metadata array nesting exceeds max depth ({MAX_GGUF_ARRAY_DEPTH})");
    }
    match val_ty {
        GgufValueType::UInt8 => Ok(GgufMetadataValue::UInt8(reader.read_u8()?)),
        GgufValueType::Int8 => Ok(GgufMetadataValue::Int8(reader.read_u8()? as i8)),
        GgufValueType::UInt16 => Ok(GgufMetadataValue::UInt16(reader.read_u16()?)),
        GgufValueType::Int16 => Ok(GgufMetadataValue::Int16(reader.read_u16()? as i16)),
        GgufValueType::UInt32 => Ok(GgufMetadataValue::UInt32(reader.read_u32()?)),
        GgufValueType::Int32 => Ok(GgufMetadataValue::Int32(reader.read_u32()? as i32)),
        GgufValueType::Float32 => Ok(GgufMetadataValue::Float32(f32::from_bits(
            reader.read_u32()?,
        ))),
        GgufValueType::Bool => Ok(GgufMetadataValue::Bool(reader.read_u8()? != 0)),
        GgufValueType::String => Ok(GgufMetadataValue::String(reader.read_gguf_string()?)),
        GgufValueType::Array => {
            let elem_ty = GgufValueType::from_u32(reader.read_u32()?)?;
            let len_u64 = reader.read_u64()?;
            let len = usize::try_from(len_u64).context("GGUF array length overflows usize")?;
            if len > MAX_GGUF_ARRAY_LEN {
                bail!("GGUF metadata array length {len} exceeds safety limit");
            }
            if len_u64 > reader.remaining() {
                bail!("Unexpected EOF reading GGUF metadata array");
            }
            let mut values = Vec::with_capacity(len.min(4096));
            for _ in 0..len {
                values.push(read_gguf_value(reader, elem_ty, depth + 1)?);
            }
            Ok(GgufMetadataValue::Array {
                elem_type: elem_ty,
                values,
            })
        }
        GgufValueType::UInt64 => Ok(GgufMetadataValue::UInt64(reader.read_u64()?)),
        GgufValueType::Int64 => Ok(GgufMetadataValue::Int64(reader.read_u64()? as i64)),
        GgufValueType::Float64 => Ok(GgufMetadataValue::Float64(f64::from_bits(
            reader.read_u64()?,
        ))),
    }
}

fn parse_gguf_header<R: Read>(inner: R, total_len: u64) -> Result<ParsedGgufHeader> {
    if total_len < 24 {
        bail!("Invalid GGUF header magic (expected 'GGUF')");
    }
    let mut reader = CountingReader::new(inner, total_len);
    let mut magic = [0u8; 4];
    reader.read_exact_bytes(&mut magic, "GGUF magic")?;
    if &magic != GGUF_MAGIC {
        bail!("Invalid GGUF header magic (expected 'GGUF')");
    }
    let version = reader.read_u32()?;
    if !(2..=3).contains(&version) {
        bail!("Unsupported GGUF version: {version}");
    }
    let tensor_count_u64 = reader.read_u64()?;
    let kv_count_u64 = reader.read_u64()?;
    if tensor_count_u64 > MAX_GGUF_HEADER_COUNTS || kv_count_u64 > MAX_GGUF_HEADER_COUNTS {
        bail!(
            "GGUF header counts (tensors={tensor_count_u64}, kv={kv_count_u64}) \
             exceed safety limit"
        );
    }
    let tensor_count = tensor_count_u64 as usize;
    let kv_count = kv_count_u64 as usize;

    let mut model_name = "gguf_model".to_string();
    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    let mut metadata = IndexMap::with_capacity(kv_count.min(256));
    for _ in 0..kv_count {
        let key = reader.read_gguf_string()?;
        let val_ty = GgufValueType::from_u32(reader.read_u32()?)?;
        let val = read_gguf_value(&mut reader, val_ty, 0)?;
        if key == "general.name"
            && let Some(s) = val.as_str()
        {
            model_name = sanitize_name(s);
        } else if key == "general.alignment"
            && let Some(a) = val.as_alignment_usize()
        {
            if a == 0 || !a.is_power_of_two() || a > MAX_GGUF_ALIGNMENT {
                bail!("GGUF general.alignment {a} is invalid or exceeds 1 MiB");
            }
            alignment = a;
        }
        metadata.insert(key, val);
    }

    let mut raw_infos = Vec::with_capacity(tensor_count.min(4096));
    let mut total_elems = 0usize;
    for _ in 0..tensor_count {
        let name = reader.read_gguf_string()?;
        let n_dims_u32 = reader.read_u32()?;
        if n_dims_u32 > 16 {
            bail!("GGUF tensor `{name}` rank {n_dims_u32} exceeds maximum rank 16");
        }
        let n_dims = n_dims_u32 as usize;
        let mut raw_dims = Vec::with_capacity(n_dims);
        let mut checked_elems = 1usize;
        for _ in 0..n_dims {
            let d = reader.read_u64()?;
            let di = i64::try_from(d).context("GGUF dimension overflows i64")?;
            if di < 0 {
                bail!("GGUF tensor `{name}` has negative dimension {di}");
            }
            checked_elems = checked_elems
                .checked_mul((di.max(1)) as usize)
                .ok_or_else(|| anyhow!("GGUF tensor `{name}` dimension product overflow"))?;
            if checked_elems > TensorType::max_tensor_elements() as usize {
                bail!("GGUF tensor `{name}` exceeds max tensor element limit");
            }
            raw_dims.push(di);
        }
        total_elems = total_elems
            .checked_add(checked_elems)
            .ok_or_else(|| anyhow!("GGUF aggregate tensor element count overflow"))?;
        if total_elems > MAX_GGUF_TOTAL_ELEMENTS {
            bail!(
                "GGUF aggregate decoded elements ({total_elems}) exceed safety limit \
                 ({MAX_GGUF_TOTAL_ELEMENTS})"
            );
        }
        // GGUF stores dimensions inner-most first; reverse into row-major [M, N]
        raw_dims.reverse();
        if raw_dims.is_empty() {
            raw_dims.push(1);
        }
        let ggml_type = GgmlType::from_u32(reader.read_u32()?)?;
        let offset = reader.read_u64()?;
        raw_infos.push((name, raw_dims, checked_elems, ggml_type, offset));
    }

    let data_base = reader
        .bytes_read
        .checked_next_multiple_of(alignment as u64)
        .ok_or_else(|| anyhow!("GGUF alignment overflow"))?;

    let mut tensors = Vec::with_capacity(raw_infos.len());
    let mut byte_ranges: Vec<(u64, u64, String)> = Vec::with_capacity(raw_infos.len());
    for (name, shape, num_elems, ggml_type, rel_offset) in raw_infos {
        let byte_len = ggml_type.tensor_byte_size(num_elems)?;
        let abs_offset = data_base
            .checked_add(rel_offset)
            .ok_or_else(|| anyhow!("GGUF tensor `{name}` offset overflow"))?;
        let abs_end = abs_offset
            .checked_add(byte_len as u64)
            .ok_or_else(|| anyhow!("GGUF tensor `{name}` slice end overflow"))?;
        if abs_end > total_len {
            bail!(
                "GGUF {ggml_type:?} tensor `{name}` data out of bounds \
                 (end={abs_end}, total={total_len})"
            );
        }
        if abs_offset < abs_end {
            byte_ranges.push((abs_offset, abs_end, name.clone()));
        }
        tensors.push(GgufTensorInfo {
            name,
            shape,
            num_elems,
            ggml_type,
            abs_offset,
            byte_len,
        });
    }
    check_no_overlapping_gguf_ranges(&mut byte_ranges)?;

    Ok(ParsedGgufHeader {
        model_name,
        metadata,
        tensors,
    })
}

fn build_gguf_module(header: ParsedGgufHeader, store: TensorStore) -> Module {
    let mut module = Module::new(Some(header.model_name));
    let fn_blk = module.create_block(None);
    let fn_reg = module.create_region(vec![fn_blk]);

    let first_k = header
        .tensors
        .first()
        .and_then(|info| info.shape.first().copied())
        .filter(|&d| d > 0)
        .unwrap_or(4);
    let cur_rows = 1i64;
    let mut cur_cols = first_k;
    let in_ty = Type::Tensor(TensorType::new(
        vec![Dim::Static(cur_rows), Dim::Static(first_k)],
        DType::F32,
    ));
    let mut cur_val = module.add_block_argument(fn_blk, Some("x".to_string()), in_ty.clone());

    for (idx, info) in header.tensors.iter().enumerate() {
        let dims: Vec<Dim> = info.shape.iter().map(|&d| Dim::Static(d)).collect();
        let const_ty = TensorType::new(dims, DType::F32);
        let mut const_attrs = IndexMap::new();
        const_attrs.insert(
            "value".to_string(),
            Attribute::TensorRef {
                key: info.name.clone(),
                ty: const_ty.clone(),
            },
        );
        let w_op = module.add_operation(
            fn_blk,
            OpName::new("stablehlo", "constant"),
            SmallVec::new(),
            vec![(Some(format!("w{idx}")), Type::Tensor(const_ty))],
            const_attrs,
            Vec::new(),
            true,
            Location::Unknown,
        );
        let w_val = module.ops[w_op].results[0];

        if info.shape.len() == 2 && info.shape[0] == cur_cols {
            let next_cols = info.shape[1];
            let mut dot_attrs = IndexMap::new();
            dot_attrs.insert(
                "lhs_contracting_dimensions".to_string(),
                Attribute::DenseIntArray(vec![1]),
            );
            dot_attrs.insert(
                "rhs_contracting_dimensions".to_string(),
                Attribute::DenseIntArray(vec![0]),
            );
            let out_ty = Type::Tensor(TensorType::new(
                vec![Dim::Static(cur_rows), Dim::Static(next_cols)],
                DType::F32,
            ));
            let op_id = module.add_operation(
                fn_blk,
                OpName::new("stablehlo", "dot_general"),
                SmallVec::from_slice(&[cur_val, w_val]),
                vec![(Some(format!("h{idx}")), out_ty)],
                dot_attrs,
                Vec::new(),
                true,
                Location::Unknown,
            );
            cur_cols = next_cols;
            cur_val = module.ops[op_id].results[0];
        } else if info.shape.len() == 2 && info.shape[0] == cur_rows && info.shape[1] == cur_cols {
            let out_ty = Type::Tensor(TensorType::new(
                vec![Dim::Static(cur_rows), Dim::Static(cur_cols)],
                DType::F32,
            ));
            let op_id = module.add_operation(
                fn_blk,
                OpName::new("stablehlo", "add"),
                SmallVec::from_slice(&[cur_val, w_val]),
                vec![(Some(format!("h{idx}")), out_ty)],
                IndexMap::new(),
                Vec::new(),
                true,
                Location::Unknown,
            );
            cur_val = module.ops[op_id].results[0];
        } else if info.shape.len() == 1 && info.shape[0] == cur_cols {
            let out_ty = Type::Tensor(TensorType::new(
                vec![Dim::Static(cur_rows), Dim::Static(cur_cols)],
                DType::F32,
            ));
            let mut bc_attrs = IndexMap::new();
            bc_attrs.insert(
                "broadcast_dimensions".to_string(),
                Attribute::DenseIntArray(vec![1]),
            );
            let bc_op = module.add_operation(
                fn_blk,
                OpName::new("stablehlo", "broadcast_in_dim"),
                SmallVec::from_slice(&[w_val]),
                vec![(Some(format!("bc{idx}")), out_ty.clone())],
                bc_attrs,
                Vec::new(),
                true,
                Location::Unknown,
            );
            let bc_val = module.ops[bc_op].results[0];
            let elem_op = if info.name.contains("norm") {
                "multiply"
            } else {
                "add"
            };
            let op_id = module.add_operation(
                fn_blk,
                OpName::new("stablehlo", elem_op),
                SmallVec::from_slice(&[cur_val, bc_val]),
                vec![(Some(format!("h{idx}")), out_ty)],
                IndexMap::new(),
                Vec::new(),
                true,
                Location::Unknown,
            );
            cur_val = module.ops[op_id].results[0];
        }
    }

    let out_ty = Type::Tensor(TensorType::new(
        vec![Dim::Static(cur_rows), Dim::Static(cur_cols)],
        DType::F32,
    ));
    module.add_operation(
        fn_blk,
        OpName::new("func", "return"),
        SmallVec::from_slice(&[cur_val]),
        Vec::new(),
        IndexMap::new(),
        Vec::new(),
        true,
        Location::Unknown,
    );

    let mut fn_attrs = IndexMap::new();
    fn_attrs.insert(
        "sym_name".to_string(),
        Attribute::String("forward".to_string()),
    );
    fn_attrs.insert(
        "function_type".to_string(),
        Attribute::Type(Type::Function {
            inputs: vec![in_ty],
            results: vec![out_ty],
        }),
    );
    let root_blk = module.body_block();
    module.add_operation(
        root_blk,
        OpName::new("func", "func"),
        SmallVec::new(),
        Vec::new(),
        fn_attrs,
        vec![fn_reg],
        true,
        Location::Unknown,
    );
    module.tensor_store = store;
    module.gguf_metadata = header.metadata;
    module
}

/// Lazily imports a binary `.gguf` file from disk into a CastForge [`Module`] + [`TensorStore`].
///
/// Reads only the GGUF header, metadata KV entries, and tensor table; tensor payloads remain on
/// disk as external file slices until requested via [`TensorStore::resolve_f32_attr`] or export.
pub fn import_gguf_file(path: impl AsRef<Path>) -> Result<Module> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)
        .with_context(|| format!("Failed to open GGUF file {}", path_ref.display()))?;
    let file_len = file
        .metadata()
        .with_context(|| format!("Failed to stat GGUF file {}", path_ref.display()))?
        .len();
    let header = parse_gguf_header(BufReader::new(file), file_len)?;

    let mut store = TensorStore::new();
    for info in &header.tensors {
        let dims: Vec<Dim> = info.shape.iter().map(|&d| Dim::Static(d)).collect();
        let entry = if info.ggml_type.is_block_quantized() {
            TensorEntry {
                name: info.name.clone(),
                ty: TensorType::new(dims, DType::F32),
                backing: TensorBacking::QuantizedBlocks {
                    ggml_type: info.ggml_type,
                    storage: GgmlBlockStorage::ExternalFile {
                        path: path_ref.to_path_buf(),
                        offset: info.abs_offset,
                        length: info.byte_len as u64,
                    },
                },
            }
        } else {
            let dtype = match info.ggml_type {
                GgmlType::F16 => DType::F16,
                GgmlType::BF16 => DType::BF16,
                _ => DType::F32,
            };
            TensorEntry {
                name: info.name.clone(),
                ty: TensorType::new(dims, dtype),
                backing: TensorBacking::ExternalFile {
                    path: path_ref.to_path_buf(),
                    offset: info.abs_offset,
                    length: info.byte_len as u64,
                },
            }
        };
        store
            .try_insert(entry)
            .context("GGUF import exceeded TensorStore budget")?;
    }

    Ok(build_gguf_module(header, store))
}

/// Parses a binary GGUF v2/v3 byte buffer, stores compressed quantized blocks in `TensorStore`,
/// preserves all typed metadata KV entries, and constructs a StableHLO forward graph using
/// `dense_resource<...>` (`Attribute::TensorRef`) constants.
pub fn import_gguf_bytes(bytes: &[u8]) -> Result<Module> {
    let header = parse_gguf_header(Cursor::new(bytes), bytes.len() as u64)?;

    let mut store = TensorStore::new();
    for info in &header.tensors {
        let start =
            usize::try_from(info.abs_offset).context("GGUF tensor offset overflows usize")?;
        let end = start
            .checked_add(info.byte_len)
            .ok_or_else(|| anyhow!("GGUF tensor `{}` slice end overflow", info.name))?;
        let slice = bytes
            .get(start..end)
            .ok_or_else(|| anyhow!("GGUF tensor `{}` data out of bounds", info.name))?;
        let dims: Vec<Dim> = info.shape.iter().map(|&d| Dim::Static(d)).collect();
        let entry = match info.ggml_type {
            GgmlType::F32 => {
                let vals = decode_ggml_blocks(slice, info.num_elems, GgmlType::F32)?;
                TensorEntry::from_f32(info.name.clone(), TensorType::new(dims, DType::F32), vals)
            }
            GgmlType::F16 => TensorEntry {
                name: info.name.clone(),
                ty: TensorType::new(dims, DType::F16),
                backing: TensorBacking::InMemory(slice.to_vec()),
            },
            GgmlType::BF16 => TensorEntry {
                name: info.name.clone(),
                ty: TensorType::new(dims, DType::BF16),
                backing: TensorBacking::InMemory(slice.to_vec()),
            },
            qtype => TensorEntry {
                name: info.name.clone(),
                ty: TensorType::new(dims, DType::F32),
                backing: TensorBacking::QuantizedBlocks {
                    ggml_type: qtype,
                    storage: GgmlBlockStorage::InMemory(slice.to_vec()),
                },
            },
        };
        store
            .try_insert(entry)
            .context("GGUF import exceeded TensorStore budget")?;
    }

    Ok(build_gguf_module(header, store))
}

/// Serializes all tensors in `module.tensor_store` (or inline constants) and preserved
/// `module.gguf_metadata` KV entries into a valid binary GGUF v3 byte buffer.
pub fn export_gguf_bytes(module: &Module) -> Result<Vec<u8>> {
    export_gguf_bytes_impl(module, None)
}

/// Serializes a CastForge [`Module`] into a binary GGUF v3 byte buffer, passing through
/// unmodified block-quantized tensors verbatim and encoding modified/float tensors to
/// `f32_target` (e.g., `Q4_0`, `Q8_0`, `Q8_K`, `F16`, `BF16`, or `F32`).
pub fn export_gguf_bytes_with_target(module: &Module, f32_target: GgmlType) -> Result<Vec<u8>> {
    export_gguf_bytes_impl(module, Some(f32_target))
}

fn export_gguf_bytes_impl(module: &Module, f32_target: Option<GgmlType>) -> Result<Vec<u8>> {
    let store = collect_module_tensors(module);
    let mut out = Vec::new();
    out.extend_from_slice(GGUF_MAGIC);
    out.extend_from_slice(&3u32.to_le_bytes()); // version 3
    let tensor_count = store.len() as u64;
    out.extend_from_slice(&tensor_count.to_le_bytes());

    let has_general_name = module.gguf_metadata.contains_key("general.name");
    let kv_count = (module.gguf_metadata.len() + usize::from(!has_general_name)) as u64;
    out.extend_from_slice(&kv_count.to_le_bytes());

    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    for (k, v) in &module.gguf_metadata {
        if k == "general.alignment"
            && let Some(a) = v.as_alignment_usize()
            && a > 0
            && a.is_power_of_two()
            && a <= MAX_GGUF_ALIGNMENT
        {
            alignment = a;
        }
        write_gguf_string(&mut out, k);
        out.extend_from_slice(&(v.value_type() as u32).to_le_bytes());
        write_gguf_value(&mut out, v);
    }
    if !has_general_name {
        let mod_name = module.name.as_deref().unwrap_or("castforge_model");
        write_gguf_string(&mut out, "general.name");
        out.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        write_gguf_string(&mut out, mod_name);
    }

    let mut raw_payloads: Vec<Vec<u8>> = Vec::with_capacity(store.len());
    let mut current_offset = 0usize;

    for (name, tensor) in store.iter() {
        write_gguf_string(&mut out, name);
        let static_dims: Vec<u64> = tensor
            .ty
            .shape
            .iter()
            .map(|d| match d {
                Dim::Static(n) if *n > 0 => *n as u64,
                _ => 1,
            })
            .collect();
        let n_dims = static_dims.len().max(1) as u32;
        out.extend_from_slice(&n_dims.to_le_bytes());
        // GGUF stores dimensions inner-most first
        for &d in static_dims.iter().rev() {
            out.extend_from_slice(&d.to_le_bytes());
        }
        let expected_len = tensor
            .ty
            .num_elements()
            .map(|n| n as usize)
            .unwrap_or(1)
            .max(1);

        let (ggml_ty, mut bytes) = match &tensor.backing {
            TensorBacking::QuantizedBlocks { ggml_type, storage } => {
                let raw = match storage {
                    GgmlBlockStorage::InMemory(b) => b.clone(),
                    GgmlBlockStorage::ExternalFile {
                        path,
                        offset,
                        length,
                    } => TensorStore::read_external_slice(path, *offset, *length).with_context(
                        || {
                            format!(
                                "Failed to read external GGUF tensor `{name}` from {}",
                                path.display()
                            )
                        },
                    )?,
                };
                (*ggml_type, raw)
            }
            TensorBacking::QuantizedI8 {
                data,
                scale,
                zero_point,
            } if *zero_point == 0 => {
                // Q8_0 block: 2-byte f16 scale + 32 x i8 quants = 34 bytes per 32 elements
                let blocks = data.len().max(1).div_ceil(32);
                let mut b = Vec::with_capacity(blocks * 34);
                let sc_bits = f32_to_f16_bits(*scale).to_le_bytes();
                for blk_idx in 0..blocks {
                    b.extend_from_slice(&sc_bits);
                    for i in 0..32 {
                        let q = data.get(blk_idx * 32 + i).copied().unwrap_or(0);
                        b.push(q as u8);
                    }
                }
                (GgmlType::Q8_0, b)
            }
            TensorBacking::QuantizedI8 {
                data,
                scale,
                zero_point,
            } => {
                // GGUF Q8_0 has no zero-point field; dequantize asymmetric tensors to F32.
                let zp = *zero_point as f32;
                let mut b = Vec::with_capacity(data.len() * 4);
                for &q in data {
                    let v = (q as f32 - zp) * *scale;
                    b.extend_from_slice(&v.to_le_bytes());
                }
                (GgmlType::F32, b)
            }
            TensorBacking::InMemory(raw)
                if f32_target.is_none()
                    && matches!(tensor.ty.dtype, DType::F32 | DType::F16 | DType::BF16)
                    && raw.len() == expected_len * dtype_raw_elem_bytes(&tensor.ty.dtype) =>
            {
                (dtype_to_ggml_float(&tensor.ty.dtype), raw.clone())
            }
            TensorBacking::ExternalFile {
                path,
                offset,
                length,
            } if f32_target.is_none()
                && matches!(tensor.ty.dtype, DType::F32 | DType::F16 | DType::BF16)
                && *length as usize == expected_len * dtype_raw_elem_bytes(&tensor.ty.dtype) =>
            {
                let raw = TensorStore::read_external_slice(path, *offset, *length).with_context(
                    || {
                        format!(
                            "Failed to read external float tensor `{name}` from {}",
                            path.display()
                        )
                    },
                )?;
                (dtype_to_ggml_float(&tensor.ty.dtype), raw)
            }
            _ => {
                let attr = Attribute::TensorRef {
                    key: name.clone(),
                    ty: tensor.ty.clone(),
                };
                let f32_vals = store
                    .resolve_f32_attr(&attr, expected_len)
                    .or_else(|| tensor.as_f32_slice().map(|s| s.to_vec()))
                    .ok_or_else(|| anyhow!("Failed to resolve float tensor `{name}` for GGUF"))?;
                let target = f32_target.unwrap_or_else(|| dtype_to_ggml_float(&tensor.ty.dtype));
                let encoded = encode_ggml_blocks(&f32_vals, target).with_context(|| {
                    format!("Failed to encode GGUF tensor `{name}` as {target:?}")
                })?;
                (target, encoded)
            }
        };
        out.extend_from_slice(&(ggml_ty as u32).to_le_bytes());
        out.extend_from_slice(&(current_offset as u64).to_le_bytes());
        let padded_len = bytes.len().div_ceil(alignment) * alignment;
        bytes.resize(padded_len, 0);
        current_offset += bytes.len();
        raw_payloads.push(bytes);
    }

    let aligned_header = out.len().div_ceil(alignment) * alignment;
    out.resize(aligned_header, 0);
    for payload in raw_payloads {
        out.extend_from_slice(&payload);
    }
    Ok(out)
}

fn dtype_raw_elem_bytes(dtype: &DType) -> usize {
    match dtype {
        DType::F16 | DType::BF16 => 2,
        _ => 4,
    }
}

fn dtype_to_ggml_float(dtype: &DType) -> GgmlType {
    match dtype {
        DType::F16 => GgmlType::F16,
        DType::BF16 => GgmlType::BF16,
        _ => GgmlType::F32,
    }
}

/// Exports a CastForge [`Module`] to a binary GGUF v3 file on disk.
pub fn export_gguf_file(module: &Module, path: impl AsRef<Path>) -> Result<()> {
    let bytes = export_gguf_bytes(module)?;
    fs::write(path.as_ref(), bytes)
        .with_context(|| format!("Failed to write GGUF file {}", path.as_ref().display()))
}

/// A-to-B Model Import Translator (`Bytes(GGUF) -> Ir(Module)`).
#[derive(Default)]
pub struct GgufImportTranslator;

impl crate::Translator for GgufImportTranslator {
    fn name(&self) -> &str {
        "import-gguf"
    }

    fn input_kind(&self) -> &'static str {
        "bytes"
    }

    fn output_kind(&self) -> &'static str {
        "ir"
    }

    fn translate(&mut self, input: crate::Payload) -> Result<crate::Payload> {
        let bytes = input.into_bytes()?;
        let module = import_gguf_bytes(&bytes)?;
        Ok(crate::Payload::from_ir(module))
    }
}

/// A-to-B Model Export Translator (`Ir(Module) -> Bytes(GGUF v3)`).
#[derive(Default)]
pub struct GgufExportTranslator;

impl crate::Translator for GgufExportTranslator {
    fn name(&self) -> &str {
        "export-gguf"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "bytes"
    }

    fn translate(&mut self, input: crate::Payload) -> Result<crate::Payload> {
        let module = input.into_ir()?;
        Ok(crate::Payload::Bytes(export_gguf_bytes(&module)?))
    }
}

fn write_gguf_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_gguf_value(out: &mut Vec<u8>, val: &GgufMetadataValue) {
    match val {
        GgufMetadataValue::UInt8(v) => out.push(*v),
        GgufMetadataValue::Int8(v) => out.push(*v as u8),
        GgufMetadataValue::UInt16(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::Int16(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::UInt32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::Int32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::Float32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::Bool(v) => out.push(u8::from(*v)),
        GgufMetadataValue::String(s) => write_gguf_string(out, s),
        GgufMetadataValue::Array { elem_type, values } => {
            out.extend_from_slice(&(*elem_type as u32).to_le_bytes());
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for elem in values {
                write_gguf_value(out, elem);
            }
        }
        GgufMetadataValue::UInt64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::Int64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufMetadataValue::Float64(v) => out.extend_from_slice(&v.to_le_bytes()),
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn check_no_overlapping_gguf_ranges(ranges: &mut [(u64, u64, String)]) -> Result<()> {
    ranges.sort_unstable_by_key(|(s, e, _)| (*s, *e));
    for pair in ranges.windows(2) {
        let (_, prev_end, prev_name) = &pair[0];
        let (curr_start, curr_end, curr_name) = &pair[1];
        if *prev_end > *curr_start {
            bail!(
                "Overlapping GGUF tensor data range [{curr_start}, {curr_end}) for tensor \
                 `{curr_name}` overlaps `{prev_name}`"
            );
        }
    }
    Ok(())
}

/// Decodes a raw GGML byte slice into `num_elems` `f32` values using official GGML block formulas.
///
/// Rejects truncated or block-misaligned slices with explicit bounds checks before decoding.
pub fn decode_ggml_blocks(raw: &[u8], num_elems: usize, ggml_type: GgmlType) -> Result<Vec<f32>> {
    let block_bytes = ggml_type.block_byte_size();
    if !raw.len().is_multiple_of(block_bytes) {
        bail!(
            "GGUF {ggml_type:?} block slice length {} is not aligned to block size {block_bytes}",
            raw.len()
        );
    }
    let required_bytes = ggml_type.tensor_byte_size(num_elems)?;
    if raw.len() < required_bytes {
        bail!(
            "GGUF {ggml_type:?} block slice truncated: got {} bytes, need at least \
             {required_bytes} bytes for {num_elems} elements",
            raw.len()
        );
    }
    let slice = &raw[..required_bytes];
    let mut out = Vec::with_capacity(num_elems);

    match ggml_type {
        GgmlType::F32 => {
            for &c in slice.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(c));
            }
        }
        GgmlType::F16 => {
            for &c in slice.as_chunks::<2>().0 {
                out.push(f16_bits_to_f32(u16::from_le_bytes(c)));
            }
        }
        GgmlType::BF16 => {
            for &c in slice.as_chunks::<2>().0 {
                out.push(bf16_bits_to_f32(u16::from_le_bytes(c)));
            }
        }
        GgmlType::Q4_0 => {
            for blk in slice.as_chunks::<18>().0 {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                let mut tmp = [0.0f32; 32];
                for j in 0..16 {
                    let x0 = (qs[j] & 0x0f) as i32 - 8;
                    let x1 = (qs[j] >> 4) as i32 - 8;
                    tmp[j] = (x0 as f32) * d;
                    tmp[j + 16] = (x1 as f32) * d;
                }
                let take = (num_elems - out.len()).min(32);
                out.extend_from_slice(&tmp[..take]);
            }
        }
        GgmlType::Q4_1 => {
            for blk in slice.as_chunks::<20>().0 {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let qs = &blk[4..20];
                let mut tmp = [0.0f32; 32];
                for j in 0..16 {
                    let x0 = (qs[j] & 0x0f) as f32;
                    let x1 = (qs[j] >> 4) as f32;
                    tmp[j] = x0 * d + m;
                    tmp[j + 16] = x1 * d + m;
                }
                let take = (num_elems - out.len()).min(32);
                out.extend_from_slice(&tmp[..take]);
            }
        }
        GgmlType::Q5_0 => {
            for blk in slice.as_chunks::<22>().0 {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                let mut tmp = [0.0f32; 32];
                for j in 0..16 {
                    let xh0 = (((qh >> j) & 1) << 4) as u8;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                    let x0 = (((qs[j] & 0x0f) | xh0) as i32) - 16;
                    let x1 = (((qs[j] >> 4) | xh1) as i32) - 16;
                    tmp[j] = (x0 as f32) * d;
                    tmp[j + 16] = (x1 as f32) * d;
                }
                let take = (num_elems - out.len()).min(32);
                out.extend_from_slice(&tmp[..take]);
            }
        }
        GgmlType::Q5_1 => {
            for blk in slice.as_chunks::<24>().0 {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let qs = &blk[8..24];
                let mut tmp = [0.0f32; 32];
                for j in 0..16 {
                    let xh0 = (((qh >> j) & 1) << 4) as u8;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                    let x0 = ((qs[j] & 0x0f) | xh0) as f32;
                    let x1 = ((qs[j] >> 4) | xh1) as f32;
                    tmp[j] = x0 * d + m;
                    tmp[j + 16] = x1 * d + m;
                }
                let take = (num_elems - out.len()).min(32);
                out.extend_from_slice(&tmp[..take]);
            }
        }
        GgmlType::Q8_0 => {
            for blk in slice.as_chunks::<34>().0 {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for &q in &blk[2..34] {
                    if out.len() < num_elems {
                        out.push((q as i8 as f32) * d);
                    }
                }
            }
        }
        GgmlType::Q2_K => {
            for blk in slice.as_chunks::<84>().0 {
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
                let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
                let mut tmp = [0.0f32; QK_K];
                let mut y_idx = 0usize;
                let mut is = 0usize;
                for n in 0..2 {
                    let q = &qs[n * 32..(n + 1) * 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let sc = scales[is];
                        is += 1;
                        let dl = d * ((sc & 0x0f) as f32);
                        let ml = dmin * ((sc >> 4) as f32);
                        for &qb in &q[0..16] {
                            tmp[y_idx] = dl * (((qb >> shift) & 3) as f32) - ml;
                            y_idx += 1;
                        }
                        let sc = scales[is];
                        is += 1;
                        let dl = d * ((sc & 0x0f) as f32);
                        let ml = dmin * ((sc >> 4) as f32);
                        for &qb in &q[16..32] {
                            tmp[y_idx] = dl * (((qb >> shift) & 3) as f32) - ml;
                            y_idx += 1;
                        }
                        shift += 2;
                    }
                }
                let take = (num_elems - out.len()).min(QK_K);
                out.extend_from_slice(&tmp[..take]);
            }
        }
        GgmlType::Q3_K => {
            const KMASK1: u32 = 0x0303_0303;
            const KMASK2: u32 = 0x0f0f_0f0f;
            for blk in slice.as_chunks::<110>().0 {
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let raw_scales = &blk[96..108];
                let d_all = f16_bits_to_f32(u16::from_le_bytes([blk[108], blk[109]]));

                let a0 = u32::from_le_bytes([
                    raw_scales[0],
                    raw_scales[1],
                    raw_scales[2],
                    raw_scales[3],
                ]);
                let a1 = u32::from_le_bytes([
                    raw_scales[4],
                    raw_scales[5],
                    raw_scales[6],
                    raw_scales[7],
                ]);
                let tmp_s = u32::from_le_bytes([
                    raw_scales[8],
                    raw_scales[9],
                    raw_scales[10],
                    raw_scales[11],
                ]);
                let u0 = (a0 & KMASK2) | ((tmp_s & KMASK1) << 4);
                let u1 = (a1 & KMASK2) | (((tmp_s >> 2) & KMASK1) << 4);
                let u2 = ((a0 >> 4) & KMASK2) | (((tmp_s >> 4) & KMASK1) << 4);
                let u3 = ((a1 >> 4) & KMASK2) | (((tmp_s >> 6) & KMASK1) << 4);
                let mut scales = [0u8; 16];
                scales[0..4].copy_from_slice(&u0.to_le_bytes());
                scales[4..8].copy_from_slice(&u1.to_le_bytes());
                scales[8..12].copy_from_slice(&u2.to_le_bytes());
                scales[12..16].copy_from_slice(&u3.to_le_bytes());

                let mut tmp = [0.0f32; QK_K];
                let mut y_idx = 0usize;
                let mut is = 0usize;
                let mut m = 1u8;
                for n in 0..2 {
                    let q = &qs[n * 32..(n + 1) * 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let dl = d_all * (((scales[is] as i8) as i32 - 32) as f32);
                        is += 1;
                        for l in 0..16 {
                            let low = ((q[l] >> shift) & 3) as i32;
                            let hi_sub = if (hmask[l] & m) != 0 { 0 } else { 4 };
                            tmp[y_idx] = dl * ((low - hi_sub) as f32);
                            y_idx += 1;
                        }
                        let dl = d_all * (((scales[is] as i8) as i32 - 32) as f32);
                        is += 1;
                        for l in 0..16 {
                            let low = ((q[l + 16] >> shift) & 3) as i32;
                            let hi_sub = if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                            tmp[y_idx] = dl * ((low - hi_sub) as f32);
                            y_idx += 1;
                        }
                        shift += 2;
                        m = m.wrapping_shl(1);
                    }
                }
                let take = (num_elems - out.len()).min(QK_K);
                out.extend_from_slice(&tmp[..take]);
            }
        }
        GgmlType::Q4_K => {
            for blk in slice.as_chunks::<144>().0 {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut tmp = [0.0f32; QK_K];
                let mut y_idx = 0usize;
                let mut is = 0usize;
                for chunk in qs.as_chunks::<32>().0 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    for &qb in chunk {
                        tmp[y_idx] = d1 * ((qb & 0x0f) as f32) - min1;
                        y_idx += 1;
                    }
                    for &qb in chunk {
                        tmp[y_idx] = d2 * ((qb >> 4) as f32) - min2;
                        y_idx += 1;
                    }
                    is += 2;
                }
                let take = (num_elems - out.len()).min(QK_K);
                out.extend_from_slice(&tmp[..take]);
            }
        }
        GgmlType::Q5_K => {
            for blk in slice.as_chunks::<176>().0 {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut tmp = [0.0f32; QK_K];
                let mut y_idx = 0usize;
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for chunk in qs.as_chunks::<32>().0 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    for l in 0..32 {
                        let hi = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        tmp[y_idx] = d1 * (((chunk[l] & 0x0f) + hi) as f32) - min1;
                        y_idx += 1;
                    }
                    for l in 0..32 {
                        let hi = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        tmp[y_idx] = d2 * (((chunk[l] >> 4) + hi) as f32) - min2;
                        y_idx += 1;
                    }
                    is += 2;
                    u1 = u1.wrapping_shl(2);
                    u2 = u2.wrapping_shl(2);
                }
                let take = (num_elems - out.len()).min(QK_K);
                out.extend_from_slice(&tmp[..take]);
            }
        }
        GgmlType::Q6_K => {
            for blk in slice.as_chunks::<210>().0 {
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                let mut tmp = [0.0f32; QK_K];
                for half in 0..2 {
                    let y = &mut tmp[half * 128..(half + 1) * 128];
                    let ql = &ql_all[half * 64..(half + 1) * 64];
                    let qh = &qh_all[half * 32..(half + 1) * 32];
                    let sc = &sc_all[half * 8..(half + 1) * 8];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i32) - 32;
                        let q2 = (((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32) - 32;
                        y[l] = d * ((sc[is] as i8) as f32) * (q1 as f32);
                        y[l + 32] = d * ((sc[is + 2] as i8) as f32) * (q2 as f32);
                        y[l + 64] = d * ((sc[is + 4] as i8) as f32) * (q3 as f32);
                        y[l + 96] = d * ((sc[is + 6] as i8) as f32) * (q4 as f32);
                    }
                }
                let take = (num_elems - out.len()).min(QK_K);
                out.extend_from_slice(&tmp[..take]);
            }
        }
        GgmlType::Q8_K => {
            for blk in slice.as_chunks::<292>().0 {
                let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                for &q in &blk[4..260] {
                    if out.len() < num_elems {
                        out.push(d * (q as i8 as f32));
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Encodes `f32` tensor values into raw GGML block bytes for `F32`, `F16`, `BF16`, `Q4_0`,
/// `Q8_0`, or `Q8_K`.
pub fn encode_ggml_blocks(vals: &[f32], ggml_type: GgmlType) -> Result<Vec<u8>> {
    match ggml_type {
        GgmlType::F32 => {
            let mut b = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            Ok(b)
        }
        GgmlType::F16 => {
            let mut b = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                b.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            Ok(b)
        }
        GgmlType::BF16 => {
            let mut b = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                b.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
            Ok(b)
        }
        GgmlType::Q4_0 => {
            let blocks = vals.len().max(1).div_ceil(32);
            let mut b = Vec::with_capacity(blocks * 18);
            for blk_idx in 0..blocks {
                let mut block = [0.0f32; 32];
                for (i, slot) in block.iter_mut().enumerate() {
                    if let Some(&v) = vals.get(blk_idx * 32 + i) {
                        *slot = v;
                    }
                }
                let mut max_abs = 0.0f32;
                let mut signed_max = 0.0f32;
                for &v in &block {
                    let av = v.abs();
                    if av > max_abs {
                        max_abs = av;
                        signed_max = v;
                    }
                }
                let d = signed_max / -8.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                b.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                for j in 0..16 {
                    let q0 = ((block[j] * id + 8.5) as i32).clamp(0, 15) as u8;
                    let q1 = ((block[j + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
                    b.push(q0 | (q1 << 4));
                }
            }
            Ok(b)
        }
        GgmlType::Q8_0 => {
            let blocks = vals.len().max(1).div_ceil(32);
            let mut b = Vec::with_capacity(blocks * 34);
            for blk_idx in 0..blocks {
                let mut block = [0.0f32; 32];
                for (i, slot) in block.iter_mut().enumerate() {
                    if let Some(&v) = vals.get(blk_idx * 32 + i) {
                        *slot = v;
                    }
                }
                let max_abs = block.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let d = max_abs / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                b.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                for &v in &block {
                    let q = (v * id).round().clamp(-127.0, 127.0) as i8;
                    b.push(q as u8);
                }
            }
            Ok(b)
        }
        GgmlType::Q8_K => {
            let blocks = vals.len().max(1).div_ceil(QK_K);
            let mut b = Vec::with_capacity(blocks * 292);
            for blk_idx in 0..blocks {
                let mut block = [0.0f32; QK_K];
                for (i, slot) in block.iter_mut().enumerate() {
                    if let Some(&v) = vals.get(blk_idx * QK_K + i) {
                        *slot = v;
                    }
                }
                let max_abs = block.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let d = max_abs / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                b.extend_from_slice(&d.to_le_bytes());
                let mut qs = [0i8; QK_K];
                for (i, &v) in block.iter().enumerate() {
                    let q = (v * id).round().clamp(-127.0, 127.0) as i8;
                    qs[i] = q;
                    b.push(q as u8);
                }
                for grp in qs.as_chunks::<16>().0 {
                    let sum: i16 = grp.iter().map(|&q| q as i16).sum();
                    b.extend_from_slice(&sum.to_le_bytes());
                }
            }
            Ok(b)
        }
        other => bail!("Direct f32 encoding to {other:?} is not supported"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_gguf_v3(tensors: &[(&str, &[u64], GgmlType, u64)], payload: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        for &(name, dims, ggml_type, offset) in tensors {
            write_gguf_string(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(ggml_type as u32).to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
        }
        let aligned = buf.len().div_ceil(GGUF_DEFAULT_ALIGNMENT) * GGUF_DEFAULT_ALIGNMENT;
        buf.resize(aligned, 0);
        buf.extend_from_slice(payload);
        buf
    }

    #[test]
    fn rejects_identical_overlapping_q4_0_offsets() {
        let names: Vec<String> = (0..256).map(|i| format!("t{i}")).collect();
        let specs: Vec<(&str, &[u64], GgmlType, u64)> = names
            .iter()
            .map(|n| (n.as_str(), &[1024u64][..], GgmlType::Q4_0, 0u64))
            .collect();
        let mut block = Vec::with_capacity(18);
        block.extend_from_slice(&0x3C00u16.to_le_bytes());
        block.extend_from_slice(&[0x97u8; 16]);
        let mut payload = Vec::with_capacity(block.len() * 32);
        for _ in 0..32 {
            payload.extend_from_slice(&block);
        }
        let gguf = build_gguf_v3(&specs, &payload);
        let err = import_gguf_bytes(&gguf).expect_err("overlapping Q4_0 offsets must fail");
        let msg = err.to_string();
        assert!(
            msg.contains("Overlapping GGUF tensor data range"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn rejects_partially_overlapping_offsets_in_any_order() {
        let payload = vec![0u8; 64];
        // Ordered partial overlap: [0, 16) and [8, 24)
        let gguf_fwd = build_gguf_v3(
            &[("a", &[4], GgmlType::F32, 0), ("b", &[4], GgmlType::F32, 8)],
            &payload,
        );
        let err = import_gguf_bytes(&gguf_fwd).expect_err("partial overlap must fail");
        assert!(
            err.to_string()
                .contains("Overlapping GGUF tensor data range")
        );

        // Reverse-ordered unaligned partial overlap: [13, 29) and [3, 19)
        let gguf_rev = build_gguf_v3(
            &[
                ("b", &[4], GgmlType::F32, 13),
                ("a", &[4], GgmlType::F32, 3),
            ],
            &payload,
        );
        let err = import_gguf_bytes(&gguf_rev).expect_err("reverse partial overlap must fail");
        assert!(
            err.to_string()
                .contains("Overlapping GGUF tensor data range")
        );
    }

    #[test]
    fn rejects_aggregate_decoded_element_budget_exceeded() {
        // Two disjoint F32 tensors whose individual counts are valid, but sum exceeds budget.
        let half_plus_one = (MAX_GGUF_TOTAL_ELEMENTS / 2 + 1) as u64;
        let second_offset = half_plus_one * 4;
        let gguf = build_gguf_v3(
            &[
                ("w0", &[half_plus_one], GgmlType::F32, 0),
                ("w1", &[half_plus_one], GgmlType::F32, second_offset),
            ],
            &[],
        );
        let err = import_gguf_bytes(&gguf).expect_err("exceeding aggregate budget must fail");
        let msg = err.to_string();
        assert!(
            msg.contains("aggregate decoded elements"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn accepts_valid_non_overlapping_and_adjacent_tensors() {
        let mut payload = Vec::new();
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        // Adjacent non-overlapping ranges: [0, 16) and [16, 32)
        let gguf = build_gguf_v3(
            &[
                ("w0", &[4], GgmlType::F32, 0),
                ("w1", &[4], GgmlType::F32, 16),
            ],
            &payload,
        );
        let module = import_gguf_bytes(&gguf).expect("valid non-overlapping GGUF should import");
        assert_eq!(module.tensor_store.len(), 2);

        // Roundtrip through export_gguf_bytes must also succeed.
        let exported = export_gguf_bytes(&module).expect("export valid GGUF");
        let reimported = import_gguf_bytes(&exported).expect("re-import exported GGUF");
        assert_eq!(reimported.tensor_store.len(), 2);
    }

    #[test]
    fn handles_zero_length_and_offset_overflow_safely() {
        assert_eq!(GgmlType::F32.tensor_byte_size(0).expect("zero f32 len"), 0);
        assert_eq!(
            GgmlType::Q4_0.tensor_byte_size(0).expect("zero q4_0 len"),
            0
        );
        let mut empty_ranges: Vec<(u64, u64, String)> = Vec::new();
        check_no_overlapping_gguf_ranges(&mut empty_ranges).expect("empty ranges ok");

        // Offset overflow: data_base + u64::MAX overflows usize.
        let gguf_overflow = build_gguf_v3(&[("bad", &[4], GgmlType::F32, u64::MAX)], &[]);
        assert!(import_gguf_bytes(&gguf_overflow).is_err());
    }
}
