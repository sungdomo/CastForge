//! Binary GGUF v2/v3 importer and exporter (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`).

use super::{collect_module_tensors, fmt_shape, sanitize_name};
use crate::{
    DType, Dim, Module, TensorBacking, TensorEntry, TensorStore, TensorType, bf16_bits_to_f32,
    f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits, parse_mlir,
};
use anyhow::{Context, Result, anyhow, bail};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: usize = 32;

/// Maximum aggregate decoded elements allowed across all tensors in a single GGUF import.
pub const MAX_GGUF_TOTAL_ELEMENTS: usize = crate::MAX_INLINE_DENSE_ELEMENTS;

/// GGML tensor element encoding supported by the GGUF reader/writer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    BF16 = 30,
}

impl GgmlType {
    fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            30 => Ok(Self::BF16),
            other => bail!("Unsupported GGML tensor type id: {other}"),
        }
    }
}

#[derive(Debug, Clone)]
struct GgufTensorInfo {
    name: String,
    shape: Vec<i64>,
    num_elems: usize,
    ggml_type: GgmlType,
    offset: usize,
}

/// Imports a binary `.gguf` file from disk into a CastForge [`Module`] + [`TensorStore`].
pub fn import_gguf_file(path: impl AsRef<Path>) -> Result<Module> {
    let bytes = fs::read(path.as_ref())
        .with_context(|| format!("Failed to read GGUF file {}", path.as_ref().display()))?;
    import_gguf_bytes(&bytes)
}

/// Parses a binary GGUF v2/v3 byte buffer, loads all tensors into `TensorStore`, and constructs
/// a StableHLO forward graph over the imported weights.
pub fn import_gguf_bytes(bytes: &[u8]) -> Result<Module> {
    if bytes.len() < 24 || &bytes[0..4] != GGUF_MAGIC {
        bail!("Invalid GGUF header magic (expected 'GGUF')");
    }
    let mut cursor = 4usize;
    let version = read_u32(bytes, &mut cursor)?;
    if !(2..=3).contains(&version) {
        bail!("Unsupported GGUF version: {version}");
    }
    let tensor_count_u64 = read_u64(bytes, &mut cursor)?;
    let kv_count_u64 = read_u64(bytes, &mut cursor)?;
    if tensor_count_u64 > 65_536 || kv_count_u64 > 65_536 {
        bail!(
            "GGUF header counts (tensors={tensor_count_u64}, kv={kv_count_u64}) exceed safety limit"
        );
    }
    let tensor_count = tensor_count_u64 as usize;
    let kv_count = kv_count_u64 as usize;

    let mut model_name = "gguf_model".to_string();
    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    for _ in 0..kv_count {
        let key = read_gguf_string(bytes, &mut cursor)?;
        let val_ty = read_u32(bytes, &mut cursor)?;
        let str_val = skip_or_read_gguf_val(bytes, &mut cursor, val_ty, 0)?;
        if key == "general.name"
            && let Some(s) = str_val
        {
            model_name = sanitize_name(&s);
        } else if key == "general.alignment"
            && let Some(s) = str_val
            && let Ok(a) = s.parse::<usize>()
        {
            if !a.is_power_of_two() || a > (1 << 20) {
                bail!("GGUF general.alignment {a} is invalid or exceeds 1 MiB");
            }
            alignment = a;
        }
    }

    let mut infos = Vec::with_capacity(tensor_count);
    let mut total_elems = 0usize;
    for _ in 0..tensor_count {
        let name = read_gguf_string(bytes, &mut cursor)?;
        let n_dims_u32 = read_u32(bytes, &mut cursor)?;
        if n_dims_u32 > 16 {
            bail!("GGUF tensor `{name}` rank {n_dims_u32} exceeds maximum rank 16");
        }
        let n_dims = n_dims_u32 as usize;
        let mut raw_dims = Vec::with_capacity(n_dims);
        let mut checked_elems = 1usize;
        for _ in 0..n_dims {
            let d = read_u64(bytes, &mut cursor)?;
            let di = i64::try_from(d).context("GGUF dimension overflows i64")?;
            if di < 0 {
                bail!("GGUF tensor `{name}` has negative dimension {di}");
            }
            checked_elems = checked_elems
                .checked_mul((di.max(1)) as usize)
                .ok_or_else(|| anyhow!("GGUF tensor `{name}` dimension product overflow"))?;
            if checked_elems > crate::TensorType::max_tensor_elements() as usize {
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
        let ggml_type = GgmlType::from_u32(read_u32(bytes, &mut cursor)?)?;
        let offset_u64 = read_u64(bytes, &mut cursor)?;
        let offset = usize::try_from(offset_u64).context("GGUF tensor offset overflows usize")?;
        infos.push(GgufTensorInfo {
            name,
            shape: raw_dims,
            num_elems: checked_elems,
            ggml_type,
            offset,
        });
    }

    let data_base = cursor
        .checked_next_multiple_of(alignment)
        .ok_or_else(|| anyhow!("GGUF alignment overflow"))?;
    let mut tensor_starts = Vec::with_capacity(infos.len());
    let mut byte_ranges = Vec::with_capacity(infos.len());
    for info in &infos {
        let start = data_base
            .checked_add(info.offset)
            .ok_or_else(|| anyhow!("GGUF tensor `{}` offset overflow", info.name))?;
        let byte_len = ggml_tensor_byte_len(info.num_elems, info.ggml_type)?;
        let end = checked_gguf_end(start, byte_len)?;
        if start < end {
            byte_ranges.push((start, end, info.name.as_str()));
        }
        tensor_starts.push(start);
    }
    check_no_overlapping_gguf_ranges(&mut byte_ranges)?;

    let mut decoded_tensors: Vec<(GgufTensorInfo, Vec<f32>)> = Vec::with_capacity(infos.len());
    for (info, start) in infos.into_iter().zip(tensor_starts) {
        let vals = decode_ggml_tensor(bytes, start, info.num_elems, info.ggml_type)?;
        decoded_tensors.push((info, vals));
    }

    // Synthesize a valid StableHLO forward module referencing the GGUF tensors
    let first_k = decoded_tensors
        .first()
        .and_then(|(info, _)| info.shape.first().copied())
        .unwrap_or(4);
    let mut mlir = String::new();
    writeln!(mlir, "module @{model_name} {{")?;
    if decoded_tensors.is_empty() {
        writeln!(
            mlir,
            "  func.func @forward(%x: tensor<1x4xf32>) -> tensor<1x4xf32> {{"
        )?;
        writeln!(mlir, "    func.return %x : tensor<1x4xf32>")?;
        writeln!(mlir, "  }}")?;
    } else {
        let cur_rows = 1i64;
        let mut cur_cols = first_k;
        let mut cur_ssa = "%x".to_string();
        let mut body = String::new();
        for (idx, (info, _vals)) in decoded_tensors.iter().enumerate() {
            let w_ssa = format!("%w{idx}");
            let shape_str = fmt_shape(&info.shape);
            let res_key = sanitize_resource_key(&info.name, idx);
            writeln!(
                body,
                "    {w_ssa} = stablehlo.constant dense_resource<{res_key}> \
                 : tensor<{shape_str}xf32>"
            )?;
            if info.shape.len() == 2 && info.shape[0] == cur_cols {
                let next_cols = info.shape[1];
                let out_ssa = format!("%h{idx}");
                writeln!(
                    body,
                    "    {out_ssa} = stablehlo.dot_general {cur_ssa}, {w_ssa}, \
                     contracting_dims = [1] x [0] : \
                     (tensor<{cur_rows}x{cur_cols}xf32>, tensor<{cur_cols}x{next_cols}xf32>) \
                     -> tensor<{cur_rows}x{next_cols}xf32>"
                )?;
                cur_cols = next_cols;
                cur_ssa = out_ssa;
            } else if info.shape.len() == 2
                && info.shape[0] == cur_rows
                && info.shape[1] == cur_cols
            {
                let out_ssa = format!("%h{idx}");
                writeln!(
                    body,
                    "    {out_ssa} = stablehlo.add {cur_ssa}, {w_ssa} \
                     : tensor<{cur_rows}x{cur_cols}xf32>"
                )?;
                cur_ssa = out_ssa;
            } else if info.shape.len() == 1 && info.shape[0] == cur_cols {
                let bc_ssa = format!("%bc{idx}");
                let out_ssa = format!("%h{idx}");
                let elem_op = if info.name.contains("norm") {
                    "multiply"
                } else {
                    "add"
                };
                writeln!(
                    body,
                    "    {bc_ssa} = stablehlo.broadcast_in_dim {w_ssa}, dims = [1] \
                     : (tensor<{cur_cols}xf32>) -> tensor<{cur_rows}x{cur_cols}xf32>"
                )?;
                writeln!(
                    body,
                    "    {out_ssa} = stablehlo.{elem_op} {cur_ssa}, {bc_ssa} \
                     : tensor<{cur_rows}x{cur_cols}xf32>"
                )?;
                cur_ssa = out_ssa;
            }
        }
        writeln!(
            mlir,
            "  func.func @forward(%x: tensor<1x{first_k}xf32>) \
             -> tensor<{cur_rows}x{cur_cols}xf32> {{"
        )?;
        mlir.push_str(&body);
        writeln!(
            mlir,
            "    func.return {cur_ssa} : tensor<{cur_rows}x{cur_cols}xf32>"
        )?;
        writeln!(mlir, "  }}")?;
    }
    writeln!(mlir, "}}")?;

    let mut module = parse_mlir(&mlir).context("Failed to parse synthesized GGUF MLIR")?;
    module.tensor_store = TensorStore::new();
    for (idx, (info, vals)) in decoded_tensors.into_iter().enumerate() {
        let dims: Vec<Dim> = info.shape.iter().map(|&d| Dim::Static(d)).collect();
        let res_key = sanitize_resource_key(&info.name, idx);
        module.tensor_store.insert(TensorEntry::from_f32(
            res_key,
            TensorType::new(dims, DType::F32),
            vals,
        ));
    }
    Ok(module)
}

fn sanitize_resource_key(name: &str, idx: usize) -> String {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return format!("tensor_{idx}");
    }
    trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Serializes all tensors in `module.tensor_store` (or inline constants) into a valid binary
/// GGUF v3 byte buffer.
pub fn export_gguf_bytes(module: &Module) -> Vec<u8> {
    let store = collect_module_tensors(module);
    let mut out = Vec::new();
    out.extend_from_slice(GGUF_MAGIC);
    out.extend_from_slice(&3u32.to_le_bytes()); // version 3
    let tensor_count = store.len() as u64;
    out.extend_from_slice(&tensor_count.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes()); // 1 metadata KV: general.name

    let mod_name = module.name.as_deref().unwrap_or("castforge_model");
    write_gguf_string(&mut out, "general.name");
    out.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
    write_gguf_string(&mut out, mod_name);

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
        let (ggml_ty, mut bytes) = match &tensor.backing {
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
            _ => {
                let expected_len = tensor
                    .ty
                    .num_elements()
                    .map(|n| n as usize)
                    .unwrap_or(1)
                    .max(1);
                let attr = crate::Attribute::TensorRef {
                    key: name.clone(),
                    ty: tensor.ty.clone(),
                };
                let f32_vals = store
                    .resolve_f32_attr(&attr, expected_len)
                    .or_else(|| tensor.as_f32_slice().map(|s| s.to_vec()))
                    .unwrap_or_else(|| vec![0.0; expected_len]);
                match tensor.ty.dtype {
                    DType::F16 => {
                        let mut b = Vec::with_capacity(f32_vals.len() * 2);
                        for v in f32_vals {
                            b.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                        }
                        (GgmlType::F16, b)
                    }
                    DType::BF16 => {
                        let mut b = Vec::with_capacity(f32_vals.len() * 2);
                        for v in f32_vals {
                            b.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                        }
                        (GgmlType::BF16, b)
                    }
                    _ => {
                        let mut b = Vec::with_capacity(f32_vals.len() * 4);
                        for v in f32_vals {
                            b.extend_from_slice(&v.to_le_bytes());
                        }
                        (GgmlType::F32, b)
                    }
                }
            }
        };
        out.extend_from_slice(&(ggml_ty as u32).to_le_bytes());
        out.extend_from_slice(&(current_offset as u64).to_le_bytes());
        let padded_len = bytes.len().div_ceil(GGUF_DEFAULT_ALIGNMENT) * GGUF_DEFAULT_ALIGNMENT;
        bytes.resize(padded_len, 0);
        current_offset += bytes.len();
        raw_payloads.push(bytes);
    }

    let aligned_header = out.len().div_ceil(GGUF_DEFAULT_ALIGNMENT) * GGUF_DEFAULT_ALIGNMENT;
    out.resize(aligned_header, 0);
    for payload in raw_payloads {
        out.extend_from_slice(&payload);
    }
    out
}

/// Exports a CastForge [`Module`] to a binary GGUF v3 file on disk.
pub fn export_gguf_file(module: &Module, path: impl AsRef<Path>) -> Result<()> {
    let bytes = export_gguf_bytes(module);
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
        Ok(crate::Payload::Bytes(export_gguf_bytes(&module)))
    }
}

fn read_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32> {
    let end = *cursor + 4;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| anyhow!("Unexpected EOF reading u32"))?;
    *cursor = end;
    Ok(u32::from_le_bytes(slice.try_into()?))
}

fn read_u64(bytes: &[u8], cursor: &mut usize) -> Result<u64> {
    let end = *cursor + 8;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| anyhow!("Unexpected EOF reading u64"))?;
    *cursor = end;
    Ok(u64::from_le_bytes(slice.try_into()?))
}

fn read_gguf_string(bytes: &[u8], cursor: &mut usize) -> Result<String> {
    let len_u64 = read_u64(bytes, cursor)?;
    let len = usize::try_from(len_u64).context("GGUF string length overflow")?;
    let end = cursor
        .checked_add(len)
        .ok_or_else(|| anyhow!("GGUF string offset overflow"))?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| anyhow!("Unexpected EOF reading GGUF string"))?;
    *cursor = end;
    Ok(String::from_utf8_lossy(slice).into_owned())
}

fn write_gguf_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

const MAX_GGUF_ARRAY_DEPTH: usize = 32;
const MAX_GGUF_ARRAY_LEN: usize = 1_000_000;

fn skip_or_read_gguf_val(
    bytes: &[u8],
    cursor: &mut usize,
    val_ty: u32,
    depth: usize,
) -> Result<Option<String>> {
    if depth > MAX_GGUF_ARRAY_DEPTH {
        bail!("GGUF metadata array nesting exceeds max depth ({MAX_GGUF_ARRAY_DEPTH})");
    }
    match val_ty {
        0 | 1 | 7 => {
            if *cursor + 1 > bytes.len() {
                bail!("Unexpected EOF reading 1-byte GGUF metadata value");
            }
            *cursor += 1;
            Ok(None)
        }
        2 | 3 => {
            if *cursor + 2 > bytes.len() {
                bail!("Unexpected EOF reading 2-byte GGUF metadata value");
            }
            *cursor += 2;
            Ok(None)
        }
        4..=6 => {
            let v = read_u32(bytes, cursor)?;
            Ok(Some(v.to_string()))
        }
        8 => Ok(Some(read_gguf_string(bytes, cursor)?)),
        9 => {
            let elem_ty = read_u32(bytes, cursor)?;
            let len_u64 = read_u64(bytes, cursor)?;
            let len = usize::try_from(len_u64).context("GGUF array length overflows usize")?;
            if len > MAX_GGUF_ARRAY_LEN {
                bail!("GGUF metadata array length {len} exceeds safety limit");
            }
            for _ in 0..len {
                let _ = skip_or_read_gguf_val(bytes, cursor, elem_ty, depth + 1)?;
            }
            Ok(None)
        }
        10..=12 => {
            let v = read_u64(bytes, cursor)?;
            Ok(Some(v.to_string()))
        }
        other => bail!("Unsupported GGUF metadata value type: {other}"),
    }
}

fn checked_gguf_end(start: usize, byte_len: usize) -> Result<usize> {
    start
        .checked_add(byte_len)
        .ok_or_else(|| anyhow!("GGUF tensor slice end overflows usize"))
}

fn ggml_tensor_byte_len(num_elems: usize, ggml_type: GgmlType) -> Result<usize> {
    match ggml_type {
        GgmlType::F32 => num_elems
            .checked_mul(4)
            .ok_or_else(|| anyhow!("GGUF F32 tensor byte length overflow")),
        GgmlType::F16 => num_elems
            .checked_mul(2)
            .ok_or_else(|| anyhow!("GGUF F16 tensor byte length overflow")),
        GgmlType::BF16 => num_elems
            .checked_mul(2)
            .ok_or_else(|| anyhow!("GGUF BF16 tensor byte length overflow")),
        GgmlType::Q4_0 => num_elems
            .div_ceil(32)
            .checked_mul(18)
            .ok_or_else(|| anyhow!("GGUF Q4_0 tensor byte length overflow")),
        GgmlType::Q8_0 => num_elems
            .div_ceil(32)
            .checked_mul(34)
            .ok_or_else(|| anyhow!("GGUF Q8_0 tensor byte length overflow")),
    }
}

fn check_no_overlapping_gguf_ranges(ranges: &mut [(usize, usize, &str)]) -> Result<()> {
    ranges.sort_unstable_by_key(|(s, e, _)| (*s, *e));
    for pair in ranges.windows(2) {
        let (_, prev_end, prev_name) = pair[0];
        let (curr_start, curr_end, curr_name) = pair[1];
        if prev_end > curr_start {
            bail!(
                "Overlapping GGUF tensor data range [{curr_start}, {curr_end}) for tensor \
                 `{curr_name}` overlaps `{prev_name}`"
            );
        }
    }
    Ok(())
}

fn decode_ggml_tensor(
    bytes: &[u8],
    start: usize,
    num_elems: usize,
    ggml_type: GgmlType,
) -> Result<Vec<f32>> {
    let byte_len = ggml_tensor_byte_len(num_elems, ggml_type)?;
    let end = checked_gguf_end(start, byte_len)?;
    match ggml_type {
        GgmlType::F32 => {
            let raw = bytes
                .get(start..end)
                .ok_or_else(|| anyhow!("GGUF F32 tensor data out of bounds"))?;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        }
        GgmlType::F16 => {
            let raw = bytes
                .get(start..end)
                .ok_or_else(|| anyhow!("GGUF F16 tensor data out of bounds"))?;
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16_bits_to_f32(u16::from_le_bytes(c)))
                .collect())
        }
        GgmlType::BF16 => {
            let raw = bytes
                .get(start..end)
                .ok_or_else(|| anyhow!("GGUF BF16 tensor data out of bounds"))?;
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_bits_to_f32(u16::from_le_bytes(c)))
                .collect())
        }
        GgmlType::Q4_0 => {
            // Q4_0 block: 2-byte f16 scale + 16 packed nibble-pair bytes = 18 bytes per 32 elems
            let raw = bytes
                .get(start..end)
                .ok_or_else(|| anyhow!("GGUF Q4_0 tensor data out of bounds"))?;
            let mut out = Vec::with_capacity(num_elems);
            for blk in raw.as_chunks::<18>().0 {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for &b in &blk[2..18] {
                    if out.len() < num_elems {
                        let lo = (b & 0x0f) as i32 - 8;
                        out.push((lo as f32) * d);
                    }
                    if out.len() < num_elems {
                        let hi = ((b >> 4) & 0x0f) as i32 - 8;
                        out.push((hi as f32) * d);
                    }
                }
            }
            Ok(out)
        }
        GgmlType::Q8_0 => {
            // Q8_0 block: 2-byte f16 scale + 32 x i8 quants = 34 bytes per 32 elements
            let raw = bytes
                .get(start..end)
                .ok_or_else(|| anyhow!("GGUF Q8_0 tensor data out of bounds"))?;
            let mut out = Vec::with_capacity(num_elems);
            for blk in raw.as_chunks::<34>().0 {
                let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for &q in &blk[2..34] {
                    if out.len() < num_elems {
                        out.push((q as i8 as f32) * d);
                    }
                }
            }
            let _ = DType::F32;
            Ok(out)
        }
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
        let exported = export_gguf_bytes(&module);
        let reimported = import_gguf_bytes(&exported).expect("re-import exported GGUF");
        assert_eq!(reimported.tensor_store.len(), 2);
    }

    #[test]
    fn handles_zero_length_and_offset_overflow_safely() {
        assert_eq!(
            ggml_tensor_byte_len(0, GgmlType::F32).expect("zero f32 len"),
            0
        );
        assert_eq!(
            ggml_tensor_byte_len(0, GgmlType::Q4_0).expect("zero q4_0 len"),
            0
        );
        let mut empty_ranges: Vec<(usize, usize, &str)> = Vec::new();
        check_no_overlapping_gguf_ranges(&mut empty_ranges).expect("empty ranges ok");

        // Offset overflow: data_base + u64::MAX overflows usize.
        let gguf_overflow = build_gguf_v3(&[("bad", &[4], GgmlType::F32, u64::MAX)], &[]);
        assert!(import_gguf_bytes(&gguf_overflow).is_err());
    }
}
