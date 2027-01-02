//! Importance-matrix (`--imatrix`) loader for importance-weighted GGUF K-quant encoding.
//!
//! Supports three input formats:
//!
//! 1. **`llama.cpp` GGUF importance matrices (`.gguf`)**: GGUF v2/v3 archives containing
//!    `<tensor>.in_sum2` (`F32`) and matching `<tensor>.counts` (`F32`) tensors (optional
//!    `<tensor>.out_sum2` tensors are ignored).
//! 2. **Legacy `llama.cpp` binary `.dat` files**: little-endian `n_entries: i32`, followed by
//!    records of `(name_len: i32, name: [u8], ncall: i32, nval: i32, values: [f32])` and an
//!    optional trailing `(m_last_call: i32, dataset_len: i32, dataset: [u8])` footer.
//! 3. **Documented JSON format (`.json`)**: either an object with an `"entries"` map (and optional
//!    metadata such as `"version"` or `"dataset"`) or a direct map from tensor name to either
//!    `{"values": [f32, ...], "ncall": f32 | [f32, ...]}` (with `"counts"` accepted as an alias
//!    for `"ncall"`, defaulting to `1.0` when omitted) or a raw `[f32, ...]` array of already
//!    normalized weights.

use std::fmt;
use std::fs::{self, File};
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use super::gguf::{
    GGUF_MAGIC, GgmlType, GgufTensorInfo, ParsedGgufHeader, parse_gguf_file_header,
    parse_gguf_header,
};

const MAX_IMATRIX_ENTRIES: usize = 100_000;
const MAX_IMATRIX_NAME_LEN: usize = 4096;
const MAX_IMATRIX_VALUES: usize = 16 * 1024 * 1024;
const MAX_IMATRIX_DATASET_LEN: usize = 1024 * 1024;

/// Reason a K-quantized tensor fell back from importance-matrix weighting to unweighted heuristics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GgufImatrixFallbackReason {
    /// Tensor name was not present in the loaded importance matrix.
    MissingEntry,
    /// Importance-matrix entry length did not cleanly divide the tensor inner dimension.
    DimensionMismatch { entry_len: usize, inner_dim: usize },
}

impl fmt::Display for GgufImatrixFallbackReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingEntry => f.write_str("missing imatrix entry"),
            Self::DimensionMismatch {
                entry_len,
                inner_dim,
            } => write!(
                f,
                "imatrix length {entry_len} does not divide inner dim {inner_dim}"
            ),
        }
    }
}

/// Diagnostic record for a K-quantized tensor that fell back from importance-matrix weighting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufImatrixFallback {
    /// Name of the tensor in the exported GGUF file.
    pub name: String,
    /// Reason importance-matrix weights were not applied.
    pub reason: GgufImatrixFallbackReason,
}

/// Result of resolving an importance-matrix entry for a specific tensor and inner dimension.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ImatrixLookup<'a> {
    Matched(&'a [f32]),
    Missing,
    DimensionMismatch { entry_len: usize, inner_dim: usize },
}

/// Loaded and normalized per-tensor importance weights keyed by GGUF tensor name.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImportanceMatrix {
    entries: IndexMap<String, Vec<f32>>,
}

impl ImportanceMatrix {
    /// Creates an [`ImportanceMatrix`] from pre-normalized per-tensor importance weights,
    /// validating that every entry is non-empty, finite, and non-negative.
    pub fn from_entries(entries: IndexMap<String, Vec<f32>>) -> Result<Self> {
        if entries.is_empty() {
            bail!("Importance matrix contains no tensor entries");
        }
        for (name, vals) in &entries {
            validate_normalized_weights(name, vals)?;
        }
        Ok(Self { entries })
    }

    /// Returns the number of tensor entries loaded in this importance matrix.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the importance matrix has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the normalized importance weights for `name`, if present.
    pub fn get(&self, name: &str) -> Option<&[f32]> {
        self.entries.get(name).map(Vec::as_slice)
    }

    /// Returns the map of all normalized importance-matrix entries.
    pub fn entries(&self) -> &IndexMap<String, Vec<f32>> {
        &self.entries
    }

    /// Resolves the importance weights for `name`, verifying that the entry length cleanly
    /// divides `inner_dim`.
    pub(crate) fn resolve_for_tensor(&self, name: &str, inner_dim: usize) -> ImatrixLookup<'_> {
        let Some(weights) = self.get(name) else {
            return ImatrixLookup::Missing;
        };
        if inner_dim == 0 || weights.is_empty() || !inner_dim.is_multiple_of(weights.len()) {
            return ImatrixLookup::DimensionMismatch {
                entry_len: weights.len(),
                inner_dim,
            };
        }
        ImatrixLookup::Matched(weights)
    }
}

/// Loads and validates an importance matrix from disk (`.gguf`, legacy `.dat`, or `.json`).
pub fn load_imatrix_file(path: impl AsRef<Path>) -> Result<ImportanceMatrix> {
    let path_ref = path.as_ref();
    let ext = path_ref
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);

    if matches!(ext.as_deref(), Some("gguf")) {
        return load_imatrix_gguf_file(path_ref);
    }
    if matches!(ext.as_deref(), Some("json")) {
        let bytes = fs::read(path_ref).with_context(|| {
            format!(
                "Failed to read JSON importance matrix {}",
                path_ref.display()
            )
        })?;
        return parse_imatrix_json(&bytes).with_context(|| {
            format!(
                "Failed to parse JSON importance matrix {}",
                path_ref.display()
            )
        });
    }

    let mut file = File::open(path_ref)
        .with_context(|| format!("Failed to open importance matrix {}", path_ref.display()))?;
    let mut magic = [0u8; 4];
    let read_n = file
        .read(&mut magic)
        .with_context(|| format!("Failed to read importance matrix {}", path_ref.display()))?;
    if read_n == 4 && &magic == GGUF_MAGIC {
        drop(file);
        return load_imatrix_gguf_file(path_ref);
    }
    drop(file);

    let bytes = fs::read(path_ref)
        .with_context(|| format!("Failed to read importance matrix {}", path_ref.display()))?;
    if bytes.is_empty() {
        bail!("Importance matrix file `{}` is empty", path_ref.display());
    }
    if is_likely_json(&bytes) {
        parse_imatrix_json(&bytes).with_context(|| {
            format!(
                "Failed to parse JSON importance matrix {}",
                path_ref.display()
            )
        })
    } else {
        parse_imatrix_legacy_dat(&bytes).with_context(|| {
            format!(
                "Failed to parse legacy .dat importance matrix {}",
                path_ref.display()
            )
        })
    }
}

/// Loads and validates an importance matrix from in-memory bytes (GGUF, legacy `.dat`, or JSON).
pub fn load_imatrix_bytes(bytes: &[u8]) -> Result<ImportanceMatrix> {
    if bytes.is_empty() {
        bail!("Importance matrix input is empty");
    }
    if bytes.len() >= 4 && &bytes[..4] == GGUF_MAGIC {
        return parse_imatrix_gguf_bytes(bytes);
    }
    if is_likely_json(bytes) {
        return parse_imatrix_json(bytes);
    }
    parse_imatrix_legacy_dat(bytes)
}

fn is_likely_json(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .copied()
        .find(|b| !b.is_ascii_whitespace())
        .is_some_and(|b| b == b'{')
}

fn load_imatrix_gguf_file(path: &Path) -> Result<ImportanceMatrix> {
    let header = parse_gguf_file_header(path)?;
    let mut file = File::open(path)
        .with_context(|| format!("Failed to open GGUF importance matrix {}", path.display()))?;
    extract_gguf_imatrix(&header, |info| read_gguf_f32_from_file(&mut file, info))
        .with_context(|| format!("Invalid GGUF importance matrix {}", path.display()))
}

fn parse_imatrix_gguf_bytes(bytes: &[u8]) -> Result<ImportanceMatrix> {
    let header = parse_gguf_header(Cursor::new(bytes), bytes.len() as u64, None)
        .context("Failed to parse GGUF importance matrix header")?;
    extract_gguf_imatrix(&header, |info| read_gguf_f32_from_slice(bytes, info))
}

fn read_gguf_f32_from_file(file: &mut File, info: &GgufTensorInfo) -> Result<Vec<f32>> {
    validate_gguf_f32_tensor(info)?;
    file.seek(SeekFrom::Start(info.abs_offset))
        .with_context(|| format!("Failed to seek to GGUF imatrix tensor `{}`", info.name))?;
    let mut raw = vec![0u8; info.byte_len];
    file.read_exact(&mut raw)
        .with_context(|| format!("Truncated GGUF imatrix tensor `{}`", info.name))?;
    decode_le_f32_slice(&raw, &info.name)
}

fn read_gguf_f32_from_slice(bytes: &[u8], info: &GgufTensorInfo) -> Result<Vec<f32>> {
    validate_gguf_f32_tensor(info)?;
    let start = usize::try_from(info.abs_offset)
        .map_err(|_| anyhow!("GGUF imatrix tensor `{}` offset overflows usize", info.name))?;
    let end = start
        .checked_add(info.byte_len)
        .ok_or_else(|| anyhow!("GGUF imatrix tensor `{}` end overflows usize", info.name))?;
    let raw = bytes
        .get(start..end)
        .ok_or_else(|| anyhow!("Truncated GGUF imatrix tensor `{}`", info.name))?;
    decode_le_f32_slice(raw, &info.name)
}

fn validate_gguf_f32_tensor(info: &GgufTensorInfo) -> Result<()> {
    if info.ggml_type != GgmlType::F32 {
        bail!(
            "GGUF importance matrix tensor `{}` has unsupported type {:?} (expected F32)",
            info.name,
            info.ggml_type
        );
    }
    if info.num_elems == 0 || info.num_elems > MAX_IMATRIX_VALUES {
        bail!(
            "GGUF importance matrix tensor `{}` has invalid element count {}",
            info.name,
            info.num_elems
        );
    }
    if info.byte_len != info.num_elems.saturating_mul(4) {
        bail!(
            "GGUF importance matrix tensor `{}` byte length {} does not match {} F32 elements",
            info.name,
            info.byte_len,
            info.num_elems
        );
    }
    Ok(())
}

fn decode_le_f32_slice(raw: &[u8], name: &str) -> Result<Vec<f32>> {
    if !raw.len().is_multiple_of(4) {
        bail!("Importance matrix tensor `{name}` has misaligned F32 byte length");
    }
    let mut out = Vec::with_capacity(raw.len() / 4);
    for &chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

fn extract_gguf_imatrix<F>(header: &ParsedGgufHeader, mut read_f32: F) -> Result<ImportanceMatrix>
where
    F: FnMut(&GgufTensorInfo) -> Result<Vec<f32>>,
{
    let mut sums: IndexMap<String, Vec<f32>> = IndexMap::new();
    let mut counts: IndexMap<String, Vec<f32>> = IndexMap::new();

    for info in &header.tensors {
        if let Some(base) = info.name.strip_suffix(".in_sum2") {
            if base.is_empty() {
                bail!("GGUF importance matrix contains `.in_sum2` tensor with empty base name");
            }
            if sums.contains_key(base) {
                bail!("GGUF importance matrix contains duplicate `.in_sum2` entry `{base}`");
            }
            sums.insert(base.to_string(), read_f32(info)?);
        } else if let Some(base) = info.name.strip_suffix(".counts") {
            if base.is_empty() {
                bail!("GGUF importance matrix contains `.counts` tensor with empty base name");
            }
            if counts.contains_key(base) {
                bail!("GGUF importance matrix contains duplicate `.counts` entry `{base}`");
            }
            counts.insert(base.to_string(), read_f32(info)?);
        }
    }

    if sums.is_empty() {
        bail!(
            "GGUF file contains no `<tensor>.in_sum2` entries and is not a valid importance matrix"
        );
    }

    let mut entries = IndexMap::with_capacity(sums.len());
    for (name, mut values) in sums {
        let entry_counts = counts.get(&name).ok_or_else(|| {
            anyhow!("GGUF importance matrix entry `{name}.in_sum2` is missing `{name}.counts`")
        })?;
        normalize_by_counts(&name, &mut values, entry_counts)?;
        entries.insert(name, values);
    }

    ImportanceMatrix::from_entries(entries)
}

fn parse_imatrix_legacy_dat(bytes: &[u8]) -> Result<ImportanceMatrix> {
    let mut pos = 0usize;
    let n_entries_i32 = read_i32_le(bytes, &mut pos, "entry count")?;
    if n_entries_i32 <= 0 {
        bail!("Legacy .dat importance matrix has invalid entry count {n_entries_i32}");
    }
    let n_entries = n_entries_i32 as usize;
    if n_entries > MAX_IMATRIX_ENTRIES {
        bail!("Legacy .dat importance matrix entry count {n_entries} exceeds safety limit");
    }

    let mut entries = IndexMap::with_capacity(n_entries.min(4096));
    for idx in 0..n_entries {
        let name_len_i32 = read_i32_le(bytes, &mut pos, "tensor name length")?;
        if name_len_i32 <= 0 || (name_len_i32 as usize) > MAX_IMATRIX_NAME_LEN {
            bail!(
                "Legacy .dat importance matrix entry {idx} has invalid name length {name_len_i32}"
            );
        }
        let name_len = name_len_i32 as usize;
        let name_bytes = read_slice(bytes, &mut pos, name_len, "tensor name")?;
        let name = std::str::from_utf8(name_bytes)
            .with_context(|| {
                format!("Legacy .dat importance matrix entry {idx} has non-UTF8 name")
            })?
            .to_string();

        let ncall = read_i32_le(bytes, &mut pos, "ncall")?;
        if ncall < 0 {
            bail!("Legacy .dat importance matrix entry `{name}` has negative ncall {ncall}");
        }

        let nval_i32 = read_i32_le(bytes, &mut pos, "value count")?;
        if nval_i32 <= 0 || (nval_i32 as usize) > MAX_IMATRIX_VALUES {
            bail!(
                "Legacy .dat importance matrix entry `{name}` has invalid value count {nval_i32}"
            );
        }
        let nval = nval_i32 as usize;
        let val_bytes_len = nval
            .checked_mul(4)
            .ok_or_else(|| anyhow!("Importance matrix entry `{name}` byte size overflow"))?;
        let val_bytes = read_slice(bytes, &mut pos, val_bytes_len, "importance values")?;
        let mut values = decode_le_f32_slice(val_bytes, &name)?;

        normalize_by_counts(&name, &mut values, &[ncall as f32])?;
        if entries.contains_key(&name) {
            bail!("Legacy .dat importance matrix contains duplicate entry `{name}`");
        }
        entries.insert(name, values);
    }

    // Optional v2 footer: (m_last_call: i32, dataset_len: i32, dataset: [u8; dataset_len]).
    if pos < bytes.len() {
        let _last_call = read_i32_le(bytes, &mut pos, "trailing m_last_call")?;
        let dataset_len_i32 = read_i32_le(bytes, &mut pos, "trailing dataset length")?;
        if dataset_len_i32 < 0 || (dataset_len_i32 as usize) > MAX_IMATRIX_DATASET_LEN {
            bail!(
                "Legacy .dat importance matrix has invalid trailing dataset length \
                 {dataset_len_i32}"
            );
        }
        let dataset_len = dataset_len_i32 as usize;
        let _dataset = read_slice(bytes, &mut pos, dataset_len, "trailing dataset name")?;
        if pos != bytes.len() {
            bail!(
                "Legacy .dat importance matrix has {} unexpected trailing byte(s)",
                bytes.len() - pos
            );
        }
    }

    ImportanceMatrix::from_entries(entries)
}

fn read_i32_le(bytes: &[u8], pos: &mut usize, label: &str) -> Result<i32> {
    let slice = read_slice(bytes, pos, 4, label)?;
    Ok(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_slice<'a>(bytes: &'a [u8], pos: &mut usize, len: usize, label: &str) -> Result<&'a [u8]> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| anyhow!("Offset overflow reading {label}"))?;
    let slice = bytes.get(*pos..end).ok_or_else(|| {
        anyhow!(
            "Truncated legacy .dat importance matrix while reading {label} \
             (needed {len} byte(s) at offset {}, file size {})",
            *pos,
            bytes.len()
        )
    })?;
    *pos = end;
    Ok(slice)
}

#[derive(Deserialize)]
#[serde(untagged)]
enum JsonNcall {
    Scalar(f32),
    PerGroup(Vec<f32>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum JsonImatrixEntry {
    Detailed {
        values: Vec<f32>,
        #[serde(default, alias = "counts")]
        ncall: Option<JsonNcall>,
    },
    RawValues(Vec<f32>),
}

fn parse_imatrix_json(bytes: &[u8]) -> Result<ImportanceMatrix> {
    let root: serde_json::Value =
        serde_json::from_slice(bytes).context("Invalid JSON in importance matrix")?;
    let obj = root
        .as_object()
        .ok_or_else(|| anyhow!("JSON importance matrix root must be a JSON object"))?;

    let raw_map: IndexMap<String, JsonImatrixEntry> =
        if let Some(entries_val) = obj.get("entries").filter(|v| v.is_object()) {
            serde_json::from_value(entries_val.clone())
                .context("Invalid `entries` map in JSON importance matrix")?
        } else {
            serde_json::from_value(root)
                .context("Invalid tensor entry map in JSON importance matrix")?
        };

    if raw_map.is_empty() {
        bail!("JSON importance matrix contains no tensor entries");
    }

    let mut entries = IndexMap::with_capacity(raw_map.len());
    for (name, entry) in raw_map {
        let (mut values, counts) = match entry {
            JsonImatrixEntry::RawValues(values) => (values, None),
            JsonImatrixEntry::Detailed { values, ncall } => {
                let counts = match ncall {
                    Some(JsonNcall::Scalar(c)) => Some(vec![c]),
                    Some(JsonNcall::PerGroup(cs)) => Some(cs),
                    None => None,
                };
                (values, counts)
            }
        };
        if let Some(cs) = counts {
            normalize_by_counts(&name, &mut values, &cs)?;
        } else {
            validate_normalized_weights(&name, &values)?;
        }
        entries.insert(name, values);
    }

    ImportanceMatrix::from_entries(entries)
}

fn normalize_by_counts(name: &str, values: &mut [f32], counts: &[f32]) -> Result<()> {
    if values.is_empty() {
        bail!("Importance matrix entry `{name}` has no values");
    }
    if counts.is_empty() {
        bail!("Importance matrix entry `{name}` has empty sample counts");
    }
    if !values.len().is_multiple_of(counts.len()) {
        bail!(
            "Importance matrix entry `{name}` count length {} does not divide value length {}",
            counts.len(),
            values.len()
        );
    }
    for (idx, &c) in counts.iter().enumerate() {
        if !c.is_finite() || c < 0.0 {
            bail!(
                "Importance matrix entry `{name}` has invalid sample count {c} at index {idx} \
                 (must be finite and non-negative)"
            );
        }
    }
    let chunk_len = values.len() / counts.len();
    for (grp_idx, (chunk, &c)) in values.chunks_exact_mut(chunk_len).zip(counts).enumerate() {
        for (elem_idx, v) in chunk.iter_mut().enumerate() {
            if !v.is_finite() || *v < 0.0 {
                bail!(
                    "Importance matrix entry `{name}` has invalid value {} at index {} \
                     (must be finite and non-negative)",
                    *v,
                    grp_idx * chunk_len + elem_idx
                );
            }
            if c == 0.0 {
                if *v != 0.0 {
                    bail!(
                        "Importance matrix entry `{name}` has zero sample count with non-zero \
                         sum {} at index {}",
                        *v,
                        grp_idx * chunk_len + elem_idx
                    );
                }
            } else {
                *v /= c;
                if !v.is_finite() {
                    bail!(
                        "Importance matrix entry `{name}` overflowed to non-finite value after \
                         normalizing by sample count {c}"
                    );
                }
            }
        }
    }
    Ok(())
}

fn validate_normalized_weights(name: &str, values: &[f32]) -> Result<()> {
    if values.is_empty() {
        bail!("Importance matrix entry `{name}` has no values");
    }
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() || v < 0.0 {
            bail!(
                "Importance matrix entry `{name}` has invalid weight {v} at index {idx} \
                 (must be finite and non-negative)"
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_gguf_imatrix_bytes(entries: &[(&str, &[f32], &[f32])], include_out: bool) -> Vec<u8> {
        let mut tensors: Vec<(String, Vec<f32>)> = Vec::new();
        for &(name, sum2, cnts) in entries {
            tensors.push((format!("{name}.in_sum2"), sum2.to_vec()));
            tensors.push((format!("{name}.counts"), cnts.to_vec()));
            if include_out {
                tensors.push((format!("{name}.out_sum2"), vec![1.0f32; sum2.len()]));
            }
        }

        let mut header = Vec::new();
        header.extend_from_slice(GGUF_MAGIC);
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&0u64.to_le_bytes());

        let mut payload = Vec::new();
        let alignment = 32usize;
        for (tname, vals) in &tensors {
            let offset = payload.len() as u64;
            header.extend_from_slice(&(tname.len() as u64).to_le_bytes());
            header.extend_from_slice(tname.as_bytes());
            header.extend_from_slice(&1u32.to_le_bytes());
            header.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            header.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
            header.extend_from_slice(&offset.to_le_bytes());

            for &v in vals {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let padded = payload.len().div_ceil(alignment) * alignment;
            payload.resize(padded, 0);
        }

        let aligned_header = header.len().div_ceil(alignment) * alignment;
        header.resize(aligned_header, 0);
        header.extend_from_slice(&payload);
        header
    }

    fn build_legacy_dat_bytes(
        entries: &[(&str, i32, &[f32])],
        footer: Option<(i32, &str)>,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(entries.len() as i32).to_le_bytes());
        for &(name, ncall, vals) in entries {
            out.extend_from_slice(&(name.len() as i32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&ncall.to_le_bytes());
            out.extend_from_slice(&(vals.len() as i32).to_le_bytes());
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        if let Some((last_call, dataset)) = footer {
            out.extend_from_slice(&last_call.to_le_bytes());
            out.extend_from_slice(&(dataset.len() as i32).to_le_bytes());
            out.extend_from_slice(dataset.as_bytes());
        }
        out
    }

    #[test]
    fn loads_gguf_imatrix_normalizes_scalar_and_group_counts() {
        let bytes = build_gguf_imatrix_bytes(
            &[
                ("blk.0.attn_q.weight", &[4.0, 8.0, 12.0, 16.0], &[4.0]),
                ("blk.0.ffn_down.weight", &[2.0, 4.0, 9.0, 18.0], &[2.0, 3.0]),
            ],
            true,
        );
        let im = load_imatrix_bytes(&bytes).expect("load GGUF imatrix");
        assert_eq!(im.len(), 2);
        assert_eq!(
            im.get("blk.0.attn_q.weight"),
            Some(&[1.0, 2.0, 3.0, 4.0][..])
        );
        assert_eq!(
            im.get("blk.0.ffn_down.weight"),
            Some(&[1.0, 2.0, 3.0, 6.0][..])
        );
        assert_eq!(
            im.resolve_for_tensor("blk.0.attn_q.weight", 8),
            ImatrixLookup::Matched(&[1.0, 2.0, 3.0, 4.0])
        );
        assert_eq!(
            im.resolve_for_tensor("blk.0.attn_q.weight", 6),
            ImatrixLookup::DimensionMismatch {
                entry_len: 4,
                inner_dim: 6
            }
        );
        assert_eq!(
            im.resolve_for_tensor("blk.1.attn_q.weight", 8),
            ImatrixLookup::Missing
        );
    }

    #[test]
    fn loads_legacy_dat_with_and_without_footer() {
        let raw_v1 = build_legacy_dat_bytes(
            &[("blk.0.attn_k.weight", 5, &[5.0, 10.0, 15.0, 20.0])],
            None,
        );
        let im_v1 = load_imatrix_bytes(&raw_v1).expect("load v1 .dat");
        assert_eq!(
            im_v1.get("blk.0.attn_k.weight"),
            Some(&[1.0, 2.0, 3.0, 4.0][..])
        );

        let raw_v2 = build_legacy_dat_bytes(
            &[("blk.0.attn_k.weight", 2, &[2.0, 6.0, 10.0, 14.0])],
            Some((12, "wikitext.txt")),
        );
        let im_v2 = load_imatrix_bytes(&raw_v2).expect("load v2 .dat");
        assert_eq!(
            im_v2.get("blk.0.attn_k.weight"),
            Some(&[1.0, 3.0, 5.0, 7.0][..])
        );
    }

    #[test]
    fn loads_json_imatrix_variants() {
        let wrapped = br#"{
            "version": 1,
            "dataset": "calib.txt",
            "entries": {
                "blk.0.attn_q.weight": { "values": [4.0, 8.0], "ncall": 4 },
                "blk.0.attn_v.weight": [1.5, 2.5]
            }
        }"#;
        let im_w = load_imatrix_bytes(wrapped).expect("load wrapped JSON");
        assert_eq!(im_w.get("blk.0.attn_q.weight"), Some(&[1.0, 2.0][..]));
        assert_eq!(im_w.get("blk.0.attn_v.weight"), Some(&[1.5, 2.5][..]));

        let flat = br#"{
            "blk.0.ffn_up.weight": { "values": [6.0, 12.0, 10.0, 20.0], "counts": [3, 5] }
        }"#;
        let im_f = load_imatrix_bytes(flat).expect("load flat JSON");
        assert_eq!(
            im_f.get("blk.0.ffn_up.weight"),
            Some(&[2.0, 4.0, 2.0, 4.0][..])
        );
    }

    #[test]
    fn rejects_invalid_truncated_and_non_finite_imatrix_inputs() {
        assert!(load_imatrix_bytes(&[]).is_err());

        // Truncated legacy .dat
        let valid_dat = build_legacy_dat_bytes(&[("w", 2, &[2.0, 4.0, 6.0, 8.0])], None);
        assert!(load_imatrix_bytes(&valid_dat[..valid_dat.len() - 3]).is_err());

        // Non-finite value in legacy .dat
        let nan_dat = build_legacy_dat_bytes(&[("w", 1, &[1.0, f32::NAN])], None);
        assert!(load_imatrix_bytes(&nan_dat).is_err());

        // Negative value in legacy .dat
        let neg_dat = build_legacy_dat_bytes(&[("w", 1, &[1.0, -0.5])], None);
        assert!(load_imatrix_bytes(&neg_dat).is_err());

        // Zero ncall with non-zero sum
        let zero_ncall = build_legacy_dat_bytes(&[("w", 0, &[1.0, 2.0])], None);
        assert!(load_imatrix_bytes(&zero_ncall).is_err());

        // Non-finite GGUF imatrix
        let inf_gguf = build_gguf_imatrix_bytes(&[("w", &[f32::INFINITY, 1.0], &[1.0])], false);
        assert!(load_imatrix_bytes(&inf_gguf).is_err());

        // Invalid JSON (negative value)
        assert!(load_imatrix_bytes(br#"{"w": [-1.0, 2.0]}"#).is_err());
        assert!(load_imatrix_bytes(br#"{}"#).is_err());
    }
}
