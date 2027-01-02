//! Binary GGUF v2/v3 importer and exporter with native K-quant storage, lazy `TensorStore`
//! indexing, on-demand block dequantization, and lossless typed metadata round-trip.

use super::gguf_imatrix::{
    GgufImatrixFallback, GgufImatrixFallbackReason, ImatrixLookup, ImportanceMatrix,
    load_imatrix_file,
};
use super::{ExportTensorView, sanitize_name};
use crate::tensor_store::ExternalSliceReader;
use crate::{
    Attribute, DType, Dim, GgmlBlockStorage, Module, OpDesc, OpName, TensorBacking, TensorEntry,
    TensorStore, TensorType, Type, bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits,
    f32_to_f16_bits,
};
use anyhow::{Context, Result, anyhow, bail};
use indexmap::IndexMap;
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Cursor, Read, Write};
use std::path::{Component, Path, PathBuf};

pub(crate) const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: usize = 32;
const MAX_GGUF_ALIGNMENT: usize = 1 << 20;
const MAX_GGUF_HEADER_COUNTS: u64 = 65_536;
const MAX_GGUF_ARRAY_DEPTH: usize = 32;
const MAX_GGUF_ARRAY_LEN: usize = 1_000_000;
const MAX_GGUF_SPLIT_COUNT: u32 = 99_999;
/// Maximum number of `--gguf-tensor-type` regex override rules permitted in a single export.
pub const MAX_GGUF_TENSOR_TYPE_OVERRIDES: usize = 256;
const MAX_GGUF_OVERRIDE_REGEX_SIZE_BYTES: usize = 64 * 1024;
const MAX_GGUF_OVERRIDE_REGEX_DFA_SIZE_BYTES: usize = 64 * 1024;
const QK_K: usize = 256;
const GGUF_SPLIT_METADATA_KEYS: [&str; 3] = ["split.no", "split.count", "split.tensors.count"];

const fn is_imatrix_k_quant(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K)
}

const fn preset_can_encode_imatrix_k_quant(preset: GgufExportPreset) -> bool {
    match preset {
        GgufExportPreset::Uniform(ty) => is_imatrix_k_quant(ty),
        GgufExportPreset::Q4_K_S
        | GgufExportPreset::Q4_K_M
        | GgufExportPreset::Q5_K_S
        | GgufExportPreset::Q5_K_M => true,
    }
}

/// Supported GGUF export target type names accepted by [`GgmlType::parse_export_target`].
pub const SUPPORTED_GGUF_EXPORT_TYPES: [&str; 9] = [
    "f32", "f16", "bf16", "q4_0", "q8_0", "q4_k", "q5_k", "q6_k", "q8_k",
];

/// Supported GGUF export preset names accepted by [`GgufExportPreset::parse`] (the nine uniform
/// types plus the four llama.cpp mixed-precision recipes).
pub const SUPPORTED_GGUF_EXPORT_PRESETS: [&str; 13] = [
    "f32", "f16", "bf16", "q4_0", "q8_0", "q4_k", "q4_k_s", "q4_k_m", "q5_k", "q5_k_s", "q5_k_m",
    "q6_k", "q8_k",
];

/// Built-in GGUF export target preset: either a single uniform [`GgmlType`] or a llama.cpp
/// mixed-precision quantization recipe (`Q4_K_S`, `Q4_K_M`, `Q5_K_S`, `Q5_K_M`).
#[expect(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GgufExportPreset {
    /// Uniform target type (one of the nine supported export [`GgmlType`]s).
    Uniform(GgmlType),
    /// llama.cpp `Q4_K_S` mixed recipe (`Q4_K` for regular 2D layers, `Q6_K` for output weights).
    Q4_K_S,
    /// llama.cpp `Q4_K_M` mixed recipe (`Q6_K` for half of `attn_v` and `ffn_down` layers plus
    /// output weights, `Q4_K` for remaining 2D tensors).
    Q4_K_M,
    /// llama.cpp `Q5_K_S` mixed recipe (`Q5_K` for regular 2D layers, `Q6_K` for output weights).
    Q5_K_S,
    /// llama.cpp `Q5_K_M` mixed recipe (`Q6_K` for half of `attn_v` and `ffn_down` layers plus
    /// output weights, `Q5_K` for remaining 2D tensors).
    Q5_K_M,
}

impl GgufExportPreset {
    /// Parses a case-insensitive GGUF export target type or mixed-precision preset name
    /// (`f32`, `f16`, `bf16`, `q4_0`, `q8_0`, `q4_k`, `q4_k_s`, `q4_k_m`, `q5_k`, `q5_k_s`,
    /// `q5_k_m`, `q6_k`, or `q8_k`).
    pub fn parse(s: &str) -> Result<Self> {
        let normalized = s.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "q4_k_s" => Ok(Self::Q4_K_S),
            "q4_k_m" => Ok(Self::Q4_K_M),
            "q5_k_s" => Ok(Self::Q5_K_S),
            "q5_k_m" => Ok(Self::Q5_K_M),
            _ => GgmlType::parse_export_target(&normalized)
                .map(Self::Uniform)
                .map_err(|_| {
                    anyhow!(
                        "Unsupported GGUF target type or preset `{normalized}` \
                         (expected one of: {})",
                        SUPPORTED_GGUF_EXPORT_PRESETS.join(", ")
                    )
                }),
        }
    }

    /// Returns `true` if this preset is a llama.cpp mixed-precision recipe.
    pub const fn is_mixed(self) -> bool {
        matches!(
            self,
            Self::Q4_K_S | Self::Q4_K_M | Self::Q5_K_S | Self::Q5_K_M
        )
    }

    /// Returns the primary [`GgmlType`] used for bulk 2D weights under this preset.
    pub const fn base_type(self) -> GgmlType {
        match self {
            Self::Uniform(ty) => ty,
            Self::Q4_K_S | Self::Q4_K_M => GgmlType::Q4_K,
            Self::Q5_K_S | Self::Q5_K_M => GgmlType::Q5_K,
        }
    }

    /// Returns the standard llama.cpp `general.file_type` (`LLAMA_FTYPE_*`) UInt32 metadata code
    /// corresponding to this preset, if defined by the GGUF specification.
    pub const fn gguf_file_type(self) -> Option<u32> {
        match self {
            Self::Uniform(GgmlType::F32) => Some(0),
            Self::Uniform(GgmlType::F16) => Some(1),
            Self::Uniform(GgmlType::Q4_0) => Some(2),
            Self::Uniform(GgmlType::Q8_0) => Some(7),
            Self::Q4_K_S | Self::Uniform(GgmlType::Q4_K) => Some(14),
            Self::Q4_K_M => Some(15),
            Self::Q5_K_S | Self::Uniform(GgmlType::Q5_K) => Some(16),
            Self::Q5_K_M => Some(17),
            Self::Uniform(GgmlType::Q6_K) => Some(18),
            Self::Uniform(GgmlType::BF16) => Some(32),
            Self::Uniform(_) => None,
        }
    }
}

/// A single regex-based per-tensor GGML type override rule (`<regex=type>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufTensorTypeOverride {
    /// Regular expression matched against tensor names (substring match, like `llama-quantize`).
    pub pattern: String,
    /// Target GGML encoding applied when `pattern` matches.
    pub target_type: GgmlType,
}

fn compile_override_regex(pattern: &str) -> std::result::Result<Regex, regex::Error> {
    RegexBuilder::new(pattern)
        .size_limit(MAX_GGUF_OVERRIDE_REGEX_SIZE_BYTES)
        .dfa_size_limit(MAX_GGUF_OVERRIDE_REGEX_DFA_SIZE_BYTES)
        .build()
}

impl GgufTensorTypeOverride {
    /// Parses a `<regex=type>` tensor override specification, splitting on the last `=` so regex
    /// patterns containing `=` remain valid.
    pub fn parse(spec: &str) -> Result<Self> {
        let Some((pattern, target_str)) = spec.rsplit_once('=') else {
            bail!(
                "Invalid GGUF tensor type override `{spec}`: expected `<regex=type>` \
                 (e.g. `.*ffn_gate_inp.*=f32`)"
            );
        };
        if pattern.trim().is_empty() {
            bail!("Invalid GGUF tensor type override `{spec}`: regex pattern cannot be empty");
        }
        let target_type = GgmlType::parse_export_target(target_str).with_context(|| {
            format!("Invalid target type in GGUF tensor type override `{spec}`")
        })?;
        compile_override_regex(pattern)
            .with_context(|| format!("Invalid regex in GGUF tensor type override `{spec}`"))?;
        Ok(Self {
            pattern: pattern.to_string(),
            target_type,
        })
    }

    fn compile_and_validate(&self) -> Result<(Regex, GgmlType)> {
        if self.pattern.trim().is_empty() {
            bail!("Invalid GGUF tensor type override: regex pattern cannot be empty");
        }
        validate_gguf_export_target(self.target_type).with_context(|| {
            format!(
                "Invalid target type in GGUF tensor type override `{}={:?}`",
                self.pattern, self.target_type
            )
        })?;
        let regex = compile_override_regex(&self.pattern).with_context(|| {
            format!(
                "Invalid regex in GGUF tensor type override `{}={:?}`",
                self.pattern, self.target_type
            )
        })?;
        Ok((regex, self.target_type))
    }
}

/// Configuration options controlling GGUF v3 tensor quantization and fallback policies.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GgufExportOptions {
    /// Optional target GGML encoding for eligible float tensors (`F32`, `F16`, `BF16`, `Q4_0`,
    /// `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, or `Q8_K`). When `None`, float tensors keep their native
    /// precision unless `preset` is set.
    pub target_type: Option<GgmlType>,
    /// Optional GGUF export preset (uniform [`GgmlType`] or llama.cpp mixed-precision recipe
    /// such as `Q4_K_M`, `Q4_K_S`, `Q5_K_M`, or `Q5_K_S`). Takes precedence over `target_type`.
    pub preset: Option<GgufExportPreset>,
    /// When `true`, encode all compatible float tensors uniformly with `target_type` without
    /// applying default 1D or unaligned-row fallback rules. Cannot be combined with a mixed
    /// `preset`.
    pub pure: bool,
    /// When `true`, leave the model output/head tensor (`output.weight`, `lm_head.weight`, etc.)
    /// in float precision instead of quantizing it.
    pub leave_output_tensor: bool,
    /// Optional explicit GGML target override for the model output/head tensor.
    pub output_tensor_type: Option<GgmlType>,
    /// Optional path to a `llama.cpp` `.gguf`, legacy `.dat`, or JSON importance-matrix file
    /// used to weight `Q4_K`, `Q5_K`, and `Q6_K` least-squares quantization.
    pub imatrix: Option<PathBuf>,
    /// Optional explicit GGML target override for token embedding tensors (`token_embd.weight`,
    /// `embed_tokens.weight`, etc.).
    pub token_embedding_type: Option<GgmlType>,
    /// Ordered list of regex-based per-tensor GGML target overrides (`<regex=type>`). Evaluated
    /// in declaration order (first match wins) with higher precedence than `leave_output_tensor`,
    /// `output_tensor_type`, `token_embedding_type`, and presets.
    pub tensor_type_overrides: Vec<GgufTensorTypeOverride>,
}

impl GgufExportOptions {
    /// Returns the effective [`GgufExportPreset`], preferring `self.preset` over
    /// `self.target_type`.
    pub const fn effective_preset(&self) -> Option<GgufExportPreset> {
        match self.preset {
            Some(preset) => Some(preset),
            None => match self.target_type {
                Some(ty) => Some(GgufExportPreset::Uniform(ty)),
                None => None,
            },
        }
    }

    /// Validates that the configured GGUF export options are internally consistent and use
    /// supported GGML target types.
    pub fn validate(&self) -> Result<()> {
        self.validate_and_compile_overrides().map(|_| ())
    }

    fn validate_and_compile_overrides(&self) -> Result<Vec<(Regex, GgmlType)>> {
        if let Some(target) = self.target_type {
            validate_gguf_export_target(target)?;
        }
        let effective_preset = self.effective_preset();
        if let Some(GgufExportPreset::Uniform(target)) = effective_preset {
            validate_gguf_export_target(target)?;
        }
        if let Some(output_target) = self.output_tensor_type {
            validate_gguf_export_target(output_target)?;
        }
        if let Some(embd_target) = self.token_embedding_type {
            validate_gguf_export_target(embd_target)?;
        }
        if self.tensor_type_overrides.len() > MAX_GGUF_TENSOR_TYPE_OVERRIDES {
            bail!(
                "Too many GGUF tensor type overrides: {} exceeds maximum allowed \
                 ({MAX_GGUF_TENSOR_TYPE_OVERRIDES})",
                self.tensor_type_overrides.len()
            );
        }
        let mut compiled = Vec::with_capacity(self.tensor_type_overrides.len());
        for rule in &self.tensor_type_overrides {
            compiled.push(rule.compile_and_validate()?);
        }
        if self.leave_output_tensor && self.output_tensor_type.is_some() {
            bail!(
                "Cannot combine `--gguf-leave-output-tensor` (`leave_output_tensor = true`) with \
                 `--gguf-output-tensor-type` (`output_tensor_type = Some(...)`): choose a single \
                 output-tensor policy"
            );
        }
        if self.pure && self.leave_output_tensor {
            bail!(
                "Cannot combine `--gguf-pure` (`pure = true`) with `--gguf-leave-output-tensor` \
                 (`leave_output_tensor = true`): pure mode enforces uniform quantization across \
                 all tensors"
            );
        }
        if self.pure && self.output_tensor_type.is_some() {
            bail!(
                "Cannot combine `--gguf-pure` (`pure = true`) with `--gguf-output-tensor-type` \
                 (`output_tensor_type = Some(...)`): pure mode enforces uniform quantization \
                 across all tensors"
            );
        }
        if self.pure && self.token_embedding_type.is_some() {
            bail!(
                "Cannot combine `--gguf-pure` (`pure = true`) with \
                 `--gguf-token-embedding-type` (`token_embedding_type = Some(...)`): pure mode \
                 enforces uniform quantization across all tensors"
            );
        }
        if self.pure && !self.tensor_type_overrides.is_empty() {
            bail!(
                "Cannot combine `--gguf-pure` (`pure = true`) with `--gguf-tensor-type` \
                 (`tensor_type_overrides` non-empty): pure mode enforces uniform quantization \
                 across all tensors"
            );
        }
        if self.pure && effective_preset.is_none() {
            bail!(
                "`--gguf-pure` (`pure = true`) requires `--gguf-type` (`target_type` or `preset`)"
            );
        }
        if self.leave_output_tensor && effective_preset.is_none() {
            bail!(
                "`--gguf-leave-output-tensor` (`leave_output_tensor = true`) requires \
                 `--gguf-type` (`target_type` or `preset`)"
            );
        }
        if let Some(preset) = effective_preset
            && self.pure
            && preset.is_mixed()
        {
            bail!(
                "Cannot combine `--gguf-pure` (`pure = true`) with mixed-precision preset \
                 `{preset:?}`: pure mode enforces uniform quantization across all tensors"
            );
        }
        if let Some(imatrix_path) = &self.imatrix {
            if imatrix_path.as_os_str().is_empty() {
                bail!("`--imatrix` path cannot be empty");
            }
            let can_produce_k_quant = effective_preset
                .is_some_and(preset_can_encode_imatrix_k_quant)
                || self.output_tensor_type.is_some_and(is_imatrix_k_quant)
                || self.token_embedding_type.is_some_and(is_imatrix_k_quant)
                || self
                    .tensor_type_overrides
                    .iter()
                    .any(|rule| is_imatrix_k_quant(rule.target_type));
            if !can_produce_k_quant {
                bail!(
                    "`--imatrix` requires at least one `Q4_K`, `Q5_K`, or `Q6_K` target or preset \
                     (via `--gguf-type`, `--gguf-output-tensor-type`, \
                     `--gguf-token-embedding-type`, or `--gguf-tensor-type`)"
                );
            }
        }
        Ok(compiled)
    }
}

/// Reason a tensor fell back from requested block quantization during non-pure GGUF export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GgufFallbackReason {
    /// 1D or 0D tensor (e.g., norm weight or bias) kept in `F32` or `F16` in non-pure mode.
    LowRank,
    /// Multi-dimensional tensor whose inner-most dimension is not divisible by the target block
    /// size, kept in `F16` in non-pure mode.
    UnalignedInnerDim {
        inner_dim: usize,
        block_elements: usize,
    },
}

impl fmt::Display for GgufFallbackReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LowRank => f.write_str("1D/0D tensor"),
            Self::UnalignedInnerDim {
                inner_dim,
                block_elements,
            } => write!(
                f,
                "inner dim {inner_dim} not divisible by block size {block_elements}"
            ),
        }
    }
}

/// Diagnostic record for a tensor that fell back from requested block quantization to float
/// precision (`F16` or `F32`) during GGUF export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufFallbackTensor {
    /// Name of the tensor in the exported GGUF file.
    pub name: String,
    /// Requested block-quantized target type prior to fallback.
    pub requested_type: GgmlType,
    /// Actual GGML fallback type written to GGUF (`F16` or `F32`).
    pub actual_type: GgmlType,
    /// Reason the tensor fell back instead of being quantized.
    pub reason: GgufFallbackReason,
}

/// Disposition recorded for a model output/head tensor (`output.weight`, `lm_head.weight`, etc.)
/// during GGUF export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GgufOutputTensorDisposition {
    /// Kept unquantized in native precision because `leave_output_tensor` was enabled.
    LeftUnquantized { name: String, actual_type: GgmlType },
    /// Encoded with an explicit `output_tensor_type` override.
    ExplicitOverride { name: String, actual_type: GgmlType },
    /// Encoded according to the active preset/target type (or fell back in non-pure mode).
    PresetOrTarget { name: String, actual_type: GgmlType },
    /// Passed through at native precision because no quantization target or override applied.
    NativePassthrough { name: String, actual_type: GgmlType },
}

/// Summary of tensor quantization, fallbacks, and output-tensor disposition returned by
/// [`export_gguf_file_with_report`] and [`export_gguf_bytes_with_report`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufExportReport {
    /// Total number of tensors written to the GGUF archive.
    pub total_tensors: usize,
    /// Number of tensors written with a block-quantized GGML encoding.
    pub quantized_tensors: usize,
    /// Tensors that fell back from requested block quantization to `F16` or `F32` in non-pure mode.
    pub fallbacks: Vec<GgufFallbackTensor>,
    /// Disposition recorded for each output/head tensor present in the exported model.
    pub output_tensors: Vec<GgufOutputTensorDisposition>,
    /// Number of entries loaded from the supplied importance matrix (`0` when omitted).
    pub imatrix_entries: usize,
    /// Number of K-quantized tensors that matched an importance-matrix entry.
    pub imatrix_matched_tensors: usize,
    /// Number of K-quantized tensors that fell back to unweighted heuristics because no compatible
    /// importance-matrix entry was available.
    pub imatrix_fallback_tensors: usize,
    /// Diagnostic details for K-quantized tensors that fell back from importance-matrix weighting.
    pub imatrix_fallbacks: Vec<GgufImatrixFallback>,
    /// `--gguf-tensor-type` override patterns that matched zero tensors during export.
    #[serde(default)]
    pub unmatched_tensor_type_overrides: Vec<String>,
}

impl GgufExportReport {
    /// Returns `true` if any tensor fell back from requested block quantization, fell back from
    /// importance-matrix weighting, or an output tensor was explicitly left unquantized.
    pub fn has_fallbacks_or_skipped(&self) -> bool {
        !self.fallbacks.is_empty()
            || !self.imatrix_fallbacks.is_empty()
            || self
                .output_tensors
                .iter()
                .any(|entry| matches!(entry, GgufOutputTensorDisposition::LeftUnquantized { .. }))
    }
}

/// Maximum aggregate decoded elements allowed across all tensors in a single GGUF import.
pub const MAX_GGUF_TOTAL_ELEMENTS: usize = crate::MAX_INLINE_DENSE_ELEMENTS;

/// GGML tensor element encoding supported by the GGUF reader/writer.
#[expect(non_camel_case_types)]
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
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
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
            16 => Ok(Self::IQ2_XXS),
            17 => Ok(Self::IQ2_XS),
            18 => Ok(Self::IQ3_XXS),
            19 => Ok(Self::IQ1_S),
            20 => Ok(Self::IQ4_NL),
            21 => Ok(Self::IQ3_S),
            22 => Ok(Self::IQ2_S),
            23 => Ok(Self::IQ4_XS),
            29 => Ok(Self::IQ1_M),
            30 => Ok(Self::BF16),
            34 => Ok(Self::TQ1_0),
            35 => Ok(Self::TQ2_0),
            other => bail!("Unsupported GGML tensor type id: {other}"),
        }
    }

    /// Number of scalar elements encoded per GGML block.
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::IQ4_NL => 32,
            Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::Q8_K
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ3_XXS
            | Self::IQ1_S
            | Self::IQ3_S
            | Self::IQ2_S
            | Self::IQ4_XS
            | Self::IQ1_M
            | Self::TQ1_0
            | Self::TQ2_0 => QK_K,
        }
    }

    /// Byte size of a single GGML block.
    pub const fn block_byte_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 | Self::IQ4_NL => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2_K => 84,
            Self::Q3_K | Self::IQ3_S => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::Q8_K => 292,
            Self::IQ2_XXS | Self::TQ2_0 => 66,
            Self::IQ2_XS => 74,
            Self::IQ3_XXS => 98,
            Self::IQ1_S => 50,
            Self::IQ2_S => 82,
            Self::IQ4_XS => 136,
            Self::IQ1_M => 56,
            Self::TQ1_0 => 54,
        }
    }

    /// Returns `true` if this encoding is a block-quantized GGML format.
    pub const fn is_block_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    /// Parses a case-insensitive GGUF export target type name
    /// (`f32`, `f16`, `bf16`, `q4_0`, `q8_0`, `q4_k`, `q5_k`, `q6_k`, or `q8_k`).
    pub fn parse_export_target(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "bf16" => Ok(Self::BF16),
            "q4_0" => Ok(Self::Q4_0),
            "q8_0" => Ok(Self::Q8_0),
            "q4_k" => Ok(Self::Q4_K),
            "q5_k" => Ok(Self::Q5_K),
            "q6_k" => Ok(Self::Q6_K),
            "q8_k" => Ok(Self::Q8_K),
            other => bail!(
                "Unsupported GGUF target type `{other}` \
                 (expected one of: f32, f16, bf16, q4_0, q8_0, q4_k, q5_k, q6_k, q8_k)"
            ),
        }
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
        values: Vec<Self>,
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

    fn as_non_neg_u64(&self) -> Option<u64> {
        match self {
            Self::UInt8(v) => Some(u64::from(*v)),
            Self::UInt16(v) => Some(u64::from(*v)),
            Self::UInt32(v) => Some(u64::from(*v)),
            Self::UInt64(v) => Some(*v),
            Self::Int8(v) => u64::try_from(*v).ok(),
            Self::Int16(v) => u64::try_from(*v).ok(),
            Self::Int32(v) => u64::try_from(*v).ok(),
            Self::Int64(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct GgufSplitInfo {
    split_no: Option<u32>,
    split_count: Option<u32>,
    tensors_count: Option<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct GgufTensorInfo {
    pub(crate) name: String,
    pub(crate) shape: Vec<i64>,
    pub(crate) num_elems: usize,
    pub(crate) ggml_type: GgmlType,
    pub(crate) abs_offset: u64,
    pub(crate) byte_len: usize,
}

pub(crate) struct ParsedGgufHeader {
    pub(crate) model_name: String,
    pub(crate) metadata: IndexMap<String, GgufMetadataValue>,
    pub(crate) tensors: Vec<GgufTensorInfo>,
    split: GgufSplitInfo,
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

pub(crate) fn parse_gguf_header<R: Read>(
    inner: R,
    total_len: u64,
    max_total_elements: Option<usize>,
) -> Result<ParsedGgufHeader> {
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
    let mut split = GgufSplitInfo::default();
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
        } else if key == "split.no" {
            let n = val
                .as_non_neg_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| anyhow!("Invalid GGUF split.no metadata value"))?;
            split.split_no = Some(n);
        } else if key == "split.count" {
            let c = val
                .as_non_neg_u64()
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| (1..=MAX_GGUF_SPLIT_COUNT).contains(&v))
                .ok_or_else(|| anyhow!("Invalid GGUF split.count metadata value"))?;
            split.split_count = Some(c);
        } else if key == "split.tensors.count" {
            let tc = val
                .as_non_neg_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| anyhow!("Invalid GGUF split.tensors.count metadata value"))?;
            split.tensors_count = Some(tc);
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
        if let Some(limit) = max_total_elements
            && total_elems > limit
        {
            bail!(
                "GGUF aggregate decoded elements ({total_elems}) exceed safety limit \
                 ({limit})"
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
        split,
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
            OpDesc {
                result_types: vec![(Some(format!("w{idx}")), Type::Tensor(const_ty))],
                attributes: const_attrs,
                ..OpDesc::new(OpName::new("stablehlo", "constant"))
            },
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
                OpDesc {
                    operands: SmallVec::from_slice(&[cur_val, w_val]),
                    result_types: vec![(Some(format!("h{idx}")), out_ty)],
                    attributes: dot_attrs,
                    ..OpDesc::new(OpName::new("stablehlo", "dot_general"))
                },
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
                OpDesc {
                    operands: SmallVec::from_slice(&[cur_val, w_val]),
                    result_types: vec![(Some(format!("h{idx}")), out_ty)],
                    ..OpDesc::new(OpName::new("stablehlo", "add"))
                },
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
                OpDesc {
                    operands: SmallVec::from_slice(&[w_val]),
                    result_types: vec![(Some(format!("bc{idx}")), out_ty.clone())],
                    attributes: bc_attrs,
                    ..OpDesc::new(OpName::new("stablehlo", "broadcast_in_dim"))
                },
            );
            let bc_val = module.ops[bc_op].results[0];
            let elem_op = if info.name.contains("norm") {
                "multiply"
            } else {
                "add"
            };
            let op_id = module.add_operation(
                fn_blk,
                OpDesc {
                    operands: SmallVec::from_slice(&[cur_val, bc_val]),
                    result_types: vec![(Some(format!("h{idx}")), out_ty)],
                    ..OpDesc::new(OpName::new("stablehlo", elem_op))
                },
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
        OpDesc {
            operands: SmallVec::from_slice(&[cur_val]),
            ..OpDesc::new(OpName::new("func", "return"))
        },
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
        OpDesc {
            attributes: fn_attrs,
            regions: vec![fn_reg],
            ..OpDesc::new(OpName::new("func", "func"))
        },
    );
    module.tensor_store = store;
    module.gguf_metadata = header.metadata;
    module
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedSplitFilename<'a> {
    prefix: &'a str,
    total_shards: u32,
    ext: &'a str,
}

fn parse_split_gguf_filename(file_name: &str) -> Option<ParsedSplitFilename<'_>> {
    if file_name.len() <= 5 {
        return None;
    }
    let ext_pos = file_name.len() - 5;
    let ext = &file_name[ext_pos..];
    if !ext.eq_ignore_ascii_case(".gguf") {
        return None;
    }
    let stem = &file_name[..ext_pos];
    // Suffix format: "-XXXXX-of-YYYYY" (15 ASCII bytes) with a non-empty prefix.
    if stem.len() <= 15 || !stem.is_char_boundary(stem.len() - 15) {
        return None;
    }
    let suffix_start = stem.len() - 15;
    let suffix = &stem[suffix_start..];
    let bytes = suffix.as_bytes();
    if bytes[0] != b'-' || &suffix[6..10] != "-of-" {
        return None;
    }
    let idx_str = &suffix[1..6];
    let total_str = &suffix[10..15];
    if !idx_str.bytes().all(|b| b.is_ascii_digit())
        || !total_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let shard_index_1based = idx_str.parse::<u32>().ok()?;
    let total_shards = total_str.parse::<u32>().ok()?;
    if shard_index_1based == 0 || total_shards == 0 || shard_index_1based > total_shards {
        return None;
    }
    Some(ParsedSplitFilename {
        prefix: &stem[..suffix_start],
        total_shards,
        ext,
    })
}

fn resolve_gguf_shard_path(canonical_base: &Path, shard_name: &str) -> Result<PathBuf> {
    if shard_name.is_empty() || shard_name.contains('\\') {
        bail!("Invalid GGUF shard filename `{shard_name}`");
    }
    let rel = Path::new(shard_name);
    if rel.is_absolute() {
        bail!("GGUF shard path `{shard_name}` must be relative to the checkpoint directory");
    }
    let mut has_normal = false;
    for comp in rel.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("GGUF shard path `{shard_name}` escapes checkpoint directory via traversal");
            }
        }
    }
    if !has_normal {
        bail!("Invalid GGUF shard filename `{shard_name}`");
    }
    let candidate = canonical_base.join(rel);
    let canonical_shard = fs::canonicalize(&candidate).with_context(|| {
        format!(
            "Missing or unreadable GGUF shard `{shard_name}` in {}",
            canonical_base.display()
        )
    })?;
    if !canonical_shard.starts_with(canonical_base) {
        bail!("GGUF shard `{shard_name}` resolves outside checkpoint directory");
    }
    if !canonical_shard.is_file() {
        bail!("GGUF shard `{shard_name}` is not a regular file");
    }
    Ok(canonical_shard)
}

pub(crate) fn parse_gguf_file_header(path: &Path) -> Result<ParsedGgufHeader> {
    let file =
        File::open(path).with_context(|| format!("Failed to open GGUF file {}", path.display()))?;
    let file_len = file
        .metadata()
        .with_context(|| format!("Failed to stat GGUF file {}", path.display()))?
        .len();
    parse_gguf_header(BufReader::new(file), file_len, None)
        .with_context(|| format!("Failed to parse GGUF header in {}", path.display()))
}

fn insert_gguf_external_tensor(
    store: &mut TensorStore,
    info: &GgufTensorInfo,
    shard_path: &Path,
) -> Result<()> {
    let dims: Vec<Dim> = info.shape.iter().map(|&d| Dim::Static(d)).collect();
    let entry = if info.ggml_type.is_block_quantized() {
        TensorEntry {
            name: info.name.clone(),
            ty: TensorType::new(dims, DType::F32),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: info.ggml_type,
                storage: GgmlBlockStorage::ExternalFile {
                    path: shard_path.to_path_buf(),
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
                path: shard_path.to_path_buf(),
                offset: info.abs_offset,
                length: info.byte_len as u64,
            },
        }
    };
    store
        .try_insert(entry)
        .context("GGUF import exceeded TensorStore budget")
}

fn import_split_gguf_files(
    path_ref: &Path,
    initial_header: &ParsedGgufHeader,
    parsed_name: Option<ParsedSplitFilename<'_>>,
) -> Result<Module> {
    let split_name = parsed_name.ok_or_else(|| {
        let count = initial_header.split.split_count.unwrap_or(0);
        anyhow!(
            "GGUF file `{}` declares split.count={count} but filename does not match \
             `<prefix>-XXXXX-of-YYYYY.gguf`",
            path_ref.display()
        )
    })?;

    let expected_count = match initial_header.split.split_count {
        Some(c) if c != split_name.total_shards => {
            bail!(
                "GGUF split.count mismatch in `{}`: header has split.count={c}, \
                 filename indicates {} shards",
                path_ref.display(),
                split_name.total_shards
            );
        }
        Some(c) => c,
        None => split_name.total_shards,
    };

    let raw_base = path_ref
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let canonical_base = fs::canonicalize(raw_base).with_context(|| {
        format!(
            "Failed to resolve GGUF checkpoint directory `{}`",
            raw_base.display()
        )
    })?;

    let mut shard_entries: Vec<(u32, PathBuf, ParsedGgufHeader)> =
        Vec::with_capacity(expected_count as usize);
    let mut any_has_split_count = initial_header.split.split_count.is_some();
    let mut any_has_split_no = initial_header.split.split_no.is_some();
    let mut expected_total_tensors: Option<usize> = None;

    for idx_1based in 1..=expected_count {
        let shard_filename = format!(
            "{}-{idx_1based:05}-of-{expected_count:05}{}",
            split_name.prefix, split_name.ext
        );
        let canonical_shard = resolve_gguf_shard_path(&canonical_base, &shard_filename)?;
        let header = parse_gguf_file_header(&canonical_shard)?;

        if header.split.split_count.is_some() {
            any_has_split_count = true;
        }
        if header.split.split_no.is_some() {
            any_has_split_no = true;
        }
        if let Some(c) = header.split.split_count
            && c != expected_count
        {
            bail!(
                "GGUF shard `{shard_filename}` has mismatched split.count={c} \
                 (expected {expected_count})"
            );
        }
        if let Some(tc) = header.split.tensors_count {
            if let Some(prev_tc) = expected_total_tensors
                && prev_tc != tc
            {
                bail!(
                    "GGUF shard `{shard_filename}` has mismatched split.tensors.count={tc} \
                     (expected {prev_tc})"
                );
            }
            expected_total_tensors = Some(tc);
        }

        shard_entries.push((idx_1based - 1, canonical_shard, header));
    }

    let mut seen_split_nos: HashSet<u32> = HashSet::with_capacity(expected_count as usize);
    let mut ordered_shards: Vec<(u32, PathBuf, ParsedGgufHeader)> =
        Vec::with_capacity(expected_count as usize);
    for (fallback_no, shard_path, header) in shard_entries {
        if any_has_split_count && header.split.split_count != Some(expected_count) {
            bail!(
                "GGUF shard `{}` is missing split.count metadata (expected {expected_count})",
                shard_path.display()
            );
        }
        let shard_no = match header.split.split_no {
            Some(no) => {
                if no >= expected_count {
                    bail!(
                        "GGUF shard `{}` has out-of-range split.no={no} \
                         for split.count={expected_count}",
                        shard_path.display()
                    );
                }
                no
            }
            None if any_has_split_no || any_has_split_count => {
                bail!(
                    "GGUF shard `{}` is missing split.no metadata",
                    shard_path.display()
                );
            }
            None => fallback_no,
        };
        if !seen_split_nos.insert(shard_no) {
            bail!("Duplicate GGUF split.no={shard_no} across split checkpoint shards");
        }
        ordered_shards.push((shard_no, shard_path, header));
    }

    ordered_shards.sort_by_key(|(no, _, _)| *no);

    let mut store = TensorStore::new();
    let mut seen_tensors: HashSet<String> = HashSet::new();
    let mut merged_tensors: Vec<GgufTensorInfo> = Vec::new();
    let mut merged_model_name = "gguf_model".to_string();
    let mut merged_metadata: IndexMap<String, GgufMetadataValue> = IndexMap::new();

    for (idx, (_, shard_path, header)) in ordered_shards.into_iter().enumerate() {
        if idx == 0 {
            merged_model_name = header.model_name;
            merged_metadata = header.metadata;
        } else {
            for (k, v) in header.metadata {
                if !is_split_metadata_key(&k) {
                    merged_metadata.entry(k).or_insert(v);
                }
            }
        }
        for info in header.tensors {
            if !seen_tensors.insert(info.name.clone()) {
                bail!(
                    "Duplicate GGUF tensor `{}` across split checkpoint shards",
                    info.name
                );
            }
            insert_gguf_external_tensor(&mut store, &info, &shard_path)?;
            merged_tensors.push(info);
        }
    }

    if let Some(expected_total) = expected_total_tensors
        && merged_tensors.len() != expected_total
    {
        bail!(
            "GGUF split checkpoint tensor count mismatch: found {}, expected {} \
             (split.tensors.count)",
            merged_tensors.len(),
            expected_total
        );
    }

    let unified_header = ParsedGgufHeader {
        model_name: merged_model_name,
        metadata: merged_metadata,
        tensors: merged_tensors,
        split: GgufSplitInfo {
            split_no: Some(0),
            split_count: Some(expected_count),
            tensors_count: expected_total_tensors,
        },
    };
    Ok(build_gguf_module(unified_header, store))
}

/// Lazily imports a binary `.gguf` file (or multi-file split GGUF checkpoint) from disk into a
/// CastForge [`Module`] + [`TensorStore`].
///
/// Reads only the GGUF header, metadata KV entries, and tensor table; tensor payloads remain on
/// disk as external file slices until requested via [`TensorStore::resolve_f32_attr`] or export.
/// When `split.count > 1` or the filename matches `-XXXXX-of-YYYYY.gguf` with `YYYYY > 1`, all
/// sibling shards in the checkpoint directory are automatically discovered and indexed lazily.
pub fn import_gguf_file(path: impl AsRef<Path>) -> Result<Module> {
    let path_ref = path.as_ref();
    let header = parse_gguf_file_header(path_ref)?;

    let file_name_opt = path_ref.file_name().and_then(|n| n.to_str());
    let parsed_name = file_name_opt.and_then(parse_split_gguf_filename);
    let is_multi_shard = header.split.split_count.is_some_and(|c| c > 1)
        || parsed_name.as_ref().is_some_and(|n| n.total_shards > 1);

    if is_multi_shard {
        return import_split_gguf_files(path_ref, &header, parsed_name);
    }

    let mut store = TensorStore::new();
    for info in &header.tensors {
        insert_gguf_external_tensor(&mut store, info, path_ref)?;
    }

    Ok(build_gguf_module(header, store))
}

/// Parses a binary GGUF v2/v3 byte buffer, stores compressed quantized blocks in `TensorStore`,
/// preserves all typed metadata KV entries, and constructs a StableHLO forward graph using
/// `dense_resource<...>` (`Attribute::TensorRef`) constants.
pub fn import_gguf_bytes(bytes: &[u8]) -> Result<Module> {
    let header = parse_gguf_header(
        Cursor::new(bytes),
        bytes.len() as u64,
        Some(MAX_GGUF_TOTAL_ELEMENTS),
    )?;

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
    export_gguf_bytes_with_options(module, &GgufExportOptions::default())
}

/// Serializes a CastForge [`Module`] into a binary GGUF v3 byte buffer, encoding tensors to
/// `f32_target` (e.g., `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `F16`, `BF16`, or `F32`)
/// in pure mode and copying existing blocks verbatim when they already match `f32_target`.
pub fn export_gguf_bytes_with_target(module: &Module, f32_target: GgmlType) -> Result<Vec<u8>> {
    let options = GgufExportOptions {
        target_type: Some(f32_target),
        pure: true,
        ..GgufExportOptions::default()
    };
    export_gguf_bytes_with_options(module, &options)
}

/// Serializes a CastForge [`Module`] into a binary GGUF v3 byte buffer using explicit
/// [`GgufExportOptions`], applying safe default fallback rules for 1D and unaligned tensors
/// unless `options.pure` is enabled.
pub fn export_gguf_bytes_with_options(
    module: &Module,
    options: &GgufExportOptions,
) -> Result<Vec<u8>> {
    let (bytes, _) = export_gguf_bytes_impl(module, options)?;
    Ok(bytes)
}

/// Serializes a CastForge [`Module`] into a binary GGUF v3 byte buffer using explicit
/// [`GgufExportOptions`] and returns a [`GgufExportReport`] summarizing quantized counts,
/// fallback tensors, and output-tensor disposition.
pub fn export_gguf_bytes_with_report(
    module: &Module,
    options: &GgufExportOptions,
) -> Result<(Vec<u8>, GgufExportReport)> {
    export_gguf_bytes_impl(module, options)
}

fn is_split_metadata_key(key: &str) -> bool {
    GGUF_SPLIT_METADATA_KEYS.contains(&key)
}

fn validate_gguf_export_target(ty: GgmlType) -> Result<()> {
    match ty {
        GgmlType::F32
        | GgmlType::F16
        | GgmlType::BF16
        | GgmlType::Q4_0
        | GgmlType::Q8_0
        | GgmlType::Q4_K
        | GgmlType::Q5_K
        | GgmlType::Q6_K
        | GgmlType::Q8_K => Ok(()),
        other => bail!(
            "Unsupported GGUF target type `{other:?}` \
             (expected one of: f32, f16, bf16, q4_0, q8_0, q4_k, q5_k, q6_k, q8_k)"
        ),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GgufTensorRole {
    Output,
    TokenEmbd,
    AttnV,
    FfnDown,
    Other,
}

#[derive(Debug, Clone, Copy, Default)]
struct GgufModelLayout {
    num_layers: usize,
    has_output_tensor: bool,
}

impl GgufModelLayout {
    fn from_names<'a>(names: impl Iterator<Item = &'a str>) -> Self {
        let mut max_layer: Option<usize> = None;
        let mut has_output_tensor = false;
        for name in names {
            if is_output_tensor_name(name) {
                has_output_tensor = true;
            }
            if let Some(layer_idx) = extract_layer_index(name) {
                max_layer = Some(max_layer.map_or(layer_idx, |m| m.max(layer_idx)));
            }
        }
        Self {
            num_layers: max_layer.map_or(0, |m| m.saturating_add(1)),
            has_output_tensor,
        }
    }

    fn from_view(view: &ExportTensorView<'_>) -> Self {
        Self::from_names(view.iter().map(|(name, _)| name.as_str()))
    }

    #[cfg(test)]
    fn from_store(store: &TensorStore) -> Self {
        Self::from_names(store.iter().map(|(name, _)| name.as_str()))
    }
}

fn is_output_tensor_name(name: &str) -> bool {
    matches!(
        name,
        "output.weight" | "lm_head.weight" | "model.lm_head.weight"
    ) || name.ends_with(".lm_head.weight")
}

fn is_token_embd_tensor_name(name: &str) -> bool {
    matches!(
        name,
        "token_embd.weight"
            | "embed_tokens.weight"
            | "model.embed_tokens.weight"
            | "wte.weight"
            | "transformer.wte.weight"
    ) || name.ends_with(".embed_tokens.weight")
        || name.ends_with(".word_embeddings.weight")
        || name.ends_with(".wte.weight")
}

fn is_attn_v_tensor_name(name: &str) -> bool {
    matches!(name, "attn_v.weight" | "v_proj.weight")
        || name.ends_with(".attn_v.weight")
        || name.ends_with(".self_attn.v_proj.weight")
        || name.ends_with(".v_proj.weight")
        || name.ends_with(".attention.wv.weight")
}

fn is_ffn_down_tensor_name(name: &str) -> bool {
    matches!(name, "ffn_down.weight" | "down_proj.weight")
        || name.ends_with(".ffn_down.weight")
        || name.ends_with(".ffn_down_exps.weight")
        || name.ends_with(".mlp.down_proj.weight")
        || name.ends_with(".down_proj.weight")
        || name.ends_with(".feed_forward.w2.weight")
        || name.ends_with(".mlp.c_proj.weight")
}

fn classify_tensor_role(name: &str) -> GgufTensorRole {
    if is_output_tensor_name(name) {
        GgufTensorRole::Output
    } else if is_token_embd_tensor_name(name) {
        GgufTensorRole::TokenEmbd
    } else if is_attn_v_tensor_name(name) {
        GgufTensorRole::AttnV
    } else if is_ffn_down_tensor_name(name) {
        GgufTensorRole::FfnDown
    } else {
        GgufTensorRole::Other
    }
}

fn extract_layer_index(name: &str) -> Option<usize> {
    let mut parts = name.split('.');
    while let Some(part) = parts.next() {
        if matches!(part, "blk" | "layers" | "h" | "blocks")
            && let Some(next) = parts.next()
            && let Ok(idx) = next.parse::<usize>()
        {
            return Some(idx);
        }
    }
    None
}

/// llama.cpp layer promotion schedule (`use_more_bits` in `llama-quant.cpp`): selects the first
/// eighth, last eighth, and every third interior layer (~50% of transformer blocks) for higher
/// precision (`Q6_K`) under `Q4_K_M` and `Q5_K_M`.
fn use_more_bits(layer_idx: usize, num_layers: usize) -> bool {
    if num_layers == 0 {
        return false;
    }
    let eighth = num_layers / 8;
    let seven_eighths = ((num_layers as u128 * 7) / 8) as usize;
    layer_idx < eighth || layer_idx >= seven_eighths || (layer_idx - eighth) % 3 == 2
}

fn resolve_preset_tensor_type(
    name: &str,
    preset: GgufExportPreset,
    layout: GgufModelLayout,
) -> GgmlType {
    let role = classify_tensor_role(name);
    match preset {
        GgufExportPreset::Uniform(ty) => ty,
        GgufExportPreset::Q4_K_S | GgufExportPreset::Q5_K_S => match role {
            GgufTensorRole::Output => GgmlType::Q6_K,
            GgufTensorRole::TokenEmbd if !layout.has_output_tensor => GgmlType::Q6_K,
            _ => preset.base_type(),
        },
        GgufExportPreset::Q4_K_M | GgufExportPreset::Q5_K_M => match role {
            GgufTensorRole::Output => GgmlType::Q6_K,
            GgufTensorRole::TokenEmbd if !layout.has_output_tensor => GgmlType::Q6_K,
            GgufTensorRole::AttnV | GgufTensorRole::FfnDown => {
                let promote = match extract_layer_index(name) {
                    Some(idx) => use_more_bits(idx, layout.num_layers),
                    None => true,
                };
                if promote {
                    GgmlType::Q6_K
                } else {
                    preset.base_type()
                }
            }
            _ => preset.base_type(),
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GgufOutputDispositionKind {
    LeftUnquantized,
    ExplicitOverride,
    PresetOrTarget,
    NativePassthrough,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ResolvedGgufTarget {
    target: Option<GgmlType>,
    fallback: Option<(GgmlType, GgufFallbackReason)>,
    output_disposition: Option<GgufOutputDispositionKind>,
}

fn resolve_tensor_gguf_target(
    name: &str,
    tensor: &TensorEntry,
    static_dims: &[u64],
    options: &GgufExportOptions,
    compiled_overrides: &[(Regex, GgmlType)],
    override_hits: &mut [bool],
    layout: GgufModelLayout,
) -> Result<ResolvedGgufTarget> {
    let effective_preset = options.effective_preset();
    let matched_override = compiled_overrides
        .iter()
        .enumerate()
        .find(|(_, (re, _))| re.is_match(name))
        .map(|(idx, (_, ty))| {
            if let Some(hit) = override_hits.get_mut(idx) {
                *hit = true;
            }
            *ty
        });
    let is_output = is_output_tensor_name(name);
    let output_disposition = if is_output {
        if matched_override.is_some() {
            Some(GgufOutputDispositionKind::ExplicitOverride)
        } else if options.leave_output_tensor {
            Some(GgufOutputDispositionKind::LeftUnquantized)
        } else if options.output_tensor_type.is_some() {
            Some(GgufOutputDispositionKind::ExplicitOverride)
        } else if effective_preset.is_some() {
            Some(GgufOutputDispositionKind::PresetOrTarget)
        } else {
            Some(GgufOutputDispositionKind::NativePassthrough)
        }
    } else {
        None
    };

    let Some(requested) = (if let Some(override_ty) = matched_override {
        Some(override_ty)
    } else if is_output {
        if options.leave_output_tensor {
            return Ok(ResolvedGgufTarget {
                target: None,
                fallback: None,
                output_disposition,
            });
        }
        options
            .output_tensor_type
            .or_else(|| effective_preset.map(|p| resolve_preset_tensor_type(name, p, layout)))
    } else if is_token_embd_tensor_name(name) && options.token_embedding_type.is_some() {
        options.token_embedding_type
    } else {
        effective_preset.map(|p| resolve_preset_tensor_type(name, p, layout))
    }) else {
        return Ok(ResolvedGgufTarget {
            target: None,
            fallback: None,
            output_disposition,
        });
    };

    if !requested.is_block_quantized() {
        return Ok(ResolvedGgufTarget {
            target: Some(requested),
            fallback: None,
            output_disposition,
        });
    }

    let inner_dim = static_dims.last().copied().unwrap_or(1) as usize;
    let block_elems = requested.block_elements();

    if options.pure {
        if !inner_dim.is_multiple_of(block_elems) {
            bail!(
                "Cannot quantize GGUF tensor `{name}` with shape {static_dims:?} to \
                 {requested:?} in pure mode: inner dimension {inner_dim} is not divisible \
                 by block size {block_elems}"
            );
        }
        return Ok(ResolvedGgufTarget {
            target: Some(requested),
            fallback: None,
            output_disposition,
        });
    }

    // Safe default fallback rules when `pure` is false:
    // 1. Keep 1D (and 0D scalar) tensors (e.g., norm weights, biases) in F32 or F16.
    if static_dims.len() <= 1 {
        let fallback = match tensor.ty.dtype {
            DType::F16 => GgmlType::F16,
            _ => GgmlType::F32,
        };
        return Ok(ResolvedGgufTarget {
            target: Some(fallback),
            fallback: Some((requested, GgufFallbackReason::LowRank)),
            output_disposition,
        });
    }

    // 2. Keep tensors whose inner-most dimension is not divisible by block_elements in F16.
    if !inner_dim.is_multiple_of(block_elems) {
        return Ok(ResolvedGgufTarget {
            target: Some(GgmlType::F16),
            fallback: Some((
                requested,
                GgufFallbackReason::UnalignedInnerDim {
                    inner_dim,
                    block_elements: block_elems,
                },
            )),
            output_disposition,
        });
    }

    Ok(ResolvedGgufTarget {
        target: Some(requested),
        fallback: None,
        output_disposition,
    })
}

struct GgufCountingWriter<'a, W: Write + ?Sized> {
    inner: &'a mut W,
    written: u64,
}

impl<W: Write + ?Sized> Write for GgufCountingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written = self.written.saturating_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

enum GgufWriteMode<'a> {
    InMemorySlice(&'a [u8]),
    ExternalStream {
        path: &'a Path,
        offset: u64,
        length: u64,
    },
    RequantizeBlocks {
        src_type: GgmlType,
        storage: &'a GgmlBlockStorage,
        target: GgmlType,
    },
    QuantizedI8ToQ8_0 {
        data: &'a [i8],
        scale: f32,
    },
    QuantizedI8Reencode {
        data: &'a [i8],
        scale: f32,
        zero_point: i64,
        target: GgmlType,
    },
    F32Slice {
        vals: &'a [f32],
        target: GgmlType,
    },
    SplatF32 {
        val: f32,
        target: GgmlType,
    },
    ResolveAndEncode {
        target: GgmlType,
    },
}

struct GgufTensorPlan<'a> {
    name: &'a str,
    tensor: &'a TensorEntry,
    expected_len: usize,
    byte_len: usize,
    padding: usize,
    mode: GgufWriteMode<'a>,
    use_imatrix: bool,
}

struct GgufExportPlan<'a> {
    header_bytes: Vec<u8>,
    total_bytes: usize,
    tensors: Vec<GgufTensorPlan<'a>>,
    imatrix: Option<ImportanceMatrix>,
    report: GgufExportReport,
}

fn encoded_ggml_byte_size(ggml_type: GgmlType, num_elems: usize) -> Result<usize> {
    let effective = if ggml_type.is_block_quantized() {
        num_elems.max(1)
    } else {
        num_elems
    };
    ggml_type.tensor_byte_size(effective)
}

fn write_zero_padding<W: Write>(writer: &mut W, mut count: usize) -> std::io::Result<()> {
    const ZEROS: [u8; 4096] = [0u8; 4096];
    while count > 0 {
        let n = count.min(ZEROS.len());
        writer.write_all(&ZEROS[..n])?;
        count -= n;
    }
    Ok(())
}

fn write_f32_as_ggml<W: Write>(
    vals: &[f32],
    target: GgmlType,
    name: &str,
    imatrix: Option<&[f32]>,
    writer: &mut W,
) -> Result<()> {
    const BUF_BYTES: usize = 4096;
    match target {
        GgmlType::F32 => {
            let mut buf = [0u8; BUF_BYTES];
            for chunk in vals.chunks(BUF_BYTES / 4) {
                let mut pos = 0usize;
                for &v in chunk {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                writer.write_all(&buf[..pos])?;
            }
            Ok(())
        }
        GgmlType::F16 => {
            let mut buf = [0u8; BUF_BYTES];
            for chunk in vals.chunks(BUF_BYTES / 2) {
                let mut pos = 0usize;
                for &v in chunk {
                    buf[pos..pos + 2].copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                    pos += 2;
                }
                writer.write_all(&buf[..pos])?;
            }
            Ok(())
        }
        GgmlType::BF16 => {
            let mut buf = [0u8; BUF_BYTES];
            for chunk in vals.chunks(BUF_BYTES / 2) {
                let mut pos = 0usize;
                for &v in chunk {
                    buf[pos..pos + 2].copy_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                    pos += 2;
                }
                writer.write_all(&buf[..pos])?;
            }
            Ok(())
        }
        _ => {
            let encoded = encode_ggml_blocks_with_imatrix(vals, target, imatrix)
                .with_context(|| format!("Failed to encode GGUF tensor `{name}` as {target:?}"))?;
            writer.write_all(&encoded)?;
            Ok(())
        }
    }
}

fn write_q8_0_from_i8<W: Write>(data: &[i8], scale: f32, writer: &mut W) -> std::io::Result<()> {
    const BLOCK_BYTES: usize = 34;
    const BATCH_BLOCKS: usize = 128;
    let blocks = data.len().max(1).div_ceil(32);
    let sc_bits = f32_to_f16_bits(scale).to_le_bytes();
    let mut buf = [0u8; BLOCK_BYTES * BATCH_BLOCKS];
    let mut blk_idx = 0usize;
    while blk_idx < blocks {
        let batch = (blocks - blk_idx).min(BATCH_BLOCKS);
        let mut pos = 0usize;
        for b in 0..batch {
            let cur = blk_idx + b;
            buf[pos..pos + 2].copy_from_slice(&sc_bits);
            pos += 2;
            for i in 0..32 {
                buf[pos] = data.get(cur * 32 + i).copied().unwrap_or(0) as u8;
                pos += 1;
            }
        }
        writer.write_all(&buf[..pos])?;
        blk_idx += batch;
    }
    Ok(())
}

fn write_splat_as_ggml<W: Write>(
    val: f32,
    expected_len: usize,
    target: GgmlType,
    name: &str,
    writer: &mut W,
) -> Result<()> {
    const BUF_BYTES: usize = 4096;
    match target {
        GgmlType::F32 => {
            let pattern = val.to_le_bytes();
            let mut buf = [0u8; BUF_BYTES];
            let chunk_elems = BUF_BYTES / 4;
            let fill = expected_len.min(chunk_elems);
            for i in 0..fill {
                buf[i * 4..i * 4 + 4].copy_from_slice(&pattern);
            }
            let mut remaining = expected_len;
            while remaining > 0 {
                let n = remaining.min(chunk_elems);
                writer.write_all(&buf[..n * 4])?;
                remaining -= n;
            }
            Ok(())
        }
        GgmlType::F16 | GgmlType::BF16 => {
            let pattern = if target == GgmlType::F16 {
                f32_to_f16_bits(val).to_le_bytes()
            } else {
                f32_to_bf16_bits(val).to_le_bytes()
            };
            let mut buf = [0u8; BUF_BYTES];
            let chunk_elems = BUF_BYTES / 2;
            let fill = expected_len.min(chunk_elems);
            for i in 0..fill {
                buf[i * 2..i * 2 + 2].copy_from_slice(&pattern);
            }
            let mut remaining = expected_len;
            while remaining > 0 {
                let n = remaining.min(chunk_elems);
                writer.write_all(&buf[..n * 2])?;
                remaining -= n;
            }
            Ok(())
        }
        _ => {
            let blk_elems = target.block_elements();
            let full_blocks = expected_len / blk_elems;
            let rem = expected_len % blk_elems;
            if full_blocks > 0 {
                let full_vals = vec![val; blk_elems];
                let full_block = encode_ggml_blocks(&full_vals, target).with_context(|| {
                    format!("Failed to encode GGUF tensor `{name}` as {target:?}")
                })?;
                for _ in 0..full_blocks {
                    writer.write_all(&full_block)?;
                }
            }
            if rem > 0 || full_blocks == 0 {
                let tail_vals = vec![val; rem];
                let tail_block = encode_ggml_blocks(&tail_vals, target).with_context(|| {
                    format!("Failed to encode GGUF tensor `{name}` as {target:?}")
                })?;
                writer.write_all(&tail_block)?;
            }
            Ok(())
        }
    }
}

fn plan_gguf_export<'a>(
    module: &Module,
    view: &'a ExportTensorView<'a>,
    options: &GgufExportOptions,
) -> Result<GgufExportPlan<'a>> {
    let compiled_overrides = options.validate_and_compile_overrides()?;
    let loaded_imatrix = options
        .imatrix
        .as_deref()
        .map(load_imatrix_file)
        .transpose()?;
    let effective_preset = options.effective_preset();

    let layout = GgufModelLayout::from_view(view);
    let mut header_bytes = Vec::new();
    header_bytes.extend_from_slice(GGUF_MAGIC);
    header_bytes.extend_from_slice(&3u32.to_le_bytes()); // version 3
    let tensor_count = view.len() as u64;
    header_bytes.extend_from_slice(&tensor_count.to_le_bytes());

    let effective_file_type = match options.preset {
        Some(preset) => preset.gguf_file_type(),
        None if module.gguf_metadata.contains_key("general.file_type") => {
            effective_preset.and_then(GgufExportPreset::gguf_file_type)
        }
        None => None,
    };
    let has_general_name = module.gguf_metadata.contains_key("general.name");
    let has_general_file_type = module.gguf_metadata.contains_key("general.file_type");
    let add_general_file_type = effective_file_type.is_some() && !has_general_file_type;
    let exported_kv_count = module
        .gguf_metadata
        .keys()
        .filter(|k| !is_split_metadata_key(k))
        .count();
    let kv_count = (exported_kv_count
        + usize::from(!has_general_name)
        + usize::from(add_general_file_type)) as u64;
    header_bytes.extend_from_slice(&kv_count.to_le_bytes());

    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    for (k, v) in &module.gguf_metadata {
        if is_split_metadata_key(k) {
            continue;
        }
        if k == "general.alignment"
            && let Some(a) = v.as_alignment_usize()
            && a > 0
            && a.is_power_of_two()
            && a <= MAX_GGUF_ALIGNMENT
        {
            alignment = a;
        }
        write_gguf_string(&mut header_bytes, k);
        if k == "general.file_type"
            && let Some(file_type) = effective_file_type
        {
            let ft_val = GgufMetadataValue::UInt32(file_type);
            header_bytes.extend_from_slice(&(ft_val.value_type() as u32).to_le_bytes());
            write_gguf_value(&mut header_bytes, &ft_val);
        } else {
            header_bytes.extend_from_slice(&(v.value_type() as u32).to_le_bytes());
            write_gguf_value(&mut header_bytes, v);
        }
    }
    if !has_general_name {
        let mod_name = module.name.as_deref().unwrap_or("castforge_model");
        write_gguf_string(&mut header_bytes, "general.name");
        header_bytes.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        write_gguf_string(&mut header_bytes, mod_name);
    }
    if add_general_file_type && let Some(file_type) = effective_file_type {
        let ft_val = GgufMetadataValue::UInt32(file_type);
        write_gguf_string(&mut header_bytes, "general.file_type");
        header_bytes.extend_from_slice(&(ft_val.value_type() as u32).to_le_bytes());
        write_gguf_value(&mut header_bytes, &ft_val);
    }

    let mut tensors: Vec<GgufTensorPlan<'a>> = Vec::with_capacity(view.len());
    let mut current_offset = 0usize;
    let mut override_hits = vec![false; compiled_overrides.len()];
    let mut report = GgufExportReport {
        total_tensors: view.len(),
        imatrix_entries: loaded_imatrix.as_ref().map_or(0, ImportanceMatrix::len),
        ..GgufExportReport::default()
    };

    for (name, tensor) in view.iter() {
        write_gguf_string(&mut header_bytes, name);
        let mut static_dims: Vec<u64> = tensor
            .ty
            .shape
            .iter()
            .map(|d| match d {
                Dim::Static(n) if *n > 0 => *n as u64,
                _ => 1,
            })
            .collect();
        if static_dims.is_empty() {
            static_dims.push(1);
        }
        let n_dims = static_dims.len() as u32;
        header_bytes.extend_from_slice(&n_dims.to_le_bytes());
        // GGUF stores dimensions inner-most first
        for &d in static_dims.iter().rev() {
            header_bytes.extend_from_slice(&d.to_le_bytes());
        }
        let expected_len = tensor
            .ty
            .num_elements()
            .map(|n| n as usize)
            .unwrap_or(1)
            .max(1);

        let resolved = resolve_tensor_gguf_target(
            name,
            tensor,
            &static_dims,
            options,
            &compiled_overrides,
            &mut override_hits,
            layout,
        )?;
        let resolved_target = resolved.target;
        let native_float = dtype_to_ggml_float(&tensor.ty.dtype);
        let passthrough_float = resolved_target.is_none() || resolved_target == Some(native_float);
        let raw_float_bytes = expected_len.checked_mul(dtype_raw_elem_bytes(&tensor.ty.dtype));

        let (ggml_ty, byte_len, mode) = match &tensor.backing {
            TensorBacking::QuantizedBlocks { ggml_type, storage } => match resolved_target {
                None => match storage {
                    GgmlBlockStorage::InMemory(b) => (
                        *ggml_type,
                        b.len(),
                        GgufWriteMode::InMemorySlice(b.as_slice()),
                    ),
                    GgmlBlockStorage::ExternalFile {
                        path,
                        offset,
                        length,
                    } => {
                        let byte_len = usize::try_from(*length).map_err(|_| {
                            anyhow!(
                                "External GGUF tensor `{name}` byte length {length} overflows \
                                 usize"
                            )
                        })?;
                        (
                            *ggml_type,
                            byte_len,
                            GgufWriteMode::ExternalStream {
                                path: path.as_path(),
                                offset: *offset,
                                length: *length,
                            },
                        )
                    }
                },
                Some(target) if target == *ggml_type => match storage {
                    GgmlBlockStorage::InMemory(b) => (
                        *ggml_type,
                        b.len(),
                        GgufWriteMode::InMemorySlice(b.as_slice()),
                    ),
                    GgmlBlockStorage::ExternalFile {
                        path,
                        offset,
                        length,
                    } => {
                        let byte_len = usize::try_from(*length).map_err(|_| {
                            anyhow!(
                                "External GGUF tensor `{name}` byte length {length} overflows \
                                 usize"
                            )
                        })?;
                        (
                            *ggml_type,
                            byte_len,
                            GgufWriteMode::ExternalStream {
                                path: path.as_path(),
                                offset: *offset,
                                length: *length,
                            },
                        )
                    }
                },
                Some(target) => {
                    let byte_len = encoded_ggml_byte_size(target, expected_len)?;
                    (
                        target,
                        byte_len,
                        GgufWriteMode::RequantizeBlocks {
                            src_type: *ggml_type,
                            storage,
                            target,
                        },
                    )
                }
            },
            TensorBacking::QuantizedI8 {
                data,
                scale,
                zero_point,
            } if *zero_point == 0 && matches!(resolved_target, None | Some(GgmlType::Q8_0)) => {
                let byte_len = encoded_ggml_byte_size(GgmlType::Q8_0, data.len())?;
                (
                    GgmlType::Q8_0,
                    byte_len,
                    GgufWriteMode::QuantizedI8ToQ8_0 {
                        data: data.as_slice(),
                        scale: *scale,
                    },
                )
            }
            TensorBacking::QuantizedI8 {
                data,
                scale,
                zero_point,
            } => {
                let target = resolved_target.unwrap_or(GgmlType::F32);
                let byte_len = encoded_ggml_byte_size(target, data.len())?;
                (
                    target,
                    byte_len,
                    GgufWriteMode::QuantizedI8Reencode {
                        data: data.as_slice(),
                        scale: *scale,
                        zero_point: *zero_point,
                        target,
                    },
                )
            }
            TensorBacking::InMemory(raw)
                if passthrough_float
                    && matches!(tensor.ty.dtype, DType::F32 | DType::F16 | DType::BF16)
                    && Some(raw.len()) == raw_float_bytes =>
            {
                (
                    native_float,
                    raw.len(),
                    GgufWriteMode::InMemorySlice(raw.as_slice()),
                )
            }
            TensorBacking::ExternalFile {
                path,
                offset,
                length,
            } if passthrough_float
                && matches!(tensor.ty.dtype, DType::F32 | DType::F16 | DType::BF16)
                && usize::try_from(*length).ok() == raw_float_bytes =>
            {
                let byte_len = usize::try_from(*length).map_err(|_| {
                    anyhow!("External float tensor `{name}` byte length {length} overflows usize")
                })?;
                (
                    native_float,
                    byte_len,
                    GgufWriteMode::ExternalStream {
                        path: path.as_path(),
                        offset: *offset,
                        length: *length,
                    },
                )
            }
            TensorBacking::F32Data(vals) => {
                let target = resolved_target.unwrap_or(native_float);
                let byte_len = encoded_ggml_byte_size(target, vals.len())?;
                (
                    target,
                    byte_len,
                    GgufWriteMode::F32Slice {
                        vals: vals.as_slice(),
                        target,
                    },
                )
            }
            TensorBacking::SplatF32(val) => {
                let needed_f32_bytes = expected_len.saturating_mul(size_of::<f32>());
                if expected_len > crate::MAX_INLINE_DENSE_ELEMENTS
                    || needed_f32_bytes > view.max_bytes()
                {
                    bail!(
                        "Splat tensor `{name}` ({expected_len} elements, {needed_f32_bytes} B) \
                         exceeds TensorStore budget ({} B)",
                        view.max_bytes()
                    );
                }
                let target = resolved_target.unwrap_or(native_float);
                let byte_len = encoded_ggml_byte_size(target, expected_len)?;
                (
                    target,
                    byte_len,
                    GgufWriteMode::SplatF32 { val: *val, target },
                )
            }
            TensorBacking::Symbolic => {
                bail!("Failed to resolve float tensor `{name}` for GGUF");
            }
            TensorBacking::InMemory(_) | TensorBacking::ExternalFile { .. } => {
                let target = resolved_target.unwrap_or(native_float);
                let byte_len = encoded_ggml_byte_size(target, expected_len)?;
                (target, byte_len, GgufWriteMode::ResolveAndEncode { target })
            }
        };

        if ggml_ty.is_block_quantized() {
            report.quantized_tensors += 1;
        }
        if let Some((requested_type, reason)) = resolved.fallback {
            report.fallbacks.push(GgufFallbackTensor {
                name: name.clone(),
                requested_type,
                actual_type: ggml_ty,
                reason,
            });
        }
        if let Some(kind) = resolved.output_disposition {
            let disposition = match kind {
                GgufOutputDispositionKind::LeftUnquantized => {
                    GgufOutputTensorDisposition::LeftUnquantized {
                        name: name.clone(),
                        actual_type: ggml_ty,
                    }
                }
                GgufOutputDispositionKind::ExplicitOverride => {
                    GgufOutputTensorDisposition::ExplicitOverride {
                        name: name.clone(),
                        actual_type: ggml_ty,
                    }
                }
                GgufOutputDispositionKind::PresetOrTarget => {
                    GgufOutputTensorDisposition::PresetOrTarget {
                        name: name.clone(),
                        actual_type: ggml_ty,
                    }
                }
                GgufOutputDispositionKind::NativePassthrough => {
                    GgufOutputTensorDisposition::NativePassthrough {
                        name: name.clone(),
                        actual_type: ggml_ty,
                    }
                }
            };
            report.output_tensors.push(disposition);
        }

        header_bytes.extend_from_slice(&(ggml_ty as u32).to_le_bytes());
        header_bytes.extend_from_slice(&(current_offset as u64).to_le_bytes());

        let padded_len = byte_len
            .div_ceil(alignment)
            .checked_mul(alignment)
            .ok_or_else(|| anyhow!("GGUF tensor `{name}` aligned size overflow"))?;
        let padding = padded_len - byte_len;
        current_offset = current_offset
            .checked_add(padded_len)
            .ok_or_else(|| anyhow!("GGUF data section offset overflow at tensor `{name}`"))?;

        let encodes_k_quant = matches!(ggml_ty, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K)
            && !matches!(
                mode,
                GgufWriteMode::InMemorySlice(_) | GgufWriteMode::ExternalStream { .. }
            );
        let use_imatrix = if encodes_k_quant {
            if let Some(im) = loaded_imatrix.as_ref() {
                let inner_dim = static_dims.last().copied().unwrap_or(1) as usize;
                match im.resolve_for_tensor(name, inner_dim) {
                    ImatrixLookup::Matched(_) => {
                        report.imatrix_matched_tensors += 1;
                        true
                    }
                    ImatrixLookup::Missing => {
                        report.imatrix_fallback_tensors += 1;
                        report.imatrix_fallbacks.push(GgufImatrixFallback {
                            name: name.clone(),
                            reason: GgufImatrixFallbackReason::MissingEntry,
                        });
                        false
                    }
                    ImatrixLookup::DimensionMismatch {
                        entry_len,
                        inner_dim,
                    } => {
                        report.imatrix_fallback_tensors += 1;
                        report.imatrix_fallbacks.push(GgufImatrixFallback {
                            name: name.clone(),
                            reason: GgufImatrixFallbackReason::DimensionMismatch {
                                entry_len,
                                inner_dim,
                            },
                        });
                        false
                    }
                }
            } else {
                false
            }
        } else {
            false
        };

        tensors.push(GgufTensorPlan {
            name: name.as_str(),
            tensor,
            expected_len,
            byte_len,
            padding,
            mode,
            use_imatrix,
        });
    }

    for (rule, &hit) in options.tensor_type_overrides.iter().zip(&override_hits) {
        if !hit {
            report
                .unmatched_tensor_type_overrides
                .push(rule.pattern.clone());
        }
    }

    let aligned_header = header_bytes
        .len()
        .div_ceil(alignment)
        .checked_mul(alignment)
        .ok_or_else(|| anyhow!("GGUF aligned header size overflow"))?;
    header_bytes.resize(aligned_header, 0);

    let total_bytes = header_bytes
        .len()
        .checked_add(current_offset)
        .ok_or_else(|| anyhow!("GGUF total output size overflow"))?;

    Ok(GgufExportPlan {
        header_bytes,
        total_bytes,
        tensors,
        imatrix: loaded_imatrix,
        report,
    })
}

fn write_gguf_plan<W: Write>(
    view: &ExportTensorView<'_>,
    plan: &GgufExportPlan<'_>,
    writer: &mut W,
) -> Result<()> {
    let mut ext_reader = ExternalSliceReader::new();
    write_gguf_plan_with_reader(view, plan, writer, &mut ext_reader)
}

fn write_gguf_plan_with_reader<W: Write>(
    view: &ExportTensorView<'_>,
    plan: &GgufExportPlan<'_>,
    writer: &mut W,
    ext_reader: &mut ExternalSliceReader,
) -> Result<()> {
    writer
        .write_all(&plan.header_bytes)
        .context("Failed to write GGUF header")?;

    for item in &plan.tensors {
        let mut cw = GgufCountingWriter {
            inner: writer,
            written: 0,
        };
        let item_imatrix = if item.use_imatrix {
            plan.imatrix.as_ref().and_then(|im| im.get(item.name))
        } else {
            None
        };
        match item.mode {
            GgufWriteMode::InMemorySlice(slice) => {
                cw.write_all(slice).with_context(|| {
                    format!("Failed to write GGUF tensor `{}` payload", item.name)
                })?;
            }
            GgufWriteMode::ExternalStream {
                path,
                offset,
                length,
            } => {
                ext_reader
                    .stream_slice(path, offset, length, &mut cw)
                    .with_context(|| {
                        format!(
                            "Failed to stream external GGUF tensor `{}` from {}",
                            item.name,
                            path.display()
                        )
                    })?;
            }
            GgufWriteMode::RequantizeBlocks {
                src_type,
                storage,
                target,
            } => {
                let raw_owned;
                let raw: &[u8] = match storage {
                    GgmlBlockStorage::InMemory(b) => b.as_slice(),
                    GgmlBlockStorage::ExternalFile {
                        path,
                        offset,
                        length,
                    } => {
                        raw_owned =
                            ext_reader
                                .read_slice(path, *offset, *length)
                                .with_context(|| {
                                    format!(
                                        "Failed to read external GGUF tensor `{}` from {}",
                                        item.name,
                                        path.display()
                                    )
                                })?;
                        raw_owned.as_slice()
                    }
                };
                let f32_vals =
                    decode_ggml_blocks(raw, item.expected_len, src_type).with_context(|| {
                        format!(
                            "Failed to decode GGUF tensor `{}` ({src_type:?}) \
                             for re-quantization to {target:?}",
                            item.name
                        )
                    })?;
                write_f32_as_ggml(&f32_vals, target, item.name, item_imatrix, &mut cw)?;
            }
            GgufWriteMode::QuantizedI8ToQ8_0 { data, scale } => {
                write_q8_0_from_i8(data, scale, &mut cw).with_context(|| {
                    format!("Failed to stream Q8_0 GGUF tensor `{}`", item.name)
                })?;
            }
            GgufWriteMode::QuantizedI8Reencode {
                data,
                scale,
                zero_point,
                target,
            } => {
                let zp = zero_point as f32;
                let f32_vals: Vec<f32> =
                    data.iter().map(|&q| (f32::from(q) - zp) * scale).collect();
                write_f32_as_ggml(&f32_vals, target, item.name, item_imatrix, &mut cw)?;
            }
            GgufWriteMode::F32Slice { vals, target } => {
                write_f32_as_ggml(vals, target, item.name, item_imatrix, &mut cw)?;
            }
            GgufWriteMode::SplatF32 { val, target } => {
                write_splat_as_ggml(val, item.expected_len, target, item.name, &mut cw)?;
            }
            GgufWriteMode::ResolveAndEncode { target } => {
                let attr = Attribute::TensorRef {
                    key: item.name.to_string(),
                    ty: item.tensor.ty.clone(),
                };
                let f32_vals = view
                    .try_resolve_f32_attr(&attr, item.expected_len)?
                    .or_else(|| item.tensor.as_f32_slice().map(|s| s.to_vec()))
                    .ok_or_else(|| {
                        anyhow!("Failed to resolve float tensor `{}` for GGUF", item.name)
                    })?;
                write_f32_as_ggml(&f32_vals, target, item.name, item_imatrix, &mut cw)?;
            }
        }

        if cw.written != item.byte_len as u64 {
            bail!(
                "GGUF tensor `{}` wrote {} bytes, expected {} bytes",
                item.name,
                cw.written,
                item.byte_len
            );
        }
        if item.padding > 0 {
            write_zero_padding(writer, item.padding).with_context(|| {
                format!("Failed to write GGUF alignment padding for `{}`", item.name)
            })?;
        }
    }

    Ok(())
}

/// Streams a CastForge [`Module`] into any [`std::io::Write`] sink as a binary GGUF v3 payload
/// using a two-pass layout-then-stream pipeline without buffering all tensor payloads in RAM.
pub fn export_gguf_writer<W: Write>(
    module: &Module,
    options: &GgufExportOptions,
    writer: &mut W,
) -> Result<()> {
    let view = ExportTensorView::from_module(module);
    let plan = plan_gguf_export(module, &view, options)?;
    write_gguf_plan(&view, &plan, writer)
}

fn export_gguf_bytes_impl(
    module: &Module,
    options: &GgufExportOptions,
) -> Result<(Vec<u8>, GgufExportReport)> {
    let view = ExportTensorView::from_module(module);
    let plan = plan_gguf_export(module, &view, options)?;
    let mut out = Vec::with_capacity(plan.total_bytes);
    write_gguf_plan(&view, &plan, &mut out)?;
    Ok((out, plan.report))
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

/// Exports a CastForge [`Module`] to a binary GGUF v3 file on disk by streaming directly through
/// a buffered file writer without materializing the full file in RAM.
pub fn export_gguf_file(module: &Module, path: impl AsRef<Path>) -> Result<()> {
    export_gguf_file_with_options(module, path, &GgufExportOptions::default())
}

/// Exports a CastForge [`Module`] to a binary GGUF v3 file on disk, encoding tensors to
/// `f32_target` (e.g., `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `Q8_0`, `Q8_K`, `F16`, `BF16`, or `F32`)
/// in pure mode and copying existing blocks verbatim when they already match `f32_target`.
pub fn export_gguf_file_with_target(
    module: &Module,
    path: impl AsRef<Path>,
    f32_target: GgmlType,
) -> Result<()> {
    let options = GgufExportOptions {
        target_type: Some(f32_target),
        pure: true,
        ..GgufExportOptions::default()
    };
    export_gguf_file_with_options(module, path, &options)
}

/// Exports a CastForge [`Module`] to a binary GGUF v3 file on disk using explicit
/// [`GgufExportOptions`], streaming Pass 2 to a sibling temporary file and atomically renaming
/// into place so in-place overwrites of lazy-backed files and Pass 2 errors never corrupt `path`.
pub fn export_gguf_file_with_options(
    module: &Module,
    path: impl AsRef<Path>,
    options: &GgufExportOptions,
) -> Result<()> {
    let _ = export_gguf_file_with_report(module, path, options)?;
    Ok(())
}

/// Exports a CastForge [`Module`] to a binary GGUF v3 file on disk using explicit
/// [`GgufExportOptions`] and returns a [`GgufExportReport`] summarizing quantized counts,
/// fallback tensors, and output-tensor disposition.
pub fn export_gguf_file_with_report(
    module: &Module,
    path: impl AsRef<Path>,
    options: &GgufExportOptions,
) -> Result<GgufExportReport> {
    let view = ExportTensorView::from_module(module);
    let plan = plan_gguf_export(module, &view, options)?;
    let path_ref = path.as_ref();
    let (tmp_file, mut guard) = crate::tensor_store::SiblingTempFile::create(path_ref)
        .with_context(|| format!("Failed to create temp GGUF file for {}", path_ref.display()))?;
    let mut writer = BufWriter::with_capacity(64 * 1024, tmp_file);
    write_gguf_plan(&view, &plan, &mut writer)?;
    writer
        .flush()
        .with_context(|| format!("Failed to flush GGUF file {}", path_ref.display()))?;
    let inner_file = writer
        .into_inner()
        .map_err(|e| anyhow!("Failed to finalize GGUF writer: {}", e.into_error()))?;
    drop(inner_file);
    guard
        .commit(path_ref)
        .with_context(|| format!("Failed to commit GGUF file {}", path_ref.display()))?;
    Ok(plan.report)
}

/// A-to-B Model Import Translator (`Bytes(GGUF) -> Ir(Module)`).
#[derive(Default)]
pub struct GgufImportTranslator {
    /// Optional on-disk GGUF path for lazy header indexing and split-shard discovery.
    pub source_path: Option<PathBuf>,
}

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
        let module = match &self.source_path {
            Some(path) => import_gguf_file(path)?,
            None => import_gguf_bytes(&bytes)?,
        };
        Ok(crate::Payload::from_ir(module))
    }
}

/// A-to-B Model Export Translator (`Ir(Module) -> Bytes(GGUF v3)`).
#[derive(Debug, Clone, Default)]
pub struct GgufExportTranslator {
    /// GGUF export and quantization options.
    pub options: GgufExportOptions,
}

impl GgufExportTranslator {
    /// Translates `input` (`Payload::Ir`) into `Payload::Bytes` (GGUF v3) and returns the
    /// accompanying [`GgufExportReport`].
    pub fn translate_with_report(
        &mut self,
        input: crate::Payload,
    ) -> Result<(crate::Payload, GgufExportReport)> {
        let module = input.into_ir()?;
        let (bytes, report) = export_gguf_bytes_with_report(&module, &self.options)?;
        Ok((crate::Payload::Bytes(bytes), report))
    }
}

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
        let (payload, _report) = self.translate_with_report(input)?;
        Ok(payload)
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
                    let x0 = i32::from(qs[j] & 0x0f) - 8;
                    let x1 = i32::from(qs[j] >> 4) - 8;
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
                    let x0 = f32::from(qs[j] & 0x0f);
                    let x1 = f32::from(qs[j] >> 4);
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
                    let x0 = i32::from((qs[j] & 0x0f) | xh0) - 16;
                    let x1 = i32::from((qs[j] >> 4) | xh1) - 16;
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
                    let x0 = f32::from((qs[j] & 0x0f) | xh0);
                    let x1 = f32::from((qs[j] >> 4) | xh1);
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
                        out.push(f32::from(q as i8) * d);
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
                        let dl = d * f32::from(sc & 0x0f);
                        let ml = dmin * f32::from(sc >> 4);
                        for &qb in &q[0..16] {
                            tmp[y_idx] = dl * f32::from((qb >> shift) & 3) - ml;
                            y_idx += 1;
                        }
                        let sc = scales[is];
                        is += 1;
                        let dl = d * f32::from(sc & 0x0f);
                        let ml = dmin * f32::from(sc >> 4);
                        for &qb in &q[16..32] {
                            tmp[y_idx] = dl * f32::from((qb >> shift) & 3) - ml;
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
                        let dl = d_all * ((i32::from(scales[is] as i8) - 32) as f32);
                        is += 1;
                        for l in 0..16 {
                            let low = i32::from((q[l] >> shift) & 3);
                            let hi_sub = if (hmask[l] & m) != 0 { 0 } else { 4 };
                            tmp[y_idx] = dl * ((low - hi_sub) as f32);
                            y_idx += 1;
                        }
                        let dl = d_all * ((i32::from(scales[is] as i8) - 32) as f32);
                        is += 1;
                        for l in 0..16 {
                            let low = i32::from((q[l + 16] >> shift) & 3);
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
                    let d1 = d * f32::from(sc1);
                    let min1 = dmin * f32::from(m1);
                    let d2 = d * f32::from(sc2);
                    let min2 = dmin * f32::from(m2);
                    for &qb in chunk {
                        tmp[y_idx] = d1 * f32::from(qb & 0x0f) - min1;
                        y_idx += 1;
                    }
                    for &qb in chunk {
                        tmp[y_idx] = d2 * f32::from(qb >> 4) - min2;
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
                    let d1 = d * f32::from(sc1);
                    let min1 = dmin * f32::from(m1);
                    let d2 = d * f32::from(sc2);
                    let min2 = dmin * f32::from(m2);
                    for l in 0..32 {
                        let hi = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        tmp[y_idx] = d1 * f32::from((chunk[l] & 0x0f) + hi) - min1;
                        y_idx += 1;
                    }
                    for l in 0..32 {
                        let hi = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        tmp[y_idx] = d2 * f32::from((chunk[l] >> 4) + hi) - min2;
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
                let take = (num_elems - out.len()).min(QK_K);
                out.extend_from_slice(&tmp[..take]);
            }
        }
        GgmlType::Q8_K => {
            for blk in slice.as_chunks::<292>().0 {
                let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                for &q in &blk[4..260] {
                    if out.len() < num_elems {
                        out.push(d * f32::from(q as i8));
                    }
                }
            }
        }
        GgmlType::IQ2_XXS => super::gguf_quants::decode_iq2_xxs(slice, num_elems, &mut out),
        GgmlType::IQ2_XS => super::gguf_quants::decode_iq2_xs(slice, num_elems, &mut out),
        GgmlType::IQ3_XXS => super::gguf_quants::decode_iq3_xxs(slice, num_elems, &mut out),
        GgmlType::IQ1_S => super::gguf_quants::decode_iq1_s(slice, num_elems, &mut out),
        GgmlType::IQ4_NL => super::gguf_quants::decode_iq4_nl(slice, num_elems, &mut out),
        GgmlType::IQ3_S => super::gguf_quants::decode_iq3_s(slice, num_elems, &mut out),
        GgmlType::IQ2_S => super::gguf_quants::decode_iq2_s(slice, num_elems, &mut out),
        GgmlType::IQ4_XS => super::gguf_quants::decode_iq4_xs(slice, num_elems, &mut out),
        GgmlType::IQ1_M => super::gguf_quants::decode_iq1_m(slice, num_elems, &mut out),
        GgmlType::TQ1_0 => super::gguf_quants::decode_tq1_0(slice, num_elems, &mut out),
        GgmlType::TQ2_0 => super::gguf_quants::decode_tq2_0(slice, num_elems, &mut out),
    }

    Ok(out)
}

/// Encodes `f32` tensor values into raw GGML block bytes for `F32`, `F16`, `BF16`, `Q4_0`,
/// `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, or `Q8_K`.
pub fn encode_ggml_blocks(vals: &[f32], ggml_type: GgmlType) -> Result<Vec<u8>> {
    encode_ggml_blocks_with_imatrix(vals, ggml_type, None)
}

/// Encodes `f32` tensor values into raw GGML block bytes, optionally applying per-column
/// importance-matrix weights for `Q4_K`, `Q5_K`, and `Q6_K`.
pub fn encode_ggml_blocks_with_imatrix(
    vals: &[f32],
    ggml_type: GgmlType,
    imatrix: Option<&[f32]>,
) -> Result<Vec<u8>> {
    if let Some(im) = imatrix {
        if im.is_empty() {
            bail!("Importance matrix slice must not be empty");
        }
        if let Some((idx, &w)) = im
            .iter()
            .enumerate()
            .find(|(_, w)| !w.is_finite() || **w < 0.0)
        {
            bail!(
                "Importance matrix weight at index {idx} is invalid ({w}): \
                 must be finite and non-negative"
            );
        }
    }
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
                    let sum: i16 = grp.iter().map(|&q| i16::from(q)).sum();
                    b.extend_from_slice(&sum.to_le_bytes());
                }
            }
            Ok(b)
        }
        GgmlType::Q4_K => Ok(super::gguf_quants::encode_q4_k(vals, imatrix)),
        GgmlType::Q5_K => Ok(super::gguf_quants::encode_q5_k(vals, imatrix)),
        GgmlType::Q6_K => Ok(super::gguf_quants::encode_q6_k(vals, imatrix)),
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

    fn build_gguf_v3_with_meta(
        metadata: &[(&str, GgufMetadataValue)],
        tensors: &[(&str, &[u64], GgmlType, u64)],
        payload: &[u8],
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
        for (k, v) in metadata {
            write_gguf_string(&mut buf, k);
            buf.extend_from_slice(&(v.value_type() as u32).to_le_bytes());
            write_gguf_value(&mut buf, v);
        }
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

    fn make_temp_dir(tag: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "castforge_gguf_test_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn iq_and_tq_types_metadata_and_roundtrip_passthrough() {
        let specs: [(u32, GgmlType, usize, usize); 11] = [
            (16, GgmlType::IQ2_XXS, 256, 66),
            (17, GgmlType::IQ2_XS, 256, 74),
            (18, GgmlType::IQ3_XXS, 256, 98),
            (19, GgmlType::IQ1_S, 256, 50),
            (20, GgmlType::IQ4_NL, 32, 18),
            (21, GgmlType::IQ3_S, 256, 110),
            (22, GgmlType::IQ2_S, 256, 82),
            (23, GgmlType::IQ4_XS, 256, 136),
            (29, GgmlType::IQ1_M, 256, 56),
            (34, GgmlType::TQ1_0, 256, 54),
            (35, GgmlType::TQ2_0, 256, 66),
        ];

        let dir = make_temp_dir("iq_tq_roundtrip");
        for (idx, (type_id, ty, blk_elems, blk_bytes)) in specs.iter().enumerate() {
            assert_eq!(GgmlType::from_u32(*type_id).expect("from_u32"), *ty);
            assert_eq!(ty.block_elements(), *blk_elems);
            assert_eq!(ty.block_byte_size(), *blk_bytes);
            assert!(ty.is_block_quantized());
            assert_eq!(
                ty.tensor_byte_size(*blk_elems).expect("1 block"),
                *blk_bytes
            );
            assert_eq!(
                ty.tensor_byte_size(*blk_elems * 2).expect("2 blocks"),
                *blk_bytes * 2
            );

            let raw_block: Vec<u8> = (0..*blk_bytes)
                .map(|i| ((i + idx * 7 + 1) & 0xff) as u8)
                .collect();
            let tname = format!("blk.{idx}.weight");
            let dims = [*blk_elems as u64];
            let gguf_bytes = build_gguf_v3(&[(tname.as_str(), &dims, *ty, 0)], &raw_block);
            let file_path = dir.join(format!("model_{idx}.gguf"));
            fs::write(&file_path, &gguf_bytes).expect("write gguf");

            let module = import_gguf_file(&file_path).expect("import iq/tq gguf");
            assert_eq!(module.tensor_store.materialized_bytes(), 0);
            let entry = module.tensor_store.get(&tname).expect("tensor present");
            match &entry.backing {
                TensorBacking::QuantizedBlocks {
                    ggml_type,
                    storage: GgmlBlockStorage::ExternalFile { length, .. },
                } => {
                    assert_eq!(*ggml_type, *ty);
                    assert_eq!(*length as usize, *blk_bytes);
                }
                other => panic!("expected ExternalFile QuantizedBlocks, got {other:?}"),
            }

            // Calling to_f32_vec now decodes all 11 IQ/TQ types to f32.
            let decoded = entry
                .to_f32_vec()
                .expect("IQ/TQ to_f32_vec must decode cleanly");
            assert_eq!(decoded.len(), *blk_elems, "decoded length for {ty:?}");

            // Verbatim pass-through round-trip via export_gguf_bytes.
            let exported = export_gguf_bytes(&module).expect("export iq/tq gguf");
            let reimported = import_gguf_bytes(&exported).expect("reimport iq/tq gguf");
            let rt_entry = reimported.tensor_store.get(&tname).expect("rt tensor");
            match &rt_entry.backing {
                TensorBacking::QuantizedBlocks {
                    ggml_type,
                    storage: GgmlBlockStorage::InMemory(bytes),
                } => {
                    assert_eq!(*ggml_type, *ty);
                    assert_eq!(bytes.as_slice(), raw_block.as_slice());
                }
                other => panic!("expected InMemory QuantizedBlocks, got {other:?}"),
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_gguf_discovers_shards_from_any_shard_and_strips_split_keys_on_export() {
        let dir = make_temp_dir("split_ok");
        let shard1_path = dir.join("tiny-llama-00001-of-00002.gguf");
        let shard2_path = dir.join("tiny-llama-00002-of-00002.gguf");

        let iq4_xs_raw: Vec<u8> = (0..136u8)
            .map(|i| i.wrapping_mul(3).wrapping_add(1))
            .collect();
        let f32_vals = [1.5f32, -2.25, 3.0, 4.75];
        let mut f32_raw = Vec::new();
        for v in f32_vals {
            f32_raw.extend_from_slice(&v.to_le_bytes());
        }

        let meta1 = vec![
            (
                "general.name",
                GgufMetadataValue::String("TinyLlama-Split".to_string()),
            ),
            (
                "general.architecture",
                GgufMetadataValue::String("llama".to_string()),
            ),
            (
                "tokenizer.ggml.model",
                GgufMetadataValue::String("llama".to_string()),
            ),
            ("split.no", GgufMetadataValue::UInt16(0)),
            ("split.count", GgufMetadataValue::UInt16(2)),
            ("split.tensors.count", GgufMetadataValue::Int32(2)),
        ];
        let meta2 = vec![
            ("split.no", GgufMetadataValue::UInt16(1)),
            ("split.count", GgufMetadataValue::UInt16(2)),
            ("split.tensors.count", GgufMetadataValue::Int32(2)),
        ];

        let shard1_bytes = build_gguf_v3_with_meta(
            &meta1,
            &[("blk.0.attn_q.weight", &[256], GgmlType::IQ4_XS, 0)],
            &iq4_xs_raw,
        );
        let shard2_bytes = build_gguf_v3_with_meta(
            &meta2,
            &[("output_norm.weight", &[4], GgmlType::F32, 0)],
            &f32_raw,
        );
        fs::write(&shard1_path, &shard1_bytes).expect("write shard 1");
        fs::write(&shard2_path, &shard2_bytes).expect("write shard 2");

        let canon1 = fs::canonicalize(&shard1_path).expect("canon shard 1");
        let canon2 = fs::canonicalize(&shard2_path).expect("canon shard 2");

        for entry_path in [&shard1_path, &shard2_path] {
            let module = import_gguf_file(entry_path).expect("import split gguf");
            assert_eq!(module.name.as_deref(), Some("TinyLlama_Split"));
            assert_eq!(module.tensor_store.len(), 2);
            assert_eq!(module.tensor_store.materialized_bytes(), 0);
            assert_eq!(
                module.gguf_metadata.get("general.architecture"),
                Some(&GgufMetadataValue::String("llama".to_string()))
            );
            assert_eq!(
                module.gguf_metadata.get("tokenizer.ggml.model"),
                Some(&GgufMetadataValue::String("llama".to_string()))
            );

            match &module
                .tensor_store
                .get("blk.0.attn_q.weight")
                .expect("shard 0 tensor")
                .backing
            {
                TensorBacking::QuantizedBlocks {
                    ggml_type,
                    storage: GgmlBlockStorage::ExternalFile { path, length, .. },
                } => {
                    assert_eq!(*ggml_type, GgmlType::IQ4_XS);
                    assert_eq!(path, &canon1);
                    assert_eq!(*length, 136);
                }
                other => panic!("unexpected shard 0 backing: {other:?}"),
            }
            match &module
                .tensor_store
                .get("output_norm.weight")
                .expect("shard 1 tensor")
                .backing
            {
                TensorBacking::ExternalFile { path, length, .. } => {
                    assert_eq!(path, &canon2);
                    assert_eq!(*length, 16);
                }
                other => panic!("unexpected shard 1 backing: {other:?}"),
            }

            // Single-file export merges both shards and strips split.* keys.
            let exported = export_gguf_bytes(&module).expect("export merged gguf");
            let reimported = import_gguf_bytes(&exported).expect("reimport merged gguf");
            assert_eq!(reimported.tensor_store.len(), 2);
            assert!(!reimported.gguf_metadata.contains_key("split.no"));
            assert!(!reimported.gguf_metadata.contains_key("split.count"));
            assert!(!reimported.gguf_metadata.contains_key("split.tensors.count"));
            assert_eq!(
                reimported.gguf_metadata.get("general.architecture"),
                Some(&GgufMetadataValue::String("llama".to_string()))
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_gguf_rejects_missing_mismatched_duplicate_and_escaping_shards() {
        let payload = vec![0u8; 16];

        // 1. Missing sibling shard
        let dir_missing = make_temp_dir("split_missing");
        let s1 = dir_missing.join("m-00001-of-00002.gguf");
        let b1 = build_gguf_v3_with_meta(
            &[
                ("split.no", GgufMetadataValue::UInt16(0)),
                ("split.count", GgufMetadataValue::UInt16(2)),
            ],
            &[("w0", &[4], GgmlType::F32, 0)],
            &payload,
        );
        fs::write(&s1, &b1).expect("write s1");
        let err = import_gguf_file(&s1).expect_err("missing sibling must fail");
        assert!(
            err.to_string().contains("Missing or unreadable GGUF shard"),
            "unexpected error: {err}"
        );
        let _ = fs::remove_dir_all(&dir_missing);

        // 2. Mismatched split.count between shards
        let dir_mismatch = make_temp_dir("split_mismatch");
        let m1 = dir_mismatch.join("m-00001-of-00002.gguf");
        let m2 = dir_mismatch.join("m-00002-of-00002.gguf");
        fs::write(&m1, &b1).expect("write m1");
        let b2_bad_count = build_gguf_v3_with_meta(
            &[
                ("split.no", GgufMetadataValue::UInt16(1)),
                ("split.count", GgufMetadataValue::UInt16(3)),
            ],
            &[("w1", &[4], GgmlType::F32, 0)],
            &payload,
        );
        fs::write(&m2, &b2_bad_count).expect("write m2");
        let err = import_gguf_file(&m1).expect_err("mismatched split.count must fail");
        assert!(
            err.to_string().contains("mismatched split.count"),
            "unexpected error: {err}"
        );
        let _ = fs::remove_dir_all(&dir_mismatch);

        // 3. Duplicate split.no across shards
        let dir_dup_no = make_temp_dir("split_dup_no");
        let d1 = dir_dup_no.join("m-00001-of-00002.gguf");
        let d2 = dir_dup_no.join("m-00002-of-00002.gguf");
        fs::write(&d1, &b1).expect("write d1");
        let b2_dup_no = build_gguf_v3_with_meta(
            &[
                ("split.no", GgufMetadataValue::UInt16(0)),
                ("split.count", GgufMetadataValue::UInt16(2)),
            ],
            &[("w1", &[4], GgmlType::F32, 0)],
            &payload,
        );
        fs::write(&d2, &b2_dup_no).expect("write d2");
        let err = import_gguf_file(&d1).expect_err("duplicate split.no must fail");
        assert!(
            err.to_string().contains("Duplicate GGUF split.no"),
            "unexpected error: {err}"
        );
        let _ = fs::remove_dir_all(&dir_dup_no);

        // 4. Duplicate tensor name across shards
        let dir_dup_t = make_temp_dir("split_dup_tensor");
        let t1 = dir_dup_t.join("m-00001-of-00002.gguf");
        let t2 = dir_dup_t.join("m-00002-of-00002.gguf");
        fs::write(&t1, &b1).expect("write t1");
        let b2_dup_t = build_gguf_v3_with_meta(
            &[
                ("split.no", GgufMetadataValue::UInt16(1)),
                ("split.count", GgufMetadataValue::UInt16(2)),
            ],
            &[("w0", &[4], GgmlType::F32, 0)],
            &payload,
        );
        fs::write(&t2, &b2_dup_t).expect("write t2");
        let err = import_gguf_file(&t1).expect_err("duplicate tensor name must fail");
        assert!(
            err.to_string().contains("Duplicate GGUF tensor `w0`"),
            "unexpected error: {err}"
        );
        let _ = fs::remove_dir_all(&dir_dup_t);

        // 5. Mismatched split.tensors.count
        let dir_tc = make_temp_dir("split_tc");
        let tc1 = dir_tc.join("m-00001-of-00002.gguf");
        let tc2 = dir_tc.join("m-00002-of-00002.gguf");
        let b1_tc = build_gguf_v3_with_meta(
            &[
                ("split.no", GgufMetadataValue::UInt16(0)),
                ("split.count", GgufMetadataValue::UInt16(2)),
                ("split.tensors.count", GgufMetadataValue::Int32(5)),
            ],
            &[("w0", &[4], GgmlType::F32, 0)],
            &payload,
        );
        let b2_tc = build_gguf_v3_with_meta(
            &[
                ("split.no", GgufMetadataValue::UInt16(1)),
                ("split.count", GgufMetadataValue::UInt16(2)),
                ("split.tensors.count", GgufMetadataValue::Int32(5)),
            ],
            &[("w1", &[4], GgmlType::F32, 0)],
            &payload,
        );
        fs::write(&tc1, &b1_tc).expect("write tc1");
        fs::write(&tc2, &b2_tc).expect("write tc2");
        let err = import_gguf_file(&tc1).expect_err("mismatched split.tensors.count must fail");
        assert!(
            err.to_string().contains("tensor count mismatch"),
            "unexpected error: {err}"
        );
        let _ = fs::remove_dir_all(&dir_tc);

        // 6. Symlink escaping checkpoint directory
        #[cfg(unix)]
        {
            let dir_outer = make_temp_dir("split_outer");
            let dir_ckpt = dir_outer.join("ckpt");
            fs::create_dir_all(&dir_ckpt).expect("create ckpt dir");
            let outside_shard = dir_outer.join("outside.gguf");
            let b2_ok = build_gguf_v3_with_meta(
                &[
                    ("split.no", GgufMetadataValue::UInt16(1)),
                    ("split.count", GgufMetadataValue::UInt16(2)),
                ],
                &[("w1", &[4], GgmlType::F32, 0)],
                &payload,
            );
            fs::write(&outside_shard, &b2_ok).expect("write outside shard");
            let inside_s1 = dir_ckpt.join("m-00001-of-00002.gguf");
            let inside_s2 = dir_ckpt.join("m-00002-of-00002.gguf");
            fs::write(&inside_s1, &b1).expect("write inside s1");
            std::os::unix::fs::symlink(&outside_shard, &inside_s2).expect("create symlink");

            let err = import_gguf_file(&inside_s1).expect_err("escaping symlink must fail");
            assert!(
                err.to_string()
                    .contains("resolves outside checkpoint directory"),
                "unexpected error: {err}"
            );
            let _ = fs::remove_dir_all(&dir_outer);
        }
    }

    #[test]
    fn lazy_gguf_file_import_exceeds_eager_element_budget_with_zero_heap_bytes() {
        use std::io::Write;
        // Two Q4_K tensors whose combined element count exceeds MAX_GGUF_TOTAL_ELEMENTS (16M),
        // while each individual tensor stays below TensorType::max_tensor_elements().
        let elems_per_tensor = ((MAX_GGUF_TOTAL_ELEMENTS / 2) + QK_K) as u64;
        let bytes_per_tensor = GgmlType::Q4_K
            .tensor_byte_size(elems_per_tensor as usize)
            .expect("Q4_K byte size") as u64;
        assert!((elems_per_tensor as usize) * 2 > MAX_GGUF_TOTAL_ELEMENTS);

        let header = build_gguf_v3(
            &[
                (
                    "blk.0.attn_q.weight",
                    &[elems_per_tensor],
                    GgmlType::Q4_K,
                    0,
                ),
                (
                    "blk.0.attn_k.weight",
                    &[elems_per_tensor],
                    GgmlType::Q4_K,
                    bytes_per_tensor,
                ),
            ],
            &[],
        );

        let tmp_path = std::env::temp_dir().join(format!(
            "castforge_lazy_gguf_over_budget_{}.gguf",
            std::process::id()
        ));
        {
            let mut f = File::create(&tmp_path).expect("create temp gguf file");
            f.write_all(&header).expect("write gguf header");
            f.set_len(header.len() as u64 + bytes_per_tensor * 2)
                .expect("extend sparse gguf file");
        }

        let module = import_gguf_file(&tmp_path).expect("lazy GGUF file import must succeed");
        let _ = fs::remove_file(&tmp_path);

        assert_eq!(module.tensor_store.len(), 2);
        assert_eq!(module.tensor_store.materialized_bytes(), 0);
        for key in ["blk.0.attn_q.weight", "blk.0.attn_k.weight"] {
            let entry = module.tensor_store.get(key).expect("tensor present");
            assert_eq!(entry.storage_dtype_label(), "Q4_K");
            assert_eq!(entry.storage_bytes(), bytes_per_tensor as usize);
            assert!(matches!(
                entry.backing,
                TensorBacking::QuantizedBlocks {
                    ggml_type: GgmlType::Q4_K,
                    storage: GgmlBlockStorage::ExternalFile { .. }
                }
            ));
        }
    }

    #[test]
    fn export_and_import_0d_scalar_followed_by_multidim_tensor_round_trips() {
        let mut module = Module::new(Some("scalar_roundtrip".to_string()));
        let scalar_ty = TensorType::new(Vec::new(), DType::F32);
        let weight_ty = TensorType::new(vec![Dim::Static(2), Dim::Static(3)], DType::F32);
        let scalar_vals = vec![3.25f32];
        let weight_vals = vec![1.0f32, -2.5, 3.0, 4.5, -5.0, 6.25];
        module.tensor_store.insert(TensorEntry::from_f32(
            "scale",
            scalar_ty,
            scalar_vals.clone(),
        ));
        module.tensor_store.insert(TensorEntry::from_f32(
            "weight",
            weight_ty,
            weight_vals.clone(),
        ));

        let bytes = export_gguf_bytes(&module).expect("export 0-D scalar + 2-D tensor");

        // Verify the binary header encodes the 0-D scalar as n_dims = 1 with shape [1u64].
        let mut cursor = Cursor::new(bytes.as_slice());
        let header = parse_gguf_header(
            &mut cursor,
            bytes.len() as u64,
            Some(MAX_GGUF_TOTAL_ELEMENTS),
        )
        .expect("parse exported GGUF header");
        assert_eq!(header.tensors.len(), 2);
        assert_eq!(header.tensors[0].name, "scale");
        assert_eq!(header.tensors[0].shape, vec![1]);
        assert_eq!(header.tensors[0].ggml_type, GgmlType::F32);
        assert_eq!(header.tensors[1].name, "weight");
        assert_eq!(header.tensors[1].shape, vec![2, 3]);
        assert_eq!(header.tensors[1].ggml_type, GgmlType::F32);

        // Verify full round-trip through import_gguf_bytes decodes both tensors with exact values.
        let imported = import_gguf_bytes(&bytes).expect("import exported GGUF bytes");
        let imported_scale = imported
            .tensor_store
            .get("scale")
            .expect("scale tensor present");
        assert_eq!(
            imported_scale.as_f32_slice().expect("scale f32 slice"),
            scalar_vals.as_slice()
        );
        let imported_weight = imported
            .tensor_store
            .get("weight")
            .expect("weight tensor present");
        assert_eq!(
            imported_weight.as_f32_slice().expect("weight f32 slice"),
            weight_vals.as_slice()
        );
    }

    #[test]
    fn export_gguf_file_with_target_writes_quantized_gguf_file() {
        let mut module = Module::new(Some("quant_file_export".to_string()));
        let ty = TensorType::new(vec![Dim::Static(1), Dim::Static(QK_K as i64)], DType::F32);
        let vals: Vec<f32> = (0..QK_K).map(|i| (i as f32 - 128.0) * 0.05).collect();
        module
            .tensor_store
            .insert(TensorEntry::from_f32("w", ty, vals));

        let tmp_path = std::env::temp_dir().join(format!(
            "castforge_export_gguf_with_target_{}.gguf",
            std::process::id()
        ));
        export_gguf_file_with_target(&module, &tmp_path, GgmlType::Q4_K)
            .expect("export Q4_K gguf file");
        let imported = import_gguf_file(&tmp_path).expect("import Q4_K gguf file");
        let _ = fs::remove_file(&tmp_path);

        let entry = imported.tensor_store.get("w").expect("w tensor present");
        assert!(matches!(
            entry.backing,
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q4_K,
                ..
            }
        ));
    }

    #[test]
    fn parse_export_target_accepts_case_insensitive_types_and_lists_valid_on_error() {
        let cases = [
            ("f32", GgmlType::F32),
            ("F32", GgmlType::F32),
            ("f16", GgmlType::F16),
            ("BF16", GgmlType::BF16),
            ("q4_0", GgmlType::Q4_0),
            ("Q8_0", GgmlType::Q8_0),
            ("q4_k", GgmlType::Q4_K),
            ("Q5_K", GgmlType::Q5_K),
            ("q6_k", GgmlType::Q6_K),
            (" Q8_K ", GgmlType::Q8_K),
        ];
        for (input, expected) in cases {
            assert_eq!(
                GgmlType::parse_export_target(input).expect("valid target"),
                expected
            );
        }

        let err = GgmlType::parse_export_target("q2_k").expect_err("q2_k unsupported");
        let msg = err.to_string();
        for valid in SUPPORTED_GGUF_EXPORT_TYPES {
            assert!(
                msg.contains(valid),
                "error message should list valid type `{valid}`, got: {msg}"
            );
        }
    }

    #[test]
    fn export_gguf_with_options_applies_safe_fallbacks_pure_and_output_tensor_policies() {
        let mut module = Module::new(Some("quant_options_test".to_string()));
        let aligned_vals: Vec<f32> = (0..(2 * QK_K)).map(|i| (i as f32 - 256.0) * 0.01).collect();
        let norm_vals: Vec<f32> = (0..QK_K).map(|i| 1.0 + i as f32 * 0.001).collect();
        let unaligned_vals: Vec<f32> = (0..200).map(|i| (i as f32 - 100.0) * 0.02).collect();

        // 2D aligned weight tensor -> quantized by default.
        module.tensor_store.insert(TensorEntry::from_f32(
            "blk.0.attn_q.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(QK_K as i64)], DType::F32),
            aligned_vals.clone(),
        ));
        // 1D norm tensor -> preserved in F32 by default.
        module.tensor_store.insert(TensorEntry::from_f32(
            "blk.0.attn_norm.weight",
            TensorType::new(vec![Dim::Static(QK_K as i64)], DType::F32),
            norm_vals,
        ));
        // 2D unaligned tensor (inner dim 100 % 256 != 0) -> falls back to F16 by default.
        module.tensor_store.insert(TensorEntry::from_f32(
            "blk.0.unaligned.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(100)], DType::F32),
            unaligned_vals,
        ));
        // Output/head tensor -> controlled by leave_output_tensor / output_tensor_type.
        module.tensor_store.insert(TensorEntry::from_f32(
            "output.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(QK_K as i64)], DType::F32),
            aligned_vals.clone(),
        ));
        // Pre-quantized Q8_0 tensor -> passed through verbatim.
        let q8_raw = encode_ggml_blocks(&aligned_vals, GgmlType::Q8_0).expect("encode q8_0");
        module.tensor_store.insert(TensorEntry {
            name: "prequant.weight".to_string(),
            ty: TensorType::new(vec![Dim::Static(2), Dim::Static(QK_K as i64)], DType::F32),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q8_0,
                storage: GgmlBlockStorage::InMemory(q8_raw),
            },
        });

        // 1. Default safe mode (pure = false) with Q4_K + leave_output_tensor = true.
        let default_opts = GgufExportOptions {
            target_type: Some(GgmlType::Q4_K),
            preset: None,
            pure: false,
            leave_output_tensor: true,
            output_tensor_type: None,
            ..GgufExportOptions::default()
        };
        let bytes = export_gguf_bytes_with_options(&module, &default_opts)
            .expect("export default quantized gguf");
        let imported = import_gguf_bytes(&bytes).expect("import default quantized gguf");

        let attn_q = imported.tensor_store.get("blk.0.attn_q.weight").expect("q");
        assert!(matches!(
            attn_q.backing,
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q4_K,
                ..
            }
        ));
        let norm = imported
            .tensor_store
            .get("blk.0.attn_norm.weight")
            .expect("norm");
        assert_eq!(norm.ty.dtype, DType::F32);
        assert!(!matches!(
            norm.backing,
            TensorBacking::QuantizedBlocks { .. }
        ));

        let unaligned = imported
            .tensor_store
            .get("blk.0.unaligned.weight")
            .expect("unaligned");
        assert_eq!(unaligned.ty.dtype, DType::F16);
        assert!(!matches!(
            unaligned.backing,
            TensorBacking::QuantizedBlocks { .. }
        ));

        let output_w = imported.tensor_store.get("output.weight").expect("output");
        assert_eq!(output_w.ty.dtype, DType::F32);
        assert!(!matches!(
            output_w.backing,
            TensorBacking::QuantizedBlocks { .. }
        ));

        let prequant = imported
            .tensor_store
            .get("prequant.weight")
            .expect("prequant");
        assert!(matches!(
            prequant.backing,
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q4_K,
                ..
            }
        ));

        // 2. output_tensor_type override (Q6_K) while body uses Q4_K.
        let override_opts = GgufExportOptions {
            target_type: Some(GgmlType::Q4_K),
            preset: None,
            pure: false,
            leave_output_tensor: false,
            output_tensor_type: Some(GgmlType::Q6_K),
            ..GgufExportOptions::default()
        };
        let bytes = export_gguf_bytes_with_options(&module, &override_opts)
            .expect("export with output_tensor_type");
        let imported = import_gguf_bytes(&bytes).expect("import override gguf");
        let output_w = imported.tensor_store.get("output.weight").expect("output");
        assert!(matches!(
            output_w.backing,
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q6_K,
                ..
            }
        ));

        // 3. Pure mode rejects unaligned tensors with an actionable error naming tensor, shape,
        //    and required block size.
        let pure_opts = GgufExportOptions {
            target_type: Some(GgmlType::Q4_K),
            preset: None,
            pure: true,
            leave_output_tensor: false,
            output_tensor_type: None,
            ..GgufExportOptions::default()
        };
        let pure_err = export_gguf_bytes_with_options(&module, &pure_opts)
            .expect_err("pure mode must reject unaligned tensor");
        let pure_msg = pure_err.to_string();
        assert!(
            pure_msg.contains("blk.0.unaligned.weight")
                && pure_msg.contains("[2, 100]")
                && pure_msg.contains("256"),
            "expected tensor, shape, and block size in error, got: {pure_msg}"
        );

        // Pure mode succeeds when all tensors are block-aligned (including 1D aligned tensors).
        let mut aligned_module = Module::new(Some("aligned_pure_test".to_string()));
        aligned_module.tensor_store.insert(TensorEntry::from_f32(
            "blk.0.attn_q.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(QK_K as i64)], DType::F32),
            aligned_vals.clone(),
        ));
        aligned_module.tensor_store.insert(TensorEntry::from_f32(
            "blk.0.attn_norm.weight",
            TensorType::new(vec![Dim::Static(QK_K as i64)], DType::F32),
            (0..QK_K).map(|i| 1.0 + i as f32 * 0.001).collect(),
        ));
        aligned_module.tensor_store.insert(TensorEntry::from_f32(
            "output.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(QK_K as i64)], DType::F32),
            aligned_vals,
        ));
        let bytes = export_gguf_bytes_with_options(&aligned_module, &pure_opts)
            .expect("export aligned pure gguf");
        let imported = import_gguf_bytes(&bytes).expect("import aligned pure gguf");
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_norm.weight",
            "output.weight",
        ] {
            let entry = imported.tensor_store.get(name).expect(name);
            assert!(
                matches!(
                    entry.backing,
                    TensorBacking::QuantizedBlocks {
                        ggml_type: GgmlType::Q4_K,
                        ..
                    }
                ),
                "expected `{name}` to be Q4_K in pure mode"
            );
        }

        // 4. Unsupported target type in GgufExportOptions fails cleanly.
        let bad_opts = GgufExportOptions {
            target_type: Some(GgmlType::Q2_K),
            ..GgufExportOptions::default()
        };
        let err = export_gguf_bytes_with_options(&module, &bad_opts)
            .expect_err("Q2_K should be rejected");
        assert!(err.to_string().contains("q4_k"));

        // 5. GgufExportTranslator forwards options identically.
        let mut translator = GgufExportTranslator {
            options: default_opts.clone(),
        };
        let translated =
            crate::Translator::translate(&mut translator, crate::Payload::from_ir(module.clone()))
                .expect("translator export")
                .into_bytes()
                .expect("bytes payload");
        let direct = export_gguf_bytes_with_options(&module, &default_opts).expect("direct export");
        assert_eq!(translated, direct);
    }

    #[test]
    fn export_gguf_requantizes_quantized_blocks_and_preserves_matching_verbatim() {
        let mut module = Module::new(Some("requant_blocks_test".to_string()));
        let vals: Vec<f32> = (0..(2 * QK_K))
            .map(|i| ((i as f32) - 256.0) * 0.01)
            .collect();
        let ty = TensorType::new(vec![Dim::Static(2), Dim::Static(QK_K as i64)], DType::F32);
        let q8_raw = encode_ggml_blocks(&vals, GgmlType::Q8_0).expect("encode q8_0");
        let q4k_raw = encode_ggml_blocks(&vals, GgmlType::Q4_K).expect("encode q4_k");

        module.tensor_store.insert(TensorEntry {
            name: "w_q8".to_string(),
            ty: ty.clone(),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q8_0,
                storage: GgmlBlockStorage::InMemory(q8_raw.clone()),
            },
        });
        module.tensor_store.insert(TensorEntry {
            name: "w_q4k".to_string(),
            ty,
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q4_K,
                storage: GgmlBlockStorage::InMemory(q4k_raw.clone()),
            },
        });

        // Default passthrough (no target) copies both payloads verbatim.
        let passthrough = export_gguf_bytes(&module).expect("passthrough export");
        let imported_pt = import_gguf_bytes(&passthrough).expect("import passthrough");
        match &imported_pt.tensor_store.get("w_q8").expect("w_q8").backing {
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q8_0,
                storage: GgmlBlockStorage::InMemory(raw),
            } => assert_eq!(raw, &q8_raw),
            other => panic!("expected verbatim Q8_0, got {other:?}"),
        }
        match &imported_pt
            .tensor_store
            .get("w_q4k")
            .expect("w_q4k")
            .backing
        {
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q4_K,
                storage: GgmlBlockStorage::InMemory(raw),
            } => assert_eq!(raw, &q4k_raw),
            other => panic!("expected verbatim Q4_K, got {other:?}"),
        }

        // Targeting Q4_K re-quantizes Q8_0 -> Q4_K and copies existing Q4_K verbatim.
        let opts_q4k = GgufExportOptions {
            target_type: Some(GgmlType::Q4_K),
            ..GgufExportOptions::default()
        };
        let requant_bytes =
            export_gguf_bytes_with_options(&module, &opts_q4k).expect("requant export");
        let imported_rq = import_gguf_bytes(&requant_bytes).expect("import requant");
        match &imported_rq.tensor_store.get("w_q8").expect("w_q8").backing {
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q4_K,
                ..
            } => {}
            other => panic!("expected re-quantized Q4_K for w_q8, got {other:?}"),
        }
        match &imported_rq
            .tensor_store
            .get("w_q4k")
            .expect("w_q4k")
            .backing
        {
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q4_K,
                storage: GgmlBlockStorage::InMemory(raw),
            } => assert_eq!(raw, &q4k_raw, "matching Q4_K must copy verbatim"),
            other => panic!("expected verbatim Q4_K for w_q4k, got {other:?}"),
        }

        // Targeting F16 decodes both quantized tensors to F16.
        let opts_f16 = GgufExportOptions {
            target_type: Some(GgmlType::F16),
            ..GgufExportOptions::default()
        };
        let f16_bytes = export_gguf_bytes_with_options(&module, &opts_f16).expect("f16 export");
        let imported_f16 = import_gguf_bytes(&f16_bytes).expect("import f16");
        for name in ["w_q8", "w_q4k"] {
            let entry = imported_f16.tensor_store.get(name).expect(name);
            assert_eq!(entry.ty.dtype, DType::F16);
            assert!(!matches!(
                entry.backing,
                TensorBacking::QuantizedBlocks { .. }
            ));
        }
    }

    #[test]
    fn export_gguf_quantized_i8_respects_resolved_target_and_zero_point() {
        let mut module = Module::new(Some("quant_i8_export_test".to_string()));
        let ty = TensorType::new(vec![Dim::Static(2), Dim::Static(QK_K as i64)], DType::F32);
        let data: Vec<i8> = (0..(2 * QK_K)).map(|i| ((i % 120) as i8) - 60).collect();

        module.tensor_store.insert(TensorEntry {
            name: "sym_i8".to_string(),
            ty: ty.clone(),
            backing: TensorBacking::QuantizedI8 {
                data: data.clone(),
                scale: 0.025,
                zero_point: 0,
            },
        });
        module.tensor_store.insert(TensorEntry {
            name: "asym_i8".to_string(),
            ty,
            backing: TensorBacking::QuantizedI8 {
                data,
                scale: 0.025,
                zero_point: 5,
            },
        });

        // 1. Default export: sym_i8 -> direct Q8_0, asym_i8 -> F32.
        let default_bytes = export_gguf_bytes(&module).expect("default i8 export");
        let imported_def = import_gguf_bytes(&default_bytes).expect("import default i8");
        let sym_def_raw = match &imported_def
            .tensor_store
            .get("sym_i8")
            .expect("sym_i8")
            .backing
        {
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q8_0,
                storage: GgmlBlockStorage::InMemory(raw),
            } => raw.clone(),
            other => panic!("expected Q8_0 for sym_i8 default, got {other:?}"),
        };
        assert_eq!(
            imported_def
                .tensor_store
                .get("asym_i8")
                .expect("asym_i8")
                .ty
                .dtype,
            DType::F32
        );

        // 2. Target Q8_0: sym_i8 keeps direct Q8_0 packing (identical raw bytes), asym_i8 -> Q8_0.
        let opts_q8 = GgufExportOptions {
            target_type: Some(GgmlType::Q8_0),
            ..GgufExportOptions::default()
        };
        let q8_bytes = export_gguf_bytes_with_options(&module, &opts_q8).expect("q8 i8 export");
        let imported_q8 = import_gguf_bytes(&q8_bytes).expect("import q8 i8");
        match &imported_q8
            .tensor_store
            .get("sym_i8")
            .expect("sym_i8")
            .backing
        {
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q8_0,
                storage: GgmlBlockStorage::InMemory(raw),
            } => assert_eq!(raw, &sym_def_raw, "sym_i8 should keep direct Q8_0 packing"),
            other => panic!("expected Q8_0 for sym_i8, got {other:?}"),
        }
        assert!(matches!(
            imported_q8
                .tensor_store
                .get("asym_i8")
                .expect("asym_i8")
                .backing,
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q8_0,
                ..
            }
        ));

        // 3. Target Q4_K: both sym_i8 and asym_i8 encode to Q4_K.
        let opts_q4k = GgufExportOptions {
            target_type: Some(GgmlType::Q4_K),
            ..GgufExportOptions::default()
        };
        let q4k_bytes = export_gguf_bytes_with_options(&module, &opts_q4k).expect("q4k i8 export");
        let imported_q4k = import_gguf_bytes(&q4k_bytes).expect("import q4k i8");
        for name in ["sym_i8", "asym_i8"] {
            assert!(
                matches!(
                    imported_q4k.tensor_store.get(name).expect(name).backing,
                    TensorBacking::QuantizedBlocks {
                        ggml_type: GgmlType::Q4_K,
                        ..
                    }
                ),
                "expected `{name}` to encode as Q4_K"
            );
        }
    }

    #[test]
    fn parse_export_preset_accepts_uniform_and_mixed_and_lists_all_on_error() {
        let cases = [
            ("f32", GgufExportPreset::Uniform(GgmlType::F32)),
            ("F16", GgufExportPreset::Uniform(GgmlType::F16)),
            ("bf16", GgufExportPreset::Uniform(GgmlType::BF16)),
            ("q4_0", GgufExportPreset::Uniform(GgmlType::Q4_0)),
            ("Q8_0", GgufExportPreset::Uniform(GgmlType::Q8_0)),
            ("q4_k", GgufExportPreset::Uniform(GgmlType::Q4_K)),
            ("Q4_K_S", GgufExportPreset::Q4_K_S),
            (" q4_k_m ", GgufExportPreset::Q4_K_M),
            ("Q5_K", GgufExportPreset::Uniform(GgmlType::Q5_K)),
            ("q5_k_s", GgufExportPreset::Q5_K_S),
            ("Q5_K_M", GgufExportPreset::Q5_K_M),
            ("q6_k", GgufExportPreset::Uniform(GgmlType::Q6_K)),
            ("Q8_K", GgufExportPreset::Uniform(GgmlType::Q8_K)),
        ];
        for (input, expected) in cases {
            assert_eq!(
                GgufExportPreset::parse(input).expect("valid preset"),
                expected
            );
        }

        // Single-tensor target parser must still reject mixed presets.
        for mixed in ["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S"] {
            assert!(
                GgmlType::parse_export_target(mixed).is_err(),
                "GgmlType::parse_export_target should reject mixed preset `{mixed}`"
            );
        }

        let err = GgufExportPreset::parse("q2_k").expect_err("q2_k unsupported");
        let msg = err.to_string();
        for valid in SUPPORTED_GGUF_EXPORT_PRESETS {
            assert!(
                msg.contains(valid),
                "preset error message should list `{valid}`, got: {msg}"
            );
        }
    }

    #[test]
    fn export_gguf_mixed_presets_promote_sensitive_layers_and_write_file_type() {
        let mut module = Module::new(Some("llama_mixed_test".to_string()));
        let w_vals: Vec<f32> = (0..(2 * QK_K)).map(|i| (i as f32 - 256.0) * 0.01).collect();
        let norm_vals: Vec<f32> = (0..QK_K).map(|i| 1.0 + i as f32 * 0.001).collect();
        let unaligned_vals: Vec<f32> = (0..200).map(|i| (i as f32 - 100.0) * 0.02).collect();
        let ty_2d = TensorType::new(vec![Dim::Static(2), Dim::Static(QK_K as i64)], DType::F32);
        let ty_1d = TensorType::new(vec![Dim::Static(QK_K as i64)], DType::F32);
        let ty_unaligned = TensorType::new(vec![Dim::Static(2), Dim::Static(100)], DType::F32);

        module.tensor_store.insert(TensorEntry::from_f32(
            "token_embd.weight",
            ty_2d.clone(),
            w_vals.clone(),
        ));
        module.tensor_store.insert(TensorEntry::from_f32(
            "output.weight",
            ty_2d.clone(),
            w_vals.clone(),
        ));
        module.tensor_store.insert(TensorEntry::from_f32(
            "blk.0.unaligned.weight",
            ty_unaligned,
            unaligned_vals,
        ));
        for layer in 0..8 {
            for suffix in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                module.tensor_store.insert(TensorEntry::from_f32(
                    format!("blk.{layer}.{suffix}"),
                    ty_2d.clone(),
                    w_vals.clone(),
                ));
            }
            module.tensor_store.insert(TensorEntry::from_f32(
                format!("blk.{layer}.attn_norm.weight"),
                ty_1d.clone(),
                norm_vals.clone(),
            ));
        }

        let assert_quant = |imported: &Module, name: &str, expected: GgmlType| {
            let entry = imported.tensor_store.get(name).expect(name);
            assert!(
                matches!(
                    entry.backing,
                    TensorBacking::QuantizedBlocks { ggml_type, .. } if ggml_type == expected
                ),
                "expected `{name}` to be {expected:?}, got {:?}",
                entry.backing
            );
        };

        // Q4_K_M and Q5_K_M: promote half of attn_v and ffn_down (layers 0, 3, 6, 7 for 8 layers)
        // plus output.weight to Q6_K; remaining 2D weights use Q4_K / Q5_K.
        for (preset, base_ty, expected_ftype) in [
            (GgufExportPreset::Q4_K_M, GgmlType::Q4_K, 15u32),
            (GgufExportPreset::Q5_K_M, GgmlType::Q5_K, 17u32),
        ] {
            let opts = GgufExportOptions {
                preset: Some(preset),
                ..GgufExportOptions::default()
            };
            let bytes = export_gguf_bytes_with_options(&module, &opts).expect("export mixed");
            let imported = import_gguf_bytes(&bytes).expect("import mixed");
            assert_eq!(
                imported.gguf_metadata.get("general.file_type"),
                Some(&GgufMetadataValue::UInt32(expected_ftype))
            );
            assert_quant(&imported, "output.weight", GgmlType::Q6_K);
            assert_quant(&imported, "token_embd.weight", base_ty);

            for layer in 0..8 {
                let promoted = matches!(layer, 0 | 3 | 6 | 7);
                let expected_sensitive = if promoted { GgmlType::Q6_K } else { base_ty };
                assert_quant(
                    &imported,
                    &format!("blk.{layer}.attn_v.weight"),
                    expected_sensitive,
                );
                assert_quant(
                    &imported,
                    &format!("blk.{layer}.ffn_down.weight"),
                    expected_sensitive,
                );
                for suffix in [
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_output.weight",
                    "ffn_gate.weight",
                    "ffn_up.weight",
                ] {
                    assert_quant(&imported, &format!("blk.{layer}.{suffix}"), base_ty);
                }
                let norm = imported
                    .tensor_store
                    .get(&format!("blk.{layer}.attn_norm.weight"))
                    .expect("norm");
                assert_eq!(norm.ty.dtype, DType::F32);
            }
            let unaligned = imported
                .tensor_store
                .get("blk.0.unaligned.weight")
                .expect("unaligned");
            assert_eq!(unaligned.ty.dtype, DType::F16);
        }

        // Q4_K_S and Q5_K_S: all regular 2D layers use Q4_K / Q5_K; output.weight uses Q6_K.
        for (preset, base_ty, expected_ftype) in [
            (GgufExportPreset::Q4_K_S, GgmlType::Q4_K, 14u32),
            (GgufExportPreset::Q5_K_S, GgmlType::Q5_K, 16u32),
        ] {
            let opts = GgufExportOptions {
                preset: Some(preset),
                ..GgufExportOptions::default()
            };
            let bytes = export_gguf_bytes_with_options(&module, &opts).expect("export _S");
            let imported = import_gguf_bytes(&bytes).expect("import _S");
            assert_eq!(
                imported.gguf_metadata.get("general.file_type"),
                Some(&GgufMetadataValue::UInt32(expected_ftype))
            );
            assert_quant(&imported, "output.weight", GgmlType::Q6_K);
            assert_quant(&imported, "token_embd.weight", base_ty);
            for layer in 0..8 {
                for suffix in ["attn_q.weight", "attn_v.weight", "ffn_down.weight"] {
                    assert_quant(&imported, &format!("blk.{layer}.{suffix}"), base_ty);
                }
            }
        }
    }

    #[test]
    fn export_gguf_mixed_presets_support_hf_names_overrides_tied_embd_and_reject_pure() {
        let mut module = Module::new(Some("hf_mixed_test".to_string()));
        let w_vals: Vec<f32> = (0..(2 * QK_K)).map(|i| (i as f32 - 256.0) * 0.01).collect();
        let ty_2d = TensorType::new(vec![Dim::Static(2), Dim::Static(QK_K as i64)], DType::F32);

        module.tensor_store.insert(TensorEntry::from_f32(
            "model.embed_tokens.weight",
            ty_2d.clone(),
            w_vals.clone(),
        ));
        module.tensor_store.insert(TensorEntry::from_f32(
            "lm_head.weight",
            ty_2d.clone(),
            w_vals.clone(),
        ));
        for layer in 0..4 {
            for suffix in [
                "self_attn.q_proj.weight",
                "self_attn.v_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.down_proj.weight",
            ] {
                module.tensor_store.insert(TensorEntry::from_f32(
                    format!("model.layers.{layer}.{suffix}"),
                    ty_2d.clone(),
                    w_vals.clone(),
                ));
            }
        }

        // 1. Q4_K_M + leave_output_tensor keeps lm_head.weight in F32 while promoting layers 2, 3.
        let leave_opts = GgufExportOptions {
            preset: Some(GgufExportPreset::Q4_K_M),
            leave_output_tensor: true,
            ..GgufExportOptions::default()
        };
        let bytes = export_gguf_bytes_with_options(&module, &leave_opts).expect("leave output");
        let imported = import_gguf_bytes(&bytes).expect("import leave output");
        let lm_head = imported
            .tensor_store
            .get("lm_head.weight")
            .expect("lm_head");
        assert_eq!(lm_head.ty.dtype, DType::F32);
        assert!(!matches!(
            lm_head.backing,
            TensorBacking::QuantizedBlocks { .. }
        ));
        for layer in 0..4 {
            let expected_sens = if layer >= 2 {
                GgmlType::Q6_K
            } else {
                GgmlType::Q4_K
            };
            for suffix in ["self_attn.v_proj.weight", "mlp.down_proj.weight"] {
                let name = format!("model.layers.{layer}.{suffix}");
                let entry = imported.tensor_store.get(&name).expect(&name);
                assert!(matches!(
                    entry.backing,
                    TensorBacking::QuantizedBlocks { ggml_type, .. } if ggml_type == expected_sens
                ));
            }
        }

        // 2. Q5_K_M + output_tensor_type = F16 overrides lm_head.weight and updates file_type.
        let override_opts = GgufExportOptions {
            preset: Some(GgufExportPreset::Q5_K_M),
            output_tensor_type: Some(GgmlType::F16),
            ..GgufExportOptions::default()
        };
        let bytes_q5 =
            export_gguf_bytes_with_options(&imported, &override_opts).expect("override output");
        let imported_q5 = import_gguf_bytes(&bytes_q5).expect("import override output");
        assert_eq!(
            imported_q5.gguf_metadata.get("general.file_type"),
            Some(&GgufMetadataValue::UInt32(17))
        );
        let lm_head_q5 = imported_q5
            .tensor_store
            .get("lm_head.weight")
            .expect("lm_head");
        assert_eq!(lm_head_q5.ty.dtype, DType::F16);

        // 3. Tied embeddings (no lm_head / output.weight) promotes embed_tokens to Q6_K.
        let mut tied = Module::new(Some("tied_embd_test".to_string()));
        tied.tensor_store.insert(TensorEntry::from_f32(
            "model.embed_tokens.weight",
            ty_2d.clone(),
            w_vals.clone(),
        ));
        tied.tensor_store.insert(TensorEntry::from_f32(
            "model.layers.0.self_attn.q_proj.weight",
            ty_2d,
            w_vals,
        ));
        let tied_bytes = export_gguf_bytes_with_options(
            &tied,
            &GgufExportOptions {
                preset: Some(GgufExportPreset::Q4_K_M),
                ..GgufExportOptions::default()
            },
        )
        .expect("export tied");
        let tied_imp = import_gguf_bytes(&tied_bytes).expect("import tied");
        assert!(matches!(
            tied_imp
                .tensor_store
                .get("model.embed_tokens.weight")
                .expect("embed")
                .backing,
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q6_K,
                ..
            }
        ));

        // 4. Combining pure = true with any mixed preset is rejected cleanly.
        for mixed in [
            GgufExportPreset::Q4_K_S,
            GgufExportPreset::Q4_K_M,
            GgufExportPreset::Q5_K_S,
            GgufExportPreset::Q5_K_M,
        ] {
            let err = export_gguf_bytes_with_options(
                &module,
                &GgufExportOptions {
                    preset: Some(mixed),
                    pure: true,
                    ..GgufExportOptions::default()
                },
            )
            .expect_err("pure + mixed preset must fail");
            assert!(
                err.to_string().contains("pure"),
                "expected pure-mode validation error for {mixed:?}, got: {err}"
            );
        }
    }

    #[test]
    fn gguf_preset_layout_handles_max_layer_index_without_overflow() {
        let mut store = TensorStore::new();
        let ty = TensorType::new(vec![Dim::Static(1), Dim::Static(QK_K as i64)], DType::F32);
        let name = format!("blk.{}.attn_v.weight", usize::MAX);
        store.insert(TensorEntry::from_f32(&name, ty, vec![0.25; QK_K]));

        let layout = GgufModelLayout::from_store(&store);
        assert_eq!(layout.num_layers, usize::MAX);
        assert!(use_more_bits(usize::MAX, layout.num_layers));
        assert_eq!(
            resolve_preset_tensor_type(&name, GgufExportPreset::Q4_K_M, layout),
            GgmlType::Q6_K
        );
    }

    #[test]
    fn export_gguf_writer_parity_exact_alloc_external_stream_and_errors() {
        let tmp_dir =
            std::env::temp_dir().join(format!("castforge_gguf_stream_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("create temp dir");

        // External float payload > 64 KiB and external quantized payload > 64 KiB.
        let ext_f32_elems = 20_000usize; // 80_000 bytes
        let mut ext_f32_raw = Vec::with_capacity(ext_f32_elems * 4);
        for i in 0..ext_f32_elems {
            ext_f32_raw.extend_from_slice(&((i as f32) * 0.5 - 10.0).to_le_bytes());
        }
        let ext_f32_path = tmp_dir.join("ext_f32.bin");
        fs::write(&ext_f32_path, &ext_f32_raw).expect("write ext_f32");

        let ext_q8_elems = 65_536usize; // 2048 blocks * 34 B = 69_632 B (> 64 KiB)
        let ext_q8_vals: Vec<f32> = (0..ext_q8_elems)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.05)
            .collect();
        let ext_q8_raw = encode_ggml_blocks(&ext_q8_vals, GgmlType::Q8_0).expect("encode Q8_0");
        let ext_q8_path = tmp_dir.join("ext_q8.bin");
        fs::write(&ext_q8_path, &ext_q8_raw).expect("write ext_q8");

        let mut module = Module::new(Some("streaming_gguf_test".to_string()));
        module.gguf_metadata.insert(
            "general.alignment".to_string(),
            GgufMetadataValue::UInt32(64),
        );
        module
            .gguf_metadata
            .insert("split.no".to_string(), GgufMetadataValue::UInt16(0));
        module
            .gguf_metadata
            .insert("split.count".to_string(), GgufMetadataValue::UInt16(2));

        module.tensor_store.insert(TensorEntry {
            name: "ext_float".to_string(),
            ty: TensorType::new(vec![Dim::Static(ext_f32_elems as i64)], DType::F32),
            backing: TensorBacking::ExternalFile {
                path: ext_f32_path.clone(),
                offset: 0,
                length: ext_f32_raw.len() as u64,
            },
        });
        module.tensor_store.insert(TensorEntry {
            name: "ext_q8".to_string(),
            ty: TensorType::new(vec![Dim::Static(ext_q8_elems as i64)], DType::F32),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q8_0,
                storage: GgmlBlockStorage::ExternalFile {
                    path: ext_q8_path,
                    offset: 0,
                    length: ext_q8_raw.len() as u64,
                },
            },
        });
        module.tensor_store.insert(TensorEntry::from_splat_f32(
            "splat_f16",
            TensorType::new(vec![Dim::Static(256)], DType::F16),
            1.25,
        ));
        module.tensor_store.insert(TensorEntry::from_f32(
            "dense_bf16",
            TensorType::new(vec![Dim::Static(8)], DType::BF16),
            vec![1.0, -2.0, 3.0, -4.0, 0.5, -0.5, 2.5, -1.5],
        ));
        module.tensor_store.insert(TensorEntry {
            name: "sym_i8".to_string(),
            ty: TensorType::new(vec![Dim::Static(64)], DType::F32),
            backing: TensorBacking::QuantizedI8 {
                data: (0..64).map(|i| (i as i8) - 32).collect(),
                scale: 0.1,
                zero_point: 0,
            },
        });

        let opts = GgufExportOptions::default();
        let bytes = export_gguf_bytes_with_options(&module, &opts).expect("export bytes");
        assert_eq!(
            bytes.len(),
            bytes.capacity(),
            "export_gguf_bytes must allocate exact single-pass capacity"
        );

        let mut streamed = Vec::new();
        export_gguf_writer(&module, &opts, &mut streamed).expect("export writer");
        assert_eq!(bytes, streamed);

        let out_path = tmp_dir.join("streamed.gguf");
        export_gguf_file_with_options(&module, &out_path, &opts).expect("export file");
        let file_bytes = fs::read(&out_path).expect("read gguf file");
        assert_eq!(bytes, file_bytes);

        let imported = import_gguf_bytes(&bytes).expect("import streamed gguf");
        assert_eq!(imported.tensor_store.len(), 5);
        assert!(!imported.gguf_metadata.contains_key("split.no"));
        assert!(!imported.gguf_metadata.contains_key("split.count"));
        assert_eq!(
            imported.gguf_metadata.get("general.name"),
            Some(&GgufMetadataValue::String(
                "streaming_gguf_test".to_string()
            ))
        );
        match &imported.tensor_store.get("ext_q8").expect("ext_q8").backing {
            TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q8_0,
                storage: GgmlBlockStorage::InMemory(raw),
            } => assert_eq!(raw, &ext_q8_raw),
            other => panic!("expected verbatim Q8_0 for ext_q8, got {other:?}"),
        }

        // Also test block-quantized splat streaming parity.
        let mut splat_mod = Module::new(Some("splat_q4_0".to_string()));
        splat_mod.tensor_store.insert(TensorEntry::from_splat_f32(
            "w",
            TensorType::new(vec![Dim::Static(2), Dim::Static(64)], DType::F32),
            0.75,
        ));
        let splat_q4_file = tmp_dir.join("splat_q4_0.gguf");
        export_gguf_file_with_target(&splat_mod, &splat_q4_file, GgmlType::Q4_0)
            .expect("export splat q4_0 file");
        let splat_q4_bytes =
            export_gguf_bytes_with_target(&splat_mod, GgmlType::Q4_0).expect("export splat bytes");
        assert_eq!(
            fs::read(&splat_q4_file).expect("read splat q4_0"),
            splat_q4_bytes
        );

        // Symbolic tensor must fail in pass 1 before writing any bytes.
        let mut sym_mod = Module::new(Some("sym".to_string()));
        sym_mod.tensor_store.insert(TensorEntry {
            name: "missing".to_string(),
            ty: TensorType::new(vec![Dim::Static(4)], DType::F32),
            backing: TensorBacking::Symbolic,
        });
        let mut sink = Vec::new();
        assert!(export_gguf_writer(&sym_mod, &opts, &mut sink).is_err());
        assert!(
            sink.is_empty(),
            "pass 1 failure must not write partial header bytes"
        );

        // Truncated external file must fail during streaming.
        let mut trunc_mod = Module::new(Some("trunc".to_string()));
        trunc_mod.tensor_store.insert(TensorEntry {
            name: "bad_ext".to_string(),
            ty: TensorType::new(vec![Dim::Static((ext_f32_elems + 4) as i64)], DType::F32),
            backing: TensorBacking::ExternalFile {
                path: ext_f32_path,
                offset: 0,
                length: (ext_f32_raw.len() + 16) as u64,
            },
        });
        assert!(export_gguf_bytes(&trunc_mod).is_err());

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn export_gguf_file_inplace_overwrite_and_error_cleanup() {
        let tmp_dir =
            std::env::temp_dir().join(format!("castforge_gguf_atomic_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let path = tmp_dir.join("model.gguf");

        let mut module = Module::new(Some("atomic_gguf".to_string()));
        let ty = TensorType::new(vec![Dim::Static(4), Dim::Static(4)], DType::F32);
        let vals: Vec<f32> = (0..16).map(|i| i as f32 * 0.25).collect();
        module
            .tensor_store
            .insert(TensorEntry::from_f32("w", ty.clone(), vals.clone()));
        export_gguf_file(&module, &path).expect("initial gguf export");

        // Lazy load from `path`, add a tensor, and overwrite `path` in place.
        let mut lazy = import_gguf_file(&path).expect("lazy import gguf");
        lazy.tensor_store
            .insert(TensorEntry::from_f32("b", ty.clone(), vec![2.0; 16]));
        export_gguf_file(&lazy, &path).expect("in-place overwrite gguf export");

        let reloaded = import_gguf_file(&path).expect("reimport overwritten gguf");
        assert_eq!(
            reloaded
                .tensor_store
                .get("w")
                .expect("w")
                .to_f32_vec()
                .expect("w vals"),
            vals
        );
        assert_eq!(
            reloaded
                .tensor_store
                .get("b")
                .expect("b")
                .to_f32_vec()
                .expect("b vals"),
            vec![2.0; 16]
        );

        // Pass 2 error must preserve original file and remove temp file.
        let orig_bytes = fs::read(&path).expect("read original");
        let mut bad = Module::new(Some("bad_gguf".to_string()));
        bad.tensor_store.insert(TensorEntry {
            name: "bad".to_string(),
            ty,
            backing: TensorBacking::ExternalFile {
                path: tmp_dir.join("missing.bin"),
                offset: 0,
                length: 64,
            },
        });
        assert!(export_gguf_file(&bad, &path).is_err());
        assert_eq!(fs::read(&path).expect("preserved bytes"), orig_bytes);
        let leftover: Vec<_> = fs::read_dir(&tmp_dir)
            .expect("read dir")
            .filter_map(Result::ok)
            .collect();
        assert_eq!(leftover.len(), 1);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn gguf_export_options_validate_rejects_contradictory_and_missing_target_combinations() {
        let invalid_cases = [
            (
                "leave_output_tensor + output_tensor_type",
                GgufExportOptions {
                    preset: Some(GgufExportPreset::Q4_K_M),
                    leave_output_tensor: true,
                    output_tensor_type: Some(GgmlType::F16),
                    ..GgufExportOptions::default()
                },
                "leave-output-tensor",
            ),
            (
                "pure + leave_output_tensor",
                GgufExportOptions {
                    target_type: Some(GgmlType::Q4_K),
                    pure: true,
                    leave_output_tensor: true,
                    ..GgufExportOptions::default()
                },
                "pure",
            ),
            (
                "pure + output_tensor_type",
                GgufExportOptions {
                    target_type: Some(GgmlType::Q4_K),
                    pure: true,
                    output_tensor_type: Some(GgmlType::F16),
                    ..GgufExportOptions::default()
                },
                "pure",
            ),
            (
                "pure without target/preset",
                GgufExportOptions {
                    pure: true,
                    ..GgufExportOptions::default()
                },
                "requires",
            ),
            (
                "leave_output_tensor without target/preset",
                GgufExportOptions {
                    leave_output_tensor: true,
                    ..GgufExportOptions::default()
                },
                "requires",
            ),
            (
                "pure + mixed preset",
                GgufExportOptions {
                    preset: Some(GgufExportPreset::Q5_K_M),
                    pure: true,
                    ..GgufExportOptions::default()
                },
                "mixed-precision",
            ),
            (
                "unsupported output_tensor_type",
                GgufExportOptions {
                    output_tensor_type: Some(GgmlType::Q2_K),
                    ..GgufExportOptions::default()
                },
                "Unsupported GGUF target type",
            ),
        ];

        let mut module = Module::new(Some("validate_test".to_string()));
        module.tensor_store.insert(TensorEntry::from_f32(
            "blk.0.attn_q.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(QK_K as i64)], DType::F32),
            vec![0.5; 2 * QK_K],
        ));

        for (label, opts, expected_substr) in invalid_cases {
            let err = opts
                .validate()
                .expect_err(&format!("validate() should reject {label}"));
            assert!(
                err.to_string().contains(expected_substr),
                "expected `{expected_substr}` for {label}, got: {err}"
            );
            let export_err = export_gguf_bytes_with_options(&module, &opts)
                .expect_err(&format!("export should reject {label}"));
            assert!(
                export_err.to_string().contains(expected_substr),
                "expected `{expected_substr}` on export for {label}, got: {export_err}"
            );
        }

        let valid_cases = [
            GgufExportOptions::default(),
            GgufExportOptions {
                preset: Some(GgufExportPreset::Q4_K_M),
                ..GgufExportOptions::default()
            },
            GgufExportOptions {
                preset: Some(GgufExportPreset::Q4_K_M),
                leave_output_tensor: true,
                ..GgufExportOptions::default()
            },
            GgufExportOptions {
                preset: Some(GgufExportPreset::Q4_K_M),
                output_tensor_type: Some(GgmlType::F16),
                ..GgufExportOptions::default()
            },
            GgufExportOptions {
                output_tensor_type: Some(GgmlType::F16),
                ..GgufExportOptions::default()
            },
            GgufExportOptions {
                target_type: Some(GgmlType::Q4_K),
                pure: true,
                ..GgufExportOptions::default()
            },
            GgufExportOptions {
                preset: Some(GgufExportPreset::Uniform(GgmlType::Q8_0)),
                pure: true,
                ..GgufExportOptions::default()
            },
        ];
        for opts in valid_cases {
            opts.validate().expect("valid GgufExportOptions");
        }
    }

    #[test]
    fn export_gguf_with_report_records_quantized_counts_fallbacks_and_output_disposition() {
        let mut module = Module::new(Some("report_test".to_string()));
        let aligned_vals: Vec<f32> = (0..(2 * QK_K)).map(|i| (i as f32) * 0.001).collect();
        module.tensor_store.insert(TensorEntry::from_f32(
            "blk.0.attn_q.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(QK_K as i64)], DType::F32),
            aligned_vals.clone(),
        ));
        module.tensor_store.insert(TensorEntry::from_f32(
            "blk.0.attn_norm.weight",
            TensorType::new(vec![Dim::Static(QK_K as i64)], DType::F32),
            vec![1.0; QK_K],
        ));
        let f16_bias_bytes: Vec<u8> = (0..QK_K)
            .flat_map(|_| f32_to_f16_bits(0.5).to_le_bytes())
            .collect();
        module.tensor_store.insert(TensorEntry {
            name: "blk.0.bias".to_string(),
            ty: TensorType::new(vec![Dim::Static(QK_K as i64)], DType::F16),
            backing: TensorBacking::InMemory(f16_bias_bytes),
        });
        module.tensor_store.insert(TensorEntry::from_f32(
            "blk.0.unaligned.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(100)], DType::F32),
            vec![0.25; 200],
        ));
        module.tensor_store.insert(TensorEntry::from_f32(
            "output.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(QK_K as i64)], DType::F32),
            aligned_vals,
        ));

        // 1. Non-pure Q4_K_M: 2 quantized, 3 fallbacks (1D F32, 1D F16, unaligned 2D -> F16).
        let opts = GgufExportOptions {
            preset: Some(GgufExportPreset::Q4_K_M),
            ..GgufExportOptions::default()
        };
        let (_bytes, report) =
            export_gguf_bytes_with_report(&module, &opts).expect("export Q4_K_M report");
        assert_eq!(report.total_tensors, 5);
        assert_eq!(report.quantized_tensors, 2);
        assert!(report.has_fallbacks_or_skipped());
        assert_eq!(
            report.fallbacks,
            vec![
                GgufFallbackTensor {
                    name: "blk.0.attn_norm.weight".to_string(),
                    requested_type: GgmlType::Q4_K,
                    actual_type: GgmlType::F32,
                    reason: GgufFallbackReason::LowRank,
                },
                GgufFallbackTensor {
                    name: "blk.0.bias".to_string(),
                    requested_type: GgmlType::Q4_K,
                    actual_type: GgmlType::F16,
                    reason: GgufFallbackReason::LowRank,
                },
                GgufFallbackTensor {
                    name: "blk.0.unaligned.weight".to_string(),
                    requested_type: GgmlType::Q4_K,
                    actual_type: GgmlType::F16,
                    reason: GgufFallbackReason::UnalignedInnerDim {
                        inner_dim: 100,
                        block_elements: QK_K,
                    },
                },
            ]
        );
        assert_eq!(
            report.output_tensors,
            vec![GgufOutputTensorDisposition::PresetOrTarget {
                name: "output.weight".to_string(),
                actual_type: GgmlType::Q6_K,
            }]
        );

        // 2. export_gguf_file_with_report produces the identical report on disk.
        let tmp_dir =
            std::env::temp_dir().join(format!("castforge_gguf_report_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let file_path = tmp_dir.join("reported.gguf");
        let file_report = export_gguf_file_with_report(&module, &file_path, &opts)
            .expect("export file with report");
        assert_eq!(file_report, report);
        let _ = fs::remove_dir_all(&tmp_dir);

        // 3. leave_output_tensor records LeftUnquantized disposition.
        let leave_opts = GgufExportOptions {
            preset: Some(GgufExportPreset::Q4_K_M),
            leave_output_tensor: true,
            ..GgufExportOptions::default()
        };
        let (_, leave_report) =
            export_gguf_bytes_with_report(&module, &leave_opts).expect("leave output report");
        assert_eq!(leave_report.quantized_tensors, 1);
        assert_eq!(
            leave_report.output_tensors,
            vec![GgufOutputTensorDisposition::LeftUnquantized {
                name: "output.weight".to_string(),
                actual_type: GgmlType::F32,
            }]
        );

        // 4. Explicit output_tensor_type records ExplicitOverride disposition.
        let override_opts = GgufExportOptions {
            output_tensor_type: Some(GgmlType::F16),
            ..GgufExportOptions::default()
        };
        let (_, override_report) =
            export_gguf_bytes_with_report(&module, &override_opts).expect("override report");
        assert!(!override_report.has_fallbacks_or_skipped());
        assert_eq!(
            override_report.output_tensors,
            vec![GgufOutputTensorDisposition::ExplicitOverride {
                name: "output.weight".to_string(),
                actual_type: GgmlType::F16,
            }]
        );
    }

    #[test]
    fn export_gguf_with_imatrix_weights_k_quants_and_reports_fallbacks() {
        let tmp_dir =
            std::env::temp_dir().join(format!("castforge_gguf_imatrix_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("create temp dir");

        let mut w_vals = vec![0.0f32; 512];
        let mut im_weights = vec![1.0f32; 256];
        for r in 0..2 {
            for (c, im_w) in im_weights.iter_mut().enumerate() {
                let idx = r * 256 + c;
                let phase = ((idx as f32) * 0.37).sin();
                if c % 16 == 0 {
                    w_vals[idx] = if (c / 16) % 2 == 0 { 12.5 } else { -11.75 };
                    *im_w = 0.01;
                } else if c % 16 < 4 {
                    w_vals[idx] = 0.85 * phase + 0.31;
                    *im_w = 500.0;
                } else {
                    w_vals[idx] = 1.4 * phase - 0.2;
                    *im_w = 1.0;
                }
            }
        }

        let mut module = Module::new(Some("imatrix_test".to_string()));
        for name in [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "output.weight",
        ] {
            module.tensor_store.insert(TensorEntry::from_f32(
                name.to_string(),
                TensorType::new(vec![Dim::Static(2), Dim::Static(256)], DType::F32),
                w_vals.clone(),
            ));
        }

        // Write a partial + mismatched JSON imatrix:
        // - blk.0.attn_q.weight: exact match (len 256)
        // - blk.0.attn_k.weight: dimension mismatch (len 100 does not divide 256)
        // - output.weight: missing
        let im_json = serde_json::json!({
            "entries": {
                "blk.0.attn_q.weight": {
                    "values": im_weights.iter().map(|&v| v * 4.0).collect::<Vec<f32>>(),
                    "ncall": 4
                },
                "blk.0.attn_k.weight": {
                    "values": vec![2.0f32; 100],
                    "ncall": 2
                }
            }
        });
        let im_path = tmp_dir.join("partial.imatrix.json");
        fs::write(
            &im_path,
            serde_json::to_vec(&im_json).expect("serialize imatrix json"),
        )
        .expect("write imatrix json");

        let unweighted_opts = GgufExportOptions {
            preset: Some(GgufExportPreset::Q4_K_M),
            ..GgufExportOptions::default()
        };
        let (unw_bytes, unw_report) =
            export_gguf_bytes_with_report(&module, &unweighted_opts).expect("unweighted export");
        assert_eq!(unw_report.imatrix_entries, 0);
        assert_eq!(unw_report.imatrix_matched_tensors, 0);
        assert_eq!(unw_report.imatrix_fallback_tensors, 0);

        let weighted_opts = GgufExportOptions {
            preset: Some(GgufExportPreset::Q4_K_M),
            imatrix: Some(im_path),
            ..GgufExportOptions::default()
        };
        let (w_bytes, w_report) =
            export_gguf_bytes_with_report(&module, &weighted_opts).expect("weighted export");
        assert_eq!(w_report.imatrix_entries, 2);
        assert_eq!(w_report.imatrix_matched_tensors, 1);
        assert_eq!(w_report.imatrix_fallback_tensors, 2);
        assert!(w_report.has_fallbacks_or_skipped());
        assert_eq!(
            w_report.imatrix_fallbacks,
            vec![
                GgufImatrixFallback {
                    name: "blk.0.attn_k.weight".to_string(),
                    reason: GgufImatrixFallbackReason::DimensionMismatch {
                        entry_len: 100,
                        inner_dim: 256,
                    },
                },
                GgufImatrixFallback {
                    name: "output.weight".to_string(),
                    reason: GgufImatrixFallbackReason::MissingEntry,
                },
            ]
        );

        let imp_unw = import_gguf_bytes(&unw_bytes).expect("import unweighted");
        let imp_w = import_gguf_bytes(&w_bytes).expect("import weighted");

        // Matched tensor blk.0.attn_q.weight must achieve strictly lower weighted MSE.
        let q_attr = Attribute::TensorRef {
            key: "blk.0.attn_q.weight".to_string(),
            ty: TensorType::new(vec![Dim::Static(2), Dim::Static(256)], DType::F32),
        };
        let q_unw = imp_unw
            .tensor_store
            .resolve_f32_attr(&q_attr, 512)
            .expect("resolve unw q");
        let q_w = imp_w
            .tensor_store
            .resolve_f32_attr(&q_attr, 512)
            .expect("resolve w q");
        let wmse = |dec: &[f32]| -> f64 {
            w_vals
                .iter()
                .zip(dec.iter())
                .enumerate()
                .map(|(i, (&orig, &d))| {
                    let diff = f64::from(orig) - f64::from(d);
                    f64::from(im_weights[i % 256]) * diff * diff
                })
                .sum()
        };
        assert!(
            wmse(&q_w) < wmse(&q_unw),
            "expected lower weighted MSE for matched tensor: {} vs {}",
            wmse(&q_w),
            wmse(&q_unw)
        );

        // Fallback tensors (missing and dimension-mismatched) must match unweighted bytes exactly.
        for fallback_name in ["blk.0.attn_k.weight", "output.weight"] {
            let t_unw = imp_unw.tensor_store.get(fallback_name).expect("unw");
            let t_w = imp_w.tensor_store.get(fallback_name).expect("w");
            assert_eq!(
                t_unw.backing, t_w.backing,
                "fallback tensor `{fallback_name}` must be bit-identical to unweighted export"
            );
        }

        // Invalid/truncated imatrix fails fast before creating output file on disk.
        let bad_im_path = tmp_dir.join("bad.dat");
        fs::write(&bad_im_path, [1u8, 0, 0, 0, 5, 0, 0, 0, b'a']).expect("write bad dat");
        let out_path = tmp_dir.join("should_not_exist.gguf");
        let bad_opts = GgufExportOptions {
            preset: Some(GgufExportPreset::Q4_K_M),
            imatrix: Some(bad_im_path),
            ..GgufExportOptions::default()
        };
        assert!(export_gguf_file_with_report(&module, &out_path, &bad_opts).is_err());
        assert!(
            !out_path.exists(),
            "output file must not be created when imatrix loading fails"
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn gguf_tensor_type_override_parse_and_validate_rules() {
        // Splits on the last '=' so regex patterns containing '=' remain valid.
        let parsed = GgufTensorTypeOverride::parse(r"blk\.0\.foo=bar=q6_k")
            .expect("parse regex containing '='");
        assert_eq!(parsed.pattern, r"blk\.0\.foo=bar");
        assert_eq!(parsed.target_type, GgmlType::Q6_K);

        // Case-insensitive target type parsing.
        let router =
            GgufTensorTypeOverride::parse(".*ffn_gate_inp.*=F32").expect("parse uppercase target");
        assert_eq!(router.pattern, ".*ffn_gate_inp.*");
        assert_eq!(router.target_type, GgmlType::F32);

        // Malformed rules, empty patterns, invalid regexes, and unsupported types fail cleanly.
        for (spec, expected_substr) in [
            ("no_equals_sign", "expected `<regex=type>`"),
            ("=f32", "cannot be empty"),
            ("   =f16", "cannot be empty"),
            ("[unclosed=f32", "Invalid regex"),
            (".*attn_q.*=q2_k", "Invalid target type"),
            (".*attn_q.*=not_a_type", "Invalid target type"),
        ] {
            let err = GgufTensorTypeOverride::parse(spec)
                .expect_err(&format!("expected parse failure for `{spec}`"));
            let msg = format!("{err:#}");
            assert!(
                msg.contains(expected_substr),
                "expected `{expected_substr}` for `{spec}`, got: {msg}"
            );
        }

        // GgufExportOptions::validate rejects pure conflicts, invalid rules, and unsupported types.
        let invalid_opts = [
            (
                "pure + token_embedding_type",
                GgufExportOptions {
                    target_type: Some(GgmlType::Q4_K),
                    pure: true,
                    token_embedding_type: Some(GgmlType::Q6_K),
                    ..GgufExportOptions::default()
                },
                "pure",
            ),
            (
                "pure + tensor_type_overrides",
                GgufExportOptions {
                    target_type: Some(GgmlType::Q4_K),
                    pure: true,
                    tensor_type_overrides: vec![GgufTensorTypeOverride {
                        pattern: ".*ffn_gate_inp.*".to_string(),
                        target_type: GgmlType::F32,
                    }],
                    ..GgufExportOptions::default()
                },
                "pure",
            ),
            (
                "unsupported token_embedding_type",
                GgufExportOptions {
                    token_embedding_type: Some(GgmlType::Q2_K),
                    ..GgufExportOptions::default()
                },
                "Unsupported GGUF target type",
            ),
            (
                "empty override pattern",
                GgufExportOptions {
                    tensor_type_overrides: vec![GgufTensorTypeOverride {
                        pattern: "   ".to_string(),
                        target_type: GgmlType::F32,
                    }],
                    ..GgufExportOptions::default()
                },
                "cannot be empty",
            ),
            (
                "invalid override regex",
                GgufExportOptions {
                    tensor_type_overrides: vec![GgufTensorTypeOverride {
                        pattern: "([unclosed".to_string(),
                        target_type: GgmlType::F16,
                    }],
                    ..GgufExportOptions::default()
                },
                "Invalid regex",
            ),
            (
                "unsupported override target type",
                GgufExportOptions {
                    tensor_type_overrides: vec![GgufTensorTypeOverride {
                        pattern: ".*attn_q.*".to_string(),
                        target_type: GgmlType::Q2_K,
                    }],
                    ..GgufExportOptions::default()
                },
                "Invalid target type",
            ),
        ];
        for (label, opts, expected_substr) in invalid_opts {
            let err = opts
                .validate()
                .expect_err(&format!("validate() should reject {label}"));
            let msg = format!("{err:#}");
            assert!(
                msg.contains(expected_substr),
                "expected `{expected_substr}` for {label}, got: {msg}"
            );
        }

        // Backward-compatible serde deserialization when new fields are omitted.
        let legacy_json = r#"{
            "target_type": "Q4_K",
            "preset": null,
            "pure": false,
            "leave_output_tensor": true,
            "output_tensor_type": null
        }"#;
        let decoded: GgufExportOptions =
            serde_json::from_str(legacy_json).expect("deserialize legacy GgufExportOptions");
        assert_eq!(decoded.target_type, Some(GgmlType::Q4_K));
        assert!(decoded.leave_output_tensor);
        assert_eq!(decoded.token_embedding_type, None);
        assert!(decoded.tensor_type_overrides.is_empty());
        decoded.validate().expect("legacy options validate");
    }

    #[test]
    fn gguf_tensor_type_and_token_embedding_override_precedence_and_fallbacks() {
        let mut module = Module::new(Some("override_precedence_test".to_string()));
        let vals_2d: Vec<f32> = (0..(2 * QK_K)).map(|i| (i as f32) * 0.001).collect();
        let shape_2d = TensorType::new(vec![Dim::Static(2), Dim::Static(QK_K as i64)], DType::F32);

        for name in [
            "token_embd.weight",
            "model.embed_tokens.weight",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "output.weight",
        ] {
            module.tensor_store.insert(TensorEntry::from_f32(
                name,
                shape_2d.clone(),
                vals_2d.clone(),
            ));
        }
        // 1D norm weight and unaligned 2D router weight to test fallback guards on explicit rules.
        module.tensor_store.insert(TensorEntry::from_f32(
            "blk.0.attn_norm.weight",
            TensorType::new(vec![Dim::Static(QK_K as i64)], DType::F32),
            vec![1.0; QK_K],
        ));
        module.tensor_store.insert(TensorEntry::from_f32(
            "blk.1.unaligned_proj.weight",
            TensorType::new(vec![Dim::Static(2), Dim::Static(100)], DType::F32),
            vec![0.25; 200],
        ));

        // 1. Default Q4_K_M without new overrides produces bit-identical output when constructed
        //    explicitly with empty overrides vs default.
        let baseline_opts = GgufExportOptions {
            preset: Some(GgufExportPreset::Q4_K_M),
            ..GgufExportOptions::default()
        };
        let baseline_bytes =
            export_gguf_bytes_with_options(&module, &baseline_opts).expect("baseline export");
        let explicit_empty_opts = GgufExportOptions {
            preset: Some(GgufExportPreset::Q4_K_M),
            token_embedding_type: None,
            tensor_type_overrides: Vec::new(),
            ..GgufExportOptions::default()
        };
        let empty_bytes = export_gguf_bytes_with_options(&module, &explicit_empty_opts)
            .expect("empty override export");
        assert_eq!(baseline_bytes, empty_bytes);

        // 2. Strict precedence:
        //    - First matching regex wins: `blk\.0\.attn_q` -> Q8_0 beats `blk\.0\.attn_.*` -> Q6_K.
        //    - Regex beats `leave_output_tensor` and `output_tensor_type` on `output.weight`.
        //    - Regex beats `token_embedding_type` on `model.embed_tokens.weight`.
        //    - `token_embedding_type` (Q6_K) applies to `token_embd.weight` (beats Q4_K_M preset).
        //    - Explicit block-quantized regex overrides on 1D / unaligned tensors trigger fallbacks
        //      and record them in GgufExportReport.
        let opts = GgufExportOptions {
            preset: Some(GgufExportPreset::Q4_K_M),
            leave_output_tensor: true,
            token_embedding_type: Some(GgmlType::Q6_K),
            tensor_type_overrides: vec![
                GgufTensorTypeOverride::parse(r"blk\.0\.ffn_gate_inp.*=f32").expect("router rule"),
                GgufTensorTypeOverride::parse(r"blk\.0\.attn_q=q8_0").expect("attn_q rule"),
                GgufTensorTypeOverride::parse(r"blk\.0\.attn_.*=q6_k").expect("attn_* rule"),
                GgufTensorTypeOverride::parse(r"^output\.weight$=f16").expect("output rule"),
                GgufTensorTypeOverride::parse(r"model\.embed_tokens\.weight=bf16")
                    .expect("hf embd rule"),
                GgufTensorTypeOverride::parse(r"unaligned_proj=q5_k").expect("unaligned rule"),
            ],
            ..GgufExportOptions::default()
        };
        let (bytes, report) =
            export_gguf_bytes_with_report(&module, &opts).expect("export with overrides");
        let imported = import_gguf_bytes(&bytes).expect("import overridden gguf");

        let assert_quant = |name: &str, expected: GgmlType| {
            let entry = imported.tensor_store.get(name).expect(name);
            assert!(
                matches!(
                    entry.backing,
                    TensorBacking::QuantizedBlocks { ggml_type, .. } if ggml_type == expected
                ),
                "expected `{name}` to be quantized as {expected:?}, got {:?}",
                entry.backing
            );
        };
        let assert_float = |name: &str, expected: DType| {
            let entry = imported.tensor_store.get(name).expect(name);
            assert_eq!(entry.ty.dtype, expected, "unexpected dtype for `{name}`");
            assert!(
                !matches!(entry.backing, TensorBacking::QuantizedBlocks { .. }),
                "expected `{name}` to be float, got quantized"
            );
        };

        assert_quant("token_embd.weight", GgmlType::Q6_K);
        assert_float("model.embed_tokens.weight", DType::BF16);
        assert_float("blk.0.ffn_gate_inp.weight", DType::F32);
        assert_quant("blk.0.attn_q.weight", GgmlType::Q8_0);
        assert_quant("blk.0.attn_k.weight", GgmlType::Q6_K);
        assert_float("output.weight", DType::F16);
        assert_float("blk.0.attn_norm.weight", DType::F32);
        assert_float("blk.1.unaligned_proj.weight", DType::F16);

        // Output tensor matched regex rule -> ExplicitOverride disposition (not LeftUnquantized).
        assert_eq!(
            report.output_tensors,
            vec![GgufOutputTensorDisposition::ExplicitOverride {
                name: "output.weight".to_string(),
                actual_type: GgmlType::F16,
            }]
        );
        // Both the 1D norm (matched `blk\.0\.attn_.*=q6_k`) and unaligned 2D tensor (matched
        // `unaligned_proj=q5_k`) fell back safely and were recorded in `report.fallbacks`.
        assert_eq!(
            report.fallbacks,
            vec![
                GgufFallbackTensor {
                    name: "blk.0.attn_norm.weight".to_string(),
                    requested_type: GgmlType::Q6_K,
                    actual_type: GgmlType::F32,
                    reason: GgufFallbackReason::LowRank,
                },
                GgufFallbackTensor {
                    name: "blk.1.unaligned_proj.weight".to_string(),
                    requested_type: GgmlType::Q5_K,
                    actual_type: GgmlType::F16,
                    reason: GgufFallbackReason::UnalignedInnerDim {
                        inner_dim: 100,
                        block_elements: QK_K,
                    },
                },
            ]
        );
    }

    #[test]
    fn gguf_tensor_type_override_rejects_oversized_regex_and_excessive_rules() {
        // Pattern expands well beyond MAX_GGUF_OVERRIDE_REGEX_SIZE_BYTES (64 KiB) while remaining
        // under regex's default 10 MiB limit, verifying the custom size cap is enforced.
        let oversized_pattern = "a{10000}";
        let parse_err = GgufTensorTypeOverride::parse(&format!("{oversized_pattern}=f16"))
            .expect_err("oversized regex pattern must fail parse");
        let parse_msg = format!("{parse_err:#}");
        assert!(
            parse_msg.contains("Invalid regex") && parse_msg.contains("size limit"),
            "unexpected parse error for oversized regex: {parse_msg}"
        );

        let validate_err = GgufExportOptions {
            tensor_type_overrides: vec![GgufTensorTypeOverride {
                pattern: oversized_pattern.to_string(),
                target_type: GgmlType::F16,
            }],
            ..GgufExportOptions::default()
        }
        .validate()
        .expect_err("oversized regex pattern must fail validate");
        let validate_msg = format!("{validate_err:#}");
        assert!(
            validate_msg.contains("Invalid regex") && validate_msg.contains("size limit"),
            "unexpected validate error for oversized regex: {validate_msg}"
        );

        // Rule count above MAX_GGUF_TENSOR_TYPE_OVERRIDES is rejected.
        let too_many_rules = (0..=MAX_GGUF_TENSOR_TYPE_OVERRIDES)
            .map(|i| GgufTensorTypeOverride {
                pattern: format!("blk\\.{i}\\.attn_q"),
                target_type: GgmlType::F16,
            })
            .collect();
        let count_err = GgufExportOptions {
            tensor_type_overrides: too_many_rules,
            ..GgufExportOptions::default()
        }
        .validate()
        .expect_err("exceeding MAX_GGUF_TENSOR_TYPE_OVERRIDES must fail validate");
        let count_msg = format!("{count_err:#}");
        assert!(
            count_msg.contains("Too many GGUF tensor type overrides"),
            "unexpected error for excessive rules: {count_msg}"
        );
    }

    #[test]
    fn test_gguf_export_reuses_shard_handles_across_many_external_tensors() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_gguf_cache_export_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).expect("create temp dir");

        const NUM_SHARDS: usize = 3;
        const TENSORS_PER_SHARD: usize = 50;
        const ELEMS_PER_TENSOR: usize = 32;
        const BYTES_PER_TENSOR: usize = ELEMS_PER_TENSOR * 4;

        let mut module = Module::new(Some("gguf_cache_test".to_string()));
        for shard_idx in 0..NUM_SHARDS {
            let path = dir.join(format!("gguf_shard_{shard_idx}.bin"));
            let mut shard_bytes = Vec::with_capacity(TENSORS_PER_SHARD * BYTES_PER_TENSOR);
            for t_idx in 0..TENSORS_PER_SHARD {
                let offset = shard_bytes.len() as u64;
                for elem in 0..ELEMS_PER_TENSOR {
                    let val = (shard_idx * 100 + t_idx * 10 + elem) as f32 * 0.5;
                    shard_bytes.extend_from_slice(&val.to_le_bytes());
                }
                module.tensor_store.insert(TensorEntry {
                    name: format!("blk.{shard_idx}.w_{t_idx:03}"),
                    ty: TensorType::new(vec![Dim::Static(ELEMS_PER_TENSOR as i64)], DType::F32),
                    backing: TensorBacking::ExternalFile {
                        path: path.clone(),
                        offset,
                        length: BYTES_PER_TENSOR as u64,
                    },
                });
            }
            fs::write(&path, &shard_bytes).expect("write shard");
        }

        let opts = GgufExportOptions::default();
        let view = ExportTensorView::from_module(&module);
        let plan = plan_gguf_export(&module, &view, &opts).expect("plan gguf export");

        let mut cached_bytes = Vec::with_capacity(plan.total_bytes);
        let mut ext_reader = ExternalSliceReader::new();
        write_gguf_plan_with_reader(&view, &plan, &mut cached_bytes, &mut ext_reader)
            .expect("cached gguf export");

        assert_eq!(
            ext_reader.open_count(),
            NUM_SHARDS,
            "150 external GGUF tensors across 3 shards must open only 3 file handles"
        );
        assert_eq!(ext_reader.cached_handles(), NUM_SHARDS);

        let reference = export_gguf_bytes(&module).expect("export gguf bytes");
        assert_eq!(cached_bytes, reference);

        let roundtrip = import_gguf_bytes(&cached_bytes).expect("import roundtrip gguf");
        assert_eq!(roundtrip.tensor_store.len(), NUM_SHARDS * TENSORS_PER_SHARD);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn imatrix_validation_requires_k_quant_and_rejects_before_loading_file() {
        let missing_path = PathBuf::from("/nonexistent/path/should_not_be_loaded.imatrix.gguf");

        // 1. Omitted target/preset and non-K-quant uniform targets fail fast during validate().
        for preset in [
            None,
            Some(GgufExportPreset::Uniform(GgmlType::F16)),
            Some(GgufExportPreset::Uniform(GgmlType::Q4_0)),
            Some(GgufExportPreset::Uniform(GgmlType::Q8_0)),
            Some(GgufExportPreset::Uniform(GgmlType::Q8_K)),
        ] {
            let opts = GgufExportOptions {
                preset,
                imatrix: Some(missing_path.clone()),
                ..GgufExportOptions::default()
            };
            let err = opts
                .validate()
                .expect_err("imatrix without K-quant target must fail validate");
            let msg = format!("{err:#}");
            assert!(
                msg.contains("--imatrix")
                    && msg.contains("Q4_K")
                    && msg.contains("Q5_K")
                    && msg.contains("Q6_K"),
                "unexpected validate error for preset {preset:?}: {msg}"
            );

            // plan_gguf_export / export_gguf_bytes_with_report must also fail before reading file.
            let module = Module::new(Some("empty_im".to_string()));
            let export_err = export_gguf_bytes_with_report(&module, &opts)
                .expect_err("export must reject incompatible imatrix before reading file");
            let export_msg = format!("{export_err:#}");
            assert!(
                export_msg.contains("Q4_K") && !export_msg.contains("should_not_be_loaded"),
                "expected static K-quant error before file I/O, got: {export_msg}"
            );
        }

        // 2. Empty imatrix path is rejected.
        let empty_err = GgufExportOptions {
            preset: Some(GgufExportPreset::Q4_K_M),
            imatrix: Some(PathBuf::new()),
            ..GgufExportOptions::default()
        }
        .validate()
        .expect_err("empty imatrix path must fail validate");
        assert!(empty_err.to_string().contains("--imatrix"));

        // 3. Valid K-quant presets and mixed recipes pass static validation.
        for preset in [
            GgufExportPreset::Uniform(GgmlType::Q4_K),
            GgufExportPreset::Uniform(GgmlType::Q5_K),
            GgufExportPreset::Uniform(GgmlType::Q6_K),
            GgufExportPreset::Q4_K_S,
            GgufExportPreset::Q4_K_M,
            GgufExportPreset::Q5_K_S,
            GgufExportPreset::Q5_K_M,
        ] {
            GgufExportOptions {
                preset: Some(preset),
                imatrix: Some(missing_path.clone()),
                ..GgufExportOptions::default()
            }
            .validate()
            .expect("K-quant preset with imatrix should pass static validate");
        }

        // 4. Non-K-quant base preset with K-quant override/output/embedding opt-in passes.
        GgufExportOptions {
            preset: Some(GgufExportPreset::Uniform(GgmlType::Q4_0)),
            tensor_type_overrides: vec![
                GgufTensorTypeOverride::parse(".*attn_v.*=q6_k").expect("parse override"),
            ],
            imatrix: Some(missing_path.clone()),
            ..GgufExportOptions::default()
        }
        .validate()
        .expect("tensor_type_overrides targeting Q6_K should satisfy imatrix validation");

        GgufExportOptions {
            preset: Some(GgufExportPreset::Uniform(GgmlType::Q4_0)),
            output_tensor_type: Some(GgmlType::Q6_K),
            imatrix: Some(missing_path.clone()),
            ..GgufExportOptions::default()
        }
        .validate()
        .expect("output_tensor_type targeting Q6_K should satisfy imatrix validation");

        GgufExportOptions {
            preset: Some(GgufExportPreset::Uniform(GgmlType::Q4_0)),
            token_embedding_type: Some(GgmlType::Q5_K),
            imatrix: Some(missing_path),
            ..GgufExportOptions::default()
        }
        .validate()
        .expect("token_embedding_type targeting Q5_K should satisfy imatrix validation");
    }

    #[test]
    fn gguf_export_tracks_unmatched_tensor_type_overrides_and_translator_report() {
        let mut module = Module::new(Some("unmatched_overrides".to_string()));
        module.tensor_store.insert(TensorEntry {
            name: "blk.0.attn_q.weight".to_string(),
            ty: TensorType::new(vec![Dim::Static(2), Dim::Static(256)], DType::F32),
            backing: TensorBacking::F32Data(vec![0.25f32; 512]),
        });
        module.tensor_store.insert(TensorEntry {
            name: "blk.0.ffn_gate.weight".to_string(),
            ty: TensorType::new(vec![Dim::Static(2), Dim::Static(256)], DType::F32),
            backing: TensorBacking::F32Data(vec![0.5f32; 512]),
        });

        let opts = GgufExportOptions {
            preset: Some(GgufExportPreset::Uniform(GgmlType::Q4_K)),
            tensor_type_overrides: vec![
                GgufTensorTypeOverride::parse(".*attn_q.*=q6_k").expect("matched rule"),
                GgufTensorTypeOverride::parse(".*ffn_gat_inp.*=f32").expect("typo rule"),
                GgufTensorTypeOverride::parse(".*nonexistent_layer.*=f16").expect("missing rule"),
            ],
            ..GgufExportOptions::default()
        };

        let (_, report) =
            export_gguf_bytes_with_report(&module, &opts).expect("export with overrides");
        assert_eq!(
            report.unmatched_tensor_type_overrides,
            vec![
                ".*ffn_gat_inp.*".to_string(),
                ".*nonexistent_layer.*".to_string(),
            ]
        );

        let mut translator = GgufExportTranslator { options: opts };
        let (payload, tr_report) = translator
            .translate_with_report(crate::Payload::from_ir(module))
            .expect("translator with report");
        assert_eq!(payload.kind(), "bytes");
        assert_eq!(tr_report, report);
    }
}
