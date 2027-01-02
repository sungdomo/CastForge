//! Streaming activation calibration observers and dataset loading for static PTQ & SmoothQuant.

use crate::codegen::eval::evaluate_function_with_trace;
use crate::ir::{
    BlockId, Dim, Module, OpId, RegionId, TensorType, ValueId, load_npy_f32_file,
    load_safetensors_f32_file,
};
use anyhow::{Context, Result, anyhow, bail};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Fixed histogram bin count used by streaming `Percentile` and `Entropy` observers.
pub const CALIBRATION_HISTOGRAM_BINS: usize = 2048;

/// Activation range estimation method used during PTQ calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CalibrationObserver {
    /// Tracks the running maximum absolute activation value (`max(|x|)`).
    #[default]
    MinMax,
    /// Estimates a clipped activation threshold at a configurable percentile (e.g. `99.9`).
    Percentile,
    /// Selects a symmetric clipping threshold minimizing KL divergence (TensorRT / ORT method).
    Entropy,
}

impl CalibrationObserver {
    /// Parses a case-insensitive observer name (`minmax`, `percentile`, `entropy`).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "minmax" | "min_max" | "min-max" => Some(Self::MinMax),
            "percentile" | "pct" => Some(Self::Percentile),
            "entropy" | "kl" | "kl_divergence" => Some(Self::Entropy),
            _ => None,
        }
    }

    /// Canonical lowercase string identifier recorded in IR attributes.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MinMax => "minmax",
            Self::Percentile => "percentile",
            Self::Entropy => "entropy",
        }
    }
}

impl std::fmt::Display for CalibrationObserver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Configuration for trace-based activation range calibration.
#[derive(Debug, Clone)]
pub struct CalibrationConfig<'a> {
    /// File or directory paths containing `.npy` or `.safetensors` calibration batches.
    pub paths: &'a [PathBuf],
    /// Observer algorithm used to aggregate activation distributions.
    pub observer: CalibrationObserver,
    /// Target percentile in `(0.0, 100.0]` used by [`CalibrationObserver::Percentile`].
    pub percentile: f64,
    /// Target quantization bit-width (used by [`CalibrationObserver::Entropy`]).
    pub bits: u8,
}

/// Result of running observed calibration across one or more real input batches.
#[derive(Debug, Clone)]
pub struct ObservedCalibration {
    /// Estimated symmetric clipping threshold (`max_abs`) per observed SSA [`ValueId`].
    pub ranges: HashMap<ValueId, f64>,
    /// Number of representative input batches successfully executed and observed.
    pub batch_count: usize,
    /// Blocks whose operations were executed and observed during calibration.
    pub observed_blocks: HashSet<BlockId>,
    /// Symbol name of the target function observed during calibration (e.g. `"main"`).
    pub observed_func_name: String,
    /// Names of other functions/subgraphs in the module omitted from trace calibration.
    pub omitted_subgraphs: Vec<String>,
}

/// A decoded `f32` tensor loaded from an input `.npy` or `.safetensors` file.
#[derive(Debug, Clone)]
pub struct LoadedTensorF32 {
    /// Static tensor shape reported by the file header, if available.
    pub shape: Option<Vec<usize>>,
    /// Row-major `f32` tensor elements.
    pub values: Vec<f32>,
}

/// Loads one or more `f32` tensors from a `.npy` or `.safetensors` file.
pub fn load_f32_tensor_file(path: &Path) -> Result<Vec<LoadedTensorF32>> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("npy") => {
            let (shape, values) = load_npy_f32_file(path)
                .with_context(|| format!("Failed to load .npy input {}", path.display()))?;
            Ok(vec![LoadedTensorF32 {
                shape: Some(shape),
                values,
            }])
        }
        Some("safetensors") => {
            let loaded = load_safetensors_f32_file(path)
                .with_context(|| format!("Failed to load .safetensors input {}", path.display()))?;
            if loaded.is_empty() {
                bail!(
                    "SafeTensors input file {} contains no tensors",
                    path.display()
                );
            }
            Ok(loaded
                .into_iter()
                .map(|(_, shape, values)| LoadedTensorF32 {
                    shape: Some(shape),
                    values,
                })
                .collect())
        }
        _ => bail!(
            "Unsupported input tensor file extension for {} (expected .npy or .safetensors)",
            path.display()
        ),
    }
}

/// Parses a pass-option `calibration_data` string (supporting `;`-separated paths).
pub fn parse_calibration_data_option(raw: &str) -> Vec<PathBuf> {
    raw.split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect()
}

/// Expands calibration data paths (files and directories) into a deterministic, sorted list of
/// `.npy` and `.safetensors` files.
///
/// Fails fast when any path is missing, unreadable, has an unsupported extension, or when a
/// directory contains no `.npy` / `.safetensors` files.
pub fn expand_calibration_paths(paths: &[PathBuf]) -> Result<Vec<PathBuf>> {
    if paths.is_empty() {
        bail!("No calibration data paths were provided");
    }
    let mut expanded = Vec::new();
    for path in paths {
        let meta = std::fs::metadata(path).with_context(|| {
            format!(
                "Calibration data path `{}` does not exist or is unreadable",
                path.display()
            )
        })?;
        if meta.is_dir() {
            let entries = std::fs::read_dir(path).with_context(|| {
                format!(
                    "Failed to read calibration data directory `{}`",
                    path.display()
                )
            })?;
            let mut dir_files = Vec::new();
            for entry in entries {
                let entry = entry.with_context(|| {
                    format!(
                        "Failed to read entry in calibration directory `{}`",
                        path.display()
                    )
                })?;
                let entry_path = entry.path();
                if entry_path.is_file() && is_supported_tensor_file(&entry_path) {
                    dir_files.push(entry_path);
                }
            }
            dir_files.sort();
            if dir_files.is_empty() {
                bail!(
                    "Calibration data directory `{}` contains no .npy or .safetensors batch files",
                    path.display()
                );
            }
            expanded.extend(dir_files);
        } else if meta.is_file() {
            if !is_supported_tensor_file(path) {
                bail!(
                    "Unsupported calibration data file `{}` (expected .npy or .safetensors)",
                    path.display()
                );
            }
            expanded.push(path.clone());
        } else {
            bail!(
                "Calibration data path `{}` is neither a regular file nor a directory",
                path.display()
            );
        }
    }
    if expanded.is_empty() {
        bail!("No calibration batch files were discovered");
    }
    Ok(expanded)
}

fn is_supported_tensor_file(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("npy") || ext.eq_ignore_ascii_case("safetensors")
        })
}

/// Validates a loaded calibration batch against the entry block arguments of `fn_op_id`.
fn validate_calibration_batch(
    module: &Module,
    fn_op_id: OpId,
    tensors: &[LoadedTensorF32],
    source_label: &str,
) -> Result<()> {
    let fn_op = &module.ops[fn_op_id];
    let reg_id = *fn_op
        .regions
        .first()
        .ok_or_else(|| anyhow!("Target function has no body region for calibration"))?;
    let blk_id = *module.regions[reg_id]
        .blocks
        .first()
        .ok_or_else(|| anyhow!("Target function region has no entry block for calibration"))?;
    let block = &module.blocks[blk_id];

    if tensors.len() != block.arguments.len() {
        bail!(
            "Calibration batch `{source_label}` input count mismatch: function expects {} \
             input(s), got {}",
            block.arguments.len(),
            tensors.len()
        );
    }

    for (idx, (&arg_id, tensor)) in block.arguments.iter().zip(tensors.iter()).enumerate() {
        if let Some(expected_ty) = module.values[arg_id].ty.as_tensor() {
            if expected_ty.num_elements().is_none() {
                bail!(
                    "Calibration does not support dynamic input shapes on argument #{idx} \
                     (`{}` has type `{expected_ty}`); specialize shapes before calibrating",
                    format_ssa_name(module, arg_id)
                );
            }
            let expected_len = expected_ty.num_elements().unwrap_or(0) as usize;
            if tensor.values.len() != expected_len {
                bail!(
                    "Calibration batch `{source_label}` input #{idx} element count mismatch: \
                     expected {expected_len}, got {}",
                    tensor.values.len()
                );
            }
            if let Some(actual_shape) = &tensor.shape {
                let expected_str = format_expected_shape(expected_ty);
                let actual_str = format_actual_shape(actual_shape);
                if actual_shape.len() != expected_ty.shape.len() {
                    bail!(
                        "Calibration batch `{source_label}` input #{idx} shape mismatch: \
                         expected {expected_str} (rank {}), got {actual_str} (rank {})",
                        expected_ty.shape.len(),
                        actual_shape.len()
                    );
                }
                for (exp_dim, &act_dim) in expected_ty.shape.iter().zip(actual_shape.iter()) {
                    if let Dim::Static(n) = exp_dim
                        && (*n < 0 || act_dim != *n as usize)
                    {
                        bail!(
                            "Calibration batch `{source_label}` input #{idx} shape mismatch: \
                             expected {expected_str}, got {actual_str}"
                        );
                    }
                }
            }
        } else if tensor.values.len() != 1 {
            bail!(
                "Calibration batch `{source_label}` input #{idx} length mismatch: expected 1 \
                 scalar element, got {}",
                tensor.values.len()
            );
        }
    }
    Ok(())
}

fn format_expected_shape(ty: &TensorType) -> String {
    if ty.shape.is_empty() {
        return "[]".to_string();
    }
    ty.shape
        .iter()
        .map(|d| match d {
            Dim::Static(n) => n.to_string(),
            Dim::Dynamic => "?".to_string(),
            Dim::Symbolic(sym) => sym.clone(),
        })
        .collect::<Vec<_>>()
        .join("x")
}

fn format_actual_shape(shape: &[usize]) -> String {
    if shape.is_empty() {
        return "[]".to_string();
    }
    shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("x")
}

fn format_ssa_name(module: &Module, vid: ValueId) -> String {
    module.values[vid]
        .ssa_name
        .as_deref()
        .map_or_else(|| format!("{vid:?}"), |name| format!("%{name}"))
}

/// Streaming per-tensor observer that aggregates activation magnitudes across batches with
/// bounded memory (`O(1)` per observed [`ValueId`]).
#[derive(Debug, Clone)]
pub enum StreamingObserver {
    /// Running maximum absolute value.
    MinMax { max_abs: f64, count: u64 },
    /// Fixed-bin streaming absolute-value histogram with dynamic-range rebinning.
    Histogram {
        bins: Vec<u64>,
        range_max: f64,
        max_abs: f64,
        total_count: u64,
    },
}

impl StreamingObserver {
    /// Creates a new empty streaming observer for the requested calibration method.
    pub fn new(kind: CalibrationObserver) -> Self {
        match kind {
            CalibrationObserver::MinMax => Self::MinMax {
                max_abs: 0.0,
                count: 0,
            },
            CalibrationObserver::Percentile | CalibrationObserver::Entropy => Self::Histogram {
                bins: vec![0u64; CALIBRATION_HISTOGRAM_BINS],
                range_max: 0.0,
                max_abs: 0.0,
                total_count: 0,
            },
        }
    }

    /// Streams a batch of activation values into the observer state without retaining the slice.
    pub fn observe(&mut self, values: &[f32]) {
        match self {
            Self::MinMax { max_abs, count } => {
                for &v in values {
                    if v.is_finite() {
                        *max_abs = (*max_abs).max(f64::from(v).abs());
                        *count += 1;
                    }
                }
            }
            Self::Histogram {
                bins,
                range_max,
                max_abs,
                total_count,
            } => {
                let mut batch_max = 0.0_f64;
                let mut finite_count = 0u64;
                for &v in values {
                    if v.is_finite() {
                        batch_max = batch_max.max(f64::from(v).abs());
                        finite_count += 1;
                    }
                }
                if finite_count == 0 {
                    return;
                }
                *max_abs = (*max_abs).max(batch_max);
                if batch_max > *range_max {
                    if *range_max > 0.0 && *total_count > 0 {
                        rebin_histogram(bins, *range_max, batch_max);
                    }
                    *range_max = batch_max;
                }
                let n_bins = bins.len();
                let inv_range = if *range_max > 0.0 {
                    (n_bins as f64) / *range_max
                } else {
                    0.0
                };
                for &v in values {
                    if v.is_finite() {
                        let a = f64::from(v).abs();
                        let idx = if inv_range > 0.0 {
                            ((a * inv_range).floor() as usize).min(n_bins - 1)
                        } else {
                            0
                        };
                        bins[idx] += 1;
                        *total_count += 1;
                    }
                }
            }
        }
    }

    /// Computes the final symmetric clipping threshold (`>= 1e-5`) from accumulated statistics.
    pub fn threshold(&self, kind: CalibrationObserver, percentile: f64, bits: u8) -> f64 {
        match (self, kind) {
            (Self::MinMax { max_abs, .. }, _) => (*max_abs).max(1e-5),
            (
                Self::Histogram {
                    bins,
                    range_max,
                    max_abs,
                    total_count,
                },
                CalibrationObserver::Percentile,
            ) => {
                histogram_percentile_threshold(bins, *range_max, *max_abs, *total_count, percentile)
            }
            (
                Self::Histogram {
                    bins,
                    range_max,
                    max_abs,
                    total_count,
                },
                CalibrationObserver::Entropy,
            ) => histogram_entropy_threshold(bins, *range_max, *max_abs, *total_count, bits),
            (Self::Histogram { max_abs, .. }, CalibrationObserver::MinMax) => (*max_abs).max(1e-5),
        }
    }
}

fn rebin_histogram(bins: &mut [u64], old_range_max: f64, new_range_max: f64) {
    let n = bins.len();
    let mut next = vec![0u64; n];
    let scale = old_range_max / new_range_max;
    for (i, &count) in bins.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let new_idx = (((i as f64 + 0.5) * scale).floor() as usize).min(n - 1);
        next[new_idx] += count;
    }
    bins.copy_from_slice(&next);
}

fn histogram_percentile_threshold(
    bins: &[u64],
    range_max: f64,
    max_abs: f64,
    total_count: u64,
    percentile: f64,
) -> f64 {
    if total_count == 0 || range_max <= 0.0 {
        return 1e-5;
    }
    let p = if percentile.is_nan() {
        99.9
    } else {
        percentile.clamp(1e-6, 100.0)
    };
    if p >= 100.0 {
        return max_abs.max(1e-5);
    }
    let target = ((p / 100.0) * (total_count as f64)).ceil().max(1.0) as u64;
    let bin_width = range_max / (bins.len() as f64);
    let mut cdf = 0u64;
    for (i, &count) in bins.iter().enumerate() {
        let prev = cdf;
        cdf += count;
        if cdf >= target {
            let frac = if count > 0 {
                ((target.saturating_sub(prev)) as f64 / (count as f64)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let thresh = (i as f64 + frac) * bin_width;
            return thresh.clamp(1e-5, max_abs.max(1e-5));
        }
    }
    max_abs.max(1e-5)
}

fn histogram_entropy_threshold(
    bins: &[u64],
    range_max: f64,
    max_abs: f64,
    total_count: u64,
    bits: u8,
) -> f64 {
    if total_count == 0 || range_max <= 0.0 {
        return 1e-5;
    }
    let n_bins = bins.len();
    let eff_bits = bits.clamp(2, 8);
    let num_quant_bins = 1usize << (eff_bits - 1);
    if n_bins <= num_quant_bins {
        return max_abs.max(1e-5);
    }

    // Prefix sums allow O(1) tail mass lookup during candidate threshold search.
    let mut suffix_sum = vec![0u64; n_bins + 1];
    for i in (0..n_bins).rev() {
        suffix_sum[i] = suffix_sum[i + 1] + bins[i];
    }

    let mut best_kl = f64::INFINITY;
    let mut best_i = n_bins;
    let mut p_buf = vec![0.0_f64; n_bins];
    let mut q_buf = vec![0.0_f64; n_bins];
    let mut quant_bins = vec![0.0_f64; num_quant_bins];

    // Step candidate bin indices deterministically (stride 4 for accurate, bounded search while
    // always testing num_quant_bins and n_bins).
    let mut candidates: Vec<usize> = (num_quant_bins..n_bins).step_by(4).collect();
    if candidates.last().copied() != Some(n_bins) {
        candidates.push(n_bins);
    }

    for &i in &candidates {
        let mut p_sum = 0.0_f64;
        for k in 0..i {
            let v = bins[k] as f64;
            p_buf[k] = v;
            p_sum += v;
        }
        let tail = suffix_sum[i] as f64;
        p_buf[i - 1] += tail;
        p_sum += tail;
        if p_sum <= 0.0 {
            continue;
        }
        for val in p_buf.iter_mut().take(i) {
            *val /= p_sum;
        }

        // Quantize unclamped `bins[0..i]` into `num_quant_bins` uniform buckets so tail mass
        // folded into `p_buf[i - 1]` is not copied verbatim into `Q`.
        quant_bins.fill(0.0);
        let merged_width = (i as f64) / (num_quant_bins as f64);
        for (q_idx, q_slot) in quant_bins.iter_mut().enumerate() {
            let start = (q_idx as f64) * merged_width;
            let end = ((q_idx + 1) as f64) * merged_width;
            let left = start.floor() as usize;
            let right = (end.ceil() as usize).min(i);
            let mut acc = 0.0_f64;
            for (k, &count) in bins.iter().enumerate().take(right).skip(left) {
                if count > 0 {
                    let lo = (k as f64).max(start);
                    let hi = ((k + 1) as f64).min(end);
                    if hi > lo {
                        acc += (count as f64) * (hi - lo);
                    }
                }
            }
            *q_slot = acc;
        }

        // Expand quantized buckets back to `i` bins over the non-zero support of unclamped
        // `bins[0..i]`.
        for val in q_buf.iter_mut().take(i) {
            *val = 0.0;
        }
        for (q_idx, &q_mass) in quant_bins.iter().enumerate() {
            if q_mass <= 0.0 {
                continue;
            }
            let start = (q_idx as f64) * merged_width;
            let end = ((q_idx + 1) as f64) * merged_width;
            let left = start.floor() as usize;
            let right = (end.ceil() as usize).min(i);
            let mut nonzero_weight = 0.0_f64;
            for (k, &count) in bins.iter().enumerate().take(right).skip(left) {
                if count > 0 {
                    let lo = (k as f64).max(start);
                    let hi = ((k + 1) as f64).min(end);
                    if hi > lo {
                        nonzero_weight += hi - lo;
                    }
                }
            }
            if nonzero_weight <= 0.0 {
                continue;
            }
            let density = q_mass / nonzero_weight;
            for (k, &count) in bins.iter().enumerate().take(right).skip(left) {
                if count > 0 {
                    let lo = (k as f64).max(start);
                    let hi = ((k + 1) as f64).min(end);
                    if hi > lo {
                        q_buf[k] += density * (hi - lo);
                    }
                }
            }
        }

        let q_sum: f64 = q_buf.iter().take(i).sum();
        if q_sum <= 0.0 {
            continue;
        }
        let mut kl = 0.0_f64;
        for k in 0..i {
            let pk = p_buf[k];
            if pk > 0.0 {
                let qk = q_buf[k] / q_sum;
                if qk <= 0.0 {
                    kl = f64::INFINITY;
                    break;
                }
                kl += pk * (pk / qk).ln();
            }
        }
        if kl < best_kl {
            best_kl = kl;
            best_i = i;
        }
    }

    let thresh = ((best_i as f64 - 0.5) / (n_bins as f64)) * range_max;
    thresh.clamp(1e-5, max_abs.max(1e-5))
}

/// Runs real calibration batches through [`evaluate_function_with_trace`] and aggregates observed
/// SSA activation ranges using the configured streaming [`CalibrationObserver`].
pub fn calibrate_value_ranges_observed(
    module: &Module,
    config: &CalibrationConfig<'_>,
) -> Result<ObservedCalibration> {
    let files = expand_calibration_paths(config.paths)?;
    let fn_op_id = resolve_calibration_target_func(module)?;
    let fn_op = &module.ops[fn_op_id];
    let reg_id = *fn_op
        .regions
        .first()
        .ok_or_else(|| anyhow!("Target function has no body region for calibration"))?;
    let blk_id = *module.regions[reg_id]
        .blocks
        .first()
        .ok_or_else(|| anyhow!("Target function region has no entry block for calibration"))?;
    let block = &module.blocks[blk_id];
    let expected_arity = block.arguments.len();

    // Precompute ordered (ValueId, ssa_name, op_name) table for entry-block op results so each
    // `IntermediateTensorSnapshot` maps cleanly back to its `ValueId`.
    let mut ordered_results: Vec<(ValueId, String, String)> = Vec::new();
    let mut ssa_lookup: HashMap<String, ValueId> = HashMap::new();
    for &op_id in &block.ops {
        let op = &module.ops[op_id];
        if op.is_op("func", "return") || op.is_op("stablehlo", "return") {
            continue;
        }
        let op_name = op.name.to_string();
        for &res_id in &op.results {
            let ssa = format_ssa_name(module, res_id);
            ssa_lookup.insert(ssa.clone(), res_id);
            ordered_results.push((res_id, ssa, op_name.clone()));
        }
    }

    let mut observers: HashMap<ValueId, StreamingObserver> = HashMap::new();
    let mut batch_count = 0usize;
    let mut pending_npy: Vec<LoadedTensorF32> = Vec::new();
    let mut pending_npy_labels: Vec<String> = Vec::new();

    for file_path in &files {
        let ext = file_path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase());
        let label = file_path.display().to_string();
        let loaded = load_f32_tensor_file(file_path)?;

        if ext.as_deref() == Some("npy") && expected_arity > 1 {
            pending_npy.extend(loaded);
            pending_npy_labels.push(label);
            if pending_npy.len() == expected_arity {
                let batch_label = pending_npy_labels.join(", ");
                run_single_calibration_batch(
                    module,
                    fn_op_id,
                    &block.arguments,
                    &ordered_results,
                    &ssa_lookup,
                    &pending_npy,
                    &batch_label,
                    config.observer,
                    &mut observers,
                )?;
                batch_count += 1;
                pending_npy.clear();
                pending_npy_labels.clear();
            }
        } else {
            if !pending_npy.is_empty() {
                bail!(
                    "Incomplete .npy calibration batch ({}): function expects {expected_arity} \
                     input(s), got {}",
                    pending_npy_labels.join(", "),
                    pending_npy.len()
                );
            }
            run_single_calibration_batch(
                module,
                fn_op_id,
                &block.arguments,
                &ordered_results,
                &ssa_lookup,
                &loaded,
                &label,
                config.observer,
                &mut observers,
            )?;
            batch_count += 1;
        }
    }

    if !pending_npy.is_empty() {
        bail!(
            "Incomplete .npy calibration batch ({}): function expects {expected_arity} \
             input(s), got {}",
            pending_npy_labels.join(", "),
            pending_npy.len()
        );
    }

    if batch_count == 0 {
        bail!("No calibration batches were executed");
    }

    let ranges = observers
        .into_iter()
        .map(|(vid, obs)| {
            (
                vid,
                obs.threshold(config.observer, config.percentile, config.bits),
            )
        })
        .collect();

    let mut observed_blocks = HashSet::new();
    observed_blocks.insert(blk_id);

    let mut observed_func_name = String::new();
    let mut omitted_subgraphs = Vec::new();
    for (idx, &fid) in module.functions().iter().enumerate() {
        let name = func_display_name(module, fid, idx);
        if fid == fn_op_id {
            observed_func_name = name;
        } else {
            omitted_subgraphs.push(name);
        }
    }

    Ok(ObservedCalibration {
        ranges,
        batch_count,
        observed_blocks,
        observed_func_name,
        omitted_subgraphs,
    })
}

#[expect(clippy::too_many_arguments)]
fn run_single_calibration_batch(
    module: &Module,
    fn_op_id: OpId,
    block_args: &[ValueId],
    ordered_results: &[(ValueId, String, String)],
    ssa_lookup: &HashMap<String, ValueId>,
    batch_tensors: &[LoadedTensorF32],
    source_label: &str,
    observer_kind: CalibrationObserver,
    observers: &mut HashMap<ValueId, StreamingObserver>,
) -> Result<()> {
    validate_calibration_batch(module, fn_op_id, batch_tensors, source_label)?;
    let inputs: Vec<Vec<f32>> = batch_tensors.iter().map(|t| t.values.clone()).collect();

    // Observe entry block arguments directly from the validated batch inputs.
    for (&arg_id, inp) in block_args.iter().zip(inputs.iter()) {
        observers
            .entry(arg_id)
            .or_insert_with(|| StreamingObserver::new(observer_kind))
            .observe(inp);
    }

    let trace = evaluate_function_with_trace(module, fn_op_id, &inputs).map_err(|err| {
        anyhow!(
            "Trace calibration failed on batch `{source_label}`: {err}. \
             Ensure all ops in the target function are supported by the reference interpreter \
             and have static shapes."
        )
    })?;

    let mut cursor = 0usize;
    for snap in &trace.intermediates {
        let matched_vid = if let Some(&(vid, ref ssa, ref op_name)) = ordered_results.get(cursor)
            && ssa == &snap.ssa_name
            && op_name == &snap.op_name
        {
            cursor += 1;
            Some(vid)
        } else {
            ssa_lookup.get(&snap.ssa_name).copied()
        };
        if let Some(vid) = matched_vid {
            observers
                .entry(vid)
                .or_insert_with(|| StreamingObserver::new(observer_kind))
                .observe(&snap.values);
        }
    }
    Ok(())
}

fn func_display_name(module: &Module, fn_op_id: OpId, index: usize) -> String {
    module.ops[fn_op_id]
        .attributes
        .get("sym_name")
        .and_then(|a| a.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| format!("func_{index}"))
}

pub(super) fn collect_block_func_names(module: &Module) -> HashMap<BlockId, String> {
    fn visit_region(
        module: &Module,
        region_id: RegionId,
        func_name: &str,
        out: &mut HashMap<BlockId, String>,
    ) {
        let Some(region) = module.regions.get(region_id) else {
            return;
        };
        for &blk_id in &region.blocks {
            out.insert(blk_id, func_name.to_string());
            if let Some(blk) = module.blocks.get(blk_id) {
                for &op_id in &blk.ops {
                    if let Some(op) = module.ops.get(op_id) {
                        for &child_reg in &op.regions {
                            visit_region(module, child_reg, func_name, out);
                        }
                    }
                }
            }
        }
    }

    let mut map = HashMap::new();
    for (idx, &fn_id) in module.functions().iter().enumerate() {
        let name = func_display_name(module, fn_id, idx);
        if let Some(fn_op) = module.ops.get(fn_id) {
            for &reg_id in &fn_op.regions {
                visit_region(module, reg_id, &name, &mut map);
            }
        }
    }
    map
}

pub(super) fn record_unobserved_func(
    unobserved_funcs: &mut Vec<String>,
    block_func_names: &HashMap<BlockId, String>,
    block_id: BlockId,
) {
    let name = block_func_names
        .get(&block_id)
        .cloned()
        .unwrap_or_else(|| "<anonymous>".to_string());
    if !unobserved_funcs.contains(&name) {
        unobserved_funcs.push(name);
    }
}

pub(super) fn format_func_names(names: &[String]) -> String {
    names
        .iter()
        .map(|name| {
            if name.starts_with('<') {
                name.clone()
            } else {
                format!("@{name}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn resolve_calibration_target_func(module: &Module) -> Result<OpId> {
    let fns = module.functions();
    if fns.is_empty() {
        bail!("Cannot run calibration: module contains no `func.func` operations");
    }
    for &fn_id in &fns {
        if module.ops[fn_id]
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str())
            == Some("main")
        {
            return Ok(fn_id);
        }
    }
    Ok(fns[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_gaussian_distribution(n: usize) -> Vec<f32> {
        // Deterministic Box-Muller standard normal N(0, 1) via fixed-seed LCG.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u01 = || -> f64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = (state >> 11) as f64 / ((1u64 << 53) as f64);
            bits.clamp(1e-12, 1.0 - 1e-12)
        };
        let mut vals = Vec::with_capacity(n);
        while vals.len() < n {
            let u1 = next_u01();
            let u2 = next_u01();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            vals.push((r * theta.cos()) as f32);
            if vals.len() < n {
                vals.push((r * theta.sin()) as f32);
            }
        }
        vals
    }

    fn synthetic_outlier_distribution() -> Vec<f32> {
        // 19_996 N(0, 1) samples plus 4 extreme outliers at +/- 20.0 (0.02% outlier rate).
        let mut vals = synthetic_gaussian_distribution(19_996);
        for i in 0..4 {
            vals.push(if i % 2 == 0 { 20.0 } else { -20.0 });
        }
        vals
    }

    #[test]
    fn test_observers_on_outlier_distribution_and_determinism() {
        let data = synthetic_outlier_distribution();

        let mut mm = StreamingObserver::new(CalibrationObserver::MinMax);
        mm.observe(&data);
        let mm_t = mm.threshold(CalibrationObserver::MinMax, 99.9, 8);
        assert!(
            (mm_t - 20.0).abs() < 1e-4,
            "expected minmax ~20.0, got {mm_t}"
        );

        let mut pct = StreamingObserver::new(CalibrationObserver::Percentile);
        pct.observe(&data);
        let pct_t = pct.threshold(CalibrationObserver::Percentile, 99.5, 8);
        assert!(
            (2.0..4.5).contains(&pct_t),
            "expected percentile(99.5) to clip outliers (~2.5-3.5), got {pct_t}"
        );

        let mut ent = StreamingObserver::new(CalibrationObserver::Entropy);
        ent.observe(&data);
        let ent_t = ent.threshold(CalibrationObserver::Entropy, 99.9, 8);
        assert!(
            ent_t < mm_t * 0.25 && ent_t > 1.5,
            "expected entropy observer to clip extreme outliers well below minmax ({mm_t}) while \
             preserving the Gaussian core, got {ent_t}"
        );

        // Determinism across repeated runs on the exact same dataset.
        let mut ent2 = StreamingObserver::new(CalibrationObserver::Entropy);
        ent2.observe(&data);
        assert_eq!(
            ent_t.to_bits(),
            ent2.threshold(CalibrationObserver::Entropy, 99.9, 8)
                .to_bits()
        );
    }

    #[test]
    fn test_entropy_observer_uniform_distribution() {
        let n = 20_000usize;
        let uniform: Vec<f32> = (0..n)
            .map(|i| -1.0 + 2.0 * (i as f32) / ((n - 1) as f32))
            .collect();

        let mut obs = StreamingObserver::new(CalibrationObserver::Entropy);
        obs.observe(&uniform);

        let t_int8 = obs.threshold(CalibrationObserver::Entropy, 99.9, 8);
        assert!(
            t_int8 > 0.95 && t_int8 <= 1.0,
            "uniform [-1, 1] INT8 entropy threshold should stay near 1.0, got {t_int8}"
        );

        let t_int4 = obs.threshold(CalibrationObserver::Entropy, 99.9, 4);
        assert!(
            t_int4 > 0.95 && t_int4 <= 1.0,
            "uniform [-1, 1] INT4 entropy threshold should stay near 1.0, got {t_int4}"
        );
    }

    #[test]
    fn test_entropy_observer_gaussian_distribution() {
        let gaussian = synthetic_gaussian_distribution(20_000);
        let max_abs = gaussian
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(f64::from(v).abs()));

        let mut obs = StreamingObserver::new(CalibrationObserver::Entropy);
        obs.observe(&gaussian);

        let t_int8 = obs.threshold(CalibrationObserver::Entropy, 99.9, 8);
        assert!(
            t_int8 > 2.0 && t_int8 < max_abs,
            "Gaussian N(0, 1) INT8 entropy threshold should be in (2.0, {max_abs:.3}), \
             got {t_int8}"
        );

        let t_int4 = obs.threshold(CalibrationObserver::Entropy, 99.9, 4);
        assert!(
            t_int4 > 1.5 && t_int4 < max_abs,
            "Gaussian N(0, 1) INT4 entropy threshold should be in (1.5, {max_abs:.3}), \
             got {t_int4}"
        );
    }

    #[test]
    fn test_streaming_histogram_rebinning_across_batches() {
        let mut obs = StreamingObserver::new(CalibrationObserver::Percentile);
        let batch1: Vec<f32> = (0..1000).map(|i| (i as f32) / 1000.0).collect();
        let mut batch2: Vec<f32> = (0..995).map(|i| (i as f32) / 1000.0).collect();
        batch2.extend([50.0_f32; 5]);

        obs.observe(&batch1);
        obs.observe(&batch2);
        let thresh = obs.threshold(CalibrationObserver::Percentile, 99.0, 8);
        assert!(
            thresh < 5.0 && thresh > 0.8,
            "expected rebinned streaming percentile(99.0) near 1.0, got {thresh}"
        );
    }

    #[test]
    fn test_observer_parse_roundtrip() {
        for (raw, expected) in [
            ("minmax", CalibrationObserver::MinMax),
            ("PERCENTILE", CalibrationObserver::Percentile),
            ("entropy", CalibrationObserver::Entropy),
            ("kl", CalibrationObserver::Entropy),
        ] {
            assert_eq!(CalibrationObserver::parse(raw), Some(expected));
        }
        assert_eq!(CalibrationObserver::parse("unknown"), None);
    }

    #[test]
    fn test_quantize_uses_calibration_and_pass_manager_consumption() {
        use crate::passes::{CalibrateQuantizePass, Pass, PassManager, PassRegistry, QuantizePass};

        for scheme in [
            "w8a8",
            "calibrate",
            "static",
            "smoothquant",
            "smooth",
            "W8A8",
        ] {
            let mut pass = QuantizePass {
                scheme: scheme.to_string(),
                ..Default::default()
            };
            assert!(
                pass.uses_calibration(),
                "expected scheme `{scheme}` to use calibration"
            );
            assert!(
                pass.set_calibration_data(&[PathBuf::from("batch.npy")]),
                "expected scheme `{scheme}` to consume calibration data"
            );
        }

        for scheme in [
            "int8",
            "weight",
            "per_tensor",
            "awq",
            "gptq",
            "fp8",
            "fp4",
            "qat",
            "f16",
            "bf16",
            "hadamard",
        ] {
            let mut pass = QuantizePass {
                scheme: scheme.to_string(),
                ..Default::default()
            };
            assert!(
                !pass.uses_calibration(),
                "expected scheme `{scheme}` not to use calibration"
            );
            assert!(
                !pass.set_calibration_data(&[PathBuf::from("batch.npy")]),
                "expected scheme `{scheme}` to reject calibration data"
            );
        }

        // Pass already holding pass-local calibration_data still reports consumed=true.
        let mut local_cal = CalibrateQuantizePass {
            calibration_data: vec![PathBuf::from("local.npy")],
            ..Default::default()
        };
        assert!(local_cal.set_calibration_data(&[PathBuf::from("cli.npy")]));
        assert_eq!(local_cal.calibration_data, vec![PathBuf::from("local.npy")]);

        let registry = PassRegistry::with_builtin_passes();
        let sample_paths = [PathBuf::from("batch.npy")];

        let mut pm_non_cal =
            PassManager::from_pipeline_str(&registry, "O2").expect("build O2 pipeline");
        assert_eq!(pm_non_cal.set_calibration_data(&sample_paths), 0);

        let mut pm_int8 = PassManager::from_pipeline_str(&registry, "quantize(scheme=int8)")
            .expect("build quantize(scheme=int8)");
        assert_eq!(pm_int8.set_calibration_data(&sample_paths), 0);

        let mut pm_cal =
            PassManager::from_pipeline_str(&registry, "calibrate-quantize,smooth-quantize")
                .expect("build calibrating pipeline");
        assert_eq!(pm_cal.set_calibration_data(&sample_paths), 2);
        assert_eq!(pm_cal.set_calibration_data(&[]), 0);

        // Pass-local calibration_data on non-calibrating quantize schemes is rejected.
        let err_fp8 = PassManager::from_pipeline_str(
            &registry,
            "quantize(scheme=fp8,calibration_data=batch.npy)",
        )
        .err()
        .expect("fp8 + calibration_data must fail");
        let msg = err_fp8.to_string();
        assert!(
            msg.contains("calibration_data") && msg.contains("w8a8") && msg.contains("smoothquant"),
            "unexpected error: {msg}"
        );
    }
}
