//! Unified Quantization & Outlier Suppression Passes (`quantize`, `rotate-hadamard`).
//!
//! Consolidates `quantize-weights`, `quantize-groupwise`, `quantize-fp8`, `calibrate-quantize`,
//! **SmoothQuant** (`scheme=smoothquant`), and `rotate-hadamard`.

use super::calibration::{
    CalibrationConfig, CalibrationObserver, calibrate_value_ranges_observed,
    collect_block_func_names, format_func_names, record_unobserved_func,
};
use super::filter::QuantizeFilter;
use super::formats::*;
use crate::ir::{
    Attribute, BlockId, BlockRewriter, ConstantWriteOptions, DType, Module, OpDesc, OpId, OpName,
    TensorType, Type, ValueId,
};
use crate::passes::{Pass, PassResult};
use anyhow::Result;
use indexmap::IndexMap;
use smallvec::SmallVec;
use std::collections::HashMap;
use std::path::PathBuf;

/// Unified Quantization, Precision Lowering & Outlier Rotation Pass (`quantize`).
///
/// Consolidates:
/// - `scheme=per_tensor` (`QuantizeWeightsPass`)
/// - `scheme=groupwise|awq|gptq` (`QuantizeGroupwisePass` with AWQ salient-channel protection)
/// - `scheme=fp8|mxfp8` (`QuantizeFp8Pass`)
/// - `scheme=fp4|mxfp4|nvfp4` (Blackwell NVFP4 / OCP MXFP4 E2M1 4-bit float microscaling)
/// - `scheme=f16|bf16|mixed_precision` (`LowerMixedPrecisionPass`)
/// - `scheme=w8a8|calibrate|static` (`CalibrateQuantizePass`)
/// - `scheme=smoothquant` (per-channel activation-to-weight migration)
/// - `scheme=hadamard|quarot|spinquant` or `hadamard=true` (`RotateHadamardPass`)
pub struct QuantizePass {
    pub scheme: String,
    pub bits: u8,
    pub min_elements: usize,
    pub group_size: usize,
    pub awq_salient: bool,
    pub salient_ratio: f32,
    pub format: String,
    pub mxfp8: bool,
    pub block_size: usize,
    pub samples: usize,
    pub alpha: f32,
    pub hadamard: bool,
    pub calibration_data: Vec<PathBuf>,
    pub observer: CalibrationObserver,
    pub percentile: f64,
    pub filter: QuantizeFilter,
    pub quiet: bool,
}

impl Default for QuantizePass {
    fn default() -> Self {
        Self {
            scheme: "per_tensor".to_string(),
            bits: 8,
            min_elements: 2,
            group_size: 32,
            awq_salient: true,
            salient_ratio: 0.01,
            format: "e4m3".to_string(),
            mxfp8: true,
            block_size: 32,
            samples: 4,
            alpha: 0.5,
            hadamard: false,
            calibration_data: Vec::new(),
            observer: CalibrationObserver::MinMax,
            percentile: 99.9,
            filter: QuantizeFilter::default(),
            quiet: false,
        }
    }
}

impl QuantizePass {
    /// Returns `true` if `scheme` routes to a calibration-aware quantization pass
    /// (`w8a8`, `calibrate`, `static`, `smoothquant`, or `smooth`).
    pub fn is_calibrating_scheme(scheme: &str) -> bool {
        matches!(
            scheme.to_ascii_lowercase().as_str(),
            "w8a8" | "calibrate" | "static" | "smoothquant" | "smooth"
        )
    }

    /// Returns `true` if this `QuantizePass` configuration consumes calibration data.
    pub fn uses_calibration(&self) -> bool {
        Self::is_calibrating_scheme(&self.scheme)
    }
}

impl Pass for QuantizePass {
    fn name(&self) -> &'static str {
        "quantize"
    }

    fn description(&self) -> &'static str {
        "Unified quantization & precision (weight|awq|fp8|nvfp4|f16|bf16|w8a8|smoothquant|hadamard)"
    }

    fn child_passes(&self) -> &'static [&'static str] {
        &[
            "rotate-hadamard",
            "quantize-weights",
            "quantize-groupwise",
            "quantize-fp8",
            "quantize-fp4",
            "calibrate-quantize",
            "smooth-quantize",
            "insert-qat-ste",
            "lower-mixed-precision",
        ]
    }

    fn set_calibration_data(&mut self, paths: &[PathBuf]) -> bool {
        if !self.uses_calibration() {
            return false;
        }
        if paths.is_empty() {
            return !self.calibration_data.is_empty();
        }
        if self.calibration_data.is_empty() {
            self.calibration_data = paths.to_vec();
        }
        true
    }

    fn set_quantize_filter(&mut self, filter: &QuantizeFilter) -> bool {
        if filter.is_empty() {
            return false;
        }
        self.filter.apply_cli_defaults(filter);
        true
    }

    fn set_quiet(&mut self, quiet: bool) {
        self.quiet = quiet;
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let s = self.scheme.to_ascii_lowercase();
        if matches!(s.as_str(), "f16" | "bf16" | "mixed_precision" | "amp") {
            let target_dtype = if s == "bf16" || self.format.eq_ignore_ascii_case("bf16") {
                DType::BF16
            } else {
                DType::F16
            };
            return Ok(LowerMixedPrecisionPass {
                target_dtype,
                filter: self.filter.clone(),
                quiet: self.quiet,
            }
            .run(module)?
            .with_name(self.name()));
        }
        if matches!(s.as_str(), "hadamard" | "quarot" | "spinquant") {
            return Ok(RotateHadamardPass {
                block_size: self.block_size.max(2),
                filter: self.filter.clone(),
                quiet: self.quiet,
            }
            .run(module)?
            .with_name(self.name()));
        }

        let mut steps = Vec::new();
        if self.hadamard {
            steps.push(
                RotateHadamardPass {
                    block_size: self.block_size.max(2),
                    filter: self.filter.clone(),
                    quiet: self.quiet,
                }
                .run(module)?,
            );
        }

        let main_step = match s.as_str() {
            "groupwise" | "awq" | "gptq" => QuantizeGroupwisePass {
                bits: self.bits,
                group_size: self.group_size,
                awq_salient: self.awq_salient || s == "awq",
                salient_ratio: self.salient_ratio,
                filter: self.filter.clone(),
                quiet: self.quiet,
            }
            .run(module)?,
            "fp8" | "mxfp8" | "e4m3" | "e5m2" => QuantizeFp8Pass {
                format: self.format.clone(),
                mxfp8: self.mxfp8,
                block_size: self.block_size,
                filter: self.filter.clone(),
                quiet: self.quiet,
            }
            .run(module)?,
            "fp4" | "mxfp4" | "nvfp4" | "e2m1" => QuantizeFp4Pass {
                scheme: s,
                block_size: self.block_size,
                filter: self.filter.clone(),
                quiet: self.quiet,
            }
            .run(module)?,
            "w8a8" | "calibrate" | "static" => CalibrateQuantizePass {
                bits: self.bits,
                num_samples: self.samples,
                calibration_data: self.calibration_data.clone(),
                observer: self.observer,
                percentile: self.percentile,
                filter: self.filter.clone(),
                quiet: self.quiet,
            }
            .run(module)?,
            "smoothquant" | "smooth" => SmoothQuantizePass {
                bits: self.bits,
                alpha: self.alpha,
                num_samples: self.samples,
                calibration_data: self.calibration_data.clone(),
                observer: self.observer,
                percentile: self.percentile,
                filter: self.filter.clone(),
                quiet: self.quiet,
            }
            .run(module)?,
            "qat" | "qat_ste" | "ste" => InsertQatStePass {
                bits: self.bits,
                filter: self.filter.clone(),
                quiet: self.quiet,
            }
            .run(module)?,
            _ => QuantizeWeightsPass {
                bits: self.bits,
                min_elements: self.min_elements,
                filter: self.filter.clone(),
                quiet: self.quiet,
            }
            .run(module)?,
        };
        steps.push(main_step);
        Ok(PassResult::aggregate(self.name(), &steps))
    }
}

/// SmoothQuant Activation-to-Weight Outlier Migration Pass (`smooth-quantize`).
pub struct SmoothQuantizePass {
    pub bits: u8,
    pub alpha: f32,
    pub num_samples: usize,
    pub calibration_data: Vec<PathBuf>,
    pub observer: CalibrationObserver,
    pub percentile: f64,
    pub filter: QuantizeFilter,
    pub quiet: bool,
}

impl Default for SmoothQuantizePass {
    fn default() -> Self {
        Self {
            bits: 8,
            alpha: 0.5,
            num_samples: 4,
            calibration_data: Vec::new(),
            observer: CalibrationObserver::MinMax,
            percentile: 99.9,
            filter: QuantizeFilter::default(),
            quiet: false,
        }
    }
}

impl Pass for SmoothQuantizePass {
    fn name(&self) -> &'static str {
        "smooth-quantize"
    }

    fn description(&self) -> &'static str {
        "Migrates activation outlier difficulty into weights via SmoothQuant alpha scaling"
    }

    fn set_calibration_data(&mut self, paths: &[PathBuf]) -> bool {
        if paths.is_empty() {
            return !self.calibration_data.is_empty();
        }
        if self.calibration_data.is_empty() {
            self.calibration_data = paths.to_vec();
        }
        true
    }

    fn set_quantize_filter(&mut self, filter: &QuantizeFilter) -> bool {
        if filter.is_empty() {
            return false;
        }
        self.filter.apply_cli_defaults(filter);
        true
    }

    fn set_quiet(&mut self, quiet: bool) {
        self.quiet = quiet;
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        Ok(run_smoothquant(
            module,
            self.bits,
            self.alpha,
            self.num_samples,
            &self.calibration_data,
            self.observer,
            self.percentile,
            &self.filter,
            self.quiet,
        )?
        .with_name(self.name()))
    }
}

#[expect(clippy::too_many_arguments)]
fn run_smoothquant(
    module: &mut Module,
    bits: u8,
    alpha: f32,
    num_samples: usize,
    calibration_data: &[PathBuf],
    observer: CalibrationObserver,
    percentile: f64,
    filter: &QuantizeFilter,
    quiet: bool,
) -> Result<PassResult> {
    let alpha = if alpha.is_nan() {
        0.5
    } else {
        alpha.clamp(0.05, 0.95)
    };
    let (bits, qmin, qmax) = symmetric_int_quant_bounds(bits);
    let synthetic_samples = num_samples.max(1);
    let (observed, fallback_ranges) = if !calibration_data.is_empty() {
        let obs = calibrate_value_ranges_observed(
            module,
            &CalibrationConfig {
                paths: calibration_data,
                observer,
                percentile,
                bits,
            },
        )?;
        let fallback = calibrate_value_ranges(module, synthetic_samples);
        (Some(obs), fallback)
    } else {
        if !quiet {
            eprintln!(
                "[castforge:warn] smooth-quantize: no --calibration-data supplied; \
                 falling back to synthetic heuristic activation ranges"
            );
        }
        (None, calibrate_value_ranges(module, synthetic_samples))
    };
    let block_func_names = if observed.is_some() {
        collect_block_func_names(module)
    } else {
        HashMap::new()
    };
    let mut unobserved_funcs: Vec<String> = Vec::new();
    let mut modified = 0usize;
    let mut tracker = filter.tracker();
    let blocks: Vec<BlockId> = module.blocks.keys().collect();

    for block_id in blocks {
        let ops = module.block_ops(block_id);
        let block_pos: HashMap<OpId, usize> =
            ops.iter().enumerate().map(|(pos, &id)| (id, pos)).collect();
        let mut insert_before: Vec<Vec<OpId>> = vec![Vec::new(); ops.len()];
        let mut block_inserted = 0usize;

        for &op_id in &ops {
            let Some(op) = module.ops.get(op_id) else {
                continue;
            };
            if !op.is_op("stablehlo", "constant")
                || op.results.is_empty()
                || op
                    .attributes
                    .get("castforge.quant_scheme")
                    .and_then(|a| a.as_str())
                    == Some("smoothquant")
            {
                continue;
            }
            let res_id = op.results[0];
            let Some(t_ty) = module.values[res_id].ty.as_tensor().cloned() else {
                continue;
            };
            let Some(num_elems) = t_ty.num_elements().map(|n| n as usize) else {
                continue;
            };
            if num_elems < 2 {
                continue;
            }
            if !tracker.allows_weight_constant(module, op_id, res_id) {
                continue;
            }
            let Some(val_attr) = op.attributes.get("value").cloned() else {
                continue;
            };
            let Some(mut raw_f32) = module.tensor_store.resolve_f32_attr(&val_attr, num_elems)
            else {
                continue;
            };

            let users = module.users_of(res_id);
            let mut dot_consumers: Vec<(usize, OpId, ValueId)> = Vec::new();
            for &other_id in &users {
                if let Some(&pos) = block_pos.get(&other_id)
                    && let Some(other_op) = module.ops.get(other_id)
                    && other_op.is_op("stablehlo", "dot_general")
                    && filter.matches_compute_op_type(other_op)
                    && other_op.operands.len() == 2
                    && other_op.operands[1] == res_id
                {
                    dot_consumers.push((pos, other_id, other_op.operands[0]));
                }
            }
            dot_consumers.sort_unstable_by_key(|&(pos, _, _)| pos);
            let (eff_act_max, op_samples, op_observer) = if let Some(obs) = &observed {
                let in_observed_block = obs.observed_blocks.contains(&block_id);
                let is_observed = if !dot_consumers.is_empty() {
                    in_observed_block
                        && dot_consumers
                            .iter()
                            .all(|&(_, _, act_id)| obs.ranges.contains_key(&act_id))
                } else {
                    in_observed_block && obs.ranges.contains_key(&res_id)
                };
                if is_observed {
                    let act_max = dot_consumers
                        .iter()
                        .filter_map(|&(_, _, act_id)| obs.ranges.get(&act_id).copied())
                        .fold(0.0_f64, f64::max) as f32;
                    let eff = if act_max > 0.0 {
                        act_max
                    } else {
                        obs.ranges.get(&res_id).copied().unwrap_or(1.0) as f32
                    };
                    (eff, obs.batch_count as i64, observer.as_str())
                } else {
                    record_unobserved_func(&mut unobserved_funcs, &block_func_names, block_id);
                    let act_max = dot_consumers
                        .iter()
                        .filter_map(|&(_, _, act_id)| {
                            in_observed_block
                                .then(|| obs.ranges.get(&act_id).copied())
                                .flatten()
                                .or_else(|| fallback_ranges.get(&act_id).copied())
                        })
                        .fold(0.0_f64, f64::max) as f32;
                    let eff = if act_max > 0.0 {
                        act_max
                    } else {
                        fallback_ranges.get(&res_id).copied().unwrap_or(1.0) as f32
                    };
                    (eff, 0_i64, "unobserved_fallback")
                }
            } else {
                let act_max = dot_consumers
                    .iter()
                    .filter_map(|&(_, _, act_id)| fallback_ranges.get(&act_id).copied())
                    .fold(0.0_f64, f64::max) as f32;
                let eff = if act_max > 0.0 {
                    act_max
                } else {
                    fallback_ranges.get(&res_id).copied().unwrap_or(1.0) as f32
                };
                (eff, synthetic_samples as i64, "synthetic")
            };
            let w_max = raw_f32
                .iter()
                .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
                .max(1e-5);
            let smooth_scale =
                (eff_act_max.max(1e-4).powf(alpha) / w_max.powf(1.0 - alpha)).max(1e-4);
            let eff_qscale = (w_max * smooth_scale / qmax).max(1e-6);

            // Migrate factor `smooth_scale` into weight and inverse `1 / smooth_scale` onto
            // activation input so `X_smooth @ W_smooth == X @ W` prior to quantize-dequantize.
            let can_scale_act = !dot_consumers.is_empty();
            for v in &mut raw_f32 {
                let migrated = *v * smooth_scale;
                let q = (migrated / eff_qscale).round().clamp(qmin, qmax);
                *v = if can_scale_act {
                    q * eff_qscale
                } else {
                    (q * eff_qscale) / smooth_scale
                };
            }

            let op_loc = op.location.clone();
            if can_scale_act {
                let inv_s = 1.0_f32 / smooth_scale;
                for (dot_pos, dot_id, act_id) in dot_consumers {
                    let act_ty = module.values[act_id].ty.clone();
                    let Some(act_tt) = act_ty.as_tensor().cloned() else {
                        continue;
                    };
                    let mut c_attrs = IndexMap::new();
                    c_attrs.insert(
                        "value".to_string(),
                        Attribute::DenseElements {
                            ty: act_tt,
                            raw_literal: std::sync::Arc::from(format!("{inv_s:.8}")),
                        },
                    );
                    c_attrs.insert(
                        "castforge.quant_scheme".to_string(),
                        Attribute::String("smoothquant".to_string()),
                    );
                    let c_op = module.add_operation(
                        block_id,
                        OpDesc {
                            result_types: vec![(None, act_ty.clone())],
                            attributes: c_attrs,
                            location: op_loc.clone(),
                            ..OpDesc::new(OpName::new("stablehlo", "constant"))
                        },
                    );
                    let c_val = module.ops[c_op].results[0];
                    let mul_op = module.add_operation(
                        block_id,
                        OpDesc {
                            operands: smallvec::smallvec![act_id, c_val],
                            result_types: vec![(None, act_ty)],
                            location: op_loc.clone(),
                            ..OpDesc::new(OpName::new("stablehlo", "multiply"))
                        },
                    );
                    let scaled_act = module.ops[mul_op].results[0];
                    insert_before[dot_pos].push(c_op);
                    insert_before[dot_pos].push(mul_op);
                    block_inserted += 2;
                    module.set_operand(dot_id, 0, scaled_act);
                }
            }

            let ssa = module.values[res_id].ssa_name.clone();
            let new_val =
                module
                    .tensor_store
                    .update_f32_constant(ssa.as_deref(), &val_attr, t_ty, raw_f32);

            let op_mut = &mut module.ops[op_id];
            op_mut.attributes.insert("value".to_string(), new_val);
            op_mut.attributes.insert(
                "castforge.quant_scheme".to_string(),
                Attribute::String("smoothquant".to_string()),
            );
            op_mut.attributes.insert(
                "castforge.smoothquant_alpha".to_string(),
                Attribute::Float(f64::from(alpha)),
            );
            op_mut.attributes.insert(
                "castforge.quant_bits".to_string(),
                Attribute::Int(i64::from(bits)),
            );
            op_mut.attributes.insert(
                "castforge.calibration_observer".to_string(),
                Attribute::String(op_observer.to_string()),
            );
            op_mut.attributes.insert(
                "castforge.calibration_samples".to_string(),
                Attribute::Int(op_samples),
            );

            for user_id in users {
                if let Some(user_op) = module.ops.get_mut(user_id) {
                    user_op.attributes.insert(
                        "castforge.quant_scheme".to_string(),
                        Attribute::String("smoothquant".to_string()),
                    );
                    user_op.attributes.insert(
                        "castforge.smoothquant_alpha".to_string(),
                        Attribute::Float(f64::from(alpha)),
                    );
                    user_op.attributes.insert(
                        "castforge.quant_bits".to_string(),
                        Attribute::Int(i64::from(bits)),
                    );
                    user_op.attributes.insert(
                        "castforge.calibration_observer".to_string(),
                        Attribute::String(op_observer.to_string()),
                    );
                    user_op.attributes.insert(
                        "castforge.calibration_samples".to_string(),
                        Attribute::Int(op_samples),
                    );
                }
            }
            modified += 1;
        }

        if block_inserted > 0 {
            let mut new_ops = Vec::with_capacity(ops.len() + block_inserted);
            for (idx, &orig_op_id) in ops.iter().enumerate() {
                if !insert_before[idx].is_empty() {
                    new_ops.extend_from_slice(&insert_before[idx]);
                }
                new_ops.push(orig_op_id);
            }
            module.set_block_ops(block_id, new_ops);
        }
    }

    tracker.warn_unmatched("smooth-quantize", quiet);
    if let Some(obs) = &observed
        && !quiet
        && !unobserved_funcs.is_empty()
    {
        let omitted = format_func_names(&unobserved_funcs);
        eprintln!(
            "[castforge:warn] smooth-quantize: calibration observed only `@{}`; \
             using heuristic fallback (`unobserved_fallback`) for unobserved function(s): \
             {omitted}",
            obs.observed_func_name
        );
    }

    Ok(PassResult {
        pass_name: "quantize".to_string(),
        changed: modified > 0,
        ops_removed: 0,
        ops_modified: modified,
        ops_created: 0,
    })
}

/// Weight Quantization Pass (`quantize-weights`).
pub struct QuantizeWeightsPass {
    pub bits: u8,
    pub min_elements: usize,
    pub filter: QuantizeFilter,
    pub quiet: bool,
}

impl Default for QuantizeWeightsPass {
    fn default() -> Self {
        Self {
            bits: 8,
            min_elements: 2,
            filter: QuantizeFilter::default(),
            quiet: false,
        }
    }
}

impl Pass for QuantizeWeightsPass {
    fn name(&self) -> &'static str {
        "quantize-weights"
    }

    fn description(&self) -> &'static str {
        "Post-training symmetric weight quantization (bits=8|4) with uniform_dequantize"
    }

    fn set_quantize_filter(&mut self, filter: &QuantizeFilter) -> bool {
        if filter.is_empty() {
            return false;
        }
        self.filter.apply_cli_defaults(filter);
        true
    }

    fn set_quiet(&mut self, quiet: bool) {
        self.quiet = quiet;
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let mut modified = 0usize;
        let mut created = 0usize;
        let mut tracker = self.filter.tracker();
        let mut tensor_ref_counts: HashMap<String, usize> = HashMap::new();
        for op in module.ops.values() {
            if let Some(Attribute::TensorRef { key, .. }) = op.attributes.get("value") {
                *tensor_ref_counts.entry(key.clone()).or_insert(0) += 1;
            }
        }
        let blocks: Vec<BlockId> = module.blocks.keys().collect();

        for block_id in blocks {
            let ops = module.block_ops(block_id);
            let mut rewriter = BlockRewriter::new(module, block_id);
            for op_id in ops {
                let Some(op) = module.ops.get(op_id) else {
                    continue;
                };
                if !op.is_op("stablehlo", "constant") || op.results.len() != 1 {
                    continue;
                }
                let const_val_id = op.results[0];
                let orig_ty = module.values[const_val_id].ty.clone();
                let Some(tensor_ty) = orig_ty.as_tensor() else {
                    continue;
                };
                if !matches!(tensor_ty.dtype, DType::F32 | DType::F16 | DType::BF16) {
                    continue;
                }
                let num_elems = tensor_ty.num_elements().unwrap_or(0) as usize;
                if num_elems < self.min_elements {
                    continue;
                }
                if !tracker.allows_weight_constant(module, op_id, const_val_id) {
                    continue;
                }

                let Some(val_attr) = op.attributes.get("value").cloned() else {
                    continue;
                };
                let resource_key = match &val_attr {
                    Attribute::TensorRef { key, .. } => Some(key.clone()),
                    _ => None,
                };
                let Some(f32_vals) = module.tensor_store.resolve_f32_attr(&val_attr, num_elems)
                else {
                    continue;
                };

                let (q_data, scale, zp, q_dtype) =
                    quantize_symmetric_f32(&f32_vals, self.bits, tensor_ty.dtype.clone());
                let q_tensor_ty = TensorType {
                    shape: tensor_ty.shape.clone(),
                    dtype: q_dtype,
                    encoding: None,
                };
                let key_hint = resource_key
                    .clone()
                    .or_else(|| module.values[const_val_id].ssa_name.clone())
                    .unwrap_or_else(|| format!("q_weight_{modified}"));
                let allow_overwrite_existing = resource_key
                    .as_deref()
                    .is_some_and(|key| tensor_ref_counts.get(key).copied().unwrap_or(0) <= 1);
                let Ok(updated_attr) = module.tensor_store.write_quantized_i8_constant(
                    &key_hint,
                    Some(&val_attr),
                    q_tensor_ty.clone(),
                    q_data,
                    scale,
                    zp,
                    ConstantWriteOptions {
                        force_tensor_ref: false,
                        allow_overwrite_existing,
                    },
                ) else {
                    continue;
                };
                if let Some(old_key) = resource_key.as_deref()
                    && let Some(count) = tensor_ref_counts.get_mut(old_key)
                {
                    *count = count.saturating_sub(1);
                }
                if let Attribute::TensorRef { key, .. } = &updated_attr {
                    *tensor_ref_counts.entry(key.clone()).or_insert(0) += 1;
                }

                let q_ty = Type::Tensor(q_tensor_ty);
                module.values[const_val_id].ty = q_ty;
                module.ops[op_id]
                    .attributes
                    .insert("value".to_string(), updated_attr);
                modified += 1;

                let deq_ssa = module.values[const_val_id]
                    .ssa_name
                    .as_ref()
                    .map(|s| format!("{s}_deq"));
                let deq_op_id = rewriter.create_and_insert_after(
                    module,
                    op_id,
                    OpDesc {
                        operands: SmallVec::from_slice(&[const_val_id]),
                        result_types: vec![(deq_ssa, orig_ty)],
                        ..OpDesc::new(OpName::new("stablehlo", "uniform_dequantize"))
                    },
                );
                let deq_val_id = module.ops[deq_op_id].results[0];

                module.replace_all_uses_if(const_val_id, deq_val_id, |id| id != deq_op_id);
                created += 1;
            }
            rewriter.apply(module);
        }

        tracker.warn_unmatched(self.name(), self.quiet);

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: modified > 0,
            ops_removed: 0,
            ops_modified: modified,
            ops_created: created,
        })
    }
}

/// Group-Wise / Activation-Aware Weight Quantization Pass (`quantize-groupwise`).
pub struct QuantizeGroupwisePass {
    pub bits: u8,
    pub group_size: usize,
    pub awq_salient: bool,
    pub salient_ratio: f32,
    pub filter: QuantizeFilter,
    pub quiet: bool,
}

impl Default for QuantizeGroupwisePass {
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: 32,
            awq_salient: true,
            salient_ratio: 0.01,
            filter: QuantizeFilter::default(),
            quiet: false,
        }
    }
}

impl Pass for QuantizeGroupwisePass {
    fn name(&self) -> &'static str {
        "quantize-groupwise"
    }

    fn description(&self) -> &'static str {
        "Group-wise AWQ/GPTQ weight quantization (bits=4|8, group_size=32, awq_salient=true)"
    }

    fn set_quantize_filter(&mut self, filter: &QuantizeFilter) -> bool {
        if filter.is_empty() {
            return false;
        }
        self.filter.apply_cli_defaults(filter);
        true
    }

    fn set_quiet(&mut self, quiet: bool) {
        self.quiet = quiet;
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let mut modified = 0usize;
        let mut tracker = self.filter.tracker();
        let (bits, qmin, qmax) = symmetric_int_quant_bounds(self.bits);
        let group_size = self.group_size.max(2);
        let ratio = self.salient_ratio.clamp(0.001, 0.5);

        let blocks: Vec<BlockId> = module.blocks.keys().collect();
        for block_id in blocks {
            let ops = module.block_ops(block_id);
            for op_id in ops {
                let Some(op) = module.ops.get(op_id) else {
                    continue;
                };
                let scheme_str = if self.awq_salient {
                    "awq_groupwise"
                } else {
                    "gptq_groupwise"
                };
                if !op.is_op("stablehlo", "constant")
                    || op.results.is_empty()
                    || op
                        .attributes
                        .get("castforge.quant_scheme")
                        .and_then(|a| a.as_str())
                        == Some(scheme_str)
                {
                    continue;
                }
                let res_id = op.results[0];
                let Some(t_ty) = module.values[res_id].ty.as_tensor().cloned() else {
                    continue;
                };
                if t_ty.shape.len() < 2 {
                    continue;
                }
                let Some(num_elems) = t_ty.num_elements().map(|n| n as usize) else {
                    continue;
                };
                if num_elems < 2 {
                    continue;
                }
                if !tracker.allows_weight_constant(module, op_id, res_id) {
                    continue;
                }
                let Some(val_attr) = op.attributes.get("value").cloned() else {
                    continue;
                };
                let Some(raw_f32) = module.tensor_store.resolve_f32_attr(&val_attr, num_elems)
                else {
                    continue;
                };

                let mut deq_f32 = Vec::with_capacity(num_elems);
                let mut scales = Vec::new();
                let mut sorted_abs: Vec<f32> = raw_f32.iter().map(|v| v.abs()).collect();
                sorted_abs.sort_by(|a, b| b.total_cmp(a));
                let salient_count = ((num_elems as f32 * ratio).ceil() as usize)
                    .max(1)
                    .min(num_elems);
                let salient_thresh = sorted_abs
                    .get(salient_count.saturating_sub(1))
                    .copied()
                    .unwrap_or(0.0);

                for chunk in raw_f32.chunks(group_size) {
                    let group_max = chunk.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
                    let scale = if group_max < 1e-12 {
                        1.0
                    } else {
                        group_max / qmax
                    };
                    scales.push(scale);
                    for &v in chunk {
                        let q = if self.awq_salient && v.abs() >= salient_thresh {
                            let sal_qmin = qmin * 4.0;
                            let sal_qmax = qmax * 4.0;
                            let eff_scale = if group_max < 1e-12 {
                                1.0
                            } else {
                                group_max / sal_qmax
                            };
                            let qv = (v / eff_scale).round().clamp(sal_qmin, sal_qmax);
                            qv * eff_scale
                        } else {
                            let qv = (v / scale).round().clamp(qmin, qmax);
                            qv * scale
                        };
                        deq_f32.push(q);
                    }
                }

                let ssa = module.values[res_id].ssa_name.clone();
                let new_val = module.tensor_store.update_f32_constant(
                    ssa.as_deref(),
                    &val_attr,
                    t_ty,
                    deq_f32,
                );
                let op_mut = &mut module.ops[op_id];
                op_mut.attributes.insert("value".to_string(), new_val);
                op_mut.attributes.insert(
                    "castforge.quant_scheme".to_string(),
                    Attribute::String(scheme_str.to_string()),
                );
                op_mut.attributes.insert(
                    "castforge.quant_bits".to_string(),
                    Attribute::Int(i64::from(bits)),
                );
                op_mut.attributes.insert(
                    "castforge.group_size".to_string(),
                    Attribute::Int(group_size as i64),
                );
                op_mut.attributes.insert(
                    "castforge.num_groups".to_string(),
                    Attribute::Int(scales.len() as i64),
                );
                if self.awq_salient {
                    op_mut.attributes.insert(
                        "castforge.awq_salient_channels".to_string(),
                        Attribute::Int(salient_count as i64),
                    );
                }

                for user_id in module.users_of(res_id) {
                    if let Some(user_op) = module.ops.get_mut(user_id) {
                        user_op.attributes.insert(
                            "castforge.quant_scheme".to_string(),
                            Attribute::String(scheme_str.to_string()),
                        );
                        user_op.attributes.insert(
                            "castforge.quant_bits".to_string(),
                            Attribute::Int(i64::from(bits)),
                        );
                        user_op.attributes.insert(
                            "castforge.group_size".to_string(),
                            Attribute::Int(group_size as i64),
                        );
                        if self.awq_salient {
                            user_op.attributes.insert(
                                "castforge.awq_salient_channels".to_string(),
                                Attribute::Int(salient_count as i64),
                            );
                        }
                    }
                }
                modified += 1;
            }
        }

        tracker.warn_unmatched(self.name(), self.quiet);

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: modified > 0,
            ops_removed: 0,
            ops_modified: modified,
            ops_created: 0,
        })
    }
}

/// FP8 (`E4M3` / `E5M2`) & MXFP8 Microscaling Quantization Pass (`quantize-fp8`).
pub struct QuantizeFp8Pass {
    pub format: String,
    pub mxfp8: bool,
    pub block_size: usize,
    pub filter: QuantizeFilter,
    pub quiet: bool,
}

impl Default for QuantizeFp8Pass {
    fn default() -> Self {
        Self {
            format: "e4m3".to_string(),
            mxfp8: true,
            block_size: 32,
            filter: QuantizeFilter::default(),
            quiet: false,
        }
    }
}

impl Pass for QuantizeFp8Pass {
    fn name(&self) -> &'static str {
        "quantize-fp8"
    }

    fn description(&self) -> &'static str {
        "Applies FP8 (E4M3/E5M2) and MXFP8 block-scaled quantization to weights and GEMMs"
    }

    fn set_quantize_filter(&mut self, filter: &QuantizeFilter) -> bool {
        if filter.is_empty() {
            return false;
        }
        self.filter.apply_cli_defaults(filter);
        true
    }

    fn set_quiet(&mut self, quiet: bool) {
        self.quiet = quiet;
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let mut modified = 0usize;
        let mut tracker = self.filter.tracker();
        let is_e5m2 = self.format.eq_ignore_ascii_case("e5m2");
        let fp8_max = if is_e5m2 { 57344.0_f32 } else { 448.0_f32 };
        let grid_steps = if is_e5m2 { 15.0_f32 } else { 31.0_f32 };
        let bsize = self.block_size.max(4);
        let fmt_str = if is_e5m2 { "fp8_e5m2" } else { "fp8_e4m3" };

        let blocks: Vec<BlockId> = module.blocks.keys().collect();
        for block_id in blocks {
            let ops = module.block_ops(block_id);
            for op_id in ops {
                let Some(op) = module.ops.get(op_id) else {
                    continue;
                };
                if !op.is_op("stablehlo", "constant")
                    || op.results.is_empty()
                    || op
                        .attributes
                        .get("castforge.fp8_format")
                        .and_then(|a| a.as_str())
                        == Some(fmt_str)
                {
                    continue;
                }
                let res_id = op.results[0];
                let Some(t_ty) = module.values[res_id].ty.as_tensor().cloned() else {
                    continue;
                };
                let Some(num_elems) = t_ty.num_elements().map(|n| n as usize) else {
                    continue;
                };
                if num_elems < 2 {
                    continue;
                }
                if !tracker.allows_weight_constant(module, op_id, res_id) {
                    continue;
                }
                let Some(val_attr) = op.attributes.get("value").cloned() else {
                    continue;
                };
                let Some(raw_f32) = module.tensor_store.resolve_f32_attr(&val_attr, num_elems)
                else {
                    continue;
                };

                let is_e5m2 = fmt_str == "fp8_e5m2";
                let mut deq_f32 = Vec::with_capacity(num_elems);
                for chunk in raw_f32.chunks(bsize) {
                    let amax = chunk.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
                    let raw_scale = if amax < 1e-12 { 1.0 } else { amax / fp8_max };
                    let scale = if self.mxfp8 {
                        2.0_f32.powf(raw_scale.log2().ceil())
                    } else {
                        raw_scale
                    };
                    for &v in chunk {
                        let scaled = (v / scale).clamp(-fp8_max, fp8_max);
                        let q = if is_e5m2 {
                            round_fp8_mantissa(scaled, 2, -14, fp8_max)
                        } else {
                            round_fp8_mantissa(scaled, 3, -6, fp8_max)
                        };
                        deq_f32.push(q * scale);
                    }
                }
                let _ = grid_steps;

                let ssa = module.values[res_id].ssa_name.clone();
                let new_val = module.tensor_store.update_f32_constant(
                    ssa.as_deref(),
                    &val_attr,
                    t_ty,
                    deq_f32,
                );
                let op_mut = &mut module.ops[op_id];
                op_mut.attributes.insert("value".to_string(), new_val);
                op_mut.attributes.insert(
                    "castforge.fp8_format".to_string(),
                    Attribute::String(fmt_str.to_string()),
                );
                for user_id in module.users_of(res_id) {
                    if let Some(user_op) = module.ops.get_mut(user_id) {
                        user_op.attributes.insert(
                            "castforge.fp8_format".to_string(),
                            Attribute::String(fmt_str.to_string()),
                        );
                        user_op
                            .attributes
                            .insert("castforge.mxfp8".to_string(), Attribute::Bool(self.mxfp8));
                    }
                }
                modified += 1;
            }
        }

        tracker.warn_unmatched(self.name(), self.quiet);

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: modified > 0,
            ops_removed: 0,
            ops_modified: modified,
            ops_created: 0,
        })
    }
}

fn round_fp8_mantissa(val: f32, mantissa_bits: u32, min_exp: i32, max_val: f32) -> f32 {
    if !val.is_finite() || val == 0.0 {
        return 0.0;
    }
    let sign = val.signum();
    let abs_v = val.abs().min(max_val);
    let min_normal = 2.0_f32.powi(min_exp);
    let q = if abs_v < min_normal {
        let sub_step = 2.0_f32.powi(min_exp - mantissa_bits as i32);
        (abs_v / sub_step).round() * sub_step
    } else {
        let exp = abs_v.log2().floor() as i32;
        let step = 2.0_f32.powi(exp - mantissa_bits as i32);
        (abs_v / step).round() * step
    };
    (sign * q).max(-max_val).min(max_val)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_mlir;

    #[test]
    fn test_smoothquant_guards_nan_alpha() {
        let mlir = concat!(
            "module @sq_nan {\n",
            "  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {\n",
            "    %w = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0], ",
            "[0.5, 1.5, 2.5, 3.5], [1.0, 0.5, 1.0, 0.5], [2.0, 1.0, 0.5, 1.5]]> : ",
            "tensor<4x4xf32>\n",
            "    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : ",
            "(tensor<2x4xf32>, tensor<4x4xf32>) -> tensor<2x4xf32>\n",
            "    func.return %y : tensor<2x4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut module = parse_mlir(mlir).expect("parse mlir");
        let mut pass = SmoothQuantizePass {
            alpha: f32::NAN,
            quiet: true,
            ..Default::default()
        };
        let res = pass.run(&mut module).expect("smoothquant with NaN alpha");
        assert!(res.changed, "expected smoothquant to modify weight op");

        let mut saw_alpha = false;
        for op in module.ops.values() {
            if let Some(Attribute::Float(a)) = op.attributes.get("castforge.smoothquant_alpha") {
                assert!(
                    a.is_finite() && (*a - 0.5).abs() < 1e-6,
                    "expected NaN alpha to fall back to 0.5, got {a}"
                );
                saw_alpha = true;
            }
        }
        assert!(saw_alpha, "expected castforge.smoothquant_alpha attribute");
    }
}
