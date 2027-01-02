//! Submodule `formats` of `quantize`.

use super::calibration::{
    CalibrationConfig, CalibrationObserver, calibrate_value_ranges_observed,
    collect_block_func_names, format_func_names, record_unobserved_func,
};
use super::filter::QuantizeFilter;
use crate::ir::{
    Attribute, BlockId, BlockRewriter, ConstantWriteOptions, DType, Dim, Module, OpDesc, OpId,
    OpName, TensorType, Type, ValueDef, ValueId,
};
use crate::passes::{Pass, PassResult, insert_op_before, rewriter_insert_op_before};
use crate::stablehlo::StableHloOp;
use anyhow::Result;
use indexmap::IndexMap;
use smallvec::SmallVec;
use std::collections::HashMap;
use std::path::PathBuf;

/// Post-Training Static Activation Calibration & W8A8 Quantization Pass (`calibrate-quantize`).
pub struct CalibrateQuantizePass {
    pub bits: u8,
    pub num_samples: usize,
    pub calibration_data: Vec<PathBuf>,
    pub observer: CalibrationObserver,
    pub percentile: f64,
    pub filter: QuantizeFilter,
    pub quiet: bool,
}

impl Default for CalibrateQuantizePass {
    fn default() -> Self {
        Self {
            bits: 8,
            num_samples: 4,
            calibration_data: Vec::new(),
            observer: CalibrationObserver::MinMax,
            percentile: 99.9,
            filter: QuantizeFilter::default(),
            quiet: false,
        }
    }
}

impl Pass for CalibrateQuantizePass {
    fn name(&self) -> &'static str {
        "calibrate-quantize"
    }

    fn description(&self) -> &'static str {
        "Calibrates activation dynamic ranges and inserts static W8A8 quantization scales"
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
        let (eff_bits, _qmin, qmax_f32) = symmetric_int_quant_bounds(self.bits);
        let qmax = f64::from(qmax_f32);
        let synthetic_samples = self.num_samples.max(1);
        let (observed, fallback_ranges) = if !self.calibration_data.is_empty() {
            let obs = calibrate_value_ranges_observed(
                module,
                &CalibrationConfig {
                    paths: &self.calibration_data,
                    observer: self.observer,
                    percentile: self.percentile,
                    bits: eff_bits,
                },
            )?;
            let fallback = calibrate_value_ranges(module, synthetic_samples);
            (Some(obs), fallback)
        } else {
            if !self.quiet {
                eprintln!(
                    "[castforge:warn] calibrate-quantize: no --calibration-data supplied; \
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
        let mut created = 0usize;
        let mut modified = 0usize;
        let mut tracker = self.filter.tracker();
        let blocks: Vec<BlockId> = module.blocks.keys().collect();

        for block_id in blocks {
            let ops = module.block_ops(block_id);
            for op_id in ops {
                let Some(op) = module.ops.get(op_id) else {
                    continue;
                };
                if op.attributes.contains_key("quant_mode") || op.operands.len() < 2 {
                    continue;
                }
                if !tracker.allows_compute_op(module, op_id) {
                    continue;
                }
                let lhs = op.operands[0];
                let rhs = op.operands[1];
                let Some(lhs_t) = module.values[lhs].ty.as_tensor() else {
                    continue;
                };
                if !matches!(lhs_t.dtype, DType::F32 | DType::F16 | DType::BF16) {
                    continue;
                }

                let (lhs_max, rhs_max, op_samples, op_observer) = if let Some(obs) = &observed {
                    let in_observed_block = obs.observed_blocks.contains(&block_id);
                    let lhs_obs = in_observed_block
                        .then(|| obs.ranges.get(&lhs).copied())
                        .flatten();
                    let rhs_obs = in_observed_block
                        .then(|| obs.ranges.get(&rhs).copied())
                        .flatten();
                    if let (Some(l), Some(r)) = (lhs_obs, rhs_obs) {
                        (
                            l.max(1e-5),
                            r.max(1e-5),
                            obs.batch_count as i64,
                            self.observer.as_str(),
                        )
                    } else {
                        record_unobserved_func(&mut unobserved_funcs, &block_func_names, block_id);
                        let l = lhs_obs
                            .or_else(|| fallback_ranges.get(&lhs).copied())
                            .unwrap_or(1.0)
                            .max(1e-5);
                        let r = rhs_obs
                            .or_else(|| fallback_ranges.get(&rhs).copied())
                            .unwrap_or(1.0)
                            .max(1e-5);
                        (l, r, 0_i64, "unobserved_fallback")
                    }
                } else {
                    let l = fallback_ranges.get(&lhs).copied().unwrap_or(1.0).max(1e-5);
                    let r = fallback_ranges.get(&rhs).copied().unwrap_or(1.0).max(1e-5);
                    (l, r, synthetic_samples as i64, "synthetic")
                };
                let lhs_scale = lhs_max / qmax;
                let rhs_scale = rhs_max / qmax;

                let lhs_q = insert_static_quantize_before(
                    module,
                    block_id,
                    op_id,
                    lhs,
                    lhs_scale,
                    i64::from(eff_bits),
                );
                module.set_operand(op_id, 0, lhs_q);
                let op_mut = &mut module.ops[op_id];
                op_mut.attributes.insert(
                    "quant_mode".to_string(),
                    Attribute::String(format!("w{eff_bits}a{eff_bits}_static")),
                );
                op_mut
                    .attributes
                    .insert("lhs_scale".to_string(), Attribute::Float(lhs_scale));
                op_mut
                    .attributes
                    .insert("rhs_scale".to_string(), Attribute::Float(rhs_scale));
                op_mut.attributes.insert(
                    "calibration_samples".to_string(),
                    Attribute::Int(op_samples),
                );
                op_mut.attributes.insert(
                    "calibration_observer".to_string(),
                    Attribute::String(op_observer.to_string()),
                );
                created += 1;
                modified += 1;
            }
        }

        tracker.warn_unmatched(self.name(), self.quiet);
        if let Some(obs) = &observed
            && !self.quiet
            && !unobserved_funcs.is_empty()
        {
            let omitted = format_func_names(&unobserved_funcs);
            eprintln!(
                "[castforge:warn] calibrate-quantize: calibration observed only `@{}`; \
                 using heuristic fallback (`unobserved_fallback`) for unobserved function(s): \
                 {omitted}",
                obs.observed_func_name
            );
        }

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: created > 0 || modified > 0,
            ops_removed: 0,
            ops_modified: modified,
            ops_created: created,
        })
    }
}

pub(super) fn calibrate_value_ranges(module: &Module, num_samples: usize) -> HashMap<ValueId, f64> {
    let mut max_abs: HashMap<ValueId, f64> = HashMap::new();
    let sample_scales: Vec<f64> = (0..num_samples)
        .map(|s| 0.5 + (s as f64) / (num_samples.max(1) as f64))
        .collect();

    for (vid, v) in &module.values {
        if matches!(v.def, ValueDef::BlockArgument { .. }) {
            let peak = sample_scales.iter().copied().fold(0.8_f64, f64::max);
            max_abs.insert(vid, peak);
        }
    }

    for (_, block) in &module.blocks {
        for &op_id in &block.ops {
            let Some(op) = module.ops.get(op_id) else {
                continue;
            };
            let Some(&res) = op.results.first() else {
                continue;
            };
            if op.is_op("stablehlo", "constant") {
                let n = module.values[res]
                    .ty
                    .as_tensor()
                    .and_then(|t| t.num_elements())
                    .unwrap_or(1) as usize;
                let peak = op
                    .attributes
                    .get("value")
                    .and_then(|a| module.tensor_store.resolve_f32_attr(a, n))
                    .map(|vals| {
                        vals.into_iter()
                            .map(|x| f64::from(x).abs())
                            .fold(1e-5_f64, f64::max)
                    })
                    .unwrap_or(1.0);
                max_abs.insert(res, peak);
                continue;
            }
            let in0 = op
                .operands
                .first()
                .and_then(|v| max_abs.get(v).copied())
                .unwrap_or(1.0);
            let in1 = op
                .operands
                .get(1)
                .and_then(|v| max_abs.get(v).copied())
                .unwrap_or(1.0);
            let est = match StableHloOp::from_op(op) {
                Some(StableHloOp::Add { .. } | StableHloOp::Subtract { .. }) => in0 + in1,
                Some(StableHloOp::Multiply { .. }) => in0 * in1,
                Some(StableHloOp::DotGeneral { lhs, .. }) => {
                    let k = module.values[lhs]
                        .ty
                        .as_tensor()
                        .and_then(|t| match t.shape.last() {
                            Some(Dim::Static(d)) => Some((*d).max(1) as f64),
                            _ => None,
                        })
                        .unwrap_or(4.0);
                    in0 * in1 * k.sqrt()
                }
                Some(StableHloOp::Tanh { .. }) => 1.0,
                _ => in0,
            };
            max_abs.insert(res, est.max(1e-5));
        }
    }

    max_abs
}

fn insert_static_quantize_before(
    module: &mut Module,
    block_id: BlockId,
    before_op: OpId,
    input: ValueId,
    scale: f64,
    bits: i64,
) -> ValueId {
    let out_ty: Type = module.values[input].ty.clone();
    let mut attrs = IndexMap::new();
    attrs.insert(
        "name".to_string(),
        Attribute::String("castforge.static_quantize".to_string()),
    );
    attrs.insert(
        "decomposition".to_string(),
        Attribute::SymbolRef("static_quantize_impl".to_string()),
    );
    attrs.insert("scale".to_string(), Attribute::Float(scale));
    attrs.insert("bits".to_string(), Attribute::Int(bits));
    insert_op_before(
        module,
        block_id,
        before_op,
        OpName::new("stablehlo", "composite"),
        &[input],
        attrs,
        out_ty,
    )
}

/// QuaRot / SpinQuant Walsh-Hadamard Outlier Suppression Pass (`rotate-hadamard`).
pub struct RotateHadamardPass {
    pub block_size: usize,
    pub filter: QuantizeFilter,
    pub quiet: bool,
}

impl Default for RotateHadamardPass {
    fn default() -> Self {
        Self {
            block_size: 4,
            filter: QuantizeFilter::default(),
            quiet: false,
        }
    }
}

impl Pass for RotateHadamardPass {
    fn name(&self) -> &'static str {
        "rotate-hadamard"
    }

    fn description(&self) -> &'static str {
        "Applies QuaRot/SpinQuant orthogonal Walsh-Hadamard rotation to suppress outliers"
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
        for o in module.ops.values() {
            if let Some(Attribute::TensorRef { key, .. }) = o.attributes.get("value") {
                *tensor_ref_counts.entry(key.clone()).or_insert(0) += 1;
            }
        }
        let blocks: Vec<BlockId> = module.blocks.keys().collect();
        for block_id in blocks {
            let ops = module.block_ops(block_id);
            let mut rewriter = BlockRewriter::new(module, block_id);
            let mut h_cache: HashMap<(usize, usize, DType), ValueId> = HashMap::new();
            for op_id in ops {
                let Some(op) = module.ops.get(op_id) else {
                    continue;
                };
                if !op.is_op("stablehlo", "constant")
                    || op.results.is_empty()
                    || op
                        .attributes
                        .get("castforge.hadamard_rotated")
                        .and_then(|a| a.as_bool())
                        == Some(true)
                    || op
                        .attributes
                        .get("castforge.hadamard_matrix")
                        .and_then(|a| a.as_bool())
                        == Some(true)
                {
                    continue;
                }
                let res_id = op.results[0];
                let Some(t_ty) = module.values[res_id].ty.as_tensor().cloned() else {
                    continue;
                };
                if t_ty.shape.len() != 2 {
                    continue;
                };
                let (Dim::Static(k_dim), Dim::Static(n_dim)) = (&t_ty.shape[0], &t_ty.shape[1])
                else {
                    continue;
                };
                let k = *k_dim as usize;
                let n = *n_dim as usize;
                if k < 2 || n == 0 || k > 512 {
                    continue;
                };
                let b = self.block_size.next_power_of_two().min(k).max(2);
                if !b.is_power_of_two() || !k.is_multiple_of(b) {
                    continue;
                }
                if !tracker.allows_weight_constant(module, op_id, res_id) {
                    continue;
                }

                // Only rotate when all consumers are compatible 2D dot_general RHS uses
                let mut consumers = Vec::new();
                let mut all_compatible = true;
                for blk_op_id in module.users_of(res_id) {
                    if !rewriter.contains_initial(blk_op_id) {
                        all_compatible = false;
                        break;
                    }
                    let Some(blk_op) = module.ops.get(blk_op_id) else {
                        all_compatible = false;
                        break;
                    };
                    let compatible = matches!(
                        StableHloOp::from_op(blk_op),
                        Some(StableHloOp::DotGeneral {
                            lhs,
                            rhs,
                            dimension_numbers: ref dims,
                            ..
                        }) if rhs == res_id
                            && blk_op.attributes.get("packed_rhs").and_then(|a| a.as_bool())
                                != Some(true)
                            && dims.lhs_batching_dimensions.is_empty()
                            && dims.rhs_batching_dimensions.is_empty()
                            && dims.rhs_contracting_dimensions == [0]
                            && module.values[lhs]
                                .ty
                                .as_tensor()
                                .and_then(|lt| lt.shape.last())
                                .is_some_and(|d| matches!(d, Dim::Static(kd) if *kd as usize == k))
                    );
                    if !compatible {
                        all_compatible = false;
                        break;
                    }
                    consumers.push(blk_op_id);
                }
                if !all_compatible
                    || consumers.is_empty()
                    || module.use_count(res_id) != consumers.len()
                {
                    continue;
                }
                if consumers.len() > 1 {
                    consumers
                        .sort_by_key(|&id| rewriter.initial_position(id).unwrap_or(usize::MAX));
                }

                let Some(val_attr) = op.attributes.get("value").cloned() else {
                    continue;
                };
                let op_loc = op.location.clone();
                let Some(mut w_data) = module.tensor_store.resolve_f32_attr(&val_attr, k * n)
                else {
                    continue;
                };

                let norm = 1.0_f32 / (b as f32).sqrt();
                fwht_rows_tiled(&mut w_data, k, n, b, norm);

                let cache_key = (k, b, t_ty.dtype.clone());
                let cached_h_val = h_cache.get(&cache_key).copied();
                let pending_h = match cached_h_val {
                    Some(_) => None,
                    None => {
                        let mut buf = vec![0.0_f32; b];
                        let mut h_mat = vec![0.0_f32; k * k];
                        for r in 0..b {
                            buf.fill(0.0);
                            buf[r] = 1.0;
                            fwht_in_place(&mut buf);
                            for (c, &v) in buf.iter().enumerate() {
                                let scaled = v * norm;
                                for k_base in (0..k).step_by(b) {
                                    h_mat[(k_base + r) * k + (k_base + c)] = scaled;
                                }
                            }
                        }
                        let h_ty = TensorType::new(
                            vec![Dim::Static(k as i64), Dim::Static(k as i64)],
                            t_ty.dtype.clone(),
                        );
                        let h_name = format!("hadamard_{b}_{modified}");
                        let Ok(h_val_attr) = module.tensor_store.write_f32_constant(
                            &h_name,
                            None,
                            h_ty.clone(),
                            h_mat,
                            ConstantWriteOptions::default(),
                        ) else {
                            continue;
                        };
                        Some((h_name, h_ty, h_val_attr))
                    }
                };

                let ssa = module.values[res_id].ssa_name.clone();
                let w_key_hint = match &val_attr {
                    Attribute::TensorRef { key, .. } => key.clone(),
                    _ => ssa.unwrap_or_else(|| format!("hadamard_w_{modified}")),
                };
                let w_ref_count = match &val_attr {
                    Attribute::TensorRef { key, .. } => {
                        tensor_ref_counts.get(key).copied().unwrap_or(0)
                    }
                    _ => 0,
                };
                let Ok(new_val) = module.tensor_store.write_f32_constant(
                    &w_key_hint,
                    Some(&val_attr),
                    t_ty,
                    w_data,
                    ConstantWriteOptions {
                        force_tensor_ref: false,
                        allow_overwrite_existing: matches!(val_attr, Attribute::TensorRef { .. })
                            && w_ref_count <= 1,
                    },
                ) else {
                    if let Some((_, _, Attribute::TensorRef { key, .. })) = &pending_h {
                        module.tensor_store.remove(key);
                    }
                    continue;
                };

                let h_val = if let Some(existing) = cached_h_val {
                    existing
                } else if let Some((h_name, h_ty, h_val_attr)) = pending_h {
                    let mut h_attrs = IndexMap::new();
                    h_attrs.insert("value".to_string(), h_val_attr);
                    h_attrs.insert(
                        "castforge.hadamard_matrix".to_string(),
                        Attribute::Bool(true),
                    );
                    let h_const_id = rewriter.create_and_insert_after(
                        module,
                        op_id,
                        OpDesc {
                            result_types: vec![(Some(h_name), Type::Tensor(h_ty))],
                            attributes: h_attrs,
                            location: op_loc,
                            ..OpDesc::new(OpName::new("stablehlo", "constant"))
                        },
                    );
                    let val = module.ops[h_const_id].results[0];
                    h_cache.insert(cache_key, val);
                    created += 1;
                    val
                } else {
                    continue;
                };

                let op_mut = &mut module.ops[op_id];
                op_mut.attributes.insert("value".to_string(), new_val);
                op_mut.attributes.insert(
                    "castforge.hadamard_rotated".to_string(),
                    Attribute::Bool(true),
                );

                for user_id in consumers {
                    let lhs_id = module.ops[user_id].operands[0];
                    let lhs_ty = module.values[lhs_id].ty.clone();
                    let mut rot_attrs = IndexMap::new();
                    rot_attrs.insert(
                        "lhs_contracting_dimensions".to_string(),
                        Attribute::DenseIntArray(vec![1]),
                    );
                    rot_attrs.insert(
                        "rhs_contracting_dimensions".to_string(),
                        Attribute::DenseIntArray(vec![0]),
                    );
                    let x_rot_id = rewriter.create_and_insert_before(
                        module,
                        user_id,
                        OpDesc {
                            operands: SmallVec::from_slice(&[lhs_id, h_val]),
                            result_types: vec![(Some("x_hadamard".to_string()), lhs_ty)],
                            attributes: rot_attrs,
                            location: module.ops[user_id].location.clone(),
                            ..OpDesc::new(OpName::new("stablehlo", "dot_general"))
                        },
                    );
                    let x_rot_val = module.ops[x_rot_id].results[0];
                    module.set_operand(user_id, 0, x_rot_val);
                    let user_op = &mut module.ops[user_id];
                    user_op.attributes.insert(
                        "castforge.hadamard_rotated".to_string(),
                        Attribute::Bool(true),
                    );
                    user_op.attributes.insert(
                        "castforge.hadamard_block".to_string(),
                        Attribute::Int(b as i64),
                    );
                    created += 1;
                }
                modified += 1;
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

fn fwht_rows_tiled(w_data: &mut [f32], k: usize, n: usize, b: usize, norm: f32) {
    const COL_TILE: usize = 64;
    for k_base in (0..k).step_by(b) {
        let block_slice = &mut w_data[k_base * n..(k_base + b) * n];
        for col_start in (0..n).step_by(COL_TILE) {
            let col_end = (col_start + COL_TILE).min(n);
            let mut h = 1;
            while h < b {
                let is_last = h * 2 >= b;
                for i in (0..b).step_by(h * 2) {
                    for j in i..(i + h) {
                        let (top, bot) = block_slice.split_at_mut((j + h) * n);
                        let row0 = &mut top[j * n + col_start..j * n + col_end];
                        let row1 = &mut bot[col_start..col_end];
                        if is_last {
                            for (a, b_val) in row0.iter_mut().zip(row1.iter_mut()) {
                                let x = *a;
                                let y = *b_val;
                                *a = (x + y) * norm;
                                *b_val = (x - y) * norm;
                            }
                        } else {
                            for (a, b_val) in row0.iter_mut().zip(row1.iter_mut()) {
                                let x = *a;
                                let y = *b_val;
                                *a = x + y;
                                *b_val = x - y;
                            }
                        }
                    }
                }
                h *= 2;
            }
        }
    }
}

fn fwht_in_place(buf: &mut [f32]) {
    let n = buf.len();
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(h * 2) {
            for j in i..(i + h) {
                let x = buf[j];
                let y = buf[j + h];
                buf[j] = x + y;
                buf[j + h] = x - y;
            }
        }
        h *= 2;
    }
}

/// Snap a normalized value in `[-6.0, 6.0]` to the exact E2M1 4-bit float grid:
/// `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`.
fn snap_e2m1(val: f32) -> f32 {
    const E2M1_LEVELS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let sign = if val < 0.0 { -1.0 } else { 1.0 };
    let abs_v = val.abs();
    let mut best = 0.0_f32;
    let mut best_err = f32::MAX;
    for &lvl in &E2M1_LEVELS {
        let err = (abs_v - lvl).abs();
        if err < best_err {
            best_err = err;
            best = lvl;
        }
    }
    sign * best
}

/// Blackwell NVFP4 / OCP MXFP4 4-Bit Float Microscaling Quantization Pass (`quantize-fp4`).
pub struct QuantizeFp4Pass {
    pub scheme: String,
    pub block_size: usize,
    pub filter: QuantizeFilter,
    pub quiet: bool,
}

impl Default for QuantizeFp4Pass {
    fn default() -> Self {
        Self {
            scheme: "nvfp4".to_string(),
            block_size: 16,
            filter: QuantizeFilter::default(),
            quiet: false,
        }
    }
}

impl Pass for QuantizeFp4Pass {
    fn name(&self) -> &'static str {
        "quantize-fp4"
    }

    fn description(&self) -> &'static str {
        "Quantizes weights to Blackwell NVFP4 / OCP MXFP4 E2M1 4-bit float microscaling blocks"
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
        Ok(run_fp4_quantize(
            module,
            &self.scheme,
            self.block_size,
            &self.filter,
            self.quiet,
        )
        .with_name(self.name()))
    }
}

pub(super) fn run_fp4_quantize(
    module: &mut Module,
    scheme: &str,
    block_size: usize,
    filter: &QuantizeFilter,
    quiet: bool,
) -> PassResult {
    let blk = if scheme == "nvfp4" && block_size == 32 {
        16
    } else {
        block_size.max(4)
    };
    let scheme_label = if scheme == "nvfp4" { "nvfp4" } else { "mxfp4" };
    let mut modified = 0usize;
    let mut tracker = filter.tracker();
    let blocks: Vec<BlockId> = module.blocks.keys().collect();

    for block_id in blocks {
        let ops = module.block_ops(block_id);
        for op_id in ops {
            let Some(op) = module.ops.get(op_id) else {
                continue;
            };
            if !op.is_op("stablehlo", "constant")
                || op
                    .attributes
                    .get("castforge.quant_scheme")
                    .and_then(|a| a.as_str())
                    == Some(scheme_label)
            {
                continue;
            }
            let Some(&res_id) = op.results.first() else {
                continue;
            };
            let Some(t_ty) = module.values[res_id].ty.as_tensor().cloned() else {
                continue;
            };
            if t_ty.dtype != DType::F32 {
                continue;
            }
            let Some(numel) = t_ty.num_elements().filter(|&n| n >= 2) else {
                continue;
            };
            if !tracker.allows_weight_constant(module, op_id, res_id) {
                continue;
            }
            let Some(val_attr) = op.attributes.get("value").cloned() else {
                continue;
            };
            let Some(mut data) = module
                .tensor_store
                .resolve_f32_attr(&val_attr, numel as usize)
            else {
                continue;
            };

            let mut num_blocks = 0i64;
            for chunk in data.chunks_mut(blk) {
                let amax = chunk.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                let scale = if amax > 1e-8 { amax / 6.0 } else { 1.0 };
                num_blocks += 1;
                for v in chunk.iter_mut() {
                    *v = snap_e2m1(*v / scale) * scale;
                }
            }

            let ssa = module.values[res_id].ssa_name.clone();
            let new_val =
                module
                    .tensor_store
                    .update_f32_constant(ssa.as_deref(), &val_attr, t_ty, data);
            let op_mut = &mut module.ops[op_id];
            op_mut.attributes.insert("value".to_string(), new_val);
            op_mut.attributes.insert(
                "castforge.quant_scheme".to_string(),
                Attribute::String(scheme_label.to_string()),
            );
            op_mut.attributes.insert(
                "castforge.fp4_block_size".to_string(),
                Attribute::Int(blk as i64),
            );
            op_mut.attributes.insert(
                "castforge.fp4_num_blocks".to_string(),
                Attribute::Int(num_blocks),
            );
            for user_id in module.users_of(res_id) {
                if let Some(user_op) = module.ops.get_mut(user_id) {
                    user_op.attributes.insert(
                        "castforge.quant_scheme".to_string(),
                        Attribute::String(scheme_label.to_string()),
                    );
                    user_op.attributes.insert(
                        "castforge.fp4_block_size".to_string(),
                        Attribute::Int(blk as i64),
                    );
                }
            }
            modified += 1;
        }
    }

    tracker.warn_unmatched("quantize-fp4", quiet);

    PassResult {
        pass_name: "quantize".to_string(),
        changed: modified > 0,
        ops_removed: 0,
        ops_modified: modified,
        ops_created: 0,
    }
}

/// Automatic Mixed Precision Lowering Pass (`lower-mixed-precision`).
pub struct LowerMixedPrecisionPass {
    pub target_dtype: DType,
    pub filter: QuantizeFilter,
    pub quiet: bool,
}

impl Default for LowerMixedPrecisionPass {
    fn default() -> Self {
        Self {
            target_dtype: DType::F16,
            filter: QuantizeFilter::default(),
            quiet: false,
        }
    }
}

impl Pass for LowerMixedPrecisionPass {
    fn name(&self) -> &'static str {
        "lower-mixed-precision"
    }

    fn description(&self) -> &'static str {
        "Applies Automatic Mixed Precision (f16/bf16) casts to GEMM/Conv ops, keeping norms in f32"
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
        let mut created = 0usize;
        let mut modified = 0usize;
        let mut tracker = self.filter.tracker();
        let low_dtype = match &self.target_dtype {
            DType::BF16 => DType::BF16,
            _ => DType::F16,
        };
        let prec_label = match &low_dtype {
            DType::BF16 => "bf16",
            _ => "f16",
        };
        let blocks: Vec<BlockId> = module.blocks.keys().collect();

        for block_id in blocks {
            let ops = module.block_ops(block_id);
            let mut rewriter = BlockRewriter::new(module, block_id);
            for op_id in ops {
                let Some(op) = module.ops.get(op_id) else {
                    continue;
                };
                if op.attributes.contains_key("compute_precision") || op.operands.len() < 2 {
                    continue;
                }
                if !tracker.allows_compute_op(module, op_id) {
                    continue;
                }

                let mut new_operands = op.operands.clone();
                for opnd_slot in new_operands.iter_mut().take(2) {
                    let orig_val = *opnd_slot;
                    let Some(t_ty) = module.values[orig_val].ty.as_tensor().cloned() else {
                        continue;
                    };
                    if t_ty.dtype != DType::F32 {
                        continue;
                    }
                    let low_ty = Type::Tensor(TensorType {
                        shape: t_ty.shape.clone(),
                        dtype: low_dtype.clone(),
                        encoding: None,
                    });
                    let f32_ty = Type::Tensor(t_ty);

                    let down_val =
                        insert_convert_before(&mut rewriter, module, op_id, orig_val, low_ty);
                    let up_val =
                        insert_convert_before(&mut rewriter, module, op_id, down_val, f32_ty);
                    *opnd_slot = up_val;
                    created += 2;
                }

                module.set_operands(op_id, new_operands);
                let op_mut = &mut module.ops[op_id];
                op_mut.attributes.insert(
                    "compute_precision".to_string(),
                    Attribute::String(prec_label.to_string()),
                );
                modified += 1;
            }
            rewriter.apply(module);
        }

        tracker.warn_unmatched(self.name(), self.quiet);

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: created > 0 || modified > 0,
            ops_removed: 0,
            ops_modified: modified,
            ops_created: created,
        })
    }
}

fn insert_convert_before(
    rewriter: &mut BlockRewriter,
    module: &mut Module,
    before_op: OpId,
    input_val: ValueId,
    out_ty: Type,
) -> ValueId {
    let mut attrs = IndexMap::new();
    attrs.insert("amp_cast".to_string(), Attribute::Bool(true));
    rewriter_insert_op_before(
        rewriter,
        module,
        before_op,
        OpName::new("stablehlo", "convert"),
        &[input_val],
        attrs,
        out_ty,
    )
}

/// Returns `(effective_bits, qmin, qmax)` for symmetric signed `i4` (`4`) or `i8` (`8`)
/// quantization.
pub const fn symmetric_int_quant_bounds(bits: u8) -> (u8, f32, f32) {
    if bits == 4 {
        (4, -8.0_f32, 7.0_f32)
    } else {
        (8, -128.0_f32, 127.0_f32)
    }
}

/// Symmetric per-tensor quantization of `f32` weights to `i8` or `i4`.
/// Returns `(quantized_values, scale, zero_point, quantized_dtype)`.
pub fn quantize_symmetric_f32(
    values: &[f32],
    bits: u8,
    expressed_dtype: DType,
) -> (Vec<i8>, f32, i64, DType) {
    let (eff_bits, qmin, qmax) = symmetric_int_quant_bounds(bits);

    let max_abs = values.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let scale = if max_abs < 1e-12 { 1.0 } else { max_abs / qmax };

    let q_data: Vec<i8> = values
        .iter()
        .map(|&v| (v / scale).round().clamp(qmin, qmax) as i8)
        .collect();

    let storage_type = if eff_bits == 4 { DType::I4 } else { DType::I8 };
    let scale_str = format!("{scale:.6}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_string();
    let scale_str = if scale_str.contains('.') {
        scale_str
    } else {
        format!("{scale_str}.0")
    };

    let q_dtype = DType::QuantUniform {
        storage_type: Box::new(storage_type),
        expressed_type: Box::new(expressed_dtype),
        scale: scale_str,
        zero_point: 0,
    };

    (q_data, scale, 0, q_dtype)
}

/// QAT Straight-Through Estimator Fake-Quantization Pass (`insert-qat-ste`).
pub struct InsertQatStePass {
    pub bits: u8,
    pub filter: QuantizeFilter,
    pub quiet: bool,
}

impl Default for InsertQatStePass {
    fn default() -> Self {
        Self {
            bits: 8,
            filter: QuantizeFilter::default(),
            quiet: false,
        }
    }
}

impl Pass for InsertQatStePass {
    fn name(&self) -> &'static str {
        "insert-qat-ste"
    }

    fn description(&self) -> &'static str {
        "Applies fake-quantization with Straight-Through Estimator (QAT-STE) for training"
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
        Ok(run_qat_ste(module, self.bits, &self.filter, self.quiet).with_name(self.name()))
    }
}

pub(super) fn run_qat_ste(
    module: &mut Module,
    bits: u8,
    filter: &QuantizeFilter,
    quiet: bool,
) -> PassResult {
    let (eff_bits, qmin, qmax) = symmetric_int_quant_bounds(bits);
    let mut modified = 0usize;
    let mut tracker = filter.tracker();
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
                    .get("castforge.qat_ste")
                    .and_then(|a| a.as_bool())
                    == Some(true)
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
            if t_ty.dtype != DType::F32 || num_elems < 2 {
                continue;
            }
            if !tracker.allows_weight_constant(module, op_id, res_id) {
                continue;
            }
            let Some(val_attr) = op.attributes.get("value").cloned() else {
                continue;
            };
            let Some(vals) = module.tensor_store.resolve_f32_attr(&val_attr, num_elems) else {
                continue;
            };

            let max_abs = vals.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let scale = if max_abs < 1e-12 { 1.0 } else { max_abs / qmax };
            let fake_quant: Vec<f32> = vals
                .iter()
                .map(|&v| (v / scale).round().clamp(qmin, qmax) * scale)
                .collect();

            let ssa = module.values[res_id].ssa_name.clone();
            let new_val = module.tensor_store.update_f32_constant(
                ssa.as_deref(),
                &val_attr,
                t_ty,
                fake_quant,
            );
            let op_mut = &mut module.ops[op_id];
            op_mut.attributes.insert("value".to_string(), new_val);
            op_mut
                .attributes
                .insert("castforge.qat_ste".to_string(), Attribute::Bool(true));
            op_mut.attributes.insert(
                "castforge.qat_bits".to_string(),
                Attribute::Int(i64::from(eff_bits)),
            );
            op_mut.attributes.insert(
                "castforge.qat_scale".to_string(),
                Attribute::Float(f64::from(scale)),
            );
            for user_id in module.users_of(res_id) {
                if let Some(user_op) = module.ops.get_mut(user_id)
                    && user_op.is_op("stablehlo", "dot_general")
                {
                    user_op
                        .attributes
                        .insert("castforge.qat_ste".to_string(), Attribute::Bool(true));
                    user_op.attributes.insert(
                        "castforge.qat_bits".to_string(),
                        Attribute::Int(i64::from(eff_bits)),
                    );
                    user_op.attributes.insert(
                        "castforge.qat_scale".to_string(),
                        Attribute::Float(f64::from(scale)),
                    );
                }
            }
            modified += 1;
        }
    }

    tracker.warn_unmatched("insert-qat-ste", quiet);

    PassResult {
        pass_name: "quantize".to_string(),
        changed: modified > 0,
        ops_removed: 0,
        ops_modified: modified,
        ops_created: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_mlir;

    #[test]
    fn test_rotate_hadamard_skips_non_power_of_two_k_below_block_size() {
        let mlir = r#"
module @hadamard_non_pow2 {
  func.func @main(%x: tensor<1x6xf32>) -> tensor<1x4xf32> {
    %w = stablehlo.constant dense<1.0> : tensor<6x4xf32>
    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0]
      : (tensor<1x6xf32>, tensor<6x4xf32>) -> tensor<1x4xf32>
    func.return %y : tensor<1x4xf32>
  }
}
"#;
        let mut module = parse_mlir(mlir).expect("parse hadamard_non_pow2");
        let mut pass = RotateHadamardPass {
            block_size: 8,
            ..Default::default()
        };
        let res = pass.run(&mut module).expect("rotate hadamard run");
        assert!(!res.changed);
        assert!(module.verify_strict().is_ok());
    }
}
