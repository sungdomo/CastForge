//! Unified Weight Merging, Task Arithmetic/DARE, and LoRA Baking (`merge-weights`).

use super::{BakeDoraPass, BakeLoraPass};
use crate::ir::{
    Attribute, BlockId, ConstantWriteOptions, INLINE_WEIGHT_PROMOTION_THRESHOLD, Module, OpId,
    OpName, TensorEntry, TensorType, ValueDef, ValueId,
};
use crate::passes::{DeadCodeEliminationPass, Pass, PassResult};
use anyhow::Result;
use indexmap::IndexMap;

/// Unified Weight Merging, Task Arithmetic, DARE & LoRA Baking Pass (`merge-weights`).
pub struct MergeWeightsPass {
    pub method: String,
    pub t: f32,
    pub lambda: f32,
    pub drop_rate: f32,
    pub alpha: f32,
}

impl Default for MergeWeightsPass {
    fn default() -> Self {
        Self {
            method: "linear".to_string(),
            t: 0.5,
            lambda: 1.0,
            drop_rate: 0.0,
            alpha: 1.0,
        }
    }
}

impl Pass for MergeWeightsPass {
    fn name(&self) -> &'static str {
        "merge-weights"
    }

    fn description(&self) -> &'static str {
        "Unified weight merging, task arithmetic/DARE, and LoRA baking (slerp|ties|dare|lora)"
    }

    fn child_passes(&self) -> &'static [&'static str] {
        &["bake-lora", "bake-dora", "merge-task-vectors"]
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let m = self.method.to_ascii_lowercase();
        let res = match m.as_str() {
            "lora" | "bake_lora" => BakeLoraPass { alpha: self.alpha }.run(module)?,
            "dora" | "bake_dora" => BakeDoraPass { alpha: self.alpha }.run(module)?,
            "task_arithmetic" | "task" | "dare" => MergeTaskVectorsPass {
                lambda: self.lambda,
                drop_rate: self.drop_rate,
            }
            .run(module)?,
            "slerp" => PairwiseMergeWeightsPass {
                method: MergeMethod::Slerp,
                t: self.t,
            }
            .run(module)?,
            "ties" => PairwiseMergeWeightsPass {
                method: MergeMethod::Ties,
                t: self.t,
            }
            .run(module)?,
            _ => PairwiseMergeWeightsPass {
                method: MergeMethod::Linear,
                t: self.t,
            }
            .run(module)?,
        };
        Ok(res.with_name(self.name()))
    }
}

/// Pairwise Weight Merging helper (`merge-weights`).
pub struct PairwiseMergeWeightsPass {
    pub method: MergeMethod,
    pub t: f32,
}

impl Pass for PairwiseMergeWeightsPass {
    fn name(&self) -> &'static str {
        "merge-weights"
    }

    fn description(&self) -> &'static str {
        "Merges paired constant weight tensors using linear, slerp, or ties (method=slerp, t=0.5)"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let mut modified = 0usize;
        let blocks: Vec<BlockId> = module.blocks.keys().collect();

        for block_id in blocks {
            let ops = module.block_ops(block_id);
            for op_id in ops {
                let Some(op) = module.ops.get(op_id) else {
                    continue;
                };
                let is_merge_target = op.is_op("stablehlo", "add")
                    || (op.is_op("stablehlo", "custom_call")
                        && op
                            .attributes
                            .get("call_target_name")
                            .and_then(|a| a.as_str())
                            == Some("castforge.merge"));
                if !is_merge_target || op.operands.len() != 2 || op.results.len() != 1 {
                    continue;
                }

                let lhs = op.operands[0];
                let rhs = op.operands[1];
                let res_val = op.results[0];

                let Some(tensor_ty) = module.values[res_val].ty.as_tensor().cloned() else {
                    continue;
                };
                let num_elems = tensor_ty.num_elements().unwrap_or(1) as usize;

                let (Some((vals_a, is_res_a)), Some((vals_b, is_res_b))) = (
                    resolve_const_operand(module, lhs, num_elems),
                    resolve_const_operand(module, rhs, num_elems),
                ) else {
                    continue;
                };
                let is_resource = is_res_a || is_res_b;

                let merged = merge_f32_tensors(&vals_a, &vals_b, self.method, self.t);
                if rewrite_op_as_f32_constant(
                    module,
                    op_id,
                    res_val,
                    tensor_ty,
                    merged,
                    is_resource,
                    "merged_weight",
                ) {
                    modified += 1;
                }
            }
        }

        finalize_merge_pass(module, self.name(), modified)
    }
}

/// Multi-Checkpoint Task Vector Merging & DARE Delta Pruning (`merge-task-vectors`).
pub struct MergeTaskVectorsPass {
    pub lambda: f32,
    pub drop_rate: f32,
}

impl Default for MergeTaskVectorsPass {
    fn default() -> Self {
        Self {
            lambda: 1.0,
            drop_rate: 0.0,
        }
    }
}

impl Pass for MergeTaskVectorsPass {
    fn name(&self) -> &'static str {
        "merge-task-vectors"
    }

    fn description(&self) -> &'static str {
        "Applies multi-checkpoint task vector arithmetic and DARE pruning (lambda, drop_rate)"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let mut modified = 0usize;
        let blocks: Vec<BlockId> = module.blocks.keys().collect();

        for block_id in blocks {
            let ops = module.block_ops(block_id);
            for op_id in ops {
                let Some(op) = module.ops.get(op_id) else {
                    continue;
                };
                let is_target = op.is_op("stablehlo", "custom_call")
                    && op
                        .attributes
                        .get("call_target_name")
                        .and_then(|a| a.as_str())
                        == Some("castforge.task_arithmetic");
                if !is_target || op.operands.len() < 2 || op.results.len() != 1 {
                    continue;
                }

                let res_val = op.results[0];
                let Some(tensor_ty) = module.values[res_val].ty.as_tensor().cloned() else {
                    continue;
                };
                let num_elems = tensor_ty.num_elements().unwrap_or(1) as usize;
                let operands: Vec<ValueId> = op.operands.iter().copied().collect();

                let Some((mut base_vals, mut any_resource)) =
                    resolve_const_operand(module, operands[0], num_elems)
                else {
                    continue;
                };

                let mut task_vectors = Vec::with_capacity(operands.len() - 1);
                let mut all_valid = true;
                for &ft_id in &operands[1..] {
                    if let Some((ft_vals, is_res)) = resolve_const_operand(module, ft_id, num_elems)
                    {
                        any_resource |= is_res;
                        let delta: Vec<f32> = ft_vals
                            .iter()
                            .zip(base_vals.iter())
                            .map(|(w, b)| w - b)
                            .collect();
                        task_vectors.push(apply_dare_pruning(&delta, self.drop_rate));
                    } else {
                        all_valid = false;
                        break;
                    }
                }
                if !all_valid {
                    continue;
                }

                for tv in &task_vectors {
                    for (b, &d) in base_vals.iter_mut().zip(tv.iter()) {
                        *b += self.lambda * d;
                    }
                }

                if rewrite_op_as_f32_constant(
                    module,
                    op_id,
                    res_val,
                    tensor_ty,
                    base_vals,
                    any_resource,
                    "task_weight",
                ) {
                    modified += 1;
                }
            }
        }

        finalize_merge_pass(module, self.name(), modified)
    }
}

fn rewrite_op_as_f32_constant(
    module: &mut Module,
    op_id: OpId,
    res_val: ValueId,
    tensor_ty: TensorType,
    values: Vec<f32>,
    is_resource: bool,
    fallback_key: &str,
) -> bool {
    let store_key = module.values[res_val]
        .ssa_name
        .clone()
        .unwrap_or_else(|| fallback_key.to_string());
    let inline_store_copy =
        (!is_resource && values.len() <= INLINE_WEIGHT_PROMOTION_THRESHOLD).then(|| values.clone());

    let Ok(new_val_attr) = module.tensor_store.write_f32_constant(
        &store_key,
        None,
        tensor_ty.clone(),
        values,
        ConstantWriteOptions {
            force_tensor_ref: is_resource,
            allow_overwrite_existing: false,
        },
    ) else {
        return false;
    };
    if let Some(inline_vals) = inline_store_copy
        && matches!(new_val_attr, Attribute::DenseElements { .. })
        && (module.tensor_store.get(&store_key).is_none()
            || module.tensor_store.can_overwrite_in_place(&store_key))
    {
        let _ = module.tensor_store.try_insert(TensorEntry::from_f32(
            store_key,
            tensor_ty,
            inline_vals,
        ));
    }

    let mut attrs = IndexMap::new();
    attrs.insert("value".to_string(), new_val_attr);

    module.clear_operands(op_id);
    let op_mut = &mut module.ops[op_id];
    op_mut.name = OpName::new("stablehlo", "constant");
    op_mut.attributes = attrs;
    true
}

fn finalize_merge_pass(
    module: &mut Module,
    pass_name: &str,
    modified: usize,
) -> Result<PassResult> {
    let removed = if modified > 0 {
        DeadCodeEliminationPass::ssa_only().run(module)?.ops_removed
    } else {
        0
    };

    Ok(PassResult {
        pass_name: pass_name.to_string(),
        changed: modified > 0 || removed > 0,
        ops_removed: removed,
        ops_modified: modified,
        ops_created: 0,
    })
}

fn resolve_const_operand(
    module: &Module,
    val_id: ValueId,
    num_elems: usize,
) -> Option<(Vec<f32>, bool)> {
    let ValueDef::OpResult { op: op_id, .. } = module.values[val_id].def else {
        return None;
    };
    let op = module.ops.get(op_id)?;
    if !op.is_op("stablehlo", "constant") {
        return None;
    }
    let attr = op.attributes.get("value")?;
    let is_res = matches!(attr, Attribute::TensorRef { .. });
    let vals = module.tensor_store.resolve_f32_attr(attr, num_elems)?;
    Some((vals, is_res))
}

fn apply_dare_pruning(delta: &[f32], drop_rate: f32) -> Vec<f32> {
    let p = drop_rate.clamp(0.0, 0.99);
    if p <= 1e-6 || delta.is_empty() {
        return delta.to_vec();
    }
    let drop_count = ((delta.len() as f32) * p).floor() as usize;
    if drop_count == 0 {
        return delta.to_vec();
    }
    let mut indexed: Vec<(usize, f32)> = delta
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v.abs()))
        .collect();
    indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    let rescale = 1.0_f32 / (1.0_f32 - p);
    let mut out = delta.to_vec();
    for (rank, &(idx, _)) in indexed.iter().enumerate() {
        if rank < drop_count {
            out[idx] = 0.0;
        } else {
            out[idx] *= rescale;
        }
    }
    out
}

/// Model Merging algorithms on two equal-length `f32` weight slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeMethod {
    /// `(1 - t) * a + t * b`
    Linear,
    /// Spherical Linear Interpolation (SLERP)
    Slerp,
    /// TIES-Merging (Trim, Elect Sign, Disjoint Merge)
    Ties,
}

pub fn merge_f32_tensors(a: &[f32], b: &[f32], method: MergeMethod, t: f32) -> Vec<f32> {
    let len = a.len().min(b.len());
    match method {
        MergeMethod::Linear => (0..len).map(|i| (1.0 - t) * a[i] + t * b[i]).collect(),
        MergeMethod::Slerp => {
            let norm_a: f32 = a.iter().take(len).map(|x| x * x).sum::<f32>().sqrt();
            let norm_b: f32 = b.iter().take(len).map(|x| x * x).sum::<f32>().sqrt();
            if norm_a < 1e-8 || norm_b < 1e-8 {
                return merge_f32_tensors(a, b, MergeMethod::Linear, t);
            }
            let dot: f32 = (0..len).map(|i| (a[i] / norm_a) * (b[i] / norm_b)).sum();
            let dot_clamped = dot.clamp(-0.9995, 0.9995);
            let omega = dot_clamped.acos();
            let sin_omega = omega.sin();
            if sin_omega.abs() < 1e-6 {
                return merge_f32_tensors(a, b, MergeMethod::Linear, t);
            }
            let coeff_a = ((1.0 - t) * omega).sin() / sin_omega;
            let coeff_b = (t * omega).sin() / sin_omega;
            (0..len).map(|i| coeff_a * a[i] + coeff_b * b[i]).collect()
        }
        MergeMethod::Ties => (0..len)
            .map(|i| {
                let va = a[i];
                let vb = b[i];
                let elected_sign = ((1.0 - t) * va + t * vb).signum();
                let mut sum = 0.0f32;
                let mut weight_sum = 0.0f32;
                if va.signum() == elected_sign || va == 0.0 {
                    sum += (1.0 - t) * va;
                    weight_sum += 1.0 - t;
                }
                if vb.signum() == elected_sign || vb == 0.0 {
                    sum += t * vb;
                    weight_sum += t;
                }
                if weight_sum > 0.0 {
                    sum / weight_sum
                } else {
                    (1.0 - t) * va + t * vb
                }
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DType, parse_mlir};

    fn find_op_by_result_name(module: &Module, name: &str) -> (OpId, ValueId) {
        for (op_id, op) in &module.ops {
            if let Some(&res_val) = op.results.first()
                && module.values[res_val].ssa_name.as_deref() == Some(name)
            {
                return (op_id, res_val);
            }
        }
        panic!("expected op with result name %{name}");
    }

    fn stored_f32(module: &Module, key: &str) -> Vec<f32> {
        module
            .tensor_store
            .get(key)
            .and_then(|e| e.to_f32_vec().ok())
            .unwrap_or_else(|| panic!("expected f32 tensor entry '{key}' in store"))
    }

    #[test]
    fn pairwise_merge_rewrites_dense_constants_and_prunes_donors() {
        let mlir = r#"
module @pairwise_dense {
  func.func @main() -> tensor<2xf32> {
    %a = stablehlo.constant dense<[1.0, 3.0]> : tensor<2xf32>
    %b = stablehlo.constant dense<[5.0, 7.0]> : tensor<2xf32>
    %m = stablehlo.custom_call %a, %b {call_target_name = "castforge.merge"}
      : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    func.return %m : tensor<2xf32>
  }
}
"#;
        let mut module = parse_mlir(mlir).expect("parse pairwise_dense");
        let res = PairwiseMergeWeightsPass {
            method: MergeMethod::Linear,
            t: 0.5,
        }
        .run(&mut module)
        .expect("run PairwiseMergeWeightsPass");

        assert_eq!(res.pass_name, "merge-weights");
        assert!(res.changed);
        assert_eq!(res.ops_modified, 1);
        assert_eq!(res.ops_removed, 2);

        let (op_id, _) = find_op_by_result_name(&module, "m");
        let op = &module.ops[op_id];
        assert!(op.is_op("stablehlo", "constant"));
        assert!(op.operands.is_empty());
        assert!(matches!(
            op.attributes.get("value"),
            Some(Attribute::DenseElements { .. })
        ));

        assert_eq!(stored_f32(&module, "m"), vec![3.0, 5.0]);
    }

    #[test]
    fn task_vectors_rewrites_dense_constants_and_prunes_donors() {
        let mlir = r#"
module @task_dense {
  func.func @main() -> tensor<2xf32> {
    %base = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
    %ft = stablehlo.constant dense<[3.0, 6.0]> : tensor<2xf32>
    %out = stablehlo.custom_call %base, %ft {call_target_name = "castforge.task_arithmetic"}
      : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    func.return %out : tensor<2xf32>
  }
}
"#;
        let mut module = parse_mlir(mlir).expect("parse task_dense");
        let res = MergeTaskVectorsPass {
            lambda: 0.5,
            drop_rate: 0.0,
        }
        .run(&mut module)
        .expect("run MergeTaskVectorsPass");

        assert_eq!(res.pass_name, "merge-task-vectors");
        assert!(res.changed);
        assert_eq!(res.ops_modified, 1);
        assert_eq!(res.ops_removed, 2);

        let (op_id, _) = find_op_by_result_name(&module, "out");
        let op = &module.ops[op_id];
        assert!(op.is_op("stablehlo", "constant"));
        assert!(matches!(
            op.attributes.get("value"),
            Some(Attribute::DenseElements { .. })
        ));

        assert_eq!(stored_f32(&module, "out"), vec![2.0, 4.0]);
    }

    #[test]
    fn pairwise_and_task_passes_preserve_tensor_ref_when_any_operand_is_resource() {
        let ty = TensorType::static_shape(&[2], DType::F32);

        let pairwise_mlir = r#"
module @pairwise_res {
  func.func @main() -> tensor<2xf32> {
    %a = stablehlo.constant dense<[0.0, 0.0]> : tensor<2xf32>
    %b = stablehlo.constant dense<[4.0, 8.0]> : tensor<2xf32>
    %m = stablehlo.custom_call %a, %b {call_target_name = "castforge.merge"}
      : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    func.return %m : tensor<2xf32>
  }
}
"#;
        let mut pairwise_mod = parse_mlir(pairwise_mlir).expect("parse pairwise_res");
        pairwise_mod.tensor_store.insert(TensorEntry::from_f32(
            "res_a".to_string(),
            ty.clone(),
            vec![2.0, 6.0],
        ));
        let (a_op, _) = find_op_by_result_name(&pairwise_mod, "a");
        pairwise_mod.ops[a_op].attributes.insert(
            "value".to_string(),
            Attribute::TensorRef {
                key: "res_a".to_string(),
                ty: ty.clone(),
            },
        );

        let res = PairwiseMergeWeightsPass {
            method: MergeMethod::Linear,
            t: 0.5,
        }
        .run(&mut pairwise_mod)
        .expect("run pairwise on TensorRef");
        assert!(res.changed);

        let (m_op, _) = find_op_by_result_name(&pairwise_mod, "m");
        match pairwise_mod.ops[m_op].attributes.get("value") {
            Some(Attribute::TensorRef { key, .. }) => assert_eq!(key, "m"),
            other => panic!("expected TensorRef for pairwise merge, got {other:?}"),
        }
        assert_eq!(stored_f32(&pairwise_mod, "m"), vec![3.0, 7.0]);

        let task_mlir = r#"
module @task_res {
  func.func @main() -> tensor<2xf32> {
    %base = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
    %ft = stablehlo.constant dense<[0.0, 0.0]> : tensor<2xf32>
    %out = stablehlo.custom_call %base, %ft {call_target_name = "castforge.task_arithmetic"}
      : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    func.return %out : tensor<2xf32>
  }
}
"#;
        let mut task_mod = parse_mlir(task_mlir).expect("parse task_res");
        task_mod.tensor_store.insert(TensorEntry::from_f32(
            "res_ft".to_string(),
            ty.clone(),
            vec![5.0, 10.0],
        ));
        let (ft_op, _) = find_op_by_result_name(&task_mod, "ft");
        task_mod.ops[ft_op].attributes.insert(
            "value".to_string(),
            Attribute::TensorRef {
                key: "res_ft".to_string(),
                ty,
            },
        );

        let res = MergeTaskVectorsPass {
            lambda: 0.5,
            drop_rate: 0.0,
        }
        .run(&mut task_mod)
        .expect("run task vectors on TensorRef");
        assert!(res.changed);

        let (out_op, _) = find_op_by_result_name(&task_mod, "out");
        match task_mod.ops[out_op].attributes.get("value") {
            Some(Attribute::TensorRef { key, .. }) => assert_eq!(key, "out"),
            other => panic!("expected TensorRef for task merge, got {other:?}"),
        }
        assert_eq!(stored_f32(&task_mod, "out"), vec![3.0, 6.0]);
    }

    #[test]
    fn unnamed_results_use_distinct_fallback_store_keys() {
        let pairwise_mlir = r#"
module @pairwise_unnamed {
  func.func @main() -> tensor<2xf32> {
    %a = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
    %b = stablehlo.constant dense<[3.0, 4.0]> : tensor<2xf32>
    %m = stablehlo.custom_call %a, %b {call_target_name = "castforge.merge"}
      : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    func.return %m : tensor<2xf32>
  }
}
"#;
        let mut pairwise_mod = parse_mlir(pairwise_mlir).expect("parse pairwise_unnamed");
        let (_, m_val) = find_op_by_result_name(&pairwise_mod, "m");
        pairwise_mod.values[m_val].ssa_name = None;

        PairwiseMergeWeightsPass {
            method: MergeMethod::Linear,
            t: 0.5,
        }
        .run(&mut pairwise_mod)
        .expect("run pairwise unnamed");
        assert_eq!(stored_f32(&pairwise_mod, "merged_weight"), vec![2.0, 3.0]);

        let task_mlir = r#"
module @task_unnamed {
  func.func @main() -> tensor<2xf32> {
    %base = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
    %ft = stablehlo.constant dense<[3.0, 6.0]> : tensor<2xf32>
    %out = stablehlo.custom_call %base, %ft {call_target_name = "castforge.task_arithmetic"}
      : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    func.return %out : tensor<2xf32>
  }
}
"#;
        let mut task_mod = parse_mlir(task_mlir).expect("parse task_unnamed");
        let (_, out_val) = find_op_by_result_name(&task_mod, "out");
        task_mod.values[out_val].ssa_name = None;

        MergeTaskVectorsPass {
            lambda: 1.0,
            drop_rate: 0.0,
        }
        .run(&mut task_mod)
        .expect("run task unnamed");
        assert_eq!(stored_f32(&task_mod, "task_weight"), vec![3.0, 6.0]);
    }

    #[test]
    fn non_constant_operands_are_skipped_without_running_dce() {
        let pairwise_mlir = r#"
module @pairwise_skip {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    %dead = stablehlo.constant dense<[9.0, 9.0]> : tensor<2xf32>
    %w = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
    %m = stablehlo.custom_call %x, %w {call_target_name = "castforge.merge"}
      : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    func.return %m : tensor<2xf32>
  }
}
"#;
        let mut pairwise_mod = parse_mlir(pairwise_mlir).expect("parse pairwise_skip");
        let res = PairwiseMergeWeightsPass {
            method: MergeMethod::Linear,
            t: 0.5,
        }
        .run(&mut pairwise_mod)
        .expect("run pairwise skip");
        assert!(!res.changed);
        assert_eq!(res.ops_modified, 0);
        assert_eq!(res.ops_removed, 0);
        let (m_op, _) = find_op_by_result_name(&pairwise_mod, "m");
        assert!(pairwise_mod.ops[m_op].is_op("stablehlo", "custom_call"));
        assert!(
            pairwise_mod
                .ops
                .contains_key(find_op_by_result_name(&pairwise_mod, "dead").0)
        );

        let task_mlir = r#"
module @task_skip {
  func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
    %dead = stablehlo.constant dense<[9.0, 9.0]> : tensor<2xf32>
    %base = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>
    %out = stablehlo.custom_call %base, %x {call_target_name = "castforge.task_arithmetic"}
      : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
    func.return %out : tensor<2xf32>
  }
}
"#;
        let mut task_mod = parse_mlir(task_mlir).expect("parse task_skip");
        let res = MergeTaskVectorsPass::default()
            .run(&mut task_mod)
            .expect("run task skip");
        assert!(!res.changed);
        assert_eq!(res.ops_modified, 0);
        assert_eq!(res.ops_removed, 0);
        let (out_op, _) = find_op_by_result_name(&task_mod, "out");
        assert!(task_mod.ops[out_op].is_op("stablehlo", "custom_call"));
        assert!(
            task_mod
                .ops
                .contains_key(find_op_by_result_name(&task_mod, "dead").0)
        );
    }
}
