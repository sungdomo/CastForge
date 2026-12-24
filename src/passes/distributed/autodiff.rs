//! Submodule `autodiff` of `shard_distributed`.

use crate::ir::{
    Attribute, BlockId, DType, Dim, Location, Module, OpId, OpName, Operation, TensorType, Type,
    Value, ValueDef, ValueId, format_dense_f32_literal,
};
use crate::passes::{Pass, PassResult};
use crate::stablehlo::StableHloOp;
use anyhow::Result;
use indexmap::IndexMap;
use smallvec::SmallVec;
use std::collections::HashMap;

/// Reverse-Mode Automatic Differentiation Pass (`autodiff`).
pub struct AutodiffPass {
    pub learning_rate: f32,
    pub optimizer: String,
    pub weight_decay: f32,
}

impl Default for AutodiffPass {
    fn default() -> Self {
        Self {
            learning_rate: 0.0,
            optimizer: "sgd".to_string(),
            weight_decay: 0.01,
        }
    }
}

impl Pass for AutodiffPass {
    fn name(&self) -> &'static str {
        "autodiff"
    }

    fn description(&self) -> &'static str {
        "Synthesizes reverse-mode VJP gradient ops in StableHLO (with SGD or AdamW optimizer step)"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let mut created = 0usize;
        let mut modified = 0usize;

        for fn_id in module.functions() {
            let Some(reg_id) = module.ops[fn_id].regions.first().copied() else {
                continue;
            };
            let Some(block_id) = module.regions[reg_id].blocks.first().copied() else {
                continue;
            };
            let forward_ops = module.block_ops(block_id);
            let Some(&ret_op_id) = forward_ops
                .iter()
                .find(|&&id| module.ops[id].is_op("func", "return"))
            else {
                continue;
            };
            let Some(&ret_val) = module.ops[ret_op_id].operands.first() else {
                continue;
            };
            let ret_ty = module.values[ret_val].ty.clone();

            let seed_grad = insert_splat_const_before(module, block_id, ret_op_id, &ret_ty, 1.0);
            created += 1;

            let mut grads: HashMap<ValueId, ValueId> = HashMap::new();
            grads.insert(ret_val, seed_grad);

            for &op_id in forward_ops.iter().rev() {
                if op_id == ret_op_id {
                    continue;
                }
                let Some(op) = module.ops.get(op_id).cloned() else {
                    continue;
                };
                let Some(&out_val) = op.results.first() else {
                    continue;
                };
                let Some(&dy) = grads.get(&out_val) else {
                    continue;
                };
                let out_ty = module.values[out_val].ty.clone();

                let Some(hlo) = StableHloOp::from_op(&op) else {
                    continue;
                };

                match hlo {
                    StableHloOp::Add { lhs, rhs, .. } => {
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            lhs,
                            dy,
                            &mut created,
                        );
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            rhs,
                            dy,
                            &mut created,
                        );
                    }
                    StableHloOp::Subtract { lhs, rhs, .. } => {
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            lhs,
                            dy,
                            &mut created,
                        );
                        let zero =
                            insert_splat_const_before(module, block_id, ret_op_id, &out_ty, 0.0);
                        let neg_dy = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "subtract"),
                            &[zero, dy],
                            IndexMap::new(),
                            out_ty,
                        );
                        created += 2;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            rhs,
                            neg_dy,
                            &mut created,
                        );
                    }
                    StableHloOp::Multiply { lhs, rhs, .. } => {
                        let dlhs = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[dy, rhs],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let drhs = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[dy, lhs],
                            IndexMap::new(),
                            out_ty,
                        );
                        created += 2;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            lhs,
                            dlhs,
                            &mut created,
                        );
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            rhs,
                            drhs,
                            &mut created,
                        );
                    }
                    StableHloOp::Divide { lhs, rhs, .. } => {
                        let dlhs = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "divide"),
                            &[dy, rhs],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        // drhs = -dy * (lhs / rhs) / rhs = -dlhs * out_val
                        let prod = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[dlhs, out_val],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let drhs = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "negate"),
                            &[prod],
                            IndexMap::new(),
                            out_ty,
                        );
                        created += 3;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            lhs,
                            dlhs,
                            &mut created,
                        );
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            rhs,
                            drhs,
                            &mut created,
                        );
                    }
                    StableHloOp::Tanh { operand, .. } => {
                        let one =
                            insert_splat_const_before(module, block_id, ret_op_id, &out_ty, 1.0);
                        let y_sq = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[out_val, out_val],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let dtanh = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "subtract"),
                            &[one, y_sq],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let dx = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[dy, dtanh],
                            IndexMap::new(),
                            out_ty,
                        );
                        created += 4;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            dx,
                            &mut created,
                        );
                    }
                    StableHloOp::Exp { operand, .. } => {
                        let dx = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[dy, out_val],
                            IndexMap::new(),
                            out_ty,
                        );
                        created += 1;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            dx,
                            &mut created,
                        );
                    }
                    StableHloOp::Log { operand, .. } => {
                        let dx = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "divide"),
                            &[dy, operand],
                            IndexMap::new(),
                            out_ty,
                        );
                        created += 1;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            dx,
                            &mut created,
                        );
                    }
                    StableHloOp::Sqrt { operand, .. } => {
                        let half =
                            insert_splat_const_before(module, block_id, ret_op_id, &out_ty, 0.5);
                        let num = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[dy, half],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let dx = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "divide"),
                            &[num, out_val],
                            IndexMap::new(),
                            out_ty,
                        );
                        created += 3;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            dx,
                            &mut created,
                        );
                    }
                    StableHloOp::Rsqrt { operand, .. } => {
                        let neg_half =
                            insert_splat_const_before(module, block_id, ret_op_id, &out_ty, -0.5);
                        let y2 = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[out_val, out_val],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let y3 = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[y2, out_val],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let sc = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[neg_half, y3],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let dx = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[dy, sc],
                            IndexMap::new(),
                            out_ty,
                        );
                        created += 5;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            dx,
                            &mut created,
                        );
                    }
                    StableHloOp::Sine { operand, .. } => {
                        let c = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "cosine"),
                            &[operand],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let dx = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[dy, c],
                            IndexMap::new(),
                            out_ty,
                        );
                        created += 2;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            dx,
                            &mut created,
                        );
                    }
                    StableHloOp::Cosine { operand, .. } => {
                        let s = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "sine"),
                            &[operand],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let prod = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[dy, s],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let dx = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "negate"),
                            &[prod],
                            IndexMap::new(),
                            out_ty,
                        );
                        created += 3;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            dx,
                            &mut created,
                        );
                    }
                    StableHloOp::Negate { operand, .. } => {
                        let dx = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "negate"),
                            &[dy],
                            IndexMap::new(),
                            out_ty,
                        );
                        created += 1;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            dx,
                            &mut created,
                        );
                    }
                    StableHloOp::Logistic { operand, .. } => {
                        let one =
                            insert_splat_const_before(module, block_id, ret_op_id, &out_ty, 1.0);
                        let one_minus_y = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "subtract"),
                            &[one, out_val],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let dsig = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[out_val, one_minus_y],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let dx = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[dy, dsig],
                            IndexMap::new(),
                            out_ty,
                        );
                        created += 4;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            dx,
                            &mut created,
                        );
                    }
                    StableHloOp::Maximum { lhs, rhs, .. }
                    | StableHloOp::Minimum { lhs, rhs, .. } => {
                        let is_max = op.name.name == "maximum";
                        let pred_dims = module.values[out_val]
                            .ty
                            .as_tensor()
                            .map(|t| t.shape.clone())
                            .unwrap_or_default();
                        let pred_ty = Type::Tensor(TensorType {
                            shape: pred_dims,
                            dtype: DType::I1,
                            encoding: None,
                        });
                        let mut cmp_attrs = IndexMap::new();
                        cmp_attrs.insert(
                            "comparison_direction".to_string(),
                            Attribute::String(if is_max { "GT" } else { "LT" }.to_string()),
                        );
                        let mask = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "compare"),
                            &[lhs, rhs],
                            cmp_attrs,
                            pred_ty,
                        );
                        let zero =
                            insert_splat_const_before(module, block_id, ret_op_id, &out_ty, 0.0);
                        let dlhs = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "select"),
                            &[mask, dy, zero],
                            IndexMap::new(),
                            out_ty.clone(),
                        );
                        let drhs = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "select"),
                            &[mask, zero, dy],
                            IndexMap::new(),
                            out_ty,
                        );
                        created += 4;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            lhs,
                            dlhs,
                            &mut created,
                        );
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            rhs,
                            drhs,
                            &mut created,
                        );
                    }
                    StableHloOp::Gather {
                        operand,
                        start_indices,
                        ..
                    } => {
                        let tbl_ty = module.values[operand].ty.clone();
                        let zero_tbl =
                            insert_splat_const_before(module, block_id, ret_op_id, &tbl_ty, 0.0);
                        let dtbl = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "scatter"),
                            &[zero_tbl, start_indices, dy],
                            IndexMap::new(),
                            tbl_ty,
                        );
                        created += 2;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            dtbl,
                            &mut created,
                        );
                    }
                    StableHloOp::BroadcastInDim {
                        operand,
                        broadcast_dimensions,
                        ..
                    } => {
                        let contrib = reduce_for_broadcast_dims(
                            module,
                            block_id,
                            ret_op_id,
                            operand,
                            dy,
                            &broadcast_dimensions,
                            &mut created,
                        );
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            contrib,
                            &mut created,
                        );
                    }
                    StableHloOp::Reshape { operand, .. } => {
                        let in_ty = module.values[operand].ty.clone();
                        let dx = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "reshape"),
                            &[dy],
                            IndexMap::new(),
                            in_ty,
                        );
                        created += 1;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            dx,
                            &mut created,
                        );
                    }
                    StableHloOp::Transpose {
                        operand,
                        permutation,
                        ..
                    } => {
                        let in_ty = module.values[operand].ty.clone();
                        let mut inv_perm = vec![0i64; permutation.len()];
                        for (dst, &src) in permutation.iter().enumerate() {
                            if (src as usize) < inv_perm.len() {
                                inv_perm[src as usize] = dst as i64;
                            }
                        }
                        let mut t_attrs = IndexMap::new();
                        t_attrs.insert(
                            "permutation".to_string(),
                            Attribute::DenseIntArray(inv_perm),
                        );
                        let dx = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "transpose"),
                            &[dy],
                            t_attrs,
                            in_ty,
                        );
                        created += 1;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            dx,
                            &mut created,
                        );
                    }
                    StableHloOp::DotGeneral {
                        lhs,
                        rhs,
                        dimension_numbers: dims,
                        ..
                    } => {
                        let lhs_ty = module.values[lhs].ty.clone();
                        let rhs_ty = module.values[rhs].ty.clone();
                        let lhs_dims = tensor_dims(&lhs_ty);
                        let rhs_dims = tensor_dims(&rhs_ty);
                        if lhs_dims.len() == 2 && rhs_dims.len() == 2 {
                            let lhs_dt = lhs_ty
                                .as_tensor()
                                .map(|t| t.dtype.clone())
                                .unwrap_or(DType::F32);
                            let rhs_dt = rhs_ty
                                .as_tensor()
                                .map(|t| t.dtype.clone())
                                .unwrap_or(DType::F32);
                            let mut t_attrs = IndexMap::new();
                            t_attrs.insert(
                                "permutation".to_string(),
                                Attribute::DenseIntArray(vec![1, 0]),
                            );
                            let rhs_transposed = dims.rhs_contracting_dimensions == [1];
                            let (dlhs, drhs) = if rhs_transposed {
                                let dlhs = insert_vjp_op(
                                    module,
                                    block_id,
                                    ret_op_id,
                                    OpName::new("stablehlo", "dot_general"),
                                    &[dy, rhs],
                                    dot_2d_attrs(),
                                    lhs_ty,
                                );
                                let dy_dims = tensor_dims(&out_ty);
                                let dyt_ty = Type::Tensor(TensorType {
                                    shape: vec![Dim::Static(dy_dims[1]), Dim::Static(dy_dims[0])],
                                    dtype: rhs_dt,
                                    encoding: None,
                                });
                                let dyt = insert_vjp_op(
                                    module,
                                    block_id,
                                    ret_op_id,
                                    OpName::new("stablehlo", "transpose"),
                                    &[dy],
                                    t_attrs,
                                    dyt_ty,
                                );
                                let drhs = insert_vjp_op(
                                    module,
                                    block_id,
                                    ret_op_id,
                                    OpName::new("stablehlo", "dot_general"),
                                    &[dyt, lhs],
                                    dot_2d_attrs(),
                                    rhs_ty,
                                );
                                created += 3;
                                (dlhs, drhs)
                            } else {
                                let bt_ty = Type::Tensor(TensorType {
                                    shape: vec![Dim::Static(rhs_dims[1]), Dim::Static(rhs_dims[0])],
                                    dtype: rhs_dt,
                                    encoding: None,
                                });
                                let bt = insert_vjp_op(
                                    module,
                                    block_id,
                                    ret_op_id,
                                    OpName::new("stablehlo", "transpose"),
                                    &[rhs],
                                    t_attrs.clone(),
                                    bt_ty,
                                );
                                let dlhs = insert_vjp_op(
                                    module,
                                    block_id,
                                    ret_op_id,
                                    OpName::new("stablehlo", "dot_general"),
                                    &[dy, bt],
                                    dot_2d_attrs(),
                                    lhs_ty,
                                );

                                let at_ty = Type::Tensor(TensorType {
                                    shape: vec![Dim::Static(lhs_dims[1]), Dim::Static(lhs_dims[0])],
                                    dtype: lhs_dt,
                                    encoding: None,
                                });
                                let at = insert_vjp_op(
                                    module,
                                    block_id,
                                    ret_op_id,
                                    OpName::new("stablehlo", "transpose"),
                                    &[lhs],
                                    t_attrs,
                                    at_ty,
                                );
                                let drhs = insert_vjp_op(
                                    module,
                                    block_id,
                                    ret_op_id,
                                    OpName::new("stablehlo", "dot_general"),
                                    &[at, dy],
                                    dot_2d_attrs(),
                                    rhs_ty,
                                );
                                created += 4;
                                (dlhs, drhs)
                            };
                            accumulate_grad(
                                module,
                                block_id,
                                ret_op_id,
                                &mut grads,
                                lhs,
                                dlhs,
                                &mut created,
                            );
                            accumulate_grad(
                                module,
                                block_id,
                                ret_op_id,
                                &mut grads,
                                rhs,
                                drhs,
                                &mut created,
                            );
                        }
                    }
                    StableHloOp::Reduce {
                        inputs,
                        dimensions,
                        reducer_op,
                        ..
                    } if reducer_op.as_deref() == Some("stablehlo.add")
                        && let Some(&operand) = inputs.first() =>
                    {
                        let opnd_ty = module.values[operand].ty.clone();
                        let rank = opnd_ty.as_tensor().map(|t| t.rank()).unwrap_or(0);
                        let bcast_dims: Vec<i64> = (0..rank as i64)
                            .filter(|ax| !dimensions.contains(ax))
                            .collect();
                        let mut b_attrs = IndexMap::new();
                        b_attrs.insert(
                            "broadcast_dimensions".to_string(),
                            Attribute::DenseIntArray(bcast_dims),
                        );
                        let grad_in = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "broadcast_in_dim"),
                            &[dy],
                            b_attrs,
                            opnd_ty,
                        );
                        created += 1;
                        accumulate_grad(
                            module,
                            block_id,
                            ret_op_id,
                            &mut grads,
                            operand,
                            grad_in,
                            &mut created,
                        );
                    }
                    _ => {}
                }
            }

            let block_args = module.blocks[block_id].arguments.clone();
            let exact_arg = block_args
                .iter()
                .rev()
                .copied()
                .find(|&arg| grads.contains_key(&arg) && module.values[arg].ty == ret_ty);
            let target_arg = exact_arg.or_else(|| {
                block_args
                    .iter()
                    .rev()
                    .copied()
                    .find(|&arg| grads.contains_key(&arg))
            });

            if let Some(arg_val) = target_arg
                && let Some(&grad_val) = grads.get(&arg_val)
            {
                let grad_ty = module.values[arg_val].ty.clone();
                let new_ret = if self.learning_rate > 0.0 {
                    let is_adamw = self.optimizer.eq_ignore_ascii_case("adamw");
                    let base_param = if is_adamw && self.weight_decay > 0.0 {
                        let decay_factor = (1.0 - self.learning_rate * self.weight_decay).max(0.0);
                        let wd_c = insert_splat_const_before(
                            module,
                            block_id,
                            ret_op_id,
                            &grad_ty,
                            decay_factor,
                        );
                        let decayed = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[arg_val, wd_c],
                            IndexMap::new(),
                            grad_ty.clone(),
                        );
                        created += 2;
                        decayed
                    } else {
                        arg_val
                    };
                    let eff_grad = if is_adamw {
                        let g2 = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[grad_val, grad_val],
                            IndexMap::new(),
                            grad_ty.clone(),
                        );
                        let eps_c =
                            insert_splat_const_before(module, block_id, ret_op_id, &grad_ty, 1e-8);
                        let v_eps = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "add"),
                            &[g2, eps_c],
                            IndexMap::new(),
                            grad_ty.clone(),
                        );
                        let inv_rms = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "rsqrt"),
                            &[v_eps],
                            IndexMap::new(),
                            grad_ty.clone(),
                        );
                        let norm_g = insert_vjp_op(
                            module,
                            block_id,
                            ret_op_id,
                            OpName::new("stablehlo", "multiply"),
                            &[grad_val, inv_rms],
                            IndexMap::new(),
                            grad_ty.clone(),
                        );
                        created += 5;
                        norm_g
                    } else {
                        grad_val
                    };
                    let lr_const = insert_splat_const_before(
                        module,
                        block_id,
                        ret_op_id,
                        &grad_ty,
                        self.learning_rate,
                    );
                    let step = insert_vjp_op(
                        module,
                        block_id,
                        ret_op_id,
                        OpName::new("stablehlo", "multiply"),
                        &[eff_grad, lr_const],
                        IndexMap::new(),
                        grad_ty.clone(),
                    );
                    let mut upd_attrs = IndexMap::new();
                    upd_attrs.insert(
                        "castforge.optimizer".to_string(),
                        Attribute::String(if is_adamw { "adamw" } else { "sgd" }.to_string()),
                    );
                    let updated = insert_vjp_op(
                        module,
                        block_id,
                        ret_op_id,
                        OpName::new("stablehlo", "subtract"),
                        &[base_param, step],
                        upd_attrs,
                        grad_ty.clone(),
                    );
                    created += 3;
                    updated
                } else {
                    grad_val
                };
                module.ops[ret_op_id].operands[0] = new_ret;
                if grad_ty != ret_ty
                    && let Some(Attribute::Type(crate::ir::Type::Function { inputs, .. })) =
                        module.ops[fn_id].attributes.get("function_type").cloned()
                {
                    module.ops[fn_id].attributes.insert(
                        "function_type".to_string(),
                        Attribute::Type(crate::ir::Type::Function {
                            inputs,
                            results: vec![grad_ty],
                        }),
                    );
                }
                modified += 1;
            }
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

fn dot_2d_attrs() -> IndexMap<String, Attribute> {
    let mut attrs = IndexMap::new();
    attrs.insert(
        "lhs_contracting_dimensions".to_string(),
        Attribute::DenseIntArray(vec![1]),
    );
    attrs.insert(
        "rhs_contracting_dimensions".to_string(),
        Attribute::DenseIntArray(vec![0]),
    );
    attrs
}

fn tensor_dims(ty: &Type) -> Vec<i64> {
    ty.as_tensor()
        .map(|t| {
            t.shape
                .iter()
                .map(|d| match d {
                    Dim::Static(n) if *n > 0 => *n,
                    _ => 1,
                })
                .collect()
        })
        .unwrap_or_default()
}

fn accumulate_grad(
    module: &mut Module,
    block_id: BlockId,
    before_op: OpId,
    grads: &mut HashMap<ValueId, ValueId>,
    target: ValueId,
    mut contrib: ValueId,
    created: &mut usize,
) {
    let target_ty = module.values[target].ty.clone();
    let contrib_ty = module.values[contrib].ty.clone();
    if target_ty != contrib_ty {
        let Some(t_tens) = target_ty.as_tensor() else {
            return;
        };
        let Some(c_tens) = contrib_ty.as_tensor() else {
            return;
        };
        let t_dims = tensor_dims(&target_ty);
        let c_dims = tensor_dims(&contrib_ty);
        if c_dims.is_empty() || t_dims.len() > c_dims.len() {
            return;
        }
        let rank_diff = c_dims.len() - t_dims.len();
        let mut red_dims = Vec::new();
        for (ax, &cd) in c_dims.iter().enumerate() {
            if ax < rank_diff {
                red_dims.push(ax as i64);
            } else {
                let td = t_dims[ax - rank_diff];
                if td == 1 && cd > 1 {
                    red_dims.push(ax as i64);
                } else if td != cd {
                    return;
                }
            }
        }
        if !red_dims.is_empty() {
            let scalar_ty = Type::Tensor(TensorType::new(vec![], c_tens.dtype.clone()));
            let zero_init = insert_splat_const_before(module, block_id, before_op, &scalar_ty, 0.0);
            let mut r_attrs = IndexMap::new();
            r_attrs.insert(
                "reducer".to_string(),
                Attribute::String("stablehlo.add".to_string()),
            );
            r_attrs.insert("dimensions".to_string(), Attribute::DenseIntArray(red_dims));
            let reduced_dims: Vec<Dim> = c_dims
                .iter()
                .enumerate()
                .filter_map(|(ax, &d)| {
                    let is_red = if ax < rank_diff {
                        true
                    } else {
                        t_dims[ax - rank_diff] == 1 && d > 1
                    };
                    if is_red { None } else { Some(Dim::Static(d)) }
                })
                .collect();
            let red_ty = if reduced_dims == t_tens.shape {
                target_ty.clone()
            } else {
                Type::Tensor(TensorType::new(reduced_dims, t_tens.dtype.clone()))
            };
            let red_val = insert_vjp_op(
                module,
                block_id,
                before_op,
                OpName::new("stablehlo", "reduce"),
                &[contrib, zero_init],
                r_attrs,
                red_ty.clone(),
            );
            *created += 2;
            contrib = if red_ty != target_ty {
                let r_val = insert_vjp_op(
                    module,
                    block_id,
                    before_op,
                    OpName::new("stablehlo", "reshape"),
                    &[red_val],
                    IndexMap::new(),
                    target_ty.clone(),
                );
                *created += 1;
                r_val
            } else {
                red_val
            };
        } else {
            return;
        }
    }
    if let Some(&existing) = grads.get(&target) {
        let sum = insert_vjp_op(
            module,
            block_id,
            before_op,
            OpName::new("stablehlo", "add"),
            &[existing, contrib],
            IndexMap::new(),
            target_ty,
        );
        *created += 1;
        grads.insert(target, sum);
    } else {
        grads.insert(target, contrib);
    }
}

fn insert_splat_const_before(
    module: &mut Module,
    block_id: BlockId,
    before_op: OpId,
    ty: &Type,
    val: f32,
) -> ValueId {
    let dims = tensor_dims(ty);
    let dim_objs: Vec<Dim> = dims.iter().map(|&d| Dim::Static(d)).collect();
    let num_elems: usize = dims.iter().map(|&d| d.max(1) as usize).product::<usize>();
    let lit = format_dense_f32_literal(&vec![val; num_elems.max(1)], &dim_objs);
    let tensor_ty = ty
        .as_tensor()
        .cloned()
        .unwrap_or_else(|| TensorType::new(dim_objs, DType::F32));
    let mut attrs = IndexMap::new();
    attrs.insert(
        "value".to_string(),
        Attribute::DenseElements {
            ty: tensor_ty,
            raw_literal: lit,
        },
    );
    insert_vjp_op(
        module,
        block_id,
        before_op,
        OpName::new("stablehlo", "constant"),
        &[],
        attrs,
        ty.clone(),
    )
}

fn insert_vjp_op(
    module: &mut Module,
    block_id: BlockId,
    before_op: OpId,
    name: OpName,
    operands: &[ValueId],
    mut attrs: IndexMap<String, Attribute>,
    out_ty: Type,
) -> ValueId {
    if name.name != "constant" {
        attrs.insert(
            "autodiff_role".to_string(),
            Attribute::String("vjp_grad".to_string()),
        );
    }
    let new_op_id = module.ops.insert_with_key(|id| Operation {
        id,
        name,
        operands: SmallVec::from_slice(operands),
        results: SmallVec::new(),
        attributes: attrs,
        regions: Vec::new(),
        custom_syntax: true,
        location: Location::Unknown,
    });
    let val_id = module.values.insert_with_key(|id| Value {
        id,
        ssa_name: None,
        ty: out_ty,
        def: ValueDef::OpResult {
            op: new_op_id,
            index: 0,
        },
    });
    module.ops[new_op_id].results.push(val_id);

    let block_ops = &mut module.blocks[block_id].ops;
    if let Some(pos) = block_ops.iter().position(|&id| id == before_op) {
        block_ops.insert(pos, new_op_id);
    } else {
        block_ops.push(new_op_id);
    }
    val_id
}

fn reduce_for_broadcast_dims(
    module: &mut Module,
    block_id: BlockId,
    before_op: OpId,
    operand: ValueId,
    dy: ValueId,
    broadcast_dimensions: &[i64],
    created: &mut usize,
) -> ValueId {
    let in_ty = module.values[operand].ty.clone();
    let out_ty = module.values[dy].ty.clone();
    let (Some(in_tens), Some(out_tens)) = (in_ty.as_tensor().cloned(), out_ty.as_tensor().cloned())
    else {
        return dy;
    };
    let in_dims = tensor_dims(&in_ty);
    let out_dims = tensor_dims(&out_ty);
    if in_dims == out_dims {
        return dy;
    }

    let mut red_dims = Vec::new();
    let mut reduced_shape = Vec::new();
    for (ax, &od) in out_dims.iter().enumerate() {
        let ax_i64 = ax as i64;
        let mapped_in = broadcast_dimensions.iter().position(|&d| d == ax_i64);
        let should_reduce = match mapped_in {
            None => true,
            Some(in_ax) => in_dims.get(in_ax) == Some(&1) && od > 1,
        };
        if should_reduce {
            red_dims.push(ax_i64);
        } else {
            reduced_shape.push(Dim::Static(od));
        }
    }

    let mut cur = dy;
    if !red_dims.is_empty() {
        let scalar_ty = Type::Tensor(TensorType::new(vec![], out_tens.dtype));
        let zero_init = insert_splat_const_before(module, block_id, before_op, &scalar_ty, 0.0);
        let mut r_attrs = IndexMap::new();
        r_attrs.insert(
            "reducer".to_string(),
            Attribute::String("stablehlo.add".to_string()),
        );
        r_attrs.insert("dimensions".to_string(), Attribute::DenseIntArray(red_dims));
        let red_ty = if reduced_shape == in_tens.shape {
            in_ty.clone()
        } else {
            Type::Tensor(TensorType::new(
                reduced_shape.clone(),
                in_tens.dtype.clone(),
            ))
        };
        cur = insert_vjp_op(
            module,
            block_id,
            before_op,
            OpName::new("stablehlo", "reduce"),
            &[dy, zero_init],
            r_attrs,
            red_ty.clone(),
        );
        *created += 2;
        if red_ty == in_ty {
            return cur;
        }
    }

    if reduced_shape != in_tens.shape {
        let r_val = insert_vjp_op(
            module,
            block_id,
            before_op,
            OpName::new("stablehlo", "reshape"),
            &[cur],
            IndexMap::new(),
            in_ty,
        );
        *created += 1;
        return r_val;
    }
    cur
}
