//! Submodule `autodiff` of `shard_distributed`.

use crate::ir::{
    Attribute, BlockId, BlockRewriter, DType, Dim, Module, OpId, OpName, TensorStore, TensorType,
    Type, ValueId,
};
use crate::passes::{Pass, PassResult, rewriter_insert_op_before};
use crate::stablehlo::StableHloOp;
use anyhow::Result;
use indexmap::IndexMap;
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

            let mut builder = VjpBuilder::new(module, block_id, ret_op_id);
            let seed_grad = builder.emit_splat_const(&ret_ty, 1.0);
            builder.grads.insert(ret_val, seed_grad);

            for &op_id in forward_ops.iter().rev() {
                if op_id == ret_op_id {
                    continue;
                }
                let Some(op) = builder.module.ops.get(op_id) else {
                    continue;
                };
                let Some(&out_val) = op.results.first() else {
                    continue;
                };
                let Some(&dy) = builder.grads.get(&out_val) else {
                    continue;
                };
                let is_max_op = op.name.name == "maximum";
                let Some(hlo) = StableHloOp::from_op(op) else {
                    continue;
                };
                let out_ty = builder.module.values[out_val].ty.clone();

                match hlo {
                    StableHloOp::Add { lhs, rhs, .. } => {
                        builder.accumulate_grad(lhs, dy);
                        builder.accumulate_grad(rhs, dy);
                    }
                    StableHloOp::Subtract { lhs, rhs, .. } => {
                        builder.accumulate_grad(lhs, dy);
                        let zero = builder.emit_splat_const(&out_ty, 0.0);
                        let neg_dy = builder.emit_hlo("subtract", &[zero, dy], out_ty);
                        builder.accumulate_grad(rhs, neg_dy);
                    }
                    StableHloOp::Multiply { lhs, rhs, .. } => {
                        let dlhs = builder.emit_hlo("multiply", &[dy, rhs], out_ty.clone());
                        let drhs = builder.emit_hlo("multiply", &[dy, lhs], out_ty);
                        builder.accumulate_grad(lhs, dlhs);
                        builder.accumulate_grad(rhs, drhs);
                    }
                    StableHloOp::Divide { lhs, rhs, .. } => {
                        let dlhs = builder.emit_hlo("divide", &[dy, rhs], out_ty.clone());
                        // drhs = -dy * (lhs / rhs) / rhs = -dlhs * out_val
                        let prod = builder.emit_hlo("multiply", &[dlhs, out_val], out_ty.clone());
                        let drhs = builder.emit_hlo("negate", &[prod], out_ty);
                        builder.accumulate_grad(lhs, dlhs);
                        builder.accumulate_grad(rhs, drhs);
                    }
                    StableHloOp::Tanh { operand, .. } => {
                        let one = builder.emit_splat_const(&out_ty, 1.0);
                        let y_sq =
                            builder.emit_hlo("multiply", &[out_val, out_val], out_ty.clone());
                        let dtanh = builder.emit_hlo("subtract", &[one, y_sq], out_ty.clone());
                        let dx = builder.emit_hlo("multiply", &[dy, dtanh], out_ty);
                        builder.accumulate_grad(operand, dx);
                    }
                    StableHloOp::Exp { operand, .. } => {
                        let dx = builder.emit_hlo("multiply", &[dy, out_val], out_ty);
                        builder.accumulate_grad(operand, dx);
                    }
                    StableHloOp::Log { operand, .. } => {
                        let dx = builder.emit_hlo("divide", &[dy, operand], out_ty);
                        builder.accumulate_grad(operand, dx);
                    }
                    StableHloOp::Sqrt { operand, .. } => {
                        let half = builder.emit_splat_const(&out_ty, 0.5);
                        let num = builder.emit_hlo("multiply", &[dy, half], out_ty.clone());
                        let dx = builder.emit_hlo("divide", &[num, out_val], out_ty);
                        builder.accumulate_grad(operand, dx);
                    }
                    StableHloOp::Rsqrt { operand, .. } => {
                        let neg_half = builder.emit_splat_const(&out_ty, -0.5);
                        let y2 = builder.emit_hlo("multiply", &[out_val, out_val], out_ty.clone());
                        let y3 = builder.emit_hlo("multiply", &[y2, out_val], out_ty.clone());
                        let sc = builder.emit_hlo("multiply", &[neg_half, y3], out_ty.clone());
                        let dx = builder.emit_hlo("multiply", &[dy, sc], out_ty);
                        builder.accumulate_grad(operand, dx);
                    }
                    StableHloOp::Sine { operand, .. } => {
                        let c = builder.emit_hlo("cosine", &[operand], out_ty.clone());
                        let dx = builder.emit_hlo("multiply", &[dy, c], out_ty);
                        builder.accumulate_grad(operand, dx);
                    }
                    StableHloOp::Cosine { operand, .. } => {
                        let s = builder.emit_hlo("sine", &[operand], out_ty.clone());
                        let prod = builder.emit_hlo("multiply", &[dy, s], out_ty.clone());
                        let dx = builder.emit_hlo("negate", &[prod], out_ty);
                        builder.accumulate_grad(operand, dx);
                    }
                    StableHloOp::Negate { operand, .. } => {
                        let dx = builder.emit_hlo("negate", &[dy], out_ty);
                        builder.accumulate_grad(operand, dx);
                    }
                    StableHloOp::Logistic { operand, .. } => {
                        let one = builder.emit_splat_const(&out_ty, 1.0);
                        let one_minus_y =
                            builder.emit_hlo("subtract", &[one, out_val], out_ty.clone());
                        let dsig =
                            builder.emit_hlo("multiply", &[out_val, one_minus_y], out_ty.clone());
                        let dx = builder.emit_hlo("multiply", &[dy, dsig], out_ty);
                        builder.accumulate_grad(operand, dx);
                    }
                    StableHloOp::Maximum { lhs, rhs, .. }
                    | StableHloOp::Minimum { lhs, rhs, .. } => {
                        let is_max = is_max_op;
                        let pred_dims = out_ty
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
                        let mask = builder.emit_op(
                            OpName::new("stablehlo", "compare"),
                            &[lhs, rhs],
                            cmp_attrs,
                            pred_ty,
                        );
                        let zero = builder.emit_splat_const(&out_ty, 0.0);
                        let dlhs = builder.emit_hlo("select", &[mask, dy, zero], out_ty.clone());
                        let drhs = builder.emit_hlo("select", &[mask, zero, dy], out_ty);
                        builder.accumulate_grad(lhs, dlhs);
                        builder.accumulate_grad(rhs, drhs);
                    }
                    StableHloOp::Gather {
                        operand,
                        start_indices,
                        ..
                    } => {
                        let gather_spec = crate::stablehlo::ResolvedGatherSpec::from_module_op(
                            builder.module,
                            &builder.module.ops[op_id],
                        )
                        .map_err(|e| anyhow::anyhow!("autodiff stablehlo.gather: {e}"))?;
                        if gather_spec.is_contiguous_axis0_row_lookup().is_none() {
                            anyhow::bail!(
                                "autodiff does not support multi-dimensional stablehlo.gather; \
                                 only contiguous 1D axis-0 gathers are currently supported"
                            );
                        }
                        let tbl_ty = builder.module.values[operand].ty.clone();
                        let zero_tbl = builder.emit_splat_const(&tbl_ty, 0.0);
                        let dtbl =
                            builder.emit_hlo("scatter", &[zero_tbl, start_indices, dy], tbl_ty);
                        builder.accumulate_grad(operand, dtbl);
                    }
                    StableHloOp::BroadcastInDim {
                        operand,
                        broadcast_dimensions,
                        ..
                    } => {
                        let contrib =
                            builder.reduce_for_broadcast_dims(operand, dy, &broadcast_dimensions);
                        builder.accumulate_grad(operand, contrib);
                    }
                    StableHloOp::Reshape { operand, .. } => {
                        let in_ty = builder.module.values[operand].ty.clone();
                        let dx = builder.emit_hlo("reshape", &[dy], in_ty);
                        builder.accumulate_grad(operand, dx);
                    }
                    StableHloOp::Transpose {
                        operand,
                        permutation,
                        ..
                    } => {
                        let in_ty = builder.module.values[operand].ty.clone();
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
                        let dx = builder.emit_op(
                            OpName::new("stablehlo", "transpose"),
                            &[dy],
                            t_attrs,
                            in_ty,
                        );
                        builder.accumulate_grad(operand, dx);
                    }
                    StableHloOp::DotGeneral {
                        lhs,
                        rhs,
                        dimension_numbers: dims,
                        ..
                    } => {
                        let lhs_ty = builder.module.values[lhs].ty.clone();
                        let rhs_ty = builder.module.values[rhs].ty.clone();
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
                                let dlhs = builder.emit_op(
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
                                let dyt = builder.emit_op(
                                    OpName::new("stablehlo", "transpose"),
                                    &[dy],
                                    t_attrs,
                                    dyt_ty,
                                );
                                let drhs = builder.emit_op(
                                    OpName::new("stablehlo", "dot_general"),
                                    &[dyt, lhs],
                                    dot_2d_attrs(),
                                    rhs_ty,
                                );
                                (dlhs, drhs)
                            } else {
                                let bt_ty = Type::Tensor(TensorType {
                                    shape: vec![Dim::Static(rhs_dims[1]), Dim::Static(rhs_dims[0])],
                                    dtype: rhs_dt,
                                    encoding: None,
                                });
                                let bt = builder.emit_op(
                                    OpName::new("stablehlo", "transpose"),
                                    &[rhs],
                                    t_attrs.clone(),
                                    bt_ty,
                                );
                                let dlhs = builder.emit_op(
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
                                let at = builder.emit_op(
                                    OpName::new("stablehlo", "transpose"),
                                    &[lhs],
                                    t_attrs,
                                    at_ty,
                                );
                                let drhs = builder.emit_op(
                                    OpName::new("stablehlo", "dot_general"),
                                    &[at, dy],
                                    dot_2d_attrs(),
                                    rhs_ty,
                                );
                                (dlhs, drhs)
                            };
                            builder.accumulate_grad(lhs, dlhs);
                            builder.accumulate_grad(rhs, drhs);
                        }
                    }
                    StableHloOp::Reduce {
                        inputs,
                        dimensions,
                        reducer_op,
                        ..
                    } if reducer_op.as_deref() == Some("stablehlo.add") => {
                        if let Some(&operand) = inputs.first() {
                            let opnd_ty = builder.module.values[operand].ty.clone();
                            let rank = opnd_ty.as_tensor().map(|t| t.rank()).unwrap_or(0);
                            let bcast_dims: Vec<i64> = (0..rank as i64)
                                .filter(|ax| !dimensions.contains(ax))
                                .collect();
                            let mut b_attrs = IndexMap::new();
                            b_attrs.insert(
                                "broadcast_dimensions".to_string(),
                                Attribute::DenseIntArray(bcast_dims),
                            );
                            let grad_in = builder.emit_op(
                                OpName::new("stablehlo", "broadcast_in_dim"),
                                &[dy],
                                b_attrs,
                                opnd_ty,
                            );
                            builder.accumulate_grad(operand, grad_in);
                        }
                    }
                    _ => {}
                }
            }

            let block_args = builder.module.blocks[block_id].arguments.clone();
            let exact_arg = block_args.iter().rev().copied().find(|&arg| {
                builder.grads.contains_key(&arg) && builder.module.values[arg].ty == ret_ty
            });
            let target_arg = exact_arg.or_else(|| {
                block_args
                    .iter()
                    .rev()
                    .copied()
                    .find(|&arg| builder.grads.contains_key(&arg))
            });

            if let Some(arg_val) = target_arg
                && let Some(&grad_val) = builder.grads.get(&arg_val)
            {
                let grad_ty = builder.module.values[arg_val].ty.clone();
                let new_ret = if self.learning_rate > 0.0 {
                    let is_adamw = self.optimizer.eq_ignore_ascii_case("adamw");
                    let base_param = if is_adamw && self.weight_decay > 0.0 {
                        let decay_factor = (1.0 - self.learning_rate * self.weight_decay).max(0.0);
                        let wd_c = builder.emit_splat_const(&grad_ty, decay_factor);
                        builder.emit_hlo("multiply", &[arg_val, wd_c], grad_ty.clone())
                    } else {
                        arg_val
                    };
                    let eff_grad = if is_adamw {
                        let g2 =
                            builder.emit_hlo("multiply", &[grad_val, grad_val], grad_ty.clone());
                        let eps_c = builder.emit_splat_const(&grad_ty, 1e-8);
                        let v_eps = builder.emit_hlo("add", &[g2, eps_c], grad_ty.clone());
                        let inv_rms = builder.emit_hlo("rsqrt", &[v_eps], grad_ty.clone());
                        builder.emit_hlo("multiply", &[grad_val, inv_rms], grad_ty.clone())
                    } else {
                        grad_val
                    };
                    let lr_const = builder.emit_splat_const(&grad_ty, self.learning_rate);
                    let step = builder.emit_hlo("multiply", &[eff_grad, lr_const], grad_ty.clone());
                    let mut upd_attrs = IndexMap::new();
                    upd_attrs.insert(
                        "castforge.optimizer".to_string(),
                        Attribute::String(if is_adamw { "adamw" } else { "sgd" }.to_string()),
                    );
                    builder.emit_op(
                        OpName::new("stablehlo", "subtract"),
                        &[base_param, step],
                        upd_attrs,
                        grad_ty.clone(),
                    )
                } else {
                    grad_val
                };
                builder.module.set_operand(ret_op_id, 0, new_ret);
                if grad_ty != ret_ty
                    && let Some(Attribute::Type(Type::Function { inputs, .. })) = builder.module.ops
                        [fn_id]
                        .attributes
                        .get("function_type")
                        .cloned()
                {
                    builder.module.ops[fn_id].attributes.insert(
                        "function_type".to_string(),
                        Attribute::Type(Type::Function {
                            inputs,
                            results: vec![grad_ty],
                        }),
                    );
                }
                modified += 1;
            }
            created += builder.finish();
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

struct VjpBuilder<'a> {
    module: &'a mut Module,
    rewriter: BlockRewriter,
    before_op: OpId,
    grads: HashMap<ValueId, ValueId>,
    created: usize,
}

impl<'a> VjpBuilder<'a> {
    fn new(module: &'a mut Module, block_id: BlockId, before_op: OpId) -> Self {
        let rewriter = BlockRewriter::new(module, block_id);
        Self {
            module,
            rewriter,
            before_op,
            grads: HashMap::new(),
            created: 0,
        }
    }

    fn finish(self) -> usize {
        self.rewriter.apply(self.module);
        self.created
    }

    fn emit_op(
        &mut self,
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
        let val = rewriter_insert_op_before(
            &mut self.rewriter,
            self.module,
            self.before_op,
            name,
            operands,
            attrs,
            out_ty,
        );
        self.created += 1;
        val
    }

    fn emit_hlo(&mut self, op: &str, operands: &[ValueId], out_ty: Type) -> ValueId {
        self.emit_op(
            OpName::new("stablehlo", op),
            operands,
            IndexMap::new(),
            out_ty,
        )
    }

    fn emit_splat_const(&mut self, ty: &Type, val: f32) -> ValueId {
        let tensor_ty = ty.as_tensor().cloned().unwrap_or_else(|| {
            let dim_objs: Vec<Dim> = tensor_dims(ty).into_iter().map(Dim::Static).collect();
            TensorType::new(dim_objs, DType::F32)
        });
        let mut attrs = IndexMap::new();
        attrs.insert(
            "value".to_string(),
            TensorStore::splat_f32_attr(tensor_ty, val),
        );
        self.emit_op(OpName::new("stablehlo", "constant"), &[], attrs, ty.clone())
    }

    fn accumulate_grad(&mut self, target: ValueId, mut contrib: ValueId) {
        let target_ty = self.module.values[target].ty.clone();
        let contrib_ty = self.module.values[contrib].ty.clone();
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
                let zero_init = self.emit_splat_const(&scalar_ty, 0.0);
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
                let red_val = self.emit_op(
                    OpName::new("stablehlo", "reduce"),
                    &[contrib, zero_init],
                    r_attrs,
                    red_ty.clone(),
                );
                contrib = if red_ty != target_ty {
                    self.emit_hlo("reshape", &[red_val], target_ty.clone())
                } else {
                    red_val
                };
            } else {
                return;
            }
        }
        if let Some(&existing) = self.grads.get(&target) {
            let sum = self.emit_hlo("add", &[existing, contrib], target_ty);
            self.grads.insert(target, sum);
        } else {
            self.grads.insert(target, contrib);
        }
    }

    fn reduce_for_broadcast_dims(
        &mut self,
        operand: ValueId,
        dy: ValueId,
        broadcast_dimensions: &[i64],
    ) -> ValueId {
        let in_ty = self.module.values[operand].ty.clone();
        let out_ty = self.module.values[dy].ty.clone();
        let (Some(in_tens), Some(out_tens)) =
            (in_ty.as_tensor().cloned(), out_ty.as_tensor().cloned())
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
            let zero_init = self.emit_splat_const(&scalar_ty, 0.0);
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
            cur = self.emit_op(
                OpName::new("stablehlo", "reduce"),
                &[dy, zero_init],
                r_attrs,
                red_ty.clone(),
            );
            if red_ty == in_ty {
                return cur;
            }
        }

        if reduced_shape != in_tens.shape {
            return self.emit_hlo("reshape", &[cur], in_ty);
        }
        cur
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_mlir;

    fn count_stablehlo_ops(module: &Module) -> usize {
        module
            .functions()
            .into_iter()
            .flat_map(|fn_id| module.ops[fn_id].regions.iter().copied())
            .flat_map(|reg_id| module.regions[reg_id].blocks.iter().copied())
            .flat_map(|blk_id| module.block_ops(blk_id))
            .filter(|&op_id| module.ops[op_id].name.dialect == "stablehlo")
            .count()
    }

    #[test]
    fn test_ops_created_matches_inserted_ops_across_vjp_broadcast_and_optimizers() {
        let src = r#"
module @vjp_count_test {
  func.func @loss(
      %x: tensor<2x4xf32>,
      %bias: tensor<1x4xf32>,
      %w: tensor<2x4xf32>
  ) -> tensor<2x4xf32> {
    %b = stablehlo.broadcast_in_dim %bias, dims = [0, 1]
      : (tensor<1x4xf32>) -> tensor<2x4xf32>
    %p = stablehlo.multiply %x, %w : tensor<2x4xf32>
    %s = stablehlo.add %p, %b : tensor<2x4xf32>
    %s2 = stablehlo.add %s, %w : tensor<2x4xf32>
    %y = stablehlo.tanh %s2 : tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
        let base_mod = parse_mlir(src).expect("parse vjp_count_test");
        let before_ops = count_stablehlo_ops(&base_mod);

        // 1. VJP + broadcast reduction + multi-use gradient accumulation
        let mut vjp_mod = base_mod.clone();
        let vjp_res = AutodiffPass::default()
            .run(&mut vjp_mod)
            .expect("run vjp autodiff");
        let vjp_inserted = count_stablehlo_ops(&vjp_mod) - before_ops;
        assert!(vjp_res.changed);
        assert!(vjp_inserted > 0);
        assert_eq!(vjp_res.ops_created, vjp_inserted);

        // Verify constants skip autodiff_role while non-constant VJP ops carry it
        for fn_id in vjp_mod.functions() {
            let reg_id = vjp_mod.ops[fn_id].regions[0];
            let blk_id = vjp_mod.regions[reg_id].blocks[0];
            let ops = vjp_mod.block_ops(blk_id);
            for &op_id in &ops[before_ops..ops.len() - 1] {
                let op = &vjp_mod.ops[op_id];
                assert_eq!(op.name.dialect, "stablehlo");
                if op.name.name == "constant" {
                    assert!(!op.attributes.contains_key("autodiff_role"));
                } else {
                    assert_eq!(
                        op.attributes.get("autodiff_role"),
                        Some(&Attribute::String("vjp_grad".to_string()))
                    );
                }
            }
        }

        // 2. SGD optimizer path (+3 ops: lr_const, step, updated)
        let mut sgd_mod = base_mod.clone();
        let mut sgd_pass = AutodiffPass {
            learning_rate: 0.05,
            optimizer: "sgd".to_string(),
            weight_decay: 0.0,
        };
        let sgd_res = sgd_pass.run(&mut sgd_mod).expect("run sgd autodiff");
        let sgd_inserted = count_stablehlo_ops(&sgd_mod) - before_ops;
        assert_eq!(sgd_res.ops_created, sgd_inserted);
        assert_eq!(sgd_res.ops_created, vjp_res.ops_created + 3);

        // 3. AdamW optimizer path with weight decay (+10 ops: 2 decay + 5 norm + 3 step)
        let mut adamw_mod = base_mod;
        let mut adamw_pass = AutodiffPass {
            learning_rate: 0.01,
            optimizer: "adamw".to_string(),
            weight_decay: 0.02,
        };
        let adamw_res = adamw_pass.run(&mut adamw_mod).expect("run adamw autodiff");
        let adamw_inserted = count_stablehlo_ops(&adamw_mod) - before_ops;
        assert_eq!(adamw_res.ops_created, adamw_inserted);
        assert_eq!(adamw_res.ops_created, vjp_res.ops_created + 10);
    }

    #[test]
    fn test_ops_created_multi_function_module_uses_fresh_grads() {
        let src = r#"
module @multi_fn_ad {
  func.func @f1(%x: tensor<2xf32>) -> tensor<2xf32> {
    %y = stablehlo.exponential %x : tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
  func.func @f2(%a: tensor<2xf32>) -> tensor<2xf32> {
    %b = stablehlo.negate %a : tensor<2xf32>
    func.return %b : tensor<2xf32>
  }
}
"#;
        let mut module = parse_mlir(src).expect("parse multi_fn_ad");
        let before_ops = count_stablehlo_ops(&module);
        let res = AutodiffPass::default()
            .run(&mut module)
            .expect("run multi_fn autodiff");
        let inserted = count_stablehlo_ops(&module) - before_ops;
        assert_eq!(res.ops_modified, 2);
        assert_eq!(res.ops_created, inserted);
        // Each function emits 1 seed constant + 1 VJP op = 2 ops per function = 4 total
        assert_eq!(res.ops_created, 4);
    }
}
