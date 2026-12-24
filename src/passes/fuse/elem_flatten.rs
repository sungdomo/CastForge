//! Elementwise chain flattening (`flatten-elementwise`) and reshape-epilogue commutation
//! (`fuse-reshape-epilogue`).

use crate::ir::{DType, Dim, Module, OpId, OpName, Operation, TensorType, Type, ValueDef, ValueId};
use crate::passes::canonicalize::transpose_sink::stamp_fused_provenance;
use crate::passes::{FuseMatmulEpiloguePass, Pass, PassResult};
use anyhow::Result;
use indexmap::IndexMap;
use smallvec::SmallVec;

fn is_flattenable_elemwise_op(op: &Operation) -> bool {
    if op.name.dialect != "stablehlo" || op.results.len() != 1 {
        return false;
    }
    let name = op.name.name.as_str();
    (op.operands.len() == 1
        && matches!(
            name,
            "tanh"
                | "abs"
                | "negate"
                | "exponential"
                | "log"
                | "logistic"
                | "sqrt"
                | "rsqrt"
                | "sine"
                | "cosine"
                | "ceil"
                | "floor"
        ))
        || (op.operands.len() == 2
            && matches!(
                name,
                "add" | "subtract" | "multiply" | "divide" | "maximum" | "minimum"
            ))
}

/// Flattens connected chains of high-rank (`rank >= 2`) elementwise operations and intervening
/// `stablehlo.reshape` views to 1D (`tensor<Nxdtype>`), eliminating interior reshapes.
///
/// Returns the number of high-rank elementwise operations flattened to rank 1.
pub fn flatten_elementwise_chains(module: &mut Module) -> usize {
    let mut flattened_count = 0usize;

    for fn_op_id in module.functions() {
        let Some(&reg_id) = module.ops[fn_op_id].regions.first() else {
            continue;
        };
        let Some(&block_id) = module.regions[reg_id].blocks.first() else {
            continue;
        };
        let orig_ops = module.blocks[block_id].ops.clone();

        for &op_id in &orig_ops {
            let Some(op) = module.ops.get(op_id).cloned() else {
                continue;
            };
            if !is_flattenable_elemwise_op(&op) {
                continue;
            }
            let res_val = op.results[0];
            let orig_ty = module.values[res_val].ty.clone();
            let Some(res_tt) = orig_ty.as_tensor() else {
                continue;
            };
            if res_tt.shape.len() <= 1 {
                continue;
            }
            let Some(num_elems) = res_tt.num_elements() else {
                continue;
            };
            if num_elems <= 0 {
                continue;
            }
            let all_same_vol = op.operands.iter().all(|&opnd| {
                module.values[opnd]
                    .ty
                    .as_tensor()
                    .and_then(|t| t.num_elements())
                    == Some(num_elems)
            });
            if !all_same_vol {
                continue;
            }

            let mut new_operands: SmallVec<[ValueId; 4]> = SmallVec::new();
            let mut pre_reshapes: Vec<OpId> = Vec::new();
            for &opnd in &op.operands {
                let opnd_dt = module.values[opnd]
                    .ty
                    .as_tensor()
                    .map(|t| t.dtype.clone())
                    .unwrap_or(DType::F32);
                let flat_in_ty =
                    Type::Tensor(TensorType::new(vec![Dim::Static(num_elems)], opnd_dt));
                if module.values[opnd].ty == flat_in_ty {
                    new_operands.push(opnd);
                } else {
                    let r_op = module.add_operation(
                        block_id,
                        OpName::new("stablehlo", "reshape"),
                        smallvec::smallvec![opnd],
                        vec![(None, flat_in_ty)],
                        IndexMap::new(),
                        Vec::new(),
                        true,
                        op.location.clone(),
                    );
                    module.blocks[block_id].ops.pop();
                    pre_reshapes.push(r_op);
                    new_operands.push(module.ops[r_op].results[0]);
                }
            }

            let flat_res_ty = Type::Tensor(TensorType::new(
                vec![Dim::Static(num_elems)],
                res_tt.dtype.clone(),
            ));
            module.values[res_val].ty = flat_res_ty;
            if let Some(op_mut) = module.ops.get_mut(op_id) {
                op_mut.operands = new_operands;
            }

            let exit_r_op = module.add_operation(
                block_id,
                OpName::new("stablehlo", "reshape"),
                smallvec::smallvec![res_val],
                vec![(None, orig_ty)],
                IndexMap::new(),
                Vec::new(),
                true,
                op.location.clone(),
            );
            module.blocks[block_id].ops.pop();
            let restored_val = module.ops[exit_r_op].results[0];

            for &other_id in &module.blocks[block_id].ops {
                if other_id == op_id || other_id == exit_r_op {
                    continue;
                }
                if let Some(other_op) = module.ops.get_mut(other_id) {
                    for opnd_slot in &mut other_op.operands {
                        if *opnd_slot == res_val {
                            *opnd_slot = restored_val;
                        }
                    }
                }
            }

            if let Some(pos) = module.blocks[block_id]
                .ops
                .iter()
                .position(|&id| id == op_id)
            {
                module.blocks[block_id].ops.insert(pos + 1, exit_r_op);
                for (offset, r_id) in pre_reshapes.into_iter().enumerate() {
                    module.blocks[block_id].ops.insert(pos + offset, r_id);
                }
            }
            flattened_count += 1;
        }

        if flattened_count > 0 {
            fold_adjacent_reshapes(module, block_id);
        }
    }
    flattened_count
}

fn fold_adjacent_reshapes(module: &mut Module, block_id: crate::ir::BlockId) {
    loop {
        let mut changed = false;
        let cur_ops = module.blocks[block_id].ops.clone();
        for &r_id in &cur_ops {
            let Some(r_op) = module.ops.get(r_id).cloned() else {
                continue;
            };
            if !r_op.is_op("stablehlo", "reshape") || r_op.operands.len() != 1 {
                continue;
            }
            let inp = r_op.operands[0];
            let out = r_op.results[0];
            if let ValueDef::OpResult { op: prev_id, .. } = module.values[inp].def
                && let Some(prev_op) = module.ops.get(prev_id).cloned()
                && prev_op.is_op("stablehlo", "reshape")
                && prev_op.operands.len() == 1
            {
                let root_inp = prev_op.operands[0];
                if let Some(r_mut) = module.ops.get_mut(r_id) {
                    r_mut.operands[0] = root_inp;
                }
                if module.use_count(inp) == 0 {
                    module.remove_op(block_id, prev_id);
                }
                changed = true;
                break;
            }
            if module.values[inp].ty == module.values[out].ty {
                module.replace_all_uses(out, inp);
                module.remove_op(block_id, r_id);
                changed = true;
                break;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Fuses elementwise epilogue consumers across an intervening `stablehlo.reshape` into a
/// preceding `dot_general` or `fused_matmul_epilogue`.
///
/// Moves the bijective `reshape` past sole-use unary or binary elementwise operations and invokes
/// `on_commuted` when one or more commutations occurred.
pub fn fuse_reshape_epilogue_with<F>(module: &mut Module, mut on_commuted: F) -> usize
where
    F: FnMut(&mut Module),
{
    let mut total_commuted = 0usize;

    for fn_op_id in module.functions() {
        let Some(&reg_id) = module.ops[fn_op_id].regions.first() else {
            continue;
        };
        let Some(&block_id) = module.regions[reg_id].blocks.first() else {
            continue;
        };

        loop {
            let mut commuted_in_iter = false;
            let ops = module.blocks[block_id].ops.clone();

            for &cons_id in &ops {
                let Some(cons_op) = module.ops.get(cons_id).cloned() else {
                    continue;
                };
                if cons_op.name.dialect != "stablehlo" || cons_op.results.len() != 1 {
                    continue;
                }
                let op_short = cons_op.name.name.as_str();
                let is_unary = cons_op.operands.len() == 1
                    && matches!(
                        op_short,
                        "tanh"
                            | "abs"
                            | "negate"
                            | "exponential"
                            | "log"
                            | "logistic"
                            | "sqrt"
                            | "rsqrt"
                    );
                let is_binary = cons_op.operands.len() == 2
                    && matches!(op_short, "add" | "multiply" | "maximum");
                if !is_unary && !is_binary {
                    continue;
                }

                let r_val = cons_op.operands[0];
                if module.use_count(r_val) != 1 {
                    continue;
                }
                let ValueDef::OpResult { op: resh_id, .. } = module.values[r_val].def else {
                    continue;
                };
                let Some(resh_op) = module.ops.get(resh_id).cloned() else {
                    continue;
                };
                if !resh_op.is_op("stablehlo", "reshape") || resh_op.operands.len() != 1 {
                    continue;
                }
                let src_val = resh_op.operands[0];
                let src_ty = module.values[src_val].ty.clone();
                let ValueDef::OpResult { op: prod_id, .. } = module.values[src_val].def else {
                    continue;
                };
                let Some(prod_op) = module.ops.get(prod_id) else {
                    continue;
                };
                let prod_eligible = prod_op.is_op("stablehlo", "dot_general")
                    || prod_op.is_op("stablehlo", "add")
                    || prod_op.is_op("stablehlo", "composite");
                if !prod_eligible {
                    continue;
                }

                let mut new_operands: SmallVec<[ValueId; 4]> = smallvec::smallvec![src_val];
                let mut dead_other_resh: Option<OpId> = None;
                if is_binary {
                    let other_val = cons_op.operands[1];
                    let ValueDef::OpResult { op: other_def, .. } = module.values[other_val].def
                    else {
                        continue;
                    };
                    let Some(other_op) = module.ops.get(other_def).cloned() else {
                        continue;
                    };
                    if other_op.is_op("stablehlo", "reshape")
                        && other_op.operands.len() == 1
                        && module.values[other_op.operands[0]].ty == src_ty
                    {
                        new_operands.push(other_op.operands[0]);
                        if module.use_count(other_val) == 1 {
                            dead_other_resh = Some(other_def);
                        }
                    } else if other_op.is_op("stablehlo", "constant")
                        && module.use_count(other_val) == 1
                    {
                        module.values[other_val].ty = src_ty.clone();
                        new_operands.push(other_val);
                    } else {
                        continue;
                    }
                }

                module.values[r_val].ty = src_ty;
                let merged_locs = [resh_op.location.clone(), cons_op.location.clone()];
                if let Some(elem_mut) = module.ops.get_mut(resh_id) {
                    elem_mut.name = cons_op.name.clone();
                    elem_mut.operands = new_operands;
                    elem_mut.attributes = cons_op.attributes.clone();
                    stamp_fused_provenance(elem_mut, &merged_locs);
                }
                if let Some(resh_mut) = module.ops.get_mut(cons_id) {
                    resh_mut.name = OpName::new("stablehlo", "reshape");
                    resh_mut.operands = smallvec::smallvec![r_val];
                    resh_mut.attributes = resh_op.attributes.clone();
                    stamp_fused_provenance(resh_mut, &merged_locs);
                }
                if let Some(dead_id) = dead_other_resh {
                    module.remove_op(block_id, dead_id);
                }
                total_commuted += 1;
                commuted_in_iter = true;
                break;
            }

            if !commuted_in_iter {
                break;
            }
        }
    }

    if total_commuted > 0 {
        on_commuted(module);
    }
    total_commuted
}

/// Fuses elementwise epilogue consumers across an intervening `stablehlo.reshape` into a
/// preceding `dot_general` or `fused_matmul_epilogue` and invokes [`FuseMatmulEpiloguePass`].
pub fn fuse_reshape_epilogue(module: &mut Module) -> usize {
    fuse_reshape_epilogue_with(module, |m| {
        let _ = FuseMatmulEpiloguePass.run(m);
    })
}

/// Pass wrapper for [`flatten_elementwise_chains`] (`flatten-elementwise`).
#[derive(Debug, Default)]
pub struct FlattenElementwisePass;

impl Pass for FlattenElementwisePass {
    fn name(&self) -> &'static str {
        "flatten-elementwise"
    }

    fn description(&self) -> &'static str {
        "Flattens high-rank elementwise chains to 1D tensors and folds interior reshapes"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let modified = flatten_elementwise_chains(module);
        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: modified > 0,
            ops_removed: 0,
            ops_modified: modified,
            ops_created: 0,
        })
    }
}

/// Pass wrapper for [`fuse_reshape_epilogue`] (`fuse-reshape-epilogue`).
#[derive(Debug, Default)]
pub struct FuseReshapeEpiloguePass;

impl Pass for FuseReshapeEpiloguePass {
    fn name(&self) -> &'static str {
        "fuse-reshape-epilogue"
    }

    fn description(&self) -> &'static str {
        "Commutes elementwise epilogues across reshape to enable matmul-epilogue fusion"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let modified = fuse_reshape_epilogue(module);
        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: modified > 0,
            ops_removed: 0,
            ops_modified: modified,
            ops_created: 0,
        })
    }
}
