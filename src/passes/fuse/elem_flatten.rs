//! Elementwise chain flattening (`flatten-elementwise`) and reshape-epilogue commutation
//! (`fuse-reshape-epilogue`).

use crate::ir::{
    BlockRewriter, DType, Dim, Module, OpDesc, OpId, OpName, Operation, TensorType, Type, ValueDef,
    ValueId,
};
use crate::passes::canonicalize::transpose_sink::stamp_fused_provenance;
use crate::passes::{FuseMatmulEpiloguePass, Pass, PassResult};
use anyhow::Result;
use smallvec::SmallVec;
use std::collections::{HashSet, VecDeque};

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
        let orig_ops = module.block_ops(block_id);
        let mut rewriter = BlockRewriter::new(module, block_id);

        for &op_id in &orig_ops {
            let Some(op) = module.ops.get(op_id) else {
                continue;
            };
            if !is_flattenable_elemwise_op(op) {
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
            let orig_operands = op.operands.clone();
            let op_location = op.location.clone();

            let mut new_operands: SmallVec<[ValueId; 4]> = SmallVec::new();
            for &opnd in &orig_operands {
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
                    let r_op = rewriter.create_and_insert_before(
                        module,
                        op_id,
                        OpDesc {
                            operands: smallvec::smallvec![opnd],
                            result_types: vec![(None, flat_in_ty)],
                            location: op_location.clone(),
                            ..OpDesc::new(OpName::new("stablehlo", "reshape"))
                        },
                    );
                    new_operands.push(module.ops[r_op].results[0]);
                }
            }

            let flat_res_ty = Type::Tensor(TensorType::new(
                vec![Dim::Static(num_elems)],
                res_tt.dtype.clone(),
            ));
            module.values[res_val].ty = flat_res_ty;
            module.set_operands(op_id, new_operands);

            let exit_r_op = rewriter.create_and_insert_after(
                module,
                op_id,
                OpDesc {
                    operands: smallvec::smallvec![res_val],
                    result_types: vec![(None, orig_ty)],
                    location: op_location,
                    ..OpDesc::new(OpName::new("stablehlo", "reshape"))
                },
            );
            let restored_val = module.ops[exit_r_op].results[0];

            module.replace_all_uses_if(res_val, restored_val, |other_id| {
                other_id != op_id && other_id != exit_r_op && rewriter.contains_op(other_id)
            });
            flattened_count += 1;
        }

        rewriter.apply(module);
        if flattened_count > 0 {
            fold_adjacent_reshapes(module, block_id);
        }
    }
    flattened_count
}

fn fold_adjacent_reshapes(module: &mut Module, block_id: crate::ir::BlockId) {
    let cur_ops = module.block_ops(block_id);
    let mut rewriter = BlockRewriter::new(module, block_id);
    for &r_id in &cur_ops {
        let Some(r_op) = module.ops.get(r_id) else {
            continue;
        };
        if !r_op.is_op("stablehlo", "reshape")
            || r_op.operands.len() != 1
            || r_op.results.is_empty()
        {
            continue;
        }
        let out = r_op.results[0];
        let mut inp = r_op.operands[0];

        while let ValueDef::OpResult { op: prev_id, .. } = module.values[inp].def {
            if prev_id == r_id {
                break;
            }
            let Some(prev_op) = module.ops.get(prev_id) else {
                break;
            };
            if !prev_op.is_op("stablehlo", "reshape") || prev_op.operands.len() != 1 {
                break;
            }
            let root_inp = prev_op.operands[0];
            if root_inp == inp {
                break;
            }
            module.set_operand(r_id, 0, root_inp);
            if module.use_count(inp) == 0 {
                if module.parent_block(prev_id) == Some(block_id) {
                    rewriter.erase_op(module, prev_id);
                } else {
                    module.remove_op(block_id, prev_id);
                }
            }
            inp = root_inp;
        }

        if module.values[inp].ty == module.values[out].ty {
            module.replace_all_uses(out, inp);
            rewriter.erase_op(module, r_id);
        }
    }
    rewriter.apply(module);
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

        let initial_ops = module.block_ops(block_id);
        let mut rewriter = BlockRewriter::new(module, block_id);
        let mut worklist: VecDeque<OpId> = initial_ops.iter().copied().collect();
        let mut in_worklist: HashSet<OpId> = initial_ops.into_iter().collect();

        while let Some(cons_id) = worklist.pop_front() {
            in_worklist.remove(&cons_id);
            if !rewriter.contains_op(cons_id) {
                continue;
            }
            let Some(cons_op) = module.ops.get(cons_id) else {
                continue;
            };
            if cons_op.name.dialect != "stablehlo" || cons_op.results.len() != 1 {
                continue;
            }
            let cons_res_val = cons_op.results[0];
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
            let is_binary =
                cons_op.operands.len() == 2 && matches!(op_short, "add" | "multiply" | "maximum");
            if !is_unary && !is_binary {
                continue;
            }

            let r_val = cons_op.operands[0];
            let other_val_opt = is_binary.then(|| cons_op.operands[1]);
            if module.use_count(r_val) != 1 {
                continue;
            }
            let ValueDef::OpResult { op: resh_id, .. } = module.values[r_val].def else {
                continue;
            };
            let Some(resh_op) = module.ops.get(resh_id) else {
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
            let mut retype_other_const: Option<ValueId> = None;
            if let Some(other_val) = other_val_opt {
                let ValueDef::OpResult { op: other_def, .. } = module.values[other_val].def else {
                    continue;
                };
                let Some(other_op) = module.ops.get(other_def) else {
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
                    retype_other_const = Some(other_val);
                    new_operands.push(other_val);
                } else {
                    continue;
                }
            }

            let cons_name = cons_op.name.clone();
            let cons_attrs = cons_op.attributes.clone();
            let cons_loc = cons_op.location.clone();
            let resh_attrs = resh_op.attributes.clone();
            let resh_loc = resh_op.location.clone();

            if let Some(other_val) = retype_other_const {
                module.values[other_val].ty = src_ty.clone();
            }
            module.values[r_val].ty = src_ty;
            let merged_locs = [resh_loc, cons_loc];
            module.set_operands(resh_id, new_operands);
            if let Some(elem_mut) = module.ops.get_mut(resh_id) {
                elem_mut.name = cons_name;
                elem_mut.attributes = cons_attrs;
                stamp_fused_provenance(elem_mut, &merged_locs);
            }
            module.set_operands(cons_id, smallvec::smallvec![r_val]);
            if let Some(resh_mut) = module.ops.get_mut(cons_id) {
                resh_mut.name = OpName::new("stablehlo", "reshape");
                resh_mut.attributes = resh_attrs;
                stamp_fused_provenance(resh_mut, &merged_locs);
            }
            if let Some(dead_id) = dead_other_resh {
                if rewriter.contains_op(dead_id) {
                    rewriter.erase_op(module, dead_id);
                } else if let Some(owner) = module.parent_block(dead_id) {
                    module.remove_op(owner, dead_id);
                } else {
                    module.remove_op_unlinked(dead_id);
                }
            } else if let Some(other_val) = other_val_opt
                && module.use_count(other_val) == 1
            {
                for user_id in module.users_of(other_val) {
                    if rewriter.contains_op(user_id) && in_worklist.insert(user_id) {
                        worklist.push_back(user_id);
                    }
                }
            }
            for user_id in module.users_of(cons_res_val) {
                if rewriter.contains_op(user_id) && in_worklist.insert(user_id) {
                    worklist.push_back(user_id);
                }
            }
            total_commuted += 1;
        }

        rewriter.apply(module);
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
