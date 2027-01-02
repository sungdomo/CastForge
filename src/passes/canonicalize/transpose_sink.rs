//! Transpose sinking pass (`sink-transposes`).
//!
//! Sinks sole-use `stablehlo.transpose` operations past unary elementwise ops, matching-permutation
//! binary elementwise ops, and right-aligned `stablehlo.broadcast_in_dim` operations.

use crate::ir::{
    Attribute, BlockRewriter, Location, Module, OpId, Operation, TensorType, Type, Value, ValueDef,
    ValueId,
};
use crate::passes::{Pass, PassResult};
use anyhow::Result;
use std::collections::{HashSet, VecDeque};

fn def_op_of(module: &Module, val: ValueId) -> Option<&Operation> {
    let v_info = module.values.get(val)?;
    let ValueDef::OpResult { op, .. } = v_info.def else {
        return None;
    };
    module.ops.get(op)
}

fn extract_int_list_attr(op: &Operation, key: &str) -> Option<Vec<i64>> {
    match op.attributes.get(key)? {
        Attribute::DenseIntArray(v) => Some(v.clone()),
        Attribute::Array(items) => items
            .iter()
            .map(|a| match a {
                Attribute::Int(i) => Some(*i),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

pub(crate) fn fuse_locations(locs: &[Location]) -> Location {
    let mut parts: Vec<String> = Vec::new();
    let mut single_flc: Option<Location> = None;
    let mut non_unknown_count = 0usize;

    for loc in locs {
        match loc {
            Location::Unknown => {}
            Location::Named(name) => {
                non_unknown_count += 1;
                for token in name.split('+') {
                    let trimmed = token.trim();
                    if !trimmed.is_empty() && !parts.iter().any(|p| p == trimmed) {
                        parts.push(trimmed.to_string());
                    }
                }
            }
            Location::FileLineCol { file, line, col } => {
                non_unknown_count += 1;
                if non_unknown_count == 1 {
                    single_flc = Some(loc.clone());
                } else {
                    single_flc = None;
                }
                let formatted = format!("{file}:{line}:{col}");
                if !parts.iter().any(|p| p == &formatted) {
                    parts.push(formatted);
                }
            }
        }
    }

    if parts.is_empty() {
        Location::Unknown
    } else if non_unknown_count == 1
        && parts.len() == 1
        && let Some(flc) = single_flc
    {
        flc
    } else {
        Location::Named(parts.join("+"))
    }
}

pub(crate) fn stamp_fused_provenance(target_op: &mut Operation, source_locs: &[Location]) {
    let fused = fuse_locations(source_locs);
    if fused != Location::Unknown {
        let prov_str = match &fused {
            Location::Named(s) => s.clone(),
            Location::FileLineCol { file, line, col } => format!("{file}:{line}:{col}"),
            Location::Unknown => String::new(),
        };
        target_op.location = fused;
        if !prov_str.is_empty() {
            target_op.attributes.insert(
                "castforge.provenance".to_string(),
                Attribute::String(prov_str),
            );
        }
    }
}

/// Applies the inverse of `perm` to `items` (`result[perm[i]] = items[i]`).
///
/// Returns `None` if `items.len() != perm.len()` or if `perm` is not a valid permutation of
/// `0..items.len()`.
pub fn unpermute_slice<T: Clone>(items: &[T], perm: &[usize]) -> Option<Vec<T>> {
    let n = items.len();
    if perm.len() != n {
        return None;
    }
    let mut out: Vec<Option<T>> = vec![None; n];
    for (idx, &perm_idx) in perm.iter().enumerate() {
        if perm_idx >= n || out[perm_idx].is_some() {
            return None;
        }
        out[perm_idx] = Some(items[idx].clone());
    }
    out.into_iter().collect()
}

fn extract_transpose_perm(op: &Operation) -> Option<Vec<usize>> {
    if !op.is_op("stablehlo", "transpose") || op.operands.is_empty() || op.results.len() != 1 {
        return None;
    }
    let raw =
        extract_int_list_attr(op, "permutation").or_else(|| extract_int_list_attr(op, "perm"))?;
    let mut perm = Vec::with_capacity(raw.len());
    for v in raw {
        if v < 0 {
            return None;
        }
        perm.push(v as usize);
    }
    let n = perm.len();
    let mut seen = vec![false; n];
    for &p in &perm {
        if p >= n || seen[p] {
            return None;
        }
        seen[p] = true;
    }
    Some(perm)
}

fn is_sinkable_unary_elementwise(op: &Operation) -> bool {
    op.name.dialect == "stablehlo"
        && op.operands.len() == 1
        && op.results.len() == 1
        && matches!(
            op.name.name.as_str(),
            "tanh"
                | "exponential"
                | "negate"
                | "abs"
                | "log"
                | "sqrt"
                | "rsqrt"
                | "logistic"
                | "erf"
                | "convert"
        )
}

fn is_sinkable_binary_elementwise(op: &Operation) -> bool {
    op.name.dialect == "stablehlo"
        && op.operands.len() == 2
        && op.results.len() == 1
        && matches!(
            op.name.name.as_str(),
            "add" | "subtract" | "multiply" | "divide" | "maximum" | "minimum" | "power"
        )
}

fn is_sinkable_broadcast_op(op: &Operation) -> bool {
    op.is_op("stablehlo", "broadcast_in_dim") && op.operands.len() == 1 && op.results.len() == 1
}

/// Sinks sole-use `stablehlo.transpose` operations past unary elementwise ops,
/// matching-permutation binary elementwise ops (coalescing two input transposes into one),
/// and right-aligned `stablehlo.broadcast_in_dim` operations.
///
/// Returns the number of transpose-sinking rewrites applied.
pub fn sink_transpose_through_elementwise_and_broadcast(module: &mut Module) -> usize {
    let mut sunk_count = 0usize;
    let block_ids: Vec<_> = module.blocks.keys().collect();

    for block_id in block_ids {
        let initial_ops = module.block_ops(block_id);
        let mut rewriter = BlockRewriter::new(module, block_id);
        let mut worklist: VecDeque<OpId> = initial_ops.iter().copied().collect();
        let mut in_worklist: HashSet<OpId> = initial_ops.into_iter().collect();

        while let Some(op_id) = worklist.pop_front() {
            in_worklist.remove(&op_id);
            if !rewriter.contains_op(op_id) {
                continue;
            }
            let Some(op) = module.ops.get(op_id) else {
                continue;
            };
            if op.results.len() != 1 {
                continue;
            }
            let orig_res_val = op.results[0];
            let is_unary = is_sinkable_unary_elementwise(op);
            let is_binary = !is_unary && is_sinkable_binary_elementwise(op);
            let is_broadcast = !is_unary && !is_binary && is_sinkable_broadcast_op(op);
            if !is_unary && !is_binary && !is_broadcast {
                continue;
            }
            let Some(orig_res_tt) = module
                .values
                .get(orig_res_val)
                .and_then(|v| v.ty.as_tensor())
                .cloned()
            else {
                continue;
            };

            if is_unary {
                let trans_val = op.operands[0];
                if module.use_count(trans_val) != 1 {
                    continue;
                }
                let Some(trans_op) = def_op_of(module, trans_val) else {
                    continue;
                };
                if extract_transpose_perm(trans_op).is_none() {
                    continue;
                }
                if trans_op.attributes.get("castforge.device")
                    != op.attributes.get("castforge.device")
                {
                    continue;
                }
                let trans_op_id = trans_op.id;
                let raw_in = trans_op.operands[0];
                let Some(raw_in_tt) = module
                    .values
                    .get(raw_in)
                    .and_then(|v| v.ty.as_tensor())
                    .cloned()
                else {
                    continue;
                };
                let inter_tt = TensorType {
                    shape: raw_in_tt.shape,
                    dtype: orig_res_tt.dtype.clone(),
                    encoding: orig_res_tt.encoding,
                };
                let inter_val = module.values.insert_with_key(|vid| Value {
                    id: vid,
                    ssa_name: None,
                    ty: Type::Tensor(inter_tt),
                    def: ValueDef::OpResult {
                        op: op_id,
                        index: 0,
                    },
                });
                rewrite_unary_sink(
                    module,
                    &mut rewriter,
                    op_id,
                    trans_op_id,
                    trans_val,
                    raw_in,
                    inter_val,
                    orig_res_val,
                );
                sunk_count += 1;
                enqueue_affected_ops(
                    module,
                    &rewriter,
                    op_id,
                    orig_res_val,
                    &mut worklist,
                    &mut in_worklist,
                );
                continue;
            }

            if is_binary {
                let lhs_val = op.operands[0];
                let rhs_val = op.operands[1];
                if lhs_val == rhs_val
                    || module.use_count(lhs_val) != 1
                    || module.use_count(rhs_val) != 1
                {
                    continue;
                }
                let (Some(t1_op), Some(t2_op)) =
                    (def_op_of(module, lhs_val), def_op_of(module, rhs_val))
                else {
                    continue;
                };
                let (Some(perm1), Some(perm2)) =
                    (extract_transpose_perm(t1_op), extract_transpose_perm(t2_op))
                else {
                    continue;
                };
                if perm1 != perm2 {
                    continue;
                }
                let dev = op.attributes.get("castforge.device");
                if t1_op.attributes.get("castforge.device") != dev
                    || t2_op.attributes.get("castforge.device") != dev
                {
                    continue;
                }
                let t1_id = t1_op.id;
                let in1 = t1_op.operands[0];
                let in2 = t2_op.operands[0];
                let t2_id = t2_op.id;
                let locs = vec![t1_op.location.clone(), t2_op.location.clone()];
                let (Some(in1_tt), Some(in2_tt)) = (
                    module
                        .values
                        .get(in1)
                        .and_then(|v| v.ty.as_tensor())
                        .cloned(),
                    module
                        .values
                        .get(in2)
                        .and_then(|v| v.ty.as_tensor())
                        .cloned(),
                ) else {
                    continue;
                };
                if in1_tt.shape != in2_tt.shape {
                    continue;
                }
                let inter_tt = TensorType {
                    shape: in1_tt.shape,
                    dtype: orig_res_tt.dtype.clone(),
                    encoding: orig_res_tt.encoding,
                };
                let inter_val = module.values.insert_with_key(|vid| Value {
                    id: vid,
                    ssa_name: None,
                    ty: Type::Tensor(inter_tt),
                    def: ValueDef::OpResult {
                        op: op_id,
                        index: 0,
                    },
                });
                module.set_operand(op_id, 0, in1);
                module.set_operand(op_id, 1, in2);
                if let Some(b_mut) = module.ops.get_mut(op_id) {
                    b_mut.results[0] = inter_val;
                }
                module.set_operand(t1_id, 0, inter_val);
                if let Some(t1_mut) = module.ops.get_mut(t1_id) {
                    t1_mut.results[0] = orig_res_val;
                    stamp_fused_provenance(t1_mut, &locs);
                }
                if let Some(v_mut) = module.values.get_mut(orig_res_val) {
                    v_mut.def = ValueDef::OpResult {
                        op: t1_id,
                        index: 0,
                    };
                }
                module.values.remove(lhs_val);
                schedule_erase_op(module, &mut rewriter, t2_id);
                schedule_move_after(module, &mut rewriter, t1_id, op_id);
                sunk_count += 1;
                enqueue_affected_ops(
                    module,
                    &rewriter,
                    op_id,
                    orig_res_val,
                    &mut worklist,
                    &mut in_worklist,
                );
                continue;
            }

            if is_broadcast {
                let trans_val = op.operands[0];
                if module.use_count(trans_val) != 1 {
                    continue;
                }
                let Some(trans_op) = def_op_of(module, trans_val).cloned() else {
                    continue;
                };
                let Some(perm) = extract_transpose_perm(&trans_op) else {
                    continue;
                };
                if trans_op.attributes.get("castforge.device")
                    != op.attributes.get("castforge.device")
                {
                    continue;
                }
                let raw_in = trans_op.operands[0];
                let Some(trans_tt) = module
                    .values
                    .get(trans_val)
                    .and_then(|v| v.ty.as_tensor())
                    .cloned()
                else {
                    continue;
                };
                if orig_res_tt.shape.len() < trans_tt.shape.len() {
                    continue;
                }
                let extra_dims = orig_res_tt.shape.len() - trans_tt.shape.len();
                if let Some(bcast_dims) = extract_int_list_attr(op, "broadcast_dimensions") {
                    let expected: Vec<i64> =
                        (extra_dims as i64..orig_res_tt.shape.len() as i64).collect();
                    if bcast_dims != expected {
                        continue;
                    }
                }
                let mut padded_perm: Vec<usize> = (0..extra_dims).collect();
                for p in perm {
                    padded_perm.push(p + extra_dims);
                }
                let Some(new_bcast_shape) = unpermute_slice(&orig_res_tt.shape, &padded_perm)
                else {
                    continue;
                };
                let inter_tt = TensorType {
                    shape: new_bcast_shape,
                    dtype: orig_res_tt.dtype.clone(),
                    encoding: orig_res_tt.encoding,
                };
                let inter_val = module.values.insert_with_key(|vid| Value {
                    id: vid,
                    ssa_name: None,
                    ty: Type::Tensor(inter_tt),
                    def: ValueDef::OpResult {
                        op: op_id,
                        index: 0,
                    },
                });
                module.set_operand(op_id, 0, raw_in);
                if let Some(b_mut) = module.ops.get_mut(op_id) {
                    b_mut.results[0] = inter_val;
                }
                let new_perm_i64: Vec<i64> = padded_perm.iter().map(|&p| p as i64).collect();
                module.set_operand(trans_op.id, 0, inter_val);
                if let Some(t_mut) = module.ops.get_mut(trans_op.id) {
                    t_mut.results[0] = orig_res_val;
                    let key = if t_mut.attributes.contains_key("perm") {
                        "perm"
                    } else {
                        "permutation"
                    };
                    t_mut
                        .attributes
                        .insert(key.to_string(), Attribute::DenseIntArray(new_perm_i64));
                }
                if let Some(v_mut) = module.values.get_mut(orig_res_val) {
                    v_mut.def = ValueDef::OpResult {
                        op: trans_op.id,
                        index: 0,
                    };
                }
                module.values.remove(trans_val);
                schedule_move_after(module, &mut rewriter, trans_op.id, op_id);
                sunk_count += 1;
                enqueue_affected_ops(
                    module,
                    &rewriter,
                    op_id,
                    orig_res_val,
                    &mut worklist,
                    &mut in_worklist,
                );
            }
        }

        rewriter.apply(module);
    }

    sunk_count
}

#[allow(clippy::too_many_arguments)]
fn rewrite_unary_sink(
    module: &mut Module,
    rewriter: &mut BlockRewriter,
    op_id: OpId,
    trans_id: OpId,
    trans_val: ValueId,
    raw_in: ValueId,
    inter_val: ValueId,
    orig_res_val: ValueId,
) {
    module.set_operand(op_id, 0, raw_in);
    if let Some(u_mut) = module.ops.get_mut(op_id) {
        u_mut.results[0] = inter_val;
    }
    module.set_operand(trans_id, 0, inter_val);
    if let Some(t_mut) = module.ops.get_mut(trans_id) {
        t_mut.results[0] = orig_res_val;
    }
    if let Some(v_mut) = module.values.get_mut(orig_res_val) {
        v_mut.def = ValueDef::OpResult {
            op: trans_id,
            index: 0,
        };
    }
    module.values.remove(trans_val);
    schedule_move_after(module, rewriter, trans_id, op_id);
}

fn schedule_move_after(
    module: &mut Module,
    rewriter: &mut BlockRewriter,
    move_id: OpId,
    anchor_id: OpId,
) {
    if rewriter.contains_op(move_id) {
        rewriter.move_after(move_id, anchor_id);
    } else {
        if let Some(owner) = module.parent_block(move_id) {
            module.retain_block_ops(owner, |id| id != move_id);
        }
        rewriter.insert_after(anchor_id, move_id);
    }
}

fn schedule_erase_op(module: &mut Module, rewriter: &mut BlockRewriter, op_id: OpId) {
    if rewriter.contains_op(op_id) {
        rewriter.erase_op(module, op_id);
    } else if let Some(owner) = module.parent_block(op_id) {
        module.remove_op(owner, op_id);
    } else {
        module.remove_op_unlinked(op_id);
    }
}

fn enqueue_affected_ops(
    module: &Module,
    rewriter: &BlockRewriter,
    op_id: OpId,
    orig_res_val: ValueId,
    worklist: &mut VecDeque<OpId>,
    in_worklist: &mut HashSet<OpId>,
) {
    if rewriter.contains_op(op_id) && in_worklist.insert(op_id) {
        worklist.push_back(op_id);
    }
    for user_id in module.users_of(orig_res_val) {
        if rewriter.contains_op(user_id) && in_worklist.insert(user_id) {
            worklist.push_back(user_id);
        }
    }
}

/// Pass wrapper for [`sink_transpose_through_elementwise_and_broadcast`] (`sink-transposes`).
#[derive(Debug, Default)]
pub struct SinkTransposesPass;

impl Pass for SinkTransposesPass {
    fn name(&self) -> &'static str {
        "sink-transposes"
    }

    fn description(&self) -> &'static str {
        "Sinks sole-use transposes past elementwise ops and right-aligned broadcasts"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let modified = sink_transpose_through_elementwise_and_broadcast(module);
        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: modified > 0,
            ops_removed: 0,
            ops_modified: modified,
            ops_created: 0,
        })
    }
}
