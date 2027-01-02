//! Activation Rematerialization (`rematerialize`), Selective Rematerialization,
//! and Host-Device DRAM Offloading (`offload-activations`).

use crate::ir::{
    Attribute, BlockId, BlockPositionIndex, BlockRewriter, Module, OpDesc, OpId, OpName, Operation,
    ValueId,
};
use crate::passes::{Pass, PassResult};
use anyhow::Result;
use indexmap::IndexMap;
use smallvec::smallvec;
use std::collections::HashMap;

/// Activation Rematerialization / Gradient Checkpointing Pass (`rematerialize`).
pub struct RematerializePass {
    pub min_distance: usize,
}

impl Default for RematerializePass {
    fn default() -> Self {
        Self { min_distance: 3 }
    }
}

impl Pass for RematerializePass {
    fn name(&self) -> &'static str {
        "rematerialize"
    }

    fn description(&self) -> &'static str {
        "Recomputes long-lived cheap elementwise activations before late consumers to save memory"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let mut created = 0usize;
        let mut modified = 0usize;
        let blocks: Vec<BlockId> = module.blocks.keys().collect();

        for block_id in blocks {
            let ops = module.block_ops(block_id);
            let pos_index = BlockPositionIndex::build(module, &ops, is_heavy_barrier);
            let mut remat_plans = Vec::new();

            for (def_pos, &def_op_id) in ops.iter().enumerate() {
                let Some(def_op) = module.ops.get(def_op_id) else {
                    continue;
                };
                if !is_cheap_remat_candidate(def_op) || def_op.results.len() != 1 {
                    continue;
                }
                let val_id = def_op.results[0];

                let Some((last_pos, last_user_op)) = pos_index.last_non_return_use(val_id) else {
                    continue;
                };
                if last_pos <= def_pos {
                    continue;
                }
                let dist = last_pos - def_pos;
                let crosses_heavy = pos_index.has_barrier_between(def_pos, last_pos);
                let use_count = pos_index.non_return_use_count(val_id);

                if dist >= self.min_distance.max(2) && (crosses_heavy || use_count >= 2) {
                    remat_plans.push((def_op_id, val_id, last_pos, last_user_op));
                }
            }

            if remat_plans.is_empty() {
                continue;
            }

            let mut insert_before: Vec<Vec<OpId>> = vec![Vec::new(); ops.len()];
            let mut block_inserted = 0usize;
            for (def_op_id, old_val, last_pos, user_op_id) in remat_plans {
                let Some(orig_op) = module.ops.get(def_op_id) else {
                    continue;
                };
                let orig_name = orig_op.name.clone();
                let orig_operands = orig_op.operands.clone();
                let mut new_attrs = orig_op.attributes.clone();
                let custom_syntax = orig_op.custom_syntax;
                module.ops[def_op_id]
                    .attributes
                    .insert("castforge.remat_source".to_string(), Attribute::Bool(true));
                let out_ty = module.values[old_val].ty.clone();
                new_attrs.insert("rematerialized".to_string(), Attribute::Bool(true));

                let new_op_id = module.add_operation(
                    block_id,
                    OpDesc {
                        operands: orig_operands,
                        result_types: vec![(None, out_ty)],
                        attributes: new_attrs,
                        custom_syntax,
                        ..OpDesc::new(orig_name)
                    },
                );
                let new_val = module.ops[new_op_id].results[0];
                module.replace_operand_in_op(user_op_id, old_val, new_val);
                insert_before[last_pos].push(new_op_id);
                block_inserted += 1;
                created += 1;
                modified += 1;
            }

            if block_inserted > 0 {
                let mut new_ops = Vec::with_capacity(ops.len() + block_inserted);
                for (idx, &op_id) in ops.iter().enumerate() {
                    if !insert_before[idx].is_empty() {
                        new_ops.extend_from_slice(&insert_before[idx]);
                    }
                    new_ops.push(op_id);
                }
                module.set_block_ops(block_id, new_ops);
            }
        }

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: created > 0,
            ops_removed: 0,
            ops_modified: modified,
            ops_created: created,
        })
    }
}

fn is_cheap_remat_candidate(op: &Operation) -> bool {
    if op.name.dialect != "stablehlo"
        || op.attributes.contains_key("rematerialized")
        || op.attributes.contains_key("castforge.remat_source")
        || op.operands.is_empty()
    {
        return false;
    }
    matches!(
        op.name.name.as_str(),
        "add"
            | "subtract"
            | "multiply"
            | "divide"
            | "maximum"
            | "minimum"
            | "tanh"
            | "exponential"
            | "logistic"
            | "rsqrt"
            | "sqrt"
            | "negate"
            | "broadcast_in_dim"
            | "reshape"
    )
}

fn is_heavy_barrier(op: &Operation) -> bool {
    op.name.dialect == "stablehlo"
        && matches!(
            op.name.name.as_str(),
            "dot_general" | "convolution" | "composite" | "reduce"
        )
}

/// Host-Device Activation Offloader Pass (`offload-activations`).
#[derive(Debug, Clone)]
pub struct OffloadActivationsPass {
    pub min_span: usize,
}

impl Default for OffloadActivationsPass {
    fn default() -> Self {
        Self { min_span: 2 }
    }
}

impl Pass for OffloadActivationsPass {
    fn name(&self) -> &'static str {
        "offload-activations"
    }

    fn description(&self) -> &'static str {
        "Inserts castforge.host_offload composite markers on long-lived intermediate activations"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let min_span = self.min_span.max(1);
        let mut created = 0usize;

        for fn_id in module.functions() {
            let reg_id = module.ops[fn_id].regions[0];
            let block_id = module.regions[reg_id].blocks[0];

            let mut def_idx: HashMap<ValueId, (usize, OpId)> = HashMap::new();
            let mut last_use_idx: HashMap<ValueId, usize> = HashMap::new();

            for (idx, &op_id) in module.blocks[block_id].ops.iter().enumerate() {
                let op = &module.ops[op_id];
                for &opnd in &op.operands {
                    last_use_idx.insert(opnd, idx);
                }
                if !op.is_op("stablehlo", "constant")
                    && !op.attributes.contains_key("castforge.offloaded")
                    && !(op.is_op("stablehlo", "composite")
                        && op.attributes.get("name").and_then(|a| a.as_str())
                            == Some("castforge.host_offload"))
                {
                    for &res in &op.results {
                        def_idx.insert(res, (idx, op_id));
                    }
                }
            }

            let mut candidates: Vec<(ValueId, OpId, usize)> = Vec::new();
            for (&vid, &(d_i, prod_op)) in &def_idx {
                if let Some(&u_i) = last_use_idx.get(&vid)
                    && u_i.saturating_sub(d_i) >= min_span
                {
                    candidates.push((vid, prod_op, u_i - d_i));
                }
            }

            if candidates.is_empty() {
                continue;
            }

            let mut rewriter = BlockRewriter::new(module, block_id);
            for (orig_res, prod_op, span) in candidates {
                module.ops[prod_op]
                    .attributes
                    .insert("castforge.offloaded".to_string(), Attribute::Bool(true));
                let res_ty = module.values[orig_res].ty.clone();
                let base_ssa = module.values[orig_res]
                    .ssa_name
                    .as_deref()
                    .unwrap_or("act")
                    .to_string();
                let mut attrs = IndexMap::new();
                attrs.insert(
                    "name".to_string(),
                    Attribute::String("castforge.host_offload".to_string()),
                );
                attrs.insert("live_span".to_string(), Attribute::Int(span as i64));

                let loc = module.ops[prod_op].location.clone();
                let offload_op_id = rewriter.create_and_insert_after(
                    module,
                    prod_op,
                    OpDesc {
                        operands: smallvec![orig_res],
                        result_types: vec![(Some(format!("{base_ssa}_offload")), res_ty)],
                        attributes: attrs,
                        custom_syntax: false,
                        location: loc,
                        ..OpDesc::new(OpName::new("stablehlo", "composite"))
                    },
                );
                let offload_res = module.ops[offload_op_id].results[0];

                module.replace_all_uses_if(orig_res, offload_res, |id| {
                    id != prod_op && id != offload_op_id
                });

                created += 1;
            }
            rewriter.apply(module);
        }

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: created > 0,
            ops_removed: 0,
            ops_modified: created,
            ops_created: created,
        })
    }
}

pub(super) fn run_selective_remat(module: &mut Module, min_distance: usize) -> Result<PassResult> {
    let remat_res = RematerializePass { min_distance }.run(module)?;
    let mut modified = remat_res.ops_modified;

    for op_id in module.live_ops() {
        let Some(op) = module.ops.get_mut(op_id) else {
            continue;
        };
        if op.is_op("stablehlo", "constant")
            || op.is_op("func", "func")
            || op.is_op("func", "return")
        {
            continue;
        }
        let is_compute_heavy = op.is_op("stablehlo", "dot_general")
            || op.is_op("stablehlo", "convolution")
            || (op.is_op("stablehlo", "composite")
                && op
                    .attributes
                    .get("name")
                    .and_then(|a| a.as_str())
                    .is_some_and(|n| n.contains("matmul") || n.contains("qmatmul")));
        let policy = if is_compute_heavy {
            "checkpoint"
        } else {
            "recompute"
        };
        if op.attributes.insert(
            "castforge.selective_remat".to_string(),
            Attribute::String(policy.to_string()),
        ) != Some(Attribute::String(policy.to_string()))
        {
            modified += 1;
        }
    }

    Ok(PassResult {
        pass_name: "optimize-memory".to_string(),
        changed: modified > 0 || remat_res.changed,
        ops_removed: remat_res.ops_removed,
        ops_modified: modified,
        ops_created: remat_res.ops_created,
    })
}
