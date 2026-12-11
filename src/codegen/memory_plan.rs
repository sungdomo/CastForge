//! Static liveness analysis ([`LiveInterval`]) and interval-coloring arena buffer planner
//! ([`MemoryPlan`], [`build_memory_plan`]).

use crate::ir::{Attribute, BlockId, Module, OpId, RegionId, ValueDef, ValueId};
use serde::Serialize;
use std::collections::{HashMap, HashSet};

/// Live range `[first_def, last_use]` (in block instruction indices) for an SSA tensor value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LiveInterval {
    pub value: ValueId,
    pub first_def: usize,
    pub last_use: usize,
    pub is_constant: bool,
    pub is_block_arg: bool,
    pub is_returned: bool,
}

/// Computes live intervals `[first_def, last_use]` for all tensor values inside `block_id`.
pub fn compute_block_liveness(module: &Module, block_id: BlockId) -> Vec<LiveInterval> {
    let block = &module.blocks[block_id];
    let num_ops = block.ops.len();
    let mut intervals: HashMap<ValueId, LiveInterval> = HashMap::new();
    let mut order: Vec<ValueId> = Vec::new();

    // 1. Block arguments are live starting at step 0
    for &arg_id in &block.arguments {
        if module.values[arg_id].ty.as_tensor().is_some() {
            order.push(arg_id);
            intervals.insert(
                arg_id,
                LiveInterval {
                    value: arg_id,
                    first_def: 0,
                    last_use: 0,
                    is_constant: false,
                    is_block_arg: true,
                    is_returned: false,
                },
            );
        }
    }

    // 2. Scan operations in topological execution order (step = idx + 1)
    for (idx, &op_id) in block.ops.iter().enumerate() {
        let step = idx + 1;
        let Some(op) = module.ops.get(op_id) else {
            continue;
        };
        let is_const = op.is_op("stablehlo", "constant");
        let is_ret = op.is_op("func", "return") || op.is_op("stablehlo", "return");

        for &res_id in &op.results {
            if module.values[res_id].ty.as_tensor().is_some() {
                order.push(res_id);
                intervals.insert(
                    res_id,
                    LiveInterval {
                        value: res_id,
                        first_def: step,
                        last_use: step,
                        is_constant: is_const,
                        is_block_arg: false,
                        is_returned: false,
                    },
                );
            }
        }

        for &operand_id in &op.operands {
            if let Some(iv) = intervals.get_mut(&operand_id) {
                iv.last_use = iv.last_use.max(step);
                if is_ret {
                    iv.is_returned = true;
                    iv.last_use = num_ops + 1;
                }
            }
        }
        for &child_reg in &op.regions {
            extend_region_liveness(module, child_reg, step, &mut intervals);
        }
    }

    order
        .into_iter()
        .filter_map(|v| intervals.remove(&v))
        .collect()
}

fn extend_region_liveness(
    module: &Module,
    region_id: crate::ir::RegionId,
    step: usize,
    intervals: &mut HashMap<ValueId, LiveInterval>,
) {
    let Some(region) = module.regions.get(region_id) else {
        return;
    };
    for &blk_id in &region.blocks {
        let Some(blk) = module.blocks.get(blk_id) else {
            continue;
        };
        for &op_id in &blk.ops {
            let Some(op) = module.ops.get(op_id) else {
                continue;
            };
            for &operand_id in &op.operands {
                if let Some(iv) = intervals.get_mut(&operand_id) {
                    iv.last_use = iv.last_use.max(step);
                }
            }
            for &child_reg in &op.regions {
                extend_region_liveness(module, child_reg, step, intervals);
            }
        }
    }
}

/// Computes live intervals across all function entry blocks in `module`.
/// Step numbers are offset across functions so distinct functions do not collide.
pub fn compute_module_liveness(module: &Module) -> HashMap<ValueId, LiveInterval> {
    let mut all = HashMap::new();
    let mut step_offset = 0usize;
    for fn_op_id in module.functions() {
        let fn_op = &module.ops[fn_op_id];
        if let Some(&reg_id) = fn_op.regions.first()
            && let Some(&blk_id) = module.regions[reg_id].blocks.first()
        {
            let mut max_step = step_offset;
            for mut iv in compute_block_liveness(module, blk_id) {
                iv.first_def += step_offset;
                iv.last_use += step_offset;
                max_step = max_step.max(iv.last_use);
                all.insert(iv.value, iv);
            }
            step_offset = max_step + 2;
        }
    }
    // Fallback for standalone modules without a `func.func` wrapper
    if all.is_empty() {
        if let Some(&blk_id) = module
            .regions
            .get(module.root_region)
            .and_then(|r| r.blocks.first())
        {
            for iv in compute_block_liveness(module, blk_id) {
                all.insert(iv.value, iv);
            }
        }
        for (val_id, val) in &module.values {
            if val.ty.as_tensor().is_none() || all.contains_key(&val_id) {
                continue;
            }
            let is_const = match val.def {
                ValueDef::OpResult { op, .. } => module
                    .ops
                    .get(op)
                    .is_some_and(|o| o.is_op("stablehlo", "constant")),
                _ => false,
            };
            all.insert(
                val_id,
                LiveInterval {
                    value: val_id,
                    first_def: 0,
                    last_use: 0,
                    is_constant: is_const,
                    is_block_arg: matches!(val.def, ValueDef::BlockArgument { .. }),
                    is_returned: false,
                },
            );
        }
    }
    all
}

#[derive(Debug, Clone, Serialize)]
pub struct BufferAllocation {
    pub value_id: Option<ValueId>,
    pub name: String,
    pub num_elements: usize,
    pub byte_size: usize,
    pub is_constant: bool,
    pub first_def: usize,
    pub last_use: usize,
    pub arena_offset: Option<usize>,
    pub arena_slot: Option<usize>,
    pub inplace_from: Option<ValueId>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct MemoryPlan {
    pub allocations: Vec<BufferAllocation>,
    #[serde(skip)]
    value_to_alloc: HashMap<ValueId, usize>,
    pub total_constant_bytes: usize,
    /// Peak arena workspace bytes required with liveness-guided buffer reuse.
    pub total_activation_bytes: usize,
    /// Naive sum of all non-constant activation buffer bytes without reuse.
    pub naive_activation_bytes: usize,
    /// Number of reusable arena slots allocated.
    pub reusable_slot_count: usize,
    /// Total contiguous arena bytes allocated strictly for reusable intermediate slots.
    pub arena_workspace_bytes: usize,
    /// Number of operations that reused an operand buffer in-place (`inplace_operand`).
    pub inplace_reuse_count: usize,
}

impl MemoryPlan {
    /// Lookup the allocation record for `val_id` in $O(1)$ time.
    pub fn allocation_for(&self, val_id: ValueId) -> Option<&BufferAllocation> {
        if let Some(&idx) = self.value_to_alloc.get(&val_id) {
            self.allocations.get(idx)
        } else {
            self.allocations.iter().find(|a| a.value_id == Some(val_id))
        }
    }

    fn push_allocation(&mut self, alloc: BufferAllocation) {
        let idx = self.allocations.len();
        if let Some(vid) = alloc.value_id {
            self.value_to_alloc.insert(vid, idx);
        }
        self.allocations.push(alloc);
    }

    /// Returns the `f32` element index (`arena_offset / 4`) in the shared `arena` workspace
    /// if `val_id` is allocated in the reusable activation arena.
    pub fn arena_f32_offset(&self, val_id: ValueId) -> Option<usize> {
        let alloc = self.allocation_for(val_id)?;
        alloc.arena_offset.map(|bytes| bytes / 4)
    }

    /// Total number of `f32` elements required by the shared `arena` workspace array.
    pub fn arena_f32_len(&self) -> usize {
        self.arena_workspace_bytes.div_ceil(4)
    }

    /// Bytes saved by liveness-based arena buffer reuse compared to naive allocation.
    pub fn saved_activation_bytes(&self) -> usize {
        self.naive_activation_bytes
            .saturating_sub(self.total_activation_bytes)
    }
}

struct ArenaSlot {
    max_bytes: usize,
    intervals: Vec<(usize, usize)>,
    offset: usize,
}

impl ArenaSlot {
    /// Two values conflict if their live ranges overlap, OR if one is defined at the exact
    /// step `s == e` where the other has its last use (because loops read operands while
    /// writing the result buffer). Thus reuse requires `first_def > e || s > last_use`.
    fn conflicts_with(&self, first_def: usize, last_use: usize) -> bool {
        self.intervals
            .iter()
            .any(|&(s, e)| first_def <= e && s <= last_use)
    }
}

/// Computes a liveness-guided static memory and arena buffer reuse plan for `module`.
pub fn build_memory_plan(module: &Module) -> MemoryPlan {
    let liveness = compute_module_liveness(module);
    build_memory_plan_from_liveness(module, &liveness)
}

/// Computes a liveness-guided static memory and arena buffer reuse plan scoped to a
/// single `func.func` operation (`fn_op_id`).
pub fn build_function_memory_plan(module: &Module, fn_op_id: OpId) -> MemoryPlan {
    let mut liveness = HashMap::new();
    let fn_op = &module.ops[fn_op_id];
    if let Some(&reg_id) = fn_op.regions.first()
        && let Some(&blk_id) = module.regions[reg_id].blocks.first()
    {
        for iv in compute_block_liveness(module, blk_id) {
            liveness.insert(iv.value, iv);
        }
    }
    build_memory_plan_from_liveness(module, &liveness)
}

fn collect_ordered_region_values(
    module: &Module,
    region_id: RegionId,
    seen: &mut HashSet<ValueId>,
    ordered: &mut Vec<ValueId>,
) {
    let Some(region) = module.regions.get(region_id) else {
        return;
    };
    for &block_id in &region.blocks {
        let Some(block) = module.blocks.get(block_id) else {
            continue;
        };
        for &arg_id in &block.arguments {
            if seen.insert(arg_id) {
                ordered.push(arg_id);
            }
        }
        for &op_id in &block.ops {
            let Some(op) = module.ops.get(op_id) else {
                continue;
            };
            for &res_id in &op.results {
                if seen.insert(res_id) {
                    ordered.push(res_id);
                }
            }
            for &child_region in &op.regions {
                collect_ordered_region_values(module, child_region, seen, ordered);
            }
        }
    }
}

fn build_memory_plan_from_liveness(
    module: &Module,
    liveness: &HashMap<ValueId, LiveInterval>,
) -> MemoryPlan {
    let mut plan = MemoryPlan::default();
    let mut slots: Vec<ArenaSlot> = Vec::new();
    let mut seen = HashSet::new();
    let mut ordered_values = Vec::new();
    collect_ordered_region_values(module, module.root_region, &mut seen, &mut ordered_values);

    for val_id in ordered_values {
        let Some(val) = module.values.get(val_id) else {
            continue;
        };
        let Some(&iv) = liveness.get(&val_id) else {
            continue;
        };
        let Some(t_ty) = val.ty.as_tensor() else {
            continue;
        };
        let elems = t_ty.num_elements().unwrap_or(1).max(1) as usize;
        let storage_bytes = (elems * t_ty.dtype.bit_width()).div_ceil(8);

        let name = val
            .ssa_name
            .clone()
            .unwrap_or_else(|| format!("v_{:?}", val_id));

        if iv.is_constant {
            plan.total_constant_bytes += storage_bytes;
            plan.push_allocation(BufferAllocation {
                value_id: Some(val_id),
                name,
                num_elements: elems,
                byte_size: storage_bytes,
                is_constant: true,
                first_def: iv.first_def,
                last_use: iv.last_use,
                arena_offset: None,
                arena_slot: None,
                inplace_from: None,
            });
            continue;
        }

        // Intermediate activation buffers in the C/Rust/WGSL arena store at least one 32-bit
        // scalar (`f32`) per element, so size arena slots to `max(storage_bytes, elems * 4)`.
        let bytes = storage_bytes.max(elems * 4);
        plan.naive_activation_bytes += bytes;

        // Block arguments are caller-provided inputs; intermediate SSA op results share the arena
        if iv.is_block_arg {
            plan.push_allocation(BufferAllocation {
                value_id: Some(val_id),
                name,
                num_elements: elems,
                byte_size: bytes,
                is_constant: false,
                first_def: iv.first_def,
                last_use: iv.last_use,
                arena_offset: None,
                arena_slot: None,
                inplace_from: None,
            });
            continue;
        }

        // Check if this value is defined by an op annotated with `inplace_operand = <idx>`.
        let mut inplace_donor: Option<(ValueId, usize)> = None;
        if let ValueDef::OpResult { op: op_id, .. } = val.def
            && let Some(op) = module.ops.get(op_id)
            && let Some(Attribute::Int(op_idx)) = op.attributes.get("inplace_operand")
            && let Some(&donor_id) = op.operands.get(*op_idx as usize)
            && let Some(donor_slot) = plan.allocation_for(donor_id).and_then(|a| a.arena_slot)
        {
            let donor_dead = liveness
                .get(&donor_id)
                .is_some_and(|d| d.last_use <= iv.first_def);
            let can_extend = donor_dead
                && (iv.last_use <= iv.first_def
                    || !slots[donor_slot].conflicts_with(iv.first_def + 1, iv.last_use));
            if can_extend {
                inplace_donor = Some((donor_id, donor_slot));
            }
        }

        let (assigned_slot, inplace_from) = if let Some((donor_id, donor_slot)) = inplace_donor {
            slots[donor_slot].max_bytes = slots[donor_slot].max_bytes.max(bytes);
            slots[donor_slot]
                .intervals
                .push((iv.first_def, iv.last_use));
            plan.inplace_reuse_count += 1;
            (donor_slot, Some(donor_id))
        } else {
            // Greedy interval coloring: pick an existing non-overlapping slot (preferring one
            // already large enough, or the one requiring minimal growth), else allocate a new slot.
            let mut best_slot_idx: Option<usize> = None;
            for (idx, slot) in slots.iter().enumerate() {
                if !slot.conflicts_with(iv.first_def, iv.last_use) {
                    match best_slot_idx {
                        None => best_slot_idx = Some(idx),
                        Some(prev_idx) => {
                            let prev_growth = bytes.saturating_sub(slots[prev_idx].max_bytes);
                            let cur_growth = bytes.saturating_sub(slot.max_bytes);
                            if cur_growth < prev_growth {
                                best_slot_idx = Some(idx);
                            }
                        }
                    }
                }
            }

            let slot_idx = if let Some(idx) = best_slot_idx {
                slots[idx].max_bytes = slots[idx].max_bytes.max(bytes);
                slots[idx].intervals.push((iv.first_def, iv.last_use));
                idx
            } else {
                let idx = slots.len();
                slots.push(ArenaSlot {
                    max_bytes: bytes,
                    intervals: vec![(iv.first_def, iv.last_use)],
                    offset: 0,
                });
                idx
            };
            (slot_idx, None)
        };

        plan.push_allocation(BufferAllocation {
            value_id: Some(val_id),
            name,
            num_elements: elems,
            byte_size: bytes,
            is_constant: false,
            first_def: iv.first_def,
            last_use: iv.last_use,
            arena_offset: None,
            arena_slot: Some(assigned_slot),
            inplace_from,
        });
    }

    // Assign contiguous byte offsets to each reusable arena slot
    let mut current_offset = 0usize;
    for slot in &mut slots {
        slot.offset = current_offset;
        current_offset += slot.max_bytes;
    }

    // Include block argument bytes if there are no intermediate ops so total_activation_bytes > 0
    let arg_bytes: usize = plan
        .allocations
        .iter()
        .filter(|a| !a.is_constant && a.arena_slot.is_none())
        .map(|a| a.byte_size)
        .sum();

    for alloc in &mut plan.allocations {
        if let Some(slot_id) = alloc.arena_slot {
            alloc.arena_offset = Some(slots[slot_id].offset);
        }
    }

    plan.reusable_slot_count = slots.len();
    plan.arena_workspace_bytes = current_offset;
    plan.total_activation_bytes = current_offset + arg_bytes;
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_mlir;

    #[test]
    fn test_memory_plan_slot_reuse_and_dead_donor_aliasing() {
        // Forked graph where %t1 stays live across %t2 -> cannot reuse %t1 in-place for %t2
        let fork_mlir = concat!(
            "module @fork_plan {\n",
            "  func.func @f(%x: tensor<8xf32>) -> tensor<8xf32> {\n",
            "    %t1 = stablehlo.tanh %x : tensor<8xf32>\n",
            "    %t2 = stablehlo.exponential %t1 {inplace_operand = 0 : i64} : tensor<8xf32>\n",
            "    %out = stablehlo.add %t1, %t2 : tensor<8xf32>\n",
            "    func.return %out : tensor<8xf32>\n",
            "  }\n",
            "}\n",
        );
        let fork_mod = parse_mlir(fork_mlir).expect("parse fork");
        let fork_plan = build_memory_plan(&fork_mod);
        assert!(fork_plan.reusable_slot_count >= 2);
        assert_eq!(fork_plan.inplace_reuse_count, 0);

        // Linear chain where %t1 dies at %t2 -> dead-donor in-place aliasing compresses to 1 slot
        let seq_mlir = concat!(
            "module @seq_plan {\n",
            "  func.func @f(%x: tensor<8xf32>) -> tensor<8xf32> {\n",
            "    %t1 = stablehlo.tanh %x : tensor<8xf32>\n",
            "    %t2 = stablehlo.exponential %t1 {inplace_operand = 0 : i64} : tensor<8xf32>\n",
            "    %t3 = stablehlo.negate %t2 {inplace_operand = 0 : i64} : tensor<8xf32>\n",
            "    func.return %t3 : tensor<8xf32>\n",
            "  }\n",
            "}\n",
        );
        let seq_mod = parse_mlir(seq_mlir).expect("parse seq");
        let seq_plan = build_memory_plan(&seq_mod);
        assert_eq!(seq_plan.reusable_slot_count, 1);
        assert_eq!(seq_plan.inplace_reuse_count, 2);
        assert!(seq_plan.saved_activation_bytes() >= 64);
    }
}
