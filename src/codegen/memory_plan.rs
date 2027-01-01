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
    region_id: RegionId,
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
    max_first_def: usize,
    max_last_use: usize,
    intervals: Vec<(usize, usize)>,
    offset: usize,
}

impl ArenaSlot {
    fn new(bytes: usize, first_def: usize, last_use: usize) -> Self {
        Self {
            max_bytes: bytes,
            max_first_def: first_def,
            max_last_use: last_use,
            intervals: vec![(first_def, last_use)],
            offset: 0,
        }
    }

    fn assign(&mut self, bytes: usize, first_def: usize, last_use: usize) {
        self.max_bytes = self.max_bytes.max(bytes);
        if self.intervals.is_empty() {
            self.max_first_def = first_def;
            self.max_last_use = last_use;
        } else {
            self.max_first_def = self.max_first_def.max(first_def);
            self.max_last_use = self.max_last_use.max(last_use);
        }
        self.intervals.push((first_def, last_use));
    }

    /// Two values conflict if their live ranges overlap, OR if one is defined at the exact
    /// step `s == e` where the other has its last use (because loops read operands while
    /// writing the result buffer). Thus reuse requires `first_def > e || s > last_use`.
    fn conflicts_with(&self, first_def: usize, last_use: usize) -> bool {
        if self.intervals.is_empty() {
            return false;
        }
        // When `self.max_first_def <= last_use`, every stored interval `(s, e)` satisfies
        // `s <= last_use`, so overlap reduces to `first_def <= max(e)` in O(1) time.
        if self.max_first_def <= last_use {
            return first_def <= self.max_last_use;
        }
        self.intervals
            .iter()
            .any(|&(s, e)| first_def <= e && s <= last_use)
    }
}

/// Computes a liveness-guided static memory and arena buffer reuse plan for `module`.
pub fn build_memory_plan(module: &Module) -> MemoryPlan {
    let liveness = compute_module_liveness(module);
    build_memory_plan_from_liveness(module, module.root_region, &liveness)
}

/// Computes a liveness-guided static memory and arena buffer reuse plan scoped to a
/// single `func.func` operation (`fn_op_id`).
pub fn build_function_memory_plan(module: &Module, fn_op_id: OpId) -> MemoryPlan {
    let mut liveness = HashMap::new();
    let fn_op = &module.ops[fn_op_id];
    let Some(&reg_id) = fn_op.regions.first() else {
        return MemoryPlan::default();
    };
    if let Some(&blk_id) = module.regions[reg_id].blocks.first() {
        for iv in compute_block_liveness(module, blk_id) {
            liveness.insert(iv.value, iv);
        }
    }
    build_memory_plan_from_liveness(module, reg_id, &liveness)
}

/// Per-function [`MemoryPlan`]s and saturating module-level summary totals.
#[derive(Debug, Clone, Default)]
pub(crate) struct ModuleMemoryPlanSummary {
    pub(crate) fn_plans: Vec<MemoryPlan>,
    pub(crate) total_constant_bytes: usize,
    pub(crate) total_activation_bytes: usize,
    pub(crate) naive_activation_bytes: usize,
    pub(crate) reusable_slot_count: usize,
    pub(crate) saved_activation_bytes: usize,
}

fn summarize_function_memory_plans(fn_plans: Vec<MemoryPlan>) -> ModuleMemoryPlanSummary {
    let mut total_constant_bytes = 0usize;
    let mut total_activation_bytes = 0usize;
    let mut naive_activation_bytes = 0usize;
    let mut reusable_slot_count = 0usize;
    for fn_plan in &fn_plans {
        total_constant_bytes = total_constant_bytes.saturating_add(fn_plan.total_constant_bytes);
        total_activation_bytes =
            total_activation_bytes.saturating_add(fn_plan.total_activation_bytes);
        naive_activation_bytes =
            naive_activation_bytes.saturating_add(fn_plan.naive_activation_bytes);
        reusable_slot_count = reusable_slot_count.saturating_add(fn_plan.reusable_slot_count);
    }
    let saved_activation_bytes = naive_activation_bytes.saturating_sub(total_activation_bytes);
    ModuleMemoryPlanSummary {
        fn_plans,
        total_constant_bytes,
        total_activation_bytes,
        naive_activation_bytes,
        reusable_slot_count,
        saved_activation_bytes,
    }
}

/// Builds per-function [`MemoryPlan`]s for `funcs` and aggregates saturating module totals.
pub(crate) fn build_module_function_memory_plans(
    module: &Module,
    funcs: &[OpId],
) -> ModuleMemoryPlanSummary {
    let fn_plans: Vec<MemoryPlan> = funcs
        .iter()
        .map(|&fn_op_id| build_function_memory_plan(module, fn_op_id))
        .collect();
    summarize_function_memory_plans(fn_plans)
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

fn constant_storage_bytes(module: &Module, def: ValueDef, default_bytes: usize) -> usize {
    if let ValueDef::OpResult { op: op_id, .. } = def
        && let Some(op) = module.ops.get(op_id)
        && let Some(Attribute::TensorRef { key, .. }) = op.attributes.get("value")
        && let Some(entry) = module.tensor_store.get(key)
    {
        return entry.storage_bytes();
    }
    default_bytes
}

fn build_memory_plan_from_liveness(
    module: &Module,
    region_id: RegionId,
    liveness: &HashMap<ValueId, LiveInterval>,
) -> MemoryPlan {
    let mut plan = MemoryPlan::default();
    let mut slots: Vec<ArenaSlot> = Vec::new();
    let mut seen = HashSet::new();
    let mut ordered_values = Vec::new();
    collect_ordered_region_values(module, region_id, &mut seen, &mut ordered_values);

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
            .unwrap_or_else(|| format!("v_{val_id:?}"));

        if iv.is_constant {
            let const_bytes = constant_storage_bytes(module, val.def, storage_bytes);
            plan.total_constant_bytes = plan.total_constant_bytes.saturating_add(const_bytes);
            plan.push_allocation(BufferAllocation {
                value_id: Some(val_id),
                name,
                num_elements: elems,
                byte_size: const_bytes,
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
            slots[donor_slot].assign(bytes, iv.first_def, iv.last_use);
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
                slots[idx].assign(bytes, iv.first_def, iv.last_use);
                idx
            } else {
                let idx = slots.len();
                slots.push(ArenaSlot::new(bytes, iv.first_def, iv.last_use));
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

    #[test]
    fn test_arena_slot_exact_boundaries_and_empty_slot() {
        let mut slot = ArenaSlot {
            max_bytes: 0,
            max_first_def: 0,
            max_last_use: 0,
            intervals: Vec::new(),
            offset: 0,
        };
        assert!(!slot.conflicts_with(0, 0));
        assert!(!slot.conflicts_with(2, 5));

        slot.assign(64, 2, 5);
        assert_eq!(slot.max_bytes, 64);
        assert_eq!(slot.max_first_def, 2);
        assert_eq!(slot.max_last_use, 5);

        // Exact boundary `first_def == e` conflicts; `first_def == e + 1` does not.
        assert!(slot.conflicts_with(5, 8));
        assert!(!slot.conflicts_with(6, 8));

        slot.assign(128, 6, 9);
        assert_eq!(slot.max_bytes, 128);
        assert_eq!(slot.max_first_def, 6);
        assert_eq!(slot.max_last_use, 9);
        assert!(slot.conflicts_with(9, 12));
        assert!(!slot.conflicts_with(10, 12));
    }

    #[test]
    fn test_arena_slot_out_of_order_fallback() {
        let mut slot = ArenaSlot::new(32, 2, 4);
        slot.assign(64, 10, 12);
        assert_eq!(slot.max_first_def, 10);
        assert_eq!(slot.max_last_use, 12);

        // Queries with `last_use < max_first_def` exercise the exact linear fallback.
        let queries = [
            ((0, 1), false),
            ((0, 2), true),
            ((3, 3), true),
            ((4, 6), true),
            ((5, 9), false),
            ((5, 10), true),
            ((0, 0), false),
        ];
        for ((first_def, last_use), expected) in queries {
            assert_eq!(
                slot.conflicts_with(first_def, last_use),
                expected,
                "interval ({first_def}, {last_use})"
            );
        }

        // Inserting an out-of-order `(0, 0)` interval keeps bounds intact and is detected.
        slot.assign(16, 0, 0);
        assert_eq!(slot.max_first_def, 10);
        assert_eq!(slot.max_last_use, 12);
        assert!(slot.conflicts_with(0, 0));
        assert!(!slot.conflicts_with(1, 1));
    }

    #[test]
    fn test_memory_plan_exact_boundary_and_inplace_extension_reuse() {
        // Without inplace_operand: %t1 is [1, 2], %t2 is [2, 3], %t3 is [3, 5].
        // %t2 conflicts with %t1 at step 2; %t3 starts at 3 > %t1.last_use (2) and reuses slot 0.
        let boundary_mlir = concat!(
            "module @boundary_plan {\n",
            "  func.func @f(%x: tensor<8xf32>) -> tensor<8xf32> {\n",
            "    %t1 = stablehlo.tanh %x : tensor<8xf32>\n",
            "    %t2 = stablehlo.exponential %t1 : tensor<8xf32>\n",
            "    %t3 = stablehlo.negate %t2 : tensor<8xf32>\n",
            "    func.return %t3 : tensor<8xf32>\n",
            "  }\n",
            "}\n",
        );
        let boundary_mod = parse_mlir(boundary_mlir).expect("parse boundary");
        let boundary_plan = build_memory_plan(&boundary_mod);
        assert_eq!(boundary_plan.reusable_slot_count, 2);
        assert_eq!(boundary_plan.inplace_reuse_count, 0);

        let slots: Vec<Option<usize>> = boundary_plan
            .allocations
            .iter()
            .filter(|a| a.arena_slot.is_some())
            .map(|a| a.arena_slot)
            .collect();
        assert_eq!(slots, vec![Some(0), Some(1), Some(0)]);

        // With inplace_operand on %t2 and a later independent consumer %t4:
        // %t2 extends %t1's slot to step 3 (`conflicts_with(3, 3)`), and %t4 at step 4
        // reuses slot 0 after %t2 dies at step 3.
        let inplace_mlir = concat!(
            "module @inplace_ext_plan {\n",
            "  func.func @f(%x: tensor<8xf32>) -> tensor<8xf32> {\n",
            "    %t1 = stablehlo.tanh %x : tensor<8xf32>\n",
            "    %t2 = stablehlo.exponential %t1 {inplace_operand = 0 : i64} : tensor<8xf32>\n",
            "    %t3 = stablehlo.negate %t2 : tensor<8xf32>\n",
            "    %t4 = stablehlo.tanh %t3 : tensor<8xf32>\n",
            "    func.return %t4 : tensor<8xf32>\n",
            "  }\n",
            "}\n",
        );
        let inplace_mod = parse_mlir(inplace_mlir).expect("parse inplace");
        let inplace_plan = build_memory_plan(&inplace_mod);
        assert_eq!(inplace_plan.reusable_slot_count, 2);
        assert_eq!(inplace_plan.inplace_reuse_count, 1);

        let inplace_slots: Vec<Option<usize>> = inplace_plan
            .allocations
            .iter()
            .filter(|a| a.arena_slot.is_some())
            .map(|a| a.arena_slot)
            .collect();
        assert_eq!(inplace_slots, vec![Some(0), Some(0), Some(1), Some(0)]);
    }

    #[test]
    fn test_memory_plan_multi_function_module() {
        let mlir = concat!(
            "module @multi_fn {\n",
            "  func.func @f1(%x: tensor<8xf32>) -> tensor<8xf32> {\n",
            "    %a = stablehlo.tanh %x : tensor<8xf32>\n",
            "    %b = stablehlo.negate %a : tensor<8xf32>\n",
            "    func.return %b : tensor<8xf32>\n",
            "  }\n",
            "  func.func @f2(%y: tensor<8xf32>) -> tensor<8xf32> {\n",
            "    %c = stablehlo.exponential %y : tensor<8xf32>\n",
            "    %d = stablehlo.tanh %c {inplace_operand = 0 : i64} : tensor<8xf32>\n",
            "    func.return %d : tensor<8xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = parse_mlir(mlir).expect("parse multi_fn");
        let plan = build_memory_plan(&module);

        // @f1 uses 2 slots; @f2 has disjoint step offsets and reuses slot 0 with in-place aliasing.
        assert_eq!(plan.reusable_slot_count, 2);
        assert_eq!(plan.inplace_reuse_count, 1);
        assert_eq!(plan.arena_workspace_bytes, 64);

        let fns = module.functions();
        assert_eq!(fns.len(), 2);
        let f1_plan = build_function_memory_plan(&module, fns[0]);
        let f2_plan = build_function_memory_plan(&module, fns[1]);
        assert_eq!(f1_plan.reusable_slot_count, 2);
        assert_eq!(f2_plan.reusable_slot_count, 1);
        assert_eq!(f2_plan.inplace_reuse_count, 1);
    }

    fn build_reference_linear_plan(module: &Module) -> MemoryPlan {
        struct ReferenceSlot {
            max_bytes: usize,
            intervals: Vec<(usize, usize)>,
            offset: usize,
        }

        let liveness = compute_module_liveness(module);
        let mut plan = MemoryPlan::default();
        let mut slots: Vec<ReferenceSlot> = Vec::new();
        let mut seen = HashSet::new();
        let mut ordered_values = Vec::new();
        collect_ordered_region_values(module, module.root_region, &mut seen, &mut ordered_values);

        let linear_conflicts = |intervals: &[(usize, usize)], first_def: usize, last_use: usize| {
            intervals
                .iter()
                .any(|&(s, e)| first_def <= e && s <= last_use)
        };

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
                .unwrap_or_else(|| format!("v_{val_id:?}"));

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

            let bytes = storage_bytes.max(elems * 4);
            plan.naive_activation_bytes += bytes;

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
                        || !linear_conflicts(
                            &slots[donor_slot].intervals,
                            iv.first_def + 1,
                            iv.last_use,
                        ));
                if can_extend {
                    inplace_donor = Some((donor_id, donor_slot));
                }
            }

            let (assigned_slot, inplace_from) = if let Some((donor_id, donor_slot)) = inplace_donor
            {
                slots[donor_slot].max_bytes = slots[donor_slot].max_bytes.max(bytes);
                slots[donor_slot]
                    .intervals
                    .push((iv.first_def, iv.last_use));
                plan.inplace_reuse_count += 1;
                (donor_slot, Some(donor_id))
            } else {
                let mut best_slot_idx: Option<usize> = None;
                for (idx, slot) in slots.iter().enumerate() {
                    if !linear_conflicts(&slot.intervals, iv.first_def, iv.last_use) {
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
                    slots.push(ReferenceSlot {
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

        let mut current_offset = 0usize;
        for slot in &mut slots {
            slot.offset = current_offset;
            current_offset += slot.max_bytes;
        }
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

    fn assert_plans_identical(actual: &MemoryPlan, expected: &MemoryPlan) {
        assert_eq!(actual.total_constant_bytes, expected.total_constant_bytes);
        assert_eq!(
            actual.total_activation_bytes,
            expected.total_activation_bytes
        );
        assert_eq!(
            actual.naive_activation_bytes,
            expected.naive_activation_bytes
        );
        assert_eq!(actual.reusable_slot_count, expected.reusable_slot_count);
        assert_eq!(actual.arena_workspace_bytes, expected.arena_workspace_bytes);
        assert_eq!(actual.inplace_reuse_count, expected.inplace_reuse_count);
        assert_eq!(actual.allocations.len(), expected.allocations.len());

        for (a, e) in actual.allocations.iter().zip(expected.allocations.iter()) {
            assert_eq!(a.value_id, e.value_id);
            assert_eq!(a.byte_size, e.byte_size);
            assert_eq!(a.is_constant, e.is_constant);
            assert_eq!(a.first_def, e.first_def);
            assert_eq!(a.last_use, e.last_use);
            assert_eq!(a.arena_slot, e.arena_slot);
            assert_eq!(a.arena_offset, e.arena_offset);
            assert_eq!(a.inplace_from, e.inplace_from);
        }
    }

    #[test]
    fn test_memory_plan_standalone_out_of_order_module_equivalence() {
        // Standalone module without `func.func`: top-level ops receive monotonic steps (>= 1),
        // while nested region op results receive `(0, 0)` fallback intervals after higher steps.
        let mlir = concat!(
            "module @standalone_ooo {\n",
            "  %c = stablehlo.constant dense<1.0> : tensor<8xf32>\n",
            "  %t1 = stablehlo.tanh %c : tensor<8xf32>\n",
            "  %t2 = stablehlo.exponential %t1 : tensor<8xf32>\n",
            "  %r = \"stablehlo.reduce\"(%t2) ({\n",
            "    ^bb0(%arg0: tensor<8xf32>):\n",
            "      %nested = stablehlo.negate %arg0 : tensor<8xf32>\n",
            "      stablehlo.return %nested : tensor<8xf32>\n",
            "  }) : (tensor<8xf32>) -> tensor<8xf32>\n",
            "  %t3 = stablehlo.tanh %r : tensor<8xf32>\n",
            "}\n",
        );
        let module = parse_mlir(mlir).expect("parse standalone_ooo");

        let actual = build_memory_plan(&module);
        let expected = build_reference_linear_plan(&module);
        assert_plans_identical(&actual, &expected);
        assert!(
            actual
                .allocations
                .iter()
                .any(|a| a.arena_slot.is_some() && a.first_def == 0 && a.last_use == 0)
        );
    }

    #[test]
    fn test_memory_plan_deep_llama_equivalence() {
        let cfg = r#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 128,
            "rms_norm_eps": 1e-5
        }"#;
        let mut module =
            crate::ir::import_hf_config_json_with_options(cfg, None, true).expect("import 32L");
        let registry = crate::passes::PassRegistry::with_builtin_passes();
        let mut pm = crate::passes::PassManager::from_pipeline_str(&registry, "O3")
            .expect("build O3 pipeline");
        pm.run(&mut module).expect("run O3 pipeline");

        let actual = build_memory_plan(&module);
        let expected = build_reference_linear_plan(&module);
        assert_plans_identical(&actual, &expected);
        assert!(actual.reusable_slot_count > 0);
        assert!(actual.saved_activation_bytes() > 0);
    }

    #[test]
    fn test_build_function_memory_plan_scoped_to_function_region() {
        let mlir = concat!(
            "module @scoped_fns {\n",
            "  func.func @f1(%x: tensor<8xf32>) -> tensor<8xf32> {\n",
            "    %a = stablehlo.tanh %x : tensor<8xf32>\n",
            "    func.return %a : tensor<8xf32>\n",
            "  }\n",
            "  func.func @f2(%y: tensor<16xf32>) -> tensor<16xf32> {\n",
            "    %c = stablehlo.exponential %y : tensor<16xf32>\n",
            "    %d = stablehlo.negate %c : tensor<16xf32>\n",
            "    func.return %d : tensor<16xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = parse_mlir(mlir).expect("parse scoped_fns");
        let fns = module.functions();
        assert_eq!(fns.len(), 2);

        let f1_plan = build_function_memory_plan(&module, fns[0]);
        let f2_plan = build_function_memory_plan(&module, fns[1]);

        let f1_ids: HashSet<ValueId> = f1_plan
            .allocations
            .iter()
            .filter_map(|a| a.value_id)
            .collect();
        let f2_ids: HashSet<ValueId> = f2_plan
            .allocations
            .iter()
            .filter_map(|a| a.value_id)
            .collect();
        assert_eq!(f1_ids.len(), 2);
        assert_eq!(f2_ids.len(), 3);
        assert!(f1_ids.is_disjoint(&f2_ids));
        assert_eq!(f1_plan.arena_workspace_bytes, 32);
        assert_eq!(f2_plan.arena_workspace_bytes, 128);
    }

    #[test]
    fn test_build_module_function_memory_plans_aggregates_and_saturates() {
        let mlir = concat!(
            "module @agg_fns {\n",
            "  func.func @f1(%x: tensor<8xf32>) -> tensor<8xf32> {\n",
            "    %k = stablehlo.constant dense<1.0> : tensor<4xf32>\n",
            "    %a = stablehlo.tanh %x : tensor<8xf32>\n",
            "    %b = stablehlo.exponential %a : tensor<8xf32>\n",
            "    %c = stablehlo.negate %b : tensor<8xf32>\n",
            "    func.return %c : tensor<8xf32>\n",
            "  }\n",
            "  func.func @f2(%y: tensor<16xf32>) -> tensor<16xf32> {\n",
            "    %k2 = stablehlo.constant dense<2.0> : tensor<8xf32>\n",
            "    %d = stablehlo.tanh %y : tensor<16xf32>\n",
            "    %e = stablehlo.negate %d : tensor<16xf32>\n",
            "    func.return %e : tensor<16xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = parse_mlir(mlir).expect("parse agg_fns");
        let fns = module.functions();
        let f1_plan = build_function_memory_plan(&module, fns[0]);
        let f2_plan = build_function_memory_plan(&module, fns[1]);

        let summary = build_module_function_memory_plans(&module, &fns);
        assert_eq!(summary.fn_plans.len(), 2);
        assert_eq!(
            summary.total_constant_bytes,
            f1_plan.total_constant_bytes + f2_plan.total_constant_bytes
        );
        assert_eq!(
            summary.total_activation_bytes,
            f1_plan.total_activation_bytes + f2_plan.total_activation_bytes
        );
        assert_eq!(
            summary.naive_activation_bytes,
            f1_plan.naive_activation_bytes + f2_plan.naive_activation_bytes
        );
        assert_eq!(
            summary.reusable_slot_count,
            f1_plan.reusable_slot_count + f2_plan.reusable_slot_count
        );
        assert_eq!(
            summary.saved_activation_bytes,
            summary
                .naive_activation_bytes
                .saturating_sub(summary.total_activation_bytes)
        );
        assert!(summary.total_constant_bytes > 0);
        assert!(summary.saved_activation_bytes > 0);

        let empty = build_module_function_memory_plans(&module, &[]);
        assert!(empty.fn_plans.is_empty());
        assert_eq!(empty.total_constant_bytes, 0);
        assert_eq!(empty.total_activation_bytes, 0);
        assert_eq!(empty.naive_activation_bytes, 0);
        assert_eq!(empty.reusable_slot_count, 0);
        assert_eq!(empty.saved_activation_bytes, 0);

        let saturated = summarize_function_memory_plans(vec![
            MemoryPlan {
                total_constant_bytes: usize::MAX - 4,
                total_activation_bytes: 100,
                naive_activation_bytes: usize::MAX - 2,
                reusable_slot_count: usize::MAX - 1,
                ..MemoryPlan::default()
            },
            MemoryPlan {
                total_constant_bytes: 16,
                total_activation_bytes: 50,
                naive_activation_bytes: 16,
                reusable_slot_count: 8,
                ..MemoryPlan::default()
            },
        ]);
        assert_eq!(saturated.total_constant_bytes, usize::MAX);
        assert_eq!(saturated.total_activation_bytes, 150);
        assert_eq!(saturated.naive_activation_bytes, usize::MAX);
        assert_eq!(saturated.reusable_slot_count, usize::MAX);
        assert_eq!(saturated.saved_activation_bytes, usize::MAX - 150);
    }
}
