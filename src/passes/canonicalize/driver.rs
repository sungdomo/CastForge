//! Composite Canonicalization (`canonicalize`) and Topological / Peak-Memory Scheduling
//! (`topological-sort`).

use crate::ir::{Attribute, BlockId, Module, OpId, ValueDef, ValueId};
use crate::passes::{
    CsePass, DeadCodeEliminationPass, FoldViewsPass, Pass, PassResult, SimplifyAlgebraicPass,
};
use anyhow::Result;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Composite Canonicalize & Topological Scheduling Pass (`canonicalize`).
///
/// - `mode = "all"` (default): Runs fixed-point canonicalization (`cse`, `fold-constants`,
///   `simplify-algebraic`, `fold-views`, `dce`) and optional `toposort`.
/// - `mode = "toposort"` / `"standard"`: Reorders operations for SSA def-before-use.
/// - `mode = "min_memory"` / `"memory"` / `"sethi_ullman"`: Reorders operations to minimize
///   peak live tensor memory footprint.
pub struct CanonicalizePass {
    pub mode: String,
    pub toposort: bool,
}

impl Default for CanonicalizePass {
    fn default() -> Self {
        Self {
            mode: "all".to_string(),
            toposort: false,
        }
    }
}

impl Pass for CanonicalizePass {
    fn name(&self) -> &'static str {
        "canonicalize"
    }

    fn description(&self) -> &'static str {
        concat!(
            "Composite canonicalization & topological/peak-memory scheduler ",
            "(mode=all|toposort|min_memory)"
        )
    }

    fn child_passes(&self) -> &'static [&'static str] {
        &[
            "cse",
            "simplify-algebraic",
            "fold-views",
            "dce",
            "topological-sort",
        ]
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let m = self.mode.to_ascii_lowercase();
        if matches!(m.as_str(), "toposort" | "standard" | "topo") {
            return Ok(TopologicalSortPass {
                mode: "standard".to_string(),
            }
            .run(module)?
            .with_name(self.name()));
        }
        if matches!(m.as_str(), "min_memory" | "memory" | "sethi_ullman") {
            return Ok(TopologicalSortPass {
                mode: "min_memory".to_string(),
            }
            .run(module)?
            .with_name(self.name()));
        }

        let (mut all_steps, _) = self.run_fixpoint(module)?;

        if self.toposort {
            all_steps.push(TopologicalSortPass::default().run(module)?);
        }

        Ok(PassResult::aggregate(self.name(), &all_steps))
    }
}

impl CanonicalizePass {
    fn run_fixpoint(&self, module: &mut Module) -> Result<(Vec<PassResult>, usize)> {
        let mut all_steps = Vec::new();
        let mut iterations = 0usize;
        for _ in 0..8 {
            iterations += 1;
            let (cse_res, cse_needs_rerun) = CsePass::default().run_for_canonicalize(module);
            let alg_res = SimplifyAlgebraicPass::default().run(module)?;
            let views_res = FoldViewsPass::default().run(module)?;
            let dce_res = DeadCodeEliminationPass::default().run(module)?;
            let downstream_changed = alg_res.changed || views_res.changed || dce_res.changed;
            all_steps.extend([cse_res, alg_res, views_res, dce_res]);
            if !downstream_changed && !cse_needs_rerun {
                break;
            }
        }
        Ok((all_steps, iterations))
    }
}

/// Topological Sort & Peak-Memory Scheduler Pass (`topological-sort`).
pub struct TopologicalSortPass {
    pub mode: String,
}

impl Default for TopologicalSortPass {
    fn default() -> Self {
        Self {
            mode: "standard".to_string(),
        }
    }
}

impl Pass for TopologicalSortPass {
    fn name(&self) -> &'static str {
        "topological-sort"
    }

    fn description(&self) -> &'static str {
        "Reorders operations for SSA def-before-use and optional peak-memory minimization"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let min_mem = matches!(
            self.mode.to_ascii_lowercase().as_str(),
            "min_memory" | "memory" | "sethi_ullman"
        );
        let mut modified = 0usize;
        let blocks: Vec<BlockId> = module.blocks.keys().collect();

        for block_id in blocks {
            let orig_ops = module.block_ops(block_id);
            if orig_ops.len() <= 1 {
                continue;
            }
            let sorted = if min_mem {
                schedule_min_memory(module, &orig_ops)
            } else {
                schedule_dfs(module, &orig_ops)
            };

            let mut attr_added = false;
            if min_mem
                && let Some(&target_op) = sorted.iter().rev().find(|&&id| {
                    module.ops.get(id).is_some_and(|o| {
                        !o.is_op("func", "return")
                            && !o.is_op("stablehlo", "return")
                            && !o.is_op("stablehlo", "constant")
                    })
                })
                && module.ops[target_op]
                    .attributes
                    .insert(
                        "castforge.min_memory_scheduled".to_string(),
                        Attribute::Bool(true),
                    )
                    .is_none()
            {
                attr_added = true;
            }

            if sorted != orig_ops || attr_added {
                module.set_block_ops(block_id, sorted);
                modified += 1;
            }
        }

        if min_mem {
            for fn_id in module.functions() {
                if module.ops[fn_id]
                    .attributes
                    .insert(
                        "castforge.min_memory_scheduled".to_string(),
                        Attribute::Bool(true),
                    )
                    .is_none()
                {
                    modified += 1;
                }
            }
        }

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: modified > 0,
            ops_removed: 0,
            ops_modified: modified,
            ops_created: 0,
        })
    }
}

fn collect_op_operands(module: &Module, op_id: OpId) -> Vec<ValueId> {
    let mut vals = Vec::new();
    let Some(op) = module.ops.get(op_id) else {
        return vals;
    };
    vals.extend(op.operands.iter().copied());
    let mut region_stack = op.regions.clone();
    while let Some(reg_id) = region_stack.pop() {
        let Some(reg) = module.regions.get(reg_id) else {
            continue;
        };
        for &blk_id in &reg.blocks {
            let Some(blk) = module.blocks.get(blk_id) else {
                continue;
            };
            for &inner_op_id in &blk.ops {
                if let Some(inner_op) = module.ops.get(inner_op_id) {
                    vals.extend(inner_op.operands.iter().copied());
                    region_stack.extend(inner_op.regions.iter().copied());
                }
            }
        }
    }
    vals
}

fn schedule_dfs(module: &Module, orig_ops: &[OpId]) -> Vec<OpId> {
    let block_op_set: HashSet<OpId> = orig_ops.iter().copied().collect();
    let mut visited: HashSet<OpId> = HashSet::new();
    let mut sorted: Vec<OpId> = Vec::with_capacity(orig_ops.len());
    let mut terminators: Vec<OpId> = Vec::new();
    let mut prev_impure: Option<OpId> = None;
    let mut extra_deps: HashMap<OpId, Vec<OpId>> = HashMap::new();

    for &op_id in orig_ops {
        let is_term = module.ops.get(op_id).is_some_and(|o| o.is_terminator());
        if !is_term && !module.is_op_pure(op_id) {
            if let Some(prev) = prev_impure {
                extra_deps.entry(op_id).or_default().push(prev);
            }
            prev_impure = Some(op_id);
        }
    }

    let mut stack: Vec<(OpId, bool)> = Vec::new();
    for &op_id in orig_ops {
        let is_term = module.ops.get(op_id).is_some_and(|o| o.is_terminator());
        if is_term {
            terminators.push(op_id);
            continue;
        }
        if visited.contains(&op_id) {
            continue;
        }
        stack.push((op_id, false));
        while let Some((cur, expanded)) = stack.pop() {
            if expanded {
                sorted.push(cur);
                continue;
            }
            if !visited.insert(cur) {
                continue;
            }
            stack.push((cur, true));
            let mut deps: Vec<OpId> = collect_op_operands(module, cur)
                .into_iter()
                .filter_map(|operand| {
                    if let ValueDef::OpResult { op: prod_op, .. } = module.values[operand].def
                        && block_op_set.contains(&prod_op)
                    {
                        Some(prod_op)
                    } else {
                        None
                    }
                })
                .collect();
            if let Some(impure_preds) = extra_deps.get(&cur) {
                deps.extend(impure_preds.iter().copied());
            }
            for dep in deps.into_iter().rev() {
                if !visited.contains(&dep) {
                    stack.push((dep, false));
                }
            }
        }
    }
    sorted.extend(terminators);
    sorted
}

fn schedule_min_memory(module: &Module, orig_ops: &[OpId]) -> Vec<OpId> {
    let block_op_set: HashSet<OpId> = orig_ops.iter().copied().collect();
    let mut non_term_ops: Vec<OpId> = Vec::new();
    let mut terminators: Vec<OpId> = Vec::new();
    for &op_id in orig_ops {
        let is_term = module
            .ops
            .get(op_id)
            .is_some_and(|o| o.is_op("func", "return") || o.is_op("stablehlo", "return"));
        if is_term {
            terminators.push(op_id);
        } else {
            non_term_ops.push(op_id);
        }
    }

    let n = non_term_ops.len();
    let orig_pos: HashMap<OpId, usize> = non_term_ops
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();

    let mut in_degree: Vec<usize> = vec![0; n];
    let mut users: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut op_operands: Vec<Vec<ValueId>> = vec![Vec::new(); n];
    let mut const_rank: Vec<i32> = vec![1; n];
    let mut alloc_bytes: Vec<i64> = vec![0; n];
    let mut remaining_uses: HashMap<ValueId, usize> = HashMap::new();
    let mut value_consumers: HashMap<ValueId, Vec<usize>> = HashMap::new();
    let mut val_bytes_map: HashMap<ValueId, i64> = HashMap::new();
    let mut preds: HashSet<OpId> = HashSet::new();

    for (idx, &op_id) in non_term_ops.iter().enumerate() {
        if let Some(op) = module.ops.get(op_id) {
            let is_const = op.is_op("stablehlo", "constant");
            const_rank[idx] = i32::from(!is_const);
            alloc_bytes[idx] = if is_const {
                0
            } else {
                op.results.iter().map(|&r| val_bytes(module, r)).sum()
            };

            let operands = collect_op_operands(module, op_id);
            preds.clear();
            for &v in &operands {
                *remaining_uses.entry(v).or_insert(0) += 1;
                val_bytes_map
                    .entry(v)
                    .or_insert_with(|| val_bytes(module, v));
                let consumers = value_consumers.entry(v).or_default();
                if consumers.last() != Some(&idx) {
                    consumers.push(idx);
                }
                if let ValueDef::OpResult { op: prod_op, .. } = module.values[v].def
                    && block_op_set.contains(&prod_op)
                    && prod_op != op_id
                {
                    preds.insert(prod_op);
                }
            }
            op_operands[idx] = operands;
            in_degree[idx] = preds.len();
            for &p in &preds {
                if let Some(&p_idx) = orig_pos.get(&p) {
                    users[p_idx].push(idx);
                }
            }
        }
    }
    for &term_id in &terminators {
        for v in collect_op_operands(module, term_id) {
            *remaining_uses.entry(v).or_insert(0) += 1;
        }
    }

    let mut current_net_delta: Vec<i64> = vec![0; n];
    let mut is_ready: Vec<bool> = vec![false; n];
    let mut ready_heap: BinaryHeap<Reverse<(i32, i64, usize)>> = BinaryHeap::new();

    for idx in 0..n {
        if in_degree[idx] == 0 {
            let freed_bytes: i64 = op_operands[idx]
                .iter()
                .filter(|v| remaining_uses.get(v).copied().unwrap_or(0) == 1)
                .map(|v| val_bytes_map.get(v).copied().unwrap_or(4))
                .sum();
            let net_delta = alloc_bytes[idx] - freed_bytes;
            current_net_delta[idx] = net_delta;
            is_ready[idx] = true;
            ready_heap.push(Reverse((const_rank[idx], net_delta, idx)));
        }
    }

    let mut scheduled: Vec<OpId> = Vec::with_capacity(orig_ops.len());
    let mut is_scheduled: Vec<bool> = vec![false; n];
    let mut newly_last_use: Vec<ValueId> = Vec::new();

    while let Some(Reverse((_, net_delta, idx))) = ready_heap.pop() {
        if !is_ready[idx] || current_net_delta[idx] != net_delta {
            continue;
        }
        is_ready[idx] = false;
        is_scheduled[idx] = true;
        scheduled.push(non_term_ops[idx]);

        newly_last_use.clear();
        for &v in &op_operands[idx] {
            if let Some(cnt) = remaining_uses.get_mut(&v) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 1 {
                    newly_last_use.push(v);
                }
            }
        }
        for &v in &newly_last_use {
            if remaining_uses.get(&v).copied().unwrap_or(0) == 1
                && let Some(consumers) = value_consumers.get(&v)
            {
                let vb = val_bytes_map.get(&v).copied().unwrap_or(4);
                for &consumer_idx in consumers {
                    if is_ready[consumer_idx] {
                        current_net_delta[consumer_idx] -= vb;
                        ready_heap.push(Reverse((
                            const_rank[consumer_idx],
                            current_net_delta[consumer_idx],
                            consumer_idx,
                        )));
                    }
                }
            }
        }

        for &succ_idx in &users[idx] {
            in_degree[succ_idx] = in_degree[succ_idx].saturating_sub(1);
            if in_degree[succ_idx] == 0 {
                let freed_bytes: i64 = op_operands[succ_idx]
                    .iter()
                    .filter(|v| remaining_uses.get(v).copied().unwrap_or(0) == 1)
                    .map(|v| val_bytes_map.get(v).copied().unwrap_or(4))
                    .sum();
                let succ_net_delta = alloc_bytes[succ_idx] - freed_bytes;
                current_net_delta[succ_idx] = succ_net_delta;
                is_ready[succ_idx] = true;
                ready_heap.push(Reverse((const_rank[succ_idx], succ_net_delta, succ_idx)));
            }
        }
    }

    for (idx, &op_id) in non_term_ops.iter().enumerate() {
        if !is_scheduled[idx] {
            scheduled.push(op_id);
        }
    }
    scheduled.extend(terminators);
    scheduled
}

fn val_bytes(module: &Module, val_id: ValueId) -> i64 {
    module.values[val_id]
        .ty
        .as_tensor()
        .and_then(|t| {
            let elems = t.num_elements()?;
            Some(((elems.max(1) * (t.dtype.bit_width() as i64)) + 7) / 8)
        })
        .unwrap_or(4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::parse_mlir;

    #[test]
    fn test_canonicalize_skips_second_iteration_when_only_cse_changes() {
        let mlir = r#"
module @cse_only_canon {
  func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %a = stablehlo.add %x, %y : tensor<4xf32>
    %b = stablehlo.add %x, %y : tensor<4xf32>
    %c = stablehlo.multiply %a, %b : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;
        let mut module = parse_mlir(mlir).expect("parse cse_only_canon");
        let pass = CanonicalizePass::default();
        let (steps, iters) = pass.run_fixpoint(&mut module).expect("run_fixpoint");

        assert_eq!(iters, 1, "expected early exit after iteration 1");
        assert_eq!(steps.len(), 4);
        assert!(steps[0].changed);
        assert!(!steps[1].changed && !steps[2].changed && !steps[3].changed);
        assert!(module.verify().is_ok());

        // A follow-up canonicalize pass must report no further changes.
        let follow_up = CanonicalizePass::default()
            .run(&mut module)
            .expect("follow-up canonicalize");
        assert!(!follow_up.changed);
    }

    #[test]
    fn test_canonicalize_iterates_when_downstream_pass_exposes_new_cse() {
        let mlir = r#"
module @alg_then_cse {
  func.func @main(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<4xf32>
    %x0 = stablehlo.add %x, %zero : tensor<4xf32>
    %a = stablehlo.multiply %x, %y : tensor<4xf32>
    %b = stablehlo.multiply %x0, %y : tensor<4xf32>
    %out = stablehlo.add %a, %b : tensor<4xf32>
    func.return %out : tensor<4xf32>
  }
}
"#;
        let mut module = parse_mlir(mlir).expect("parse alg_then_cse");
        let pass = CanonicalizePass::default();
        let (_steps, iters) = pass.run_fixpoint(&mut module).expect("run_fixpoint");

        assert!(
            iters >= 2,
            "expected multiple iterations when algebraic simplification exposes CSE"
        );
        let mul_count = module
            .live_ops()
            .into_iter()
            .filter(|&id| module.ops[id].is_op("stablehlo", "multiply"))
            .count();
        assert_eq!(mul_count, 1);
        assert!(module.verify().is_ok());
    }

    #[test]
    fn test_canonicalize_single_iteration_on_64_layer_llama() {
        let cfg = r#"{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "hidden_size": 64,
  "intermediate_size": 128,
  "num_hidden_layers": 64,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "vocab_size": 128,
  "rms_norm_eps": 1e-5
}"#;
        let mut module = crate::ir::import_hf_config_json_with_options(cfg, None, true)
            .expect("import 64-layer LLaMA");
        let pass = CanonicalizePass::default();
        let (steps, iters) = pass.run_fixpoint(&mut module).expect("run_fixpoint 64L");

        assert_eq!(iters, 1, "expected single iteration on 64-layer LLaMA");
        assert_eq!(steps.len(), 4);
        assert!(steps[0].changed);
        assert!(!steps[1].changed && !steps[2].changed && !steps[3].changed);
        assert!(module.verify().is_ok());

        let follow_up = CanonicalizePass::default()
            .run(&mut module)
            .expect("follow-up canonicalize on 64L");
        assert!(!follow_up.changed);
    }

    #[test]
    fn test_canonicalize_reruns_when_while_cse_exposes_licm() {
        let mlir = r#"
module @while_cse_licm {
  func.func @main(
    %init: tensor<4xf32>, %x: tensor<4xf32>, %y: tensor<4xf32>, %z: tensor<4xf32>
  ) -> tensor<4xf32> {
    %a = stablehlo.divide %x, %y : tensor<4xf32>
    %loop_out = stablehlo.while %init : (tensor<4xf32>) -> tensor<4xf32> {
      ^bb0(%acc: tensor<4xf32>):
        %b = stablehlo.divide %x, %y : tensor<4xf32>
        %c = stablehlo.add %b, %z : tensor<4xf32>
        %next_acc = stablehlo.add %acc, %c : tensor<4xf32>
        stablehlo.return %next_acc : tensor<4xf32>
    }
    %out = stablehlo.add %a, %loop_out : tensor<4xf32>
    func.return %out : tensor<4xf32>
  }
}
"#;
        let mut module = parse_mlir(mlir).expect("parse while_cse_licm");
        let pass = CanonicalizePass::default();
        let (_steps, iters) = pass.run_fixpoint(&mut module).expect("run_fixpoint");
        assert!(
            iters >= 2,
            "expected rerun when inner while CSE exposes LICM (iters={iters})"
        );
        assert!(module.verify().is_ok());

        // `%c = add %a, %z` must have been hoisted out of the while loop body.
        let fn_id = module.functions()[0];
        let body_blk = module.regions[module.ops[fn_id].regions[0]].blocks[0];
        let outer_adds = module.blocks[body_blk]
            .ops
            .iter()
            .filter(|&&id| module.ops[id].is_op("stablehlo", "add"))
            .count();
        assert!(
            outer_adds >= 2,
            "expected hoisted add in outer block, got {outer_adds}"
        );

        let follow_up = CanonicalizePass::default()
            .run(&mut module)
            .expect("follow-up canonicalize");
        assert!(!follow_up.changed);
    }
}
