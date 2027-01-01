//! Submodule `outline` of `normalize_ir`.

use super::*;
use crate::ir::{Attribute, Module, OpDesc, OpId, OpName, Type, ValueId};
use crate::passes::{Pass, PassResult};
use anyhow::Result;
use indexmap::IndexMap;
use smallvec::{SmallVec, smallvec};
use std::collections::{HashMap, HashSet};

/// Unified Subgraph Outlining, Inlining, Extraction, Deduplication, Composition & Unrolling
/// (`outline-subgraphs`).
pub struct OutlineSubgraphsPass {
    pub mode: String,
    pub dedup: bool,
    pub first: String,
    pub second: String,
    pub entry_name: String,
    pub repeat: usize,
    pub target: String,
    pub stop_at: String,
    pub max_ops: Option<usize>,
    pub keep_op: String,
}

impl Default for OutlineSubgraphsPass {
    fn default() -> Self {
        Self {
            mode: "all".to_string(),
            dedup: false,
            first: String::new(),
            second: String::new(),
            entry_name: "composed_main".to_string(),
            repeat: 1,
            target: String::new(),
            stop_at: String::new(),
            max_ops: None,
            keep_op: String::new(),
        }
    }
}

impl Pass for OutlineSubgraphsPass {
    fn name(&self) -> &'static str {
        "outline-subgraphs"
    }

    fn description(&self) -> &'static str {
        "Unified subgraph outlining, inlining, extraction, function dedup, composition & unrolling"
    }

    fn child_passes(&self) -> &'static [&'static str] {
        &[
            "outline-kernels",
            "inline-calls",
            "extract-subgraph",
            "reduce-ir",
            "dedup-functions",
            "compose-functions",
            "unroll-calls",
        ]
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let m = self.mode.to_ascii_lowercase();
        let mut steps = Vec::new();
        match m.as_str() {
            "inline" | "inliner" | "inline-calls" => {
                steps.push(InlineCallsPass.run(module)?);
            }
            "extract" | "reduce" => {
                steps.push(
                    ExtractSubgraphPass {
                        target: self.target.clone(),
                        stop_at: self.stop_at.clone(),
                        max_ops: self.max_ops,
                        keep_op: self.keep_op.clone(),
                    }
                    .run(module)?,
                );
            }
            "dedup" => {
                steps.push(DedupFunctionsPass.run(module)?);
            }
            "compose" => {
                steps.push(
                    ComposeFunctionsPass {
                        first: self.first.clone(),
                        second: self.second.clone(),
                        entry_name: self.entry_name.clone(),
                        strict: false,
                    }
                    .run(module)?,
                );
            }
            "unroll" => {
                steps.push(
                    UnrollCallsPass {
                        repeat: self.repeat.max(2),
                    }
                    .run(module)?,
                );
            }
            _ => {
                if !self.target.is_empty()
                    || !self.stop_at.is_empty()
                    || self.max_ops.is_some()
                    || !self.keep_op.is_empty()
                {
                    steps.push(
                        ExtractSubgraphPass {
                            target: self.target.clone(),
                            stop_at: self.stop_at.clone(),
                            max_ops: self.max_ops,
                            keep_op: self.keep_op.clone(),
                        }
                        .run(module)?,
                    );
                } else {
                    steps.push(
                        OutlineKernelsPass {
                            mode: self.mode.clone(),
                        }
                        .run(module)?,
                    );
                    if self.dedup {
                        steps.push(DedupFunctionsPass.run(module)?);
                    }
                    if self.repeat > 1 {
                        steps.push(
                            UnrollCallsPass {
                                repeat: self.repeat,
                            }
                            .run(module)?,
                        );
                    }
                }
            }
        }
        Ok(PassResult::aggregate(self.name(), &steps))
    }
}

/// Kernel Subgraph Outliner Pass (`outline-kernels`).
#[derive(Debug, Clone)]
pub struct OutlineKernelsPass {
    pub mode: String,
}

impl Default for OutlineKernelsPass {
    fn default() -> Self {
        Self {
            mode: "all".to_string(),
        }
    }
}

impl Pass for OutlineKernelsPass {
    fn name(&self) -> &'static str {
        "outline-kernels"
    }

    fn description(&self) -> &'static str {
        "Outlines GEMM and composite subgraphs into private func.func kernels + func.call sites"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let Some(&caller_fn_id) = module.functions().first() else {
            return Ok(PassResult::unchanged(self.name()));
        };
        let caller_reg = module.ops[caller_fn_id].regions[0];
        let caller_block = module.regions[caller_reg].blocks[0];
        let ops = module.blocks[caller_block].ops.clone();

        let mode_lc = self.mode.to_ascii_lowercase();
        let mut outlined_count = 0usize;
        let mod_body = module.body_block();

        for op_id in ops {
            let Some(op_ref) = module.ops.get(op_id) else {
                continue;
            };
            let is_match = match mode_lc.as_str() {
                "gemm" | "dot" => op_ref.is_op("stablehlo", "dot_general"),
                "composite" | "composites" => op_ref.is_op("stablehlo", "composite"),
                _ => {
                    op_ref.is_op("stablehlo", "dot_general")
                        || op_ref.is_op("stablehlo", "composite")
                }
            };
            if !is_match || op_ref.results.is_empty() {
                continue;
            }
            let op = op_ref.clone();

            let kernel_sym = format!("outlined_kernel_{outlined_count}");
            outlined_count += 1;

            let kernel_block = module.create_block(None);
            let mut kernel_args: SmallVec<[ValueId; 4]> = SmallVec::new();
            let mut in_types = Vec::with_capacity(op.operands.len());
            for (idx, &opnd) in op.operands.iter().enumerate() {
                let ty = module.values[opnd].ty.clone();
                in_types.push(ty.clone());
                let arg_val =
                    module.add_block_argument(kernel_block, Some(format!("arg{idx}")), ty);
                kernel_args.push(arg_val);
            }

            let out_types: Vec<Type> = op
                .results
                .iter()
                .map(|&r| module.values[r].ty.clone())
                .collect();
            let kernel_res_specs: Vec<(Option<String>, Type)> = out_types
                .iter()
                .enumerate()
                .map(|(i, t)| (Some(format!("k_res{i}")), t.clone()))
                .collect();

            let mut kernel_val_map: HashMap<ValueId, ValueId> = op
                .operands
                .iter()
                .copied()
                .zip(kernel_args.iter().copied())
                .collect();
            let cloned_regions = module.clone_regions_local(&op.regions, &mut kernel_val_map);
            let inner_op_id = module.add_operation(
                kernel_block,
                OpDesc {
                    name: op.name.clone(),
                    operands: kernel_args,
                    result_types: kernel_res_specs,
                    attributes: op.attributes.clone(),
                    regions: cloned_regions,
                    custom_syntax: op.custom_syntax,
                    location: op.location.clone(),
                },
            );
            let inner_results: SmallVec<[ValueId; 4]> =
                SmallVec::from_slice(&module.ops[inner_op_id].results);
            module.add_operation(
                kernel_block,
                OpDesc {
                    operands: inner_results,
                    ..OpDesc::new(OpName::new("func", "return"))
                },
            );

            let kernel_reg = module.create_region(vec![kernel_block]);
            let mut fn_attrs = IndexMap::new();
            fn_attrs.insert(
                "sym_name".to_string(),
                Attribute::String(kernel_sym.clone()),
            );
            fn_attrs.insert(
                "sym_visibility".to_string(),
                Attribute::String("private".to_string()),
            );
            fn_attrs.insert(
                "function_type".to_string(),
                Attribute::Type(Type::Function {
                    inputs: in_types,
                    results: out_types,
                }),
            );
            module.add_operation(
                mod_body,
                OpDesc {
                    attributes: fn_attrs,
                    regions: vec![kernel_reg],
                    ..OpDesc::new(OpName::new("func", "func"))
                },
            );

            let call_res_specs: Vec<(Option<String>, Type)> = op
                .results
                .iter()
                .map(|&r| {
                    (
                        module.values[r].ssa_name.clone(),
                        module.values[r].ty.clone(),
                    )
                })
                .collect();
            let mut call_attrs = IndexMap::new();
            call_attrs.insert("callee".to_string(), Attribute::String(kernel_sym));

            let call_op_id = module.insert_operation_before(
                caller_block,
                op_id,
                OpDesc {
                    operands: op.operands.clone(),
                    result_types: call_res_specs,
                    attributes: call_attrs,
                    location: op.location.clone(),
                    ..OpDesc::new(OpName::new("func", "call"))
                },
            );
            let call_results = module.ops[call_op_id].results.clone();
            for (&old_r, &new_r) in op.results.iter().zip(call_results.iter()) {
                module.replace_all_uses(old_r, new_r);
            }
            module.remove_op(caller_block, op_id);
        }

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: outlined_count > 0,
            ops_removed: outlined_count,
            ops_modified: 0,
            ops_created: outlined_count * 3,
        })
    }
}

/// Links all functions and [`TensorStore`](crate::ir::TensorStore) weights from `other` into
/// `base`, disambiguating colliding symbol names automatically.
pub fn link_modules(base: &mut Module, other: &Module) -> Result<usize> {
    for (_, entry) in other.tensor_store.iter() {
        base.tensor_store.insert(entry.clone());
    }

    let mut existing_syms: HashSet<String> = base
        .functions()
        .into_iter()
        .filter_map(|id| {
            base.ops[id]
                .attributes
                .get("sym_name")
                .and_then(|a| a.as_str())
                .map(str::to_string)
        })
        .collect();

    let mut sym_renames: HashMap<String, String> = HashMap::new();
    let mut fn_plans = Vec::new();
    for src_fn_id in other.functions() {
        let src_fn = &other.ops[src_fn_id];
        let orig_sym = src_fn
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str())
            .unwrap_or("func")
            .to_string();
        let new_sym = if existing_syms.contains(&orig_sym) {
            let mut k = 0usize;
            loop {
                let candidate = format!("{orig_sym}_linked_{k}");
                if !existing_syms.contains(&candidate) {
                    break candidate;
                }
                k += 1;
            }
        } else {
            orig_sym.clone()
        };
        existing_syms.insert(new_sym.clone());
        if new_sym != orig_sym {
            sym_renames.insert(orig_sym, new_sym.clone());
        }
        fn_plans.push((src_fn_id, new_sym));
    }

    let mut linked = 0usize;
    let mod_body = base.body_block();

    for (src_fn_id, new_sym) in fn_plans {
        let src_fn = &other.ops[src_fn_id];
        if src_fn.regions.is_empty() {
            let mut attrs = src_fn.attributes.clone();
            attrs.insert("sym_name".to_string(), Attribute::String(new_sym));
            base.add_operation(
                mod_body,
                OpDesc {
                    attributes: attrs,
                    location: src_fn.location.clone(),
                    ..OpDesc::new(OpName::new("func", "func"))
                },
            );
            linked += 1;
            continue;
        }
        let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
        let cloned_regs = base.clone_regions_from(other, &src_fn.regions, &mut val_map);
        for &reg_id in &cloned_regs {
            if let Some(reg) = base.regions.get(reg_id) {
                let blk_ids = reg.blocks.clone();
                for blk_id in blk_ids {
                    let op_ids = base.blocks[blk_id].ops.clone();
                    for op_id in op_ids {
                        if let Some(op_mut) = base.ops.get_mut(op_id)
                            && op_mut.is_op("func", "call")
                            && let Some(old_callee) = op_mut
                                .attributes
                                .get("callee")
                                .and_then(|a| a.as_str())
                                .map(str::to_string)
                            && let Some(renamed) = sym_renames.get(&old_callee)
                        {
                            op_mut
                                .attributes
                                .insert("callee".to_string(), Attribute::String(renamed.clone()));
                        }
                    }
                }
            }
        }
        let mut attrs = src_fn.attributes.clone();
        attrs.insert("sym_name".to_string(), Attribute::String(new_sym));
        base.add_operation(
            mod_body,
            OpDesc {
                attributes: attrs,
                regions: cloned_regs,
                location: src_fn.location.clone(),
                ..OpDesc::new(OpName::new("func", "func"))
            },
        );
        linked += 1;
    }

    Ok(linked)
}

/// Function Composer Pass (`compose-functions`).
#[derive(Debug, Clone)]
pub struct ComposeFunctionsPass {
    pub first: String,
    pub second: String,
    pub entry_name: String,
    pub strict: bool,
}

impl Default for ComposeFunctionsPass {
    fn default() -> Self {
        Self {
            first: String::new(),
            second: String::new(),
            entry_name: "composed_main".to_string(),
            strict: false,
        }
    }
}

impl Pass for ComposeFunctionsPass {
    fn name(&self) -> &'static str {
        "compose-functions"
    }

    fn description(&self) -> &'static str {
        "Synthesizes a composed entry function chaining two module functions (f2(f1(x)))"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let funcs = module.functions();
        let available_syms: Vec<String> = funcs
            .iter()
            .filter_map(|&fid| {
                module.ops[fid]
                    .attributes
                    .get("sym_name")
                    .and_then(|a| a.as_str())
                    .map(str::to_string)
            })
            .collect();
        let available_desc = if available_syms.is_empty() {
            "<none>".to_string()
        } else {
            available_syms
                .iter()
                .map(|s| format!("@{s}"))
                .collect::<Vec<_>>()
                .join(", ")
        };

        let first_req = self.first.trim().trim_start_matches('@');
        let second_req = self.second.trim().trim_start_matches('@');

        if funcs.len() < 2 {
            if self.strict {
                anyhow::bail!(
                    "compose-functions requires at least 2 functions in module, \
                     found {} (available: {available_desc})",
                    funcs.len()
                );
            }
            if first_req.is_empty() && second_req.is_empty() {
                return Ok(PassResult::unchanged(self.name()));
            }
        }

        let resolve_fn = |req: &str, role: &str, fallback_idx: usize| -> Result<Option<OpId>> {
            if !req.is_empty() {
                for &fid in &funcs {
                    if module.ops[fid]
                        .attributes
                        .get("sym_name")
                        .and_then(|a| a.as_str())
                        == Some(req)
                    {
                        return Ok(Some(fid));
                    }
                }
                anyhow::bail!(
                    "compose-functions: {role} function `@{req}` not found in module \
                     (available: {available_desc})"
                );
            }
            Ok(funcs.get(fallback_idx).copied())
        };

        let f1_opt = resolve_fn(first_req, "first", 0)?;
        let f2_opt = resolve_fn(second_req, "second", 1)?;
        let (Some(f1_id), Some(f2_id)) = (f1_opt, f2_opt) else {
            if self.strict {
                anyhow::bail!(
                    "compose-functions requires at least 2 functions in module, \
                     found {} (available: {available_desc})",
                    funcs.len()
                );
            }
            return Ok(PassResult::unchanged(self.name()));
        };

        if funcs.len() < 2 {
            return Ok(PassResult::unchanged(self.name()));
        }

        let entry_sym = if self.entry_name.trim().is_empty() {
            "composed_main".to_string()
        } else {
            self.entry_name.trim().trim_start_matches('@').to_string()
        };
        if funcs.iter().any(|&fid| {
            module.ops[fid]
                .attributes
                .get("sym_name")
                .and_then(|a| a.as_str())
                == Some(entry_sym.as_str())
        }) {
            if self.strict {
                anyhow::bail!(
                    "compose-functions: entry function `@{entry_sym}` already exists in module \
                     (available: {available_desc})"
                );
            }
            return Ok(PassResult::unchanged(self.name()));
        }

        let (sym1, in1, out1) = extract_fn_sig(module, f1_id);
        let (sym2, in2, out2) = extract_fn_sig(module, f2_id);
        if out1.is_empty() || in2.is_empty() || out2.is_empty() {
            if self.strict {
                if out1.is_empty() {
                    anyhow::bail!(
                        "compose-functions: first function `@{sym1}` has no return values \
                         and cannot feed into `@{sym2}`"
                    );
                }
                if in2.is_empty() {
                    anyhow::bail!(
                        "compose-functions: second function `@{sym2}` has no input parameters \
                         and cannot accept output from `@{sym1}`"
                    );
                }
                anyhow::bail!(
                    "compose-functions: second function `@{sym2}` has no return values \
                     for composed entry `@{entry_sym}`"
                );
            }
            return Ok(PassResult::unchanged(self.name()));
        }

        let comp_block = module.create_block(None);
        let mut f1_call_args: SmallVec<[ValueId; 4]> = SmallVec::new();
        let mut comp_inputs = Vec::new();
        for (i, ty) in in1.iter().enumerate() {
            let arg = module.add_block_argument(comp_block, Some(format!("in_{i}")), ty.clone());
            f1_call_args.push(arg);
            comp_inputs.push(ty.clone());
        }

        let mut f2_extra_args: SmallVec<[ValueId; 4]> = SmallVec::new();
        for (j, ty) in in2.iter().enumerate().skip(1) {
            let arg = module.add_block_argument(comp_block, Some(format!("in2_{j}")), ty.clone());
            f2_extra_args.push(arg);
            comp_inputs.push(ty.clone());
        }

        let mut call1_attrs = IndexMap::new();
        call1_attrs.insert("callee".to_string(), Attribute::String(sym1));
        let call1_id = module.add_operation(
            comp_block,
            OpDesc {
                operands: f1_call_args,
                result_types: vec![(Some("stage1_out".to_string()), out1[0].clone())],
                attributes: call1_attrs,
                ..OpDesc::new(OpName::new("func", "call"))
            },
        );
        let stage1_val = module.ops[call1_id].results[0];

        let mut f2_call_args: SmallVec<[ValueId; 4]> = smallvec![stage1_val];
        f2_call_args.extend(f2_extra_args);
        let mut call2_attrs = IndexMap::new();
        call2_attrs.insert("callee".to_string(), Attribute::String(sym2));
        let call2_id = module.add_operation(
            comp_block,
            OpDesc {
                operands: f2_call_args,
                result_types: vec![(Some("stage2_out".to_string()), out2[0].clone())],
                attributes: call2_attrs,
                ..OpDesc::new(OpName::new("func", "call"))
            },
        );
        let stage2_val = module.ops[call2_id].results[0];

        module.add_operation(
            comp_block,
            OpDesc {
                operands: smallvec![stage2_val],
                ..OpDesc::new(OpName::new("func", "return"))
            },
        );

        let comp_reg = module.create_region(vec![comp_block]);
        let mut fn_attrs = IndexMap::new();
        fn_attrs.insert("sym_name".to_string(), Attribute::String(entry_sym));
        fn_attrs.insert(
            "function_type".to_string(),
            Attribute::Type(Type::Function {
                inputs: comp_inputs,
                results: vec![out2[0].clone()],
            }),
        );
        let mod_body = module.body_block();
        module.add_operation(
            mod_body,
            OpDesc {
                attributes: fn_attrs,
                regions: vec![comp_reg],
                ..OpDesc::new(OpName::new("func", "func"))
            },
        );

        Ok(PassResult {
            pass_name: self.name().to_string(),
            changed: true,
            ops_removed: 0,
            ops_modified: 0,
            ops_created: 4,
        })
    }
}

fn extract_fn_sig(module: &Module, fn_id: OpId) -> (String, Vec<Type>, Vec<Type>) {
    let op = &module.ops[fn_id];
    let sym = op
        .attributes
        .get("sym_name")
        .and_then(|a| a.as_str())
        .unwrap_or("main")
        .to_string();
    if let Some(Attribute::Type(Type::Function { inputs, results })) =
        op.attributes.get("function_type")
    {
        return (sym, inputs.clone(), results.clone());
    }
    (sym, Vec::new(), Vec::new())
}

/// Bounded Call-Chain Unroller Pass (`unroll-calls`).
#[derive(Debug, Clone)]
pub struct UnrollCallsPass {
    pub repeat: usize,
}

impl Default for UnrollCallsPass {
    fn default() -> Self {
        Self { repeat: 2 }
    }
}

impl Pass for UnrollCallsPass {
    fn name(&self) -> &'static str {
        "unroll-calls"
    }

    fn description(&self) -> &'static str {
        "Unrolls repeated func.call invocations (repeat=N) for stacked layer blocks"
    }

    fn run(&mut self, module: &mut Module) -> Result<PassResult> {
        let repeat = self.repeat.max(1);
        if repeat <= 1 {
            return Ok(PassResult::unchanged(self.name()));
        }
        let mut created = 0usize;

        for fn_id in module.functions() {
            let Some(&reg_id) = module.ops[fn_id].regions.first() else {
                continue;
            };
            let Some(&block_id) = module.regions[reg_id].blocks.first() else {
                continue;
            };
            let ops = module.blocks[block_id].ops.clone();

            for op_id in ops {
                let Some(op_ref) = module.ops.get(op_id) else {
                    continue;
                };
                if !op_ref.is_op("func", "call")
                    || op_ref.operands.is_empty()
                    || op_ref.results.len() != 1
                    || op_ref.attributes.contains_key("unroll_step")
                    || op_ref.attributes.contains_key("castforge.unrolled")
                {
                    continue;
                }
                let orig_res = op_ref.results[0];
                let res_ty = module.values[orig_res].ty.clone();
                if module.values[op_ref.operands[0]].ty != res_ty {
                    continue;
                }
                let op = op_ref.clone();

                module.ops[op_id]
                    .attributes
                    .insert("castforge.unrolled".to_string(), Attribute::Bool(true));

                let mut cur_val = orig_res;
                let mut new_call_ids: Vec<OpId> = Vec::with_capacity(repeat - 1);
                for step in 1..repeat {
                    let mut next_operands: SmallVec<[_; 4]> = op.operands.clone();
                    next_operands[0] = cur_val;
                    let mut attrs = op.attributes.clone();
                    attrs.insert("unroll_step".to_string(), Attribute::Int(step as i64));

                    let call_id = module.add_operation(
                        block_id,
                        OpDesc {
                            operands: next_operands,
                            result_types: vec![(Some(format!("call_u{step}")), res_ty.clone())],
                            attributes: attrs,
                            location: op.location.clone(),
                            ..OpDesc::new(OpName::new("func", "call"))
                        },
                    );
                    cur_val = module.ops[call_id].results[0];
                    new_call_ids.push(call_id);
                    created += 1;
                }

                module.replace_all_uses_if(orig_res, cur_val, |id| {
                    id != op_id && !new_call_ids.contains(&id)
                });

                module.move_ops_after(block_id, &new_call_ids, op_id);
            }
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
