//! Computation graph visualization exporter (Mermaid, Graphviz DOT, JSON, Interactive HTML
//! Pass Timeline Debugger) and IR snapshot diffing translators (`castforge::ir::viz`).

use crate::codegen::{MemoryPlan, build_memory_plan};
use crate::ir::{Attribute, BlockId, Module, OpId, ValueDef, ValueId, print_mlir};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VizFormat {
    Mermaid,
    Dot,
    Json,
    Html,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GraphJson {
    pub module_name: Option<String>,
    pub nodes: Vec<GraphNodeJson>,
    pub edges: Vec<GraphEdgeJson>,
}

fn serialize_sorted_map<S>(map: &HashMap<String, String>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    let ordered: BTreeMap<&String, &String> = map.iter().collect();
    ordered.serialize(serializer)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GraphNodeJson {
    pub id: String,
    pub label: String,
    pub op_name: String,
    pub category: String,
    pub result_type: String,
    pub result_names: Vec<String>,
    pub result_types: Vec<String>,
    pub target_name: Option<String>,
    #[serde(serialize_with = "serialize_sorted_map")]
    pub attributes: HashMap<String, String>,
    pub function_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GraphEdgeJson {
    pub from: String,
    pub to: String,
    pub ssa_name: String,
    pub tensor_type: String,
}

/// Frame passed to the interactive HTML Pass Timeline Debugger.
#[derive(Debug, Clone, Serialize)]
pub struct TimelineFrame {
    pub step_index: usize,
    pub pass_name: String,
    pub changed: bool,
    pub ops_removed: usize,
    pub ops_modified: usize,
    pub ops_created: usize,
    pub mlir_text: String,
    pub graph: GraphJson,
    pub memory_plan: MemoryPlan,
}

/// Render a single `Module` into Mermaid, Graphviz DOT, JSON, or standalone HTML.
pub fn render_module(module: &Module, format: VizFormat) -> String {
    match format {
        VizFormat::Mermaid => render_mermaid(module),
        VizFormat::Dot => render_dot(module),
        VizFormat::Json => render_json(module),
        VizFormat::Html => {
            let frame = TimelineFrame {
                step_index: 0,
                pass_name: "Module Snapshot".to_string(),
                changed: false,
                ops_removed: 0,
                ops_modified: 0,
                ops_created: 0,
                mlir_text: print_mlir(module),
                graph: build_graph_json(module),
                memory_plan: build_memory_plan(module),
            };
            render_timeline_html(&[frame])
        }
    }
}

/// A-to-B Visualization Translator (`Ir(Module) -> Text(Mermaid | DOT | JSON | HTML)`).
pub struct VizTranslator {
    pub format: VizFormat,
}

impl crate::ir::Translator for VizTranslator {
    fn name(&self) -> &str {
        "viz"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "text"
    }

    fn translate(&mut self, input: crate::ir::Payload) -> anyhow::Result<crate::ir::Payload> {
        let module = input.into_ir()?;
        Ok(crate::ir::Payload::Text(render_module(
            &module,
            self.format,
        )))
    }
}

fn classify_op_category(op_name: &str) -> &'static str {
    if op_name.contains("constant") || op_name.contains("iota") {
        "constant"
    } else if op_name.contains("transpose")
        || op_name.contains("reshape")
        || op_name.contains("broadcast")
        || op_name.contains("slice")
        || op_name.contains("concatenate")
    {
        "shape"
    } else if op_name.contains("quant") {
        "quant"
    } else if op_name.contains("composite") {
        "composite"
    } else if op_name.contains("return") {
        "return"
    } else {
        "compute"
    }
}

pub fn build_graph_json(module: &Module) -> GraphJson {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut counter = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn recurse_block(
        module: &Module,
        block_id: crate::ir::BlockId,
        fn_name: &str,
        nodes: &mut Vec<GraphNodeJson>,
        edges: &mut Vec<GraphEdgeJson>,
        op_node_ids: &mut HashMap<OpId, String>,
        arg_node_ids: &mut HashMap<ValueId, String>,
        counter: &mut usize,
    ) {
        let block = &module.blocks[block_id];
        for &arg_id in &block.arguments {
            *counter += 1;
            let nid = format!("n{counter}");
            let val = &module.values[arg_id];
            let ssa = val
                .ssa_name
                .as_deref()
                .unwrap_or("arg")
                .trim_start_matches('%');
            let ssa_label = format!("%{ssa}");
            let ty_str = val.ty.to_string();
            nodes.push(GraphNodeJson {
                id: nid.clone(),
                label: ssa_label.clone(),
                op_name: "input_arg".to_string(),
                category: "arg".to_string(),
                result_type: ty_str.clone(),
                result_names: vec![ssa_label],
                result_types: vec![ty_str],
                target_name: None,
                attributes: HashMap::new(),
                function_name: fn_name.to_string(),
            });
            arg_node_ids.insert(arg_id, nid);
        }

        for &op_id in &block.ops {
            *counter += 1;
            let nid = format!("n{counter}");
            let op = &module.ops[op_id];
            let full_name = op.name.to_string();
            let result_names: Vec<String> = op
                .results
                .iter()
                .enumerate()
                .map(|(idx, &r)| match module.values[r].ssa_name.as_deref() {
                    Some(s) if !s.is_empty() => format!("%{}", s.trim_start_matches('%')),
                    _ => format!("%{idx}"),
                })
                .collect();
            let result_types: Vec<String> = op
                .results
                .iter()
                .map(|&r| module.values[r].ty.to_string())
                .collect();
            let res_ty = match result_types.as_slice() {
                [] => "()".to_string(),
                [single] => single.clone(),
                many => format!("({})", many.join(", ")),
            };
            let target_name = extract_op_target_name(module, op_id);
            let display_label = format_op_display_label(module, op_id);
            let mut attrs = HashMap::new();
            for (k, v) in &op.attributes {
                attrs.insert(k.clone(), v.to_string());
            }
            nodes.push(GraphNodeJson {
                id: nid.clone(),
                label: display_label,
                op_name: full_name.clone(),
                category: classify_op_category(&full_name).to_string(),
                result_type: res_ty,
                result_names,
                result_types,
                target_name,
                attributes: attrs,
                function_name: fn_name.to_string(),
            });
            op_node_ids.insert(op_id, nid.clone());

            for &operand_val in &op.operands {
                let val = &module.values[operand_val];
                let src_nid = match val.def {
                    ValueDef::BlockArgument { .. } => arg_node_ids.get(&operand_val).cloned(),
                    ValueDef::OpResult { op: prod_op, .. } => op_node_ids.get(&prod_op).cloned(),
                };
                if let Some(src) = src_nid {
                    edges.push(GraphEdgeJson {
                        from: src,
                        to: nid.clone(),
                        ssa_name: val.ssa_name.clone().unwrap_or_default(),
                        tensor_type: val.ty.to_string(),
                    });
                }
            }

            for &sub_reg in &op.regions {
                if let Some(reg) = module.regions.get(sub_reg) {
                    for &sub_blk in &reg.blocks {
                        recurse_block(
                            module,
                            sub_blk,
                            fn_name,
                            nodes,
                            edges,
                            op_node_ids,
                            arg_node_ids,
                            counter,
                        );
                    }
                }
            }
        }
    }

    for func_op_id in module.functions() {
        let func_op = &module.ops[func_op_id];
        let fn_name = func_op
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str())
            .unwrap_or("main");
        let Some(&region_id) = func_op.regions.first() else {
            continue;
        };
        let mut op_node_ids: HashMap<OpId, String> = HashMap::new();
        let mut arg_node_ids: HashMap<ValueId, String> = HashMap::new();
        for &block_id in &module.regions[region_id].blocks {
            recurse_block(
                module,
                block_id,
                fn_name,
                &mut nodes,
                &mut edges,
                &mut op_node_ids,
                &mut arg_node_ids,
                &mut counter,
            );
        }
    }

    GraphJson {
        module_name: module.name.clone(),
        nodes,
        edges,
    }
}

fn sanitize_graph_id(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "id".to_string()
    } else {
        cleaned
    }
}

fn unique_graph_id(s: &str, used: &mut HashSet<String>) -> String {
    let base = sanitize_graph_id(s);
    if used.insert(base.clone()) {
        return base;
    }
    let mut suffix = 2usize;
    loop {
        let candidate = format!("{base}_{suffix}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        suffix += 1;
    }
}

fn extract_op_target_name(module: &Module, op_id: OpId) -> Option<String> {
    let op = &module.ops[op_id];
    if op.name.name == "composite" {
        if let Some(Attribute::String(comp_name)) = op.attributes.get("name") {
            return Some(comp_name.clone());
        }
    } else if op.is_op("func", "call") {
        if let Some(Attribute::SymbolRef(s) | Attribute::String(s)) = op.attributes.get("callee") {
            let callee = s.trim_start_matches('@');
            return Some(format!("@{callee}"));
        }
    } else if op.is_op("stablehlo", "custom_call")
        && let Some(Attribute::String(s) | Attribute::SymbolRef(s)) =
            op.attributes.get("call_target_name")
    {
        return Some(s.clone());
    }
    None
}

fn format_op_display_label(module: &Module, op_id: OpId) -> String {
    let op = &module.ops[op_id];
    let op_part = match extract_op_target_name(module, op_id) {
        Some(target) => format!("{} ({target})", op.name),
        None => op.name.to_string(),
    };

    let res_names: Vec<String> = op
        .results
        .iter()
        .filter_map(|&r| module.values[r].ssa_name.as_deref())
        .map(|s| format!("%{}", s.trim_start_matches('%')))
        .collect();

    if res_names.is_empty() {
        op_part
    } else {
        format!("{} = {op_part}", res_names.join(", "))
    }
}

fn dot_category_fillcolor(category: &str) -> &'static str {
    match category {
        "constant" => "#fef3c7",
        "shape" => "#f3e8ff",
        "quant" => "#fce7f3",
        "composite" => "#dcfce7",
        "return" => "#e2e8f0",
        _ => "#f8fafc",
    }
}

fn escape_mermaid_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("&quot;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '#' => out.push_str("#35;"),
            '|' => out.push_str("#124;"),
            '\n' | '\r' => out.push(' '),
            _ => out.push(c),
        }
    }
    out
}

fn escape_dot_label(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' | '\r' => out.push(' '),
            _ => out.push(c),
        }
    }
    out
}

pub fn render_mermaid(module: &Module) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "flowchart TD");
    let _ = writeln!(
        out,
        "  classDef arg fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e"
    );
    let _ = writeln!(
        out,
        "  classDef constant fill:#fef3c7,stroke:#d97706,color:#78350f"
    );
    let _ = writeln!(
        out,
        "  classDef shape fill:#f3e8ff,stroke:#9333ea,color:#581c87"
    );
    let _ = writeln!(
        out,
        "  classDef quant fill:#fce7f3,stroke:#db2777,color:#831843"
    );
    let _ = writeln!(
        out,
        "  classDef composite fill:#dcfce7,stroke:#16a34a,color:#14532d"
    );
    let _ = writeln!(
        out,
        "  classDef return fill:#e2e8f0,stroke:#475569,color:#0f172a"
    );
    let _ = writeln!(
        out,
        "  classDef compute fill:#f8fafc,stroke:#334155,color:#0f172a"
    );

    let mut op_node_ids: HashMap<OpId, String> = HashMap::new();
    let mut arg_node_ids: HashMap<ValueId, String> = HashMap::new();
    let mut used_ids: HashSet<String> = HashSet::new();
    let mut counter = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn render_mermaid_block(
        module: &Module,
        block_id: BlockId,
        indent: &str,
        out: &mut String,
        op_node_ids: &mut HashMap<OpId, String>,
        arg_node_ids: &mut HashMap<ValueId, String>,
        counter: &mut usize,
    ) {
        let block = &module.blocks[block_id];
        for &arg_id in &block.arguments {
            *counter += 1;
            let nid = format!("N{counter}");
            let val = &module.values[arg_id];
            let ssa = escape_mermaid_label(val.ssa_name.as_deref().unwrap_or("arg"));
            let ty_label = escape_mermaid_label(&val.ty.to_string());
            let _ = writeln!(out, "{indent}{nid}([\"%{ssa} : {ty_label}\"])");
            let _ = writeln!(out, "{indent}class {nid} arg");
            arg_node_ids.insert(arg_id, nid);
        }

        for &op_id in &block.ops {
            *counter += 1;
            let nid = format!("N{counter}");
            let op = &module.ops[op_id];
            let op_name = op.name.to_string();
            let category = classify_op_category(&op_name);
            let op_label = escape_mermaid_label(&format_op_display_label(module, op_id));
            let _ = writeln!(out, "{indent}{nid}[\"{op_label}\"]");
            let _ = writeln!(out, "{indent}class {nid} {category}");
            op_node_ids.insert(op_id, nid.clone());

            for &operand_val in &op.operands {
                let val = &module.values[operand_val];
                let src_nid = match val.def {
                    ValueDef::BlockArgument { .. } => arg_node_ids.get(&operand_val).cloned(),
                    ValueDef::OpResult { op: prod_op, .. } => op_node_ids.get(&prod_op).cloned(),
                };
                if let Some(src) = src_nid {
                    let ty_label = escape_mermaid_label(&val.ty.to_string());
                    let _ = writeln!(out, "{indent}{src} -->|\"{ty_label}\"| {nid}");
                }
            }

            for &sub_reg in &op.regions {
                if let Some(reg) = module.regions.get(sub_reg) {
                    for &sub_blk in &reg.blocks {
                        render_mermaid_block(
                            module,
                            sub_blk,
                            indent,
                            out,
                            op_node_ids,
                            arg_node_ids,
                            counter,
                        );
                    }
                }
            }
        }
    }

    for func_op_id in module.functions() {
        let func_op = &module.ops[func_op_id];
        let fn_name = func_op
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str())
            .unwrap_or("main");
        let fn_id = unique_graph_id(&format!("fn_{fn_name}"), &mut used_ids);
        let fn_label = escape_mermaid_label(fn_name);

        let _ = writeln!(out, "  subgraph {fn_id}[\"func.func @{fn_label}\"]");
        for &region_id in &func_op.regions {
            let Some(reg) = module.regions.get(region_id) else {
                continue;
            };
            let multi_block = reg.blocks.len() > 1;
            for (blk_idx, &block_id) in reg.blocks.iter().enumerate() {
                if multi_block {
                    let raw_lbl = module.blocks[block_id]
                        .label
                        .as_deref()
                        .unwrap_or("bb")
                        .trim_start_matches('^');
                    let blk_lbl = if module.blocks[block_id].label.is_some() {
                        format!("^{raw_lbl}")
                    } else {
                        format!("^bb{blk_idx}")
                    };
                    let blk_sg_id = unique_graph_id(&format!("{fn_id}_{blk_lbl}"), &mut used_ids);
                    let esc_lbl = escape_mermaid_label(&blk_lbl);
                    let _ = writeln!(out, "    subgraph {blk_sg_id}[\"{esc_lbl}\"]");
                    render_mermaid_block(
                        module,
                        block_id,
                        "      ",
                        &mut out,
                        &mut op_node_ids,
                        &mut arg_node_ids,
                        &mut counter,
                    );
                    let _ = writeln!(out, "    end");
                } else {
                    render_mermaid_block(
                        module,
                        block_id,
                        "    ",
                        &mut out,
                        &mut op_node_ids,
                        &mut arg_node_ids,
                        &mut counter,
                    );
                }
            }
        }

        let _ = writeln!(out, "  end");
    }

    out
}

pub fn render_dot(module: &Module) -> String {
    let mut out = String::new();
    let mod_name = escape_dot_label(module.name.as_deref().unwrap_or("castforge_module"));
    let _ = writeln!(out, "digraph \"{mod_name}\" {{");
    let _ = writeln!(out, "  rankdir=TB;");
    let _ = writeln!(
        out,
        "  node [shape=box, style=\"rounded,filled\", \
         fillcolor=\"#f8fafc\", fontname=\"monospace\"];"
    );
    let _ = writeln!(out, "  edge [fontname=\"monospace\", fontsize=10];");

    let mut op_node_ids: HashMap<OpId, String> = HashMap::new();
    let mut arg_node_ids: HashMap<ValueId, String> = HashMap::new();
    let mut used_ids: HashSet<String> = HashSet::new();
    let mut counter = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn render_dot_block(
        module: &Module,
        block_id: BlockId,
        indent: &str,
        out: &mut String,
        op_node_ids: &mut HashMap<OpId, String>,
        arg_node_ids: &mut HashMap<ValueId, String>,
        counter: &mut usize,
    ) {
        let block = &module.blocks[block_id];
        for &arg_id in &block.arguments {
            *counter += 1;
            let nid = format!("n{counter}");
            let val = &module.values[arg_id];
            let ssa = escape_dot_label(val.ssa_name.as_deref().unwrap_or("arg"));
            let ty_label = escape_dot_label(&val.ty.to_string());
            let _ = writeln!(
                out,
                "{indent}{nid} [label=\"%{ssa}\\n{ty_label}\", shape=oval, fillcolor=\"#e0f2fe\"];"
            );
            arg_node_ids.insert(arg_id, nid);
        }

        for &op_id in &block.ops {
            *counter += 1;
            let nid = format!("n{counter}");
            let op = &module.ops[op_id];
            let op_name = op.name.to_string();
            let category = classify_op_category(&op_name);
            let fill = dot_category_fillcolor(category);
            let op_label = escape_dot_label(&format_op_display_label(module, op_id));
            let _ = writeln!(
                out,
                "{indent}{nid} [label=\"{op_label}\", fillcolor=\"{fill}\"];"
            );
            op_node_ids.insert(op_id, nid.clone());

            for &operand_val in &op.operands {
                let val = &module.values[operand_val];
                let src_nid = match val.def {
                    ValueDef::BlockArgument { .. } => arg_node_ids.get(&operand_val).cloned(),
                    ValueDef::OpResult { op: prod_op, .. } => op_node_ids.get(&prod_op).cloned(),
                };
                if let Some(src) = src_nid {
                    let ty_label = escape_dot_label(&val.ty.to_string());
                    let _ = writeln!(out, "{indent}{src} -> {nid} [label=\"{ty_label}\"];");
                }
            }

            for &sub_reg in &op.regions {
                if let Some(reg) = module.regions.get(sub_reg) {
                    for &sub_blk in &reg.blocks {
                        render_dot_block(
                            module,
                            sub_blk,
                            indent,
                            out,
                            op_node_ids,
                            arg_node_ids,
                            counter,
                        );
                    }
                }
            }
        }
    }

    for func_op_id in module.functions() {
        let func_op = &module.ops[func_op_id];
        let fn_name = func_op
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str())
            .unwrap_or("main");
        let fn_id = unique_graph_id(&format!("cluster_{fn_name}"), &mut used_ids);
        let fn_label = escape_dot_label(fn_name);

        let _ = writeln!(out, "  subgraph {fn_id} {{");
        let _ = writeln!(out, "    label=\"func.func @{fn_label}\";");
        for &region_id in &func_op.regions {
            let Some(reg) = module.regions.get(region_id) else {
                continue;
            };
            let multi_block = reg.blocks.len() > 1;
            for (blk_idx, &block_id) in reg.blocks.iter().enumerate() {
                if multi_block {
                    let raw_lbl = module.blocks[block_id]
                        .label
                        .as_deref()
                        .unwrap_or("bb")
                        .trim_start_matches('^');
                    let blk_lbl = if module.blocks[block_id].label.is_some() {
                        format!("^{raw_lbl}")
                    } else {
                        format!("^bb{blk_idx}")
                    };
                    let blk_sg_id = unique_graph_id(&format!("{fn_id}_{blk_lbl}"), &mut used_ids);
                    let esc_lbl = escape_dot_label(&blk_lbl);
                    let _ = writeln!(out, "    subgraph {blk_sg_id} {{");
                    let _ = writeln!(out, "      label=\"{esc_lbl}\";");
                    render_dot_block(
                        module,
                        block_id,
                        "      ",
                        &mut out,
                        &mut op_node_ids,
                        &mut arg_node_ids,
                        &mut counter,
                    );
                    let _ = writeln!(out, "    }}");
                } else {
                    render_dot_block(
                        module,
                        block_id,
                        "    ",
                        &mut out,
                        &mut op_node_ids,
                        &mut arg_node_ids,
                        &mut counter,
                    );
                }
            }
        }

        let _ = writeln!(out, "  }}");
    }

    let _ = writeln!(out, "}}");
    out
}

pub fn render_json(module: &Module) -> String {
    let graph = build_graph_json(module);
    serde_json::to_string_pretty(&graph).unwrap_or_default()
}

/// Computes a unified line-by-line MLIR diff and operation-count delta between `before` and
/// `after`.
pub fn diff_modules(before: &Module, after: &Module) -> String {
    let before_txt = print_mlir(before);
    let after_txt = print_mlir(after);
    diff_mlir_strings(&before_txt, &after_txt)
}

/// Maximum edit distance explored by the bounded Myers diff before falling back to linear output.
///
/// Storing only the `d + 1` active diagonals per step bounds trace heap usage to
/// `(MAX_EDIT_DISTANCE + 1) * (MAX_EDIT_DISTANCE + 2) / 2` `usize` entries (~4.2 MiB on 64-bit).
const MAX_DIFF_EDIT_DISTANCE: usize = 1024;

#[derive(Clone, Copy)]
enum DiffOp<'a> {
    Equal(&'a str),
    Delete(&'a str),
    Insert(&'a str),
}

/// Computes a shortest edit script between `a` and `b` using Myers' O(ND) algorithm bounded by
/// `max_edit_distance`. Returns `None` if the edit distance exceeds `max_edit_distance`.
fn bounded_myers_diff<'a>(
    a: &[&'a str],
    b: &[&'a str],
    max_edit_distance: usize,
) -> Option<Vec<DiffOp<'a>>> {
    let n = a.len();
    let m = b.len();
    let max_d = (n + m).min(max_edit_distance);

    let mut x0 = 0usize;
    while x0 < n && x0 < m && a[x0] == b[x0] {
        x0 += 1;
    }
    if x0 == n && x0 == m {
        return Some(a.iter().copied().map(DiffOp::Equal).collect());
    }

    let mut trace: Vec<Vec<usize>> = Vec::new();
    trace.push(vec![x0]);

    let mut found: Option<(usize, usize)> = None;
    for d in 1..=max_d {
        let prev = &trace[d - 1];
        let mut cur = vec![0usize; d + 1];
        for idx in 0..=d {
            let mut x = if idx == 0 {
                prev[0]
            } else if idx == d {
                prev[d - 1] + 1
            } else if prev[idx - 1] < prev[idx] {
                prev[idx]
            } else {
                prev[idx - 1] + 1
            };
            let mut y = x + d - 2 * idx;
            while x < n && y < m && a[x] == b[y] {
                x += 1;
                y += 1;
            }
            cur[idx] = x;
            if x == n && y == m {
                found = Some((d, idx));
                break;
            }
        }
        if found.is_some() {
            break;
        }
        trace.push(cur);
    }

    let (final_d, mut idx) = found?;
    let mut ops = Vec::with_capacity(n.max(m) + final_d);
    let mut x = n;
    let mut y = m;

    for d in (1..=final_d).rev() {
        let prev = &trace[d - 1];
        let came_from_down = idx == 0 || (idx < d && prev[idx - 1] < prev[idx]);
        if came_from_down {
            let prev_idx = idx;
            let prev_x = prev[prev_idx];
            let mid_x = prev_x;
            while x > mid_x {
                x -= 1;
                y -= 1;
                ops.push(DiffOp::Equal(a[x]));
            }
            y -= 1;
            ops.push(DiffOp::Insert(b[y]));
            idx = prev_idx;
        } else {
            let prev_idx = idx - 1;
            let prev_x = prev[prev_idx];
            let mid_x = prev_x + 1;
            while x > mid_x {
                x -= 1;
                y -= 1;
                ops.push(DiffOp::Equal(a[x]));
            }
            x -= 1;
            ops.push(DiffOp::Delete(a[x]));
            idx = prev_idx;
        }
    }

    while x > 0 {
        x -= 1;
        ops.push(DiffOp::Equal(a[x]));
    }
    ops.reverse();
    Some(ops)
}

/// Computes a unified diff between two MLIR text strings using bounded-memory Myers diff
/// with common prefix/suffix stripping and a linear-space fallback for large edit distances.
pub fn diff_mlir_strings(before_txt: &str, after_txt: &str) -> String {
    let a: Vec<&str> = before_txt.lines().collect();
    let b: Vec<&str> = after_txt.lines().collect();

    let mut prefix = 0usize;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }

    let mut suffix = 0usize;
    let max_suffix = (a.len() - prefix).min(b.len() - prefix);
    while suffix < max_suffix && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix] {
        suffix += 1;
    }

    let a_mid = &a[prefix..a.len() - suffix];
    let b_mid = &b[prefix..b.len() - suffix];

    let mut out = String::new();
    let _ = writeln!(out, "--- a/module.mlir");
    let _ = writeln!(out, "+++ b/module.mlir");

    for line in &a[..prefix] {
        let _ = writeln!(out, "  {line}");
    }

    let mut removed = 0usize;
    let mut added = 0usize;

    if a_mid.is_empty() {
        for line in b_mid {
            let _ = writeln!(out, "+ {line}");
        }
        added += b_mid.len();
    } else if b_mid.is_empty() {
        for line in a_mid {
            let _ = writeln!(out, "- {line}");
        }
        removed += a_mid.len();
    } else if let Some(ops) = bounded_myers_diff(a_mid, b_mid, MAX_DIFF_EDIT_DISTANCE) {
        for op in ops {
            match op {
                DiffOp::Equal(line) => {
                    let _ = writeln!(out, "  {line}");
                }
                DiffOp::Delete(line) => {
                    let _ = writeln!(out, "- {line}");
                    removed += 1;
                }
                DiffOp::Insert(line) => {
                    let _ = writeln!(out, "+ {line}");
                    added += 1;
                }
            }
        }
    } else {
        for line in a_mid {
            let _ = writeln!(out, "- {line}");
        }
        for line in b_mid {
            let _ = writeln!(out, "+ {line}");
        }
        removed += a_mid.len();
        added += b_mid.len();
    }

    for line in &a[a.len() - suffix..] {
        let _ = writeln!(out, "  {line}");
    }

    let _ = writeln!(out, "// Summary: -{removed} removed / +{added} added lines");
    out
}

/// Pipeable IR Snapshot Translator (`Ir(Module) -> Ir(Module)`).
///
/// Captures the current MLIR text into the root `builtin.module` attribute
/// `"castforge.snapshot_mlir"` so a downstream [`IrDiffTranslator`] (`ir-diff`) can emit a
/// unified before/after diff across any sequence of intervening passes.
#[derive(Default)]
pub struct SnapshotIrTranslator;

impl crate::ir::Translator for SnapshotIrTranslator {
    fn name(&self) -> &str {
        "snapshot-ir"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "ir"
    }

    fn translate(&mut self, input: crate::ir::Payload) -> anyhow::Result<crate::ir::Payload> {
        let mut module = input.into_ir()?;
        let snap = print_mlir(&module);
        if let Some(&fn_op) = module.functions().first() {
            module.ops[fn_op].attributes.insert(
                "castforge.snapshot_mlir".to_string(),
                crate::ir::Attribute::String(snap),
            );
        }
        Ok(crate::ir::Payload::from_ir(module))
    }
}

/// Pipeable IR Diff Translator (`Ir(Module) -> Text(Unified Diff)`).
///
/// Compares the incoming [`Module`] against an explicit `baseline` module or the snapshot
/// recorded by an upstream [`SnapshotIrTranslator`] (`snapshot-ir`).
#[derive(Default)]
pub struct IrDiffTranslator {
    pub baseline: Option<Module>,
}

impl IrDiffTranslator {
    /// Creates an [`IrDiffTranslator`] comparing against `baseline`.
    pub fn with_baseline(baseline: Module) -> Self {
        Self {
            baseline: Some(baseline),
        }
    }
}

impl crate::ir::Translator for IrDiffTranslator {
    fn name(&self) -> &str {
        "ir-diff"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "text"
    }

    fn translate(&mut self, input: crate::ir::Payload) -> anyhow::Result<crate::ir::Payload> {
        let mut module = input.into_ir()?;
        let snap_attr = module.functions().first().and_then(|&fn_op| {
            module.ops[fn_op]
                .attributes
                .swap_remove("castforge.snapshot_mlir")
        });
        let after_txt = print_mlir(&module);
        let before_txt = if let Some(base) = &self.baseline {
            print_mlir(base)
        } else if let Some(crate::ir::Attribute::String(s)) = snap_attr {
            s
        } else {
            after_txt.clone()
        };
        Ok(crate::ir::Payload::Text(diff_mlir_strings(
            &before_txt,
            &after_txt,
        )))
    }
}

fn escape_json_for_html_script(json: &str) -> String {
    let mut escaped = String::with_capacity(json.len());
    let mut last = 0;
    for (idx, ch) in json.char_indices() {
        let replacement = match ch {
            '<' => "\\u003c",
            '>' => "\\u003e",
            '&' => "\\u0026",
            '\u{2028}' => "\\u2028",
            '\u{2029}' => "\\u2029",
            _ => continue,
        };
        escaped.push_str(&json[last..idx]);
        escaped.push_str(replacement);
        last = idx + ch.len_utf8();
    }
    escaped.push_str(&json[last..]);
    escaped
}

/// Renders a self-contained, zero-dependency interactive HTML Pass Debugger
/// allowing users to scrub through each pass step, inspect the DAG, and diff MLIR code.
pub fn render_timeline_html(frames: &[TimelineFrame]) -> String {
    #[derive(PartialEq, Eq, Serialize)]
    struct HtmlMemoryPlanSummary {
        total_constant_bytes: usize,
        total_activation_bytes: usize,
        naive_activation_bytes: usize,
        reusable_slot_count: usize,
        arena_workspace_bytes: usize,
        inplace_reuse_count: usize,
    }

    #[derive(Serialize)]
    struct HtmlSnapshot<'a> {
        mlir_text: &'a str,
        graph: &'a GraphJson,
        memory_plan: HtmlMemoryPlanSummary,
    }

    #[derive(Serialize)]
    struct HtmlTimelineFrame<'a> {
        step_index: usize,
        pass_name: &'a str,
        changed: bool,
        ops_removed: usize,
        ops_modified: usize,
        ops_created: usize,
        snapshot_index: usize,
        mlir_diff: Option<String>,
    }

    #[derive(Serialize)]
    struct HtmlTimelinePayload<'a> {
        snapshots: Vec<HtmlSnapshot<'a>>,
        frames: Vec<HtmlTimelineFrame<'a>>,
    }

    let mut snapshots: Vec<HtmlSnapshot<'_>> = Vec::new();
    let mut html_frames: Vec<HtmlTimelineFrame<'_>> = Vec::with_capacity(frames.len());

    for (idx, frame) in frames.iter().enumerate() {
        let memory_plan = HtmlMemoryPlanSummary {
            total_constant_bytes: frame.memory_plan.total_constant_bytes,
            total_activation_bytes: frame.memory_plan.total_activation_bytes,
            naive_activation_bytes: frame.memory_plan.naive_activation_bytes,
            reusable_slot_count: frame.memory_plan.reusable_slot_count,
            arena_workspace_bytes: frame.memory_plan.arena_workspace_bytes,
            inplace_reuse_count: frame.memory_plan.inplace_reuse_count,
        };
        let snapshot_index = if let Some(existing) = snapshots.iter().rposition(|snap| {
            snap.mlir_text == frame.mlir_text
                && snap.graph == &frame.graph
                && snap.memory_plan == memory_plan
        }) {
            existing
        } else {
            let new_idx = snapshots.len();
            snapshots.push(HtmlSnapshot {
                mlir_text: &frame.mlir_text,
                graph: &frame.graph,
                memory_plan,
            });
            new_idx
        };

        let mlir_diff = if idx > 0 && frame.changed {
            Some(diff_mlir_strings(
                &frames[idx - 1].mlir_text,
                &frame.mlir_text,
            ))
        } else {
            None
        };

        html_frames.push(HtmlTimelineFrame {
            step_index: frame.step_index,
            pass_name: &frame.pass_name,
            changed: frame.changed,
            ops_removed: frame.ops_removed,
            ops_modified: frame.ops_modified,
            ops_created: frame.ops_created,
            snapshot_index,
            mlir_diff,
        });
    }

    let payload = HtmlTimelinePayload {
        snapshots,
        frames: html_frames,
    };
    let raw_json = serde_json::to_string(&payload)
        .unwrap_or_else(|_| r#"{"snapshots":[],"frames":[]}"#.to_string());
    let payload_json = escape_json_for_html_script(&raw_json);

    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CastForge — Interactive Pass Timeline &amp; Graph Debugger</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --border-interactive: #64748b;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  .sr-only {{
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
  }}
  body {{
    font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  header {{
    background: #020617;
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }}
  header h1 {{ font-size: 16px; font-weight: 700; letter-spacing: 0.4px; color: var(--accent); }}
  .controls {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }}
  button {{
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border-interactive);
    padding: 6px 12px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 13px;
  }}
  button:hover:not(:disabled) {{ border-color: var(--accent); }}
  button:disabled {{
    opacity: 0.45;
    cursor: not-allowed;
    border-color: var(--border);
  }}
  button:focus-visible,
  .step-item:focus-visible,
  .node-card:focus-visible,
  #mlirCode:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }}
  #stepIndicator {{
    font-size: 13px;
    color: var(--muted);
    overflow-wrap: anywhere;
  }}
  .mini-btn {{
    padding: 3px 8px;
    font-size: 11px;
    text-transform: none;
    letter-spacing: 0;
  }}
  .mini-btn[aria-pressed="true"] {{
    border-color: var(--accent);
    background: rgba(56, 189, 248, 0.18);
    color: var(--text);
  }}
  .workspace {{
    flex: 1;
    display: grid;
    grid-template-columns: minmax(220px, 270px) minmax(0, 1fr) minmax(320px, 460px);
    min-height: 0;
  }}
  .sidebar {{
    background: var(--panel);
    border-right: 1px solid var(--border);
    overflow-y: auto;
    padding: 12px;
    min-width: 0;
  }}
  .step-item {{
    display: block;
    width: 100%;
    text-align: left;
    color: inherit;
    font: inherit;
    background: transparent;
    padding: 10px 12px;
    border-radius: 8px;
    border: 1px solid transparent;
    margin-bottom: 8px;
    cursor: pointer;
    transition: 0.15s;
  }}
  .step-item:hover {{ background: rgba(255,255,255,0.04); }}
  .step-item.active {{
    background: rgba(56, 189, 248, 0.12);
    border-color: var(--accent);
  }}
  .step-title {{
    font-size: 13px;
    font-weight: 600;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .badges {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 6px;
    font-size: 11px;
    color: var(--muted);
  }}
  .badge {{ padding: 2px 6px; border-radius: 4px; background: #0f172a; }}
  .badge.changed {{ color: #4ade80; }}
  .canvas-pane {{
    position: relative;
    overflow: auto;
    background: radial-gradient(#1e293b 1px, transparent 1px);
    background-size: 20px 20px;
    padding: 18px 24px 28px;
    min-width: 0;
  }}
  #canvasContent {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 16px;
    width: 100%;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px 12px;
    padding: 8px 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: rgba(15, 23, 42, 0.9);
    font-size: 11px;
    color: var(--muted);
    max-width: 100%;
    flex-shrink: 0;
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .legend-swatch {{
    width: 12px;
    height: 12px;
    border-radius: 3px;
    border: 1.5px solid var(--border);
    display: inline-block;
  }}
  .fn-section {{
    width: min(560px, 100%);
    border: 1px solid var(--border);
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.72);
    overflow: hidden;
    flex-shrink: 0;
  }}
  .fn-header {{
    margin: 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 8px 14px;
    background: rgba(30, 41, 59, 0.9);
    border-bottom: 1px solid var(--border);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
    font-weight: 700;
    color: var(--accent);
  }}
  .fn-count {{
    font-weight: 500;
    font-size: 11px;
    color: var(--muted);
  }}
  .fn-body {{
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 14px 16px;
  }}
  .empty-state {{
    margin: 32px auto;
    padding: 18px 22px;
    border-radius: 8px;
    border: 1px dashed var(--border);
    background: rgba(30, 41, 59, 0.6);
    color: var(--muted);
    font-size: 13px;
    text-align: center;
  }}
  .code-pane {{
    background: #0b1120;
    border-left: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
    min-width: 0;
  }}
  .pane-header {{
    padding: 8px 14px;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-shrink: 0;
  }}
  .pane-header-title {{
    margin: 0;
    font-size: inherit;
    font-weight: inherit;
    color: inherit;
  }}
  pre {{
    flex: 1;
    min-height: 180px;
    max-width: 100%;
    padding: 14px;
    overflow: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12.5px;
    line-height: 1.55;
  }}
  .diff-add {{ color: #4ade80; display: block; background: rgba(74, 222, 128, 0.08); }}
  .diff-del {{ color: #f87171; display: block; background: rgba(248, 113, 113, 0.08); }}
  .diff-meta {{ color: var(--accent); display: block; }}
  .diff-ctx {{ color: var(--text); display: block; }}
  .arena-panel {{
    padding: 10px 14px;
    font-size: 12px;
    flex-shrink: 0;
    border-bottom: 1px solid var(--border);
  }}
  .inspector {{
    padding: 12px 14px;
    font-size: 12.5px;
    background: var(--panel);
    min-height: 135px;
    max-height: 240px;
    overflow-y: auto;
    flex-shrink: 0;
    word-break: break-word;
  }}
  .inspector code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
  }}
  .node-card {{
    display: block;
    color: inherit;
    font: inherit;
    width: min(330px, 100%);
    border-radius: 8px;
    padding: 0;
    margin: 6px 0;
    border: 1.5px solid var(--border);
    background: #1e293b;
    cursor: pointer;
    text-align: center;
    overflow: hidden;
    box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    transition: border-color 0.15s, box-shadow 0.15s;
  }}
  .node-card:hover {{ border-color: var(--accent); }}
  .node-card.selected {{
    border-color: #7dd3fc;
    box-shadow: 0 0 0 2px var(--accent), 0 6px 16px rgba(56, 189, 248, 0.28);
  }}
  .cat-arg {{ border-color: #38bdf8; background: #0c2a40; }}
  .cat-constant {{ border-color: #f59e0b; background: #382509; }}
  .cat-shape {{ border-color: #a855f7; background: #2a1442; }}
  .cat-quant {{ border-color: #ec4899; background: #3d122b; }}
  .cat-composite {{ border-color: #10b981; background: #093527; }}
  .cat-return {{ border-color: #64748b; background: #1e293b; }}
  .cat-compute {{ border-color: #60a5fa; background: #172554; }}
  .node-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 6px 12px;
    background: rgba(15, 23, 42, 0.55);
    border-bottom: 1px solid rgba(148, 163, 184, 0.22);
  }}
  .node-cat {{
    display: inline-block;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--text);
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(248, 250, 252, 0.25);
    border-radius: 999px;
    padding: 1px 8px;
    flex-shrink: 0;
  }}
  .node-ssa {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
    font-weight: 700;
    color: var(--text);
    text-align: right;
    word-break: break-all;
  }}
  .node-body {{
    display: block;
    padding: 8px 12px 10px;
  }}
  .node-op-row {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .node-op {{ display: inline-block; font-family: monospace; font-weight: 700; font-size: 13px; }}
  .node-target {{
    display: inline-block;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 10.5px;
    font-weight: 600;
    color: #bae6fd;
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(125, 211, 252, 0.35);
    border-radius: 4px;
    padding: 1px 6px;
    word-break: break-all;
  }}
  .node-ty {{
    display: block;
    font-family: monospace;
    font-size: 11px;
    color: var(--muted);
    margin-top: 4px;
    word-break: break-all;
  }}
  .edge-arrow {{
    color: #94a3b8;
    font-size: 11px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    margin: 2px 0;
    text-align: center;
    word-break: break-word;
    max-width: 100%;
  }}
  @media (max-width: 1024px) {{
    body {{
      height: auto;
      min-height: 100vh;
      overflow-y: auto;
      overflow-x: hidden;
    }}
    .workspace {{
      display: flex;
      flex-direction: column;
    }}
    .sidebar {{
      max-height: 220px;
      border-right: none;
      border-bottom: 1px solid var(--border);
    }}
    .canvas-pane {{
      min-height: 320px;
      overflow: visible;
    }}
    .code-pane {{
      border-left: none;
      border-top: 1px solid var(--border);
    }}
    pre {{
      max-height: 360px;
    }}
  }}
</style>
</head>
<body>
<header>
  <h1>CastForge Pass Timeline &amp; IR Debugger</h1>
  <div class="controls">
    <button id="prevBtn" type="button">&#8592; Prev Pass</button>
    <span id="stepIndicator" role="status" aria-live="polite" aria-atomic="true">Step 0</span>
    <button id="nextBtn" type="button">Next Pass &#8594;</button>
  </div>
</header>
<div class="workspace">
  <nav class="sidebar" id="sidebar" aria-label="Pass timeline">
    <h2 class="sr-only">Pass Timeline</h2>
    <div id="sidebarList"></div>
  </nav>
  <main class="canvas-pane" id="canvasPane" aria-label="Computation graph">
    <h2 class="sr-only">Computation Graph</h2>
    <div id="canvasContent"></div>
  </main>
  <aside class="code-pane" aria-label="IR and operation inspector">
    <div class="pane-header">
      <h2 id="mlirHeaderTitle" class="pane-header-title">MLIR IR Snapshot</h2>
      <button id="diffToggleBtn" type="button" class="mini-btn" aria-pressed="false">
        Show Diff
      </button>
    </div>
    <pre id="mlirCode" tabindex="0" role="region" aria-labelledby="mlirHeaderTitle"></pre>
    <h2 class="pane-header">Arena Memory &amp; Liveness Summary</h2>
    <div id="arenaPanel" class="arena-panel"></div>
    <h2 class="pane-header">Selected Operation Inspector</h2>
    <div class="inspector" id="inspector" aria-live="polite">
      Click any node in the graph to inspect its tensor types and attributes.
    </div>
  </aside>
</div>
<script>
const TIMELINE_DATA = {payload_json};
const SNAPSHOTS = TIMELINE_DATA.snapshots || [];
const FRAMES = (TIMELINE_DATA.frames || []).map(f => {{
  const snap = SNAPSHOTS[f.snapshot_index] || {{}};
  return {{
    ...f,
    mlir_text: snap.mlir_text || '',
    graph: snap.graph || {{ nodes: [], edges: [] }},
    memory_plan: snap.memory_plan || {{}}
  }};
}});
const INSPECTOR_PLACEHOLDER =
  'Click any node in the graph to inspect its tensor types and attributes.';
const CATEGORIES = [
  ['arg', 'Arg'],
  ['constant', 'Constant'],
  ['shape', 'Shape'],
  ['quant', 'Quant'],
  ['composite', 'Composite'],
  ['return', 'Return'],
  ['compute', 'Compute']
];
const CATEGORY_LABELS = new Map(CATEGORIES);
let currentIdx = FRAMES.length > 0 ? FRAMES.length - 1 : 0;
let showDiff = false;

function esc(s) {{
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}}

function formatCategoryLabel(cat) {{
  const key = typeof cat === 'string' ? cat.trim() : '';
  if (!key) return 'Unknown';
  return CATEGORY_LABELS.get(key) || key;
}}

function resetInspector() {{
  document.getElementById('inspector').textContent = INSPECTOR_PLACEHOLDER;
}}

function renderMlirPane(f) {{
  const codeEl = document.getElementById('mlirCode');
  const titleEl = document.getElementById('mlirHeaderTitle');
  const diffBtn = document.getElementById('diffToggleBtn');
  const hasDiff = currentIdx > 0 && typeof f.mlir_diff === 'string';

  if (!hasDiff) {{
    diffBtn.disabled = true;
    diffBtn.setAttribute('aria-pressed', 'false');
    diffBtn.textContent = 'Show Diff';
    diffBtn.title = currentIdx === 0
      ? 'No previous pass step to diff against'
      : 'No IR changes in this pass step';
    titleEl.textContent = 'MLIR IR Snapshot';
    codeEl.textContent = f.mlir_text || '';
    return;
  }}

  diffBtn.disabled = false;
  diffBtn.textContent = 'Show Diff';
  diffBtn.title = 'Toggle unified MLIR diff against previous pass step';
  if (showDiff) {{
    diffBtn.setAttribute('aria-pressed', 'true');
    titleEl.textContent = 'MLIR Unified Diff';
    const lines = f.mlir_diff.split('\n');
    codeEl.innerHTML = lines.map(line => {{
      let cls = 'diff-ctx';
      if (line.startsWith('+ ')) cls = 'diff-add';
      else if (line.startsWith('- ')) cls = 'diff-del';
      else if (
        line.startsWith('---') ||
        line.startsWith('+++') ||
        line.startsWith('// Summary:')
      ) {{
        cls = 'diff-meta';
      }}
      return `<span class="${{cls}}">${{esc(line)}}</span>`;
    }}).join('');
  }} else {{
    diffBtn.setAttribute('aria-pressed', 'false');
    titleEl.textContent = 'MLIR IR Snapshot';
    codeEl.textContent = f.mlir_text || '';
  }}
}}

function selectNode(node, cardEl) {{
  document.querySelectorAll('.node-card.selected').forEach(el => {{
    el.classList.remove('selected');
    el.setAttribute('aria-pressed', 'false');
  }});
  cardEl.classList.add('selected');
  cardEl.setAttribute('aria-pressed', 'true');

  const attrs = Object.entries(node.attributes || {{}})
    .map(([k, v]) => `<div><b>${{esc(k)}}</b>: <code>${{esc(v)}}</code></div>`)
    .join('');
  const fallback = '<div style="color:var(--muted)">No attributes</div>';
  const fnName = node.function_name || 'main';
  const resNames = Array.isArray(node.result_names) ? node.result_names : [];
  const resTypes = Array.isArray(node.result_types) ? node.result_types : [];
  const resCount = Math.max(resNames.length, resTypes.length);
  const resItems = [];
  for (let i = 0; i < resCount; i++) {{
    const raw = resNames[i] || '';
    const ssa = raw ? (raw.startsWith('%') ? raw : '%' + raw) : `%${{i}}`;
    const ty = resTypes[i] || node.result_type || '()';
    resItems.push(`<code>${{esc(ssa)}} : ${{esc(ty)}}</code>`);
  }}
  const resultsRow = resItems.length > 0
    ? resItems.join(', ')
    : `<code>${{esc(node.result_type || '()')}}</code>`;
  const targetRow = node.target_name
    ? `<div style="margin-bottom:6px;">
      <b>Target:</b> <code>${{esc(node.target_name)}}</code>
    </div>`
    : '';
  document.getElementById('inspector').innerHTML = `
    <div style="margin-bottom:6px;">
      <b>Op:</b> <code>${{esc(node.op_name)}}</code> (${{esc(node.category)}})
    </div>
    ${{targetRow}}
    <div style="margin-bottom:6px;">
      <b>Function:</b> <code>@${{esc(fnName)}}</code>
    </div>
    <div style="margin-bottom:6px;">
      <b>Results:</b> ${{resultsRow}}
    </div>
    <div style="margin-bottom:6px;">
      <b>Result Type:</b> <code>${{esc(node.result_type)}}</code>
    </div>
    ${{attrs || fallback}}
  `;
}}

function renderLegend() {{
  const legend = document.createElement('div');
  legend.className = 'legend';
  legend.setAttribute('role', 'group');
  legend.setAttribute('aria-label', 'Operation category legend');
  legend.innerHTML = CATEGORIES.map(([cls, label]) => `
    <span class="legend-item">
      <span class="legend-swatch cat-${{cls}}"></span>${{label}}
    </span>
  `).join('');
  return legend;
}}

function formatEdgeSource(edge, nodeById) {{
  if (edge.ssa_name) {{
    const ssa = edge.ssa_name.startsWith('%') ? edge.ssa_name : '%' + edge.ssa_name;
    return `${{ssa}} : ${{edge.tensor_type}}`;
  }}
  const src = nodeById.get(edge.from);
  const origin = src ? (src.label || src.op_name) : edge.from;
  return `${{origin}} : ${{edge.tensor_type}}`;
}}

function selectStep(idx) {{
  resetInspector();
  if (FRAMES.length === 0) {{
    currentIdx = 0;
    renderSidebar();
    renderMain();
    return;
  }}
  currentIdx = Math.max(0, Math.min(FRAMES.length - 1, idx));
  renderSidebar();
  renderMain();
}}

function renderSidebar() {{
  const sb = document.getElementById('sidebarList');
  const hadSidebarFocus = sb.contains(document.activeElement);
  sb.innerHTML = '';
  let activeBtn = null;
  FRAMES.forEach((f, idx) => {{
    const btn = document.createElement('button');
    const isActive = idx === currentIdx;
    btn.type = 'button';
    btn.className = 'step-item' + (isActive ? ' active' : '');
    if (isActive) {{
      btn.setAttribute('aria-current', 'step');
      activeBtn = btn;
    }}
    btn.onclick = () => selectStep(idx);
    const statusCls = f.changed ? 'changed' : '';
    const statusTxt = f.changed ? 'CHANGED' : 'NO-OP';
    btn.innerHTML = `
      <span class="step-title">
        <span>#${{f.step_index}} ${{esc(f.pass_name)}}</span>
        <span>${{f.graph.nodes.length}} nodes</span>
      </span>
      <span class="badges">
        <span class="badge ${{statusCls}}">${{statusTxt}}</span>
        <span class="badge">-${{f.ops_removed}}</span>
        <span class="badge">~${{f.ops_modified}}</span>
        <span class="badge">+${{f.ops_created}}</span>
      </span>
    `;
    sb.appendChild(btn);
  }});
  if (hadSidebarFocus && activeBtn) activeBtn.focus();
}}

function renderMain() {{
  const prevBtn = document.getElementById('prevBtn');
  const nextBtn = document.getElementById('nextBtn');
  const diffBtn = document.getElementById('diffToggleBtn');
  const canvas = document.getElementById('canvasContent');

  if (FRAMES.length === 0) {{
    prevBtn.disabled = true;
    nextBtn.disabled = true;
    diffBtn.disabled = true;
    diffBtn.setAttribute('aria-pressed', 'false');
    document.getElementById('stepIndicator').textContent = 'No frames';
    document.getElementById('mlirCode').textContent = '';
    document.getElementById('arenaPanel').textContent = '';
    canvas.innerHTML = '';
    canvas.appendChild(renderLegend());
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    empty.textContent = 'No timeline frames.';
    canvas.appendChild(empty);
    return;
  }}

  const f = FRAMES[currentIdx];
  const total = FRAMES.length - 1;
  const hadPrevFocus = document.activeElement === prevBtn;
  const hadNextFocus = document.activeElement === nextBtn;
  const disablePrev = currentIdx <= 0;
  const disableNext = currentIdx >= total;
  prevBtn.disabled = disablePrev;
  nextBtn.disabled = disableNext;
  const ind = document.getElementById('stepIndicator');
  ind.textContent = `Step ${{f.step_index}} / ${{total}}: ${{f.pass_name}}`;
  if ((hadPrevFocus && disablePrev) || (hadNextFocus && disableNext)) {{
    const target = (hadPrevFocus && !disableNext)
      ? nextBtn
      : (hadNextFocus && !disablePrev)
        ? prevBtn
        : document.querySelector('#sidebarList .step-item.active');
    if (target) target.focus();
  }}

  renderMlirPane(f);

  const mp = f.memory_plan || {{}};
  const saved = (mp.naive_activation_bytes || 0) - (mp.total_activation_bytes || 0);
  document.getElementById('arenaPanel').innerHTML = `
    <div><b>Weights:</b> ${{mp.total_constant_bytes || 0}} B |
    <b>Arena Workspace:</b> ${{mp.total_activation_bytes || 0}} B
    (Naive: ${{mp.naive_activation_bytes || 0}} B, Saved: ${{saved}} B,
    Slots: ${{mp.reusable_slot_count || 0}})</div>
  `;

  canvas.innerHTML = '';
  canvas.appendChild(renderLegend());

  const nodes = (f.graph && f.graph.nodes) ? f.graph.nodes : [];
  const edges = (f.graph && f.graph.edges) ? f.graph.edges : [];

  if (nodes.length === 0) {{
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    empty.textContent = 'No graph operations in this pass step.';
    canvas.appendChild(empty);
    return;
  }}

  const nodeById = new Map();
  nodes.forEach(n => nodeById.set(n.id, n));

  const groups = [];
  const groupByName = new Map();
  nodes.forEach(n => {{
    const fnName = n.function_name || 'main';
    let grp = groupByName.get(fnName);
    if (!grp) {{
      grp = {{ name: fnName, nodes: [] }};
      groupByName.set(fnName, grp);
      groups.push(grp);
    }}
    grp.nodes.push(n);
  }});

  groups.forEach((grp, idx) => {{
    const headingId = `fn-heading-${{idx}}`;
    const section = document.createElement('section');
    section.className = 'fn-section';
    section.setAttribute('data-function', grp.name);
    section.setAttribute('aria-labelledby', headingId);

    const hdr = document.createElement('h3');
    hdr.id = headingId;
    hdr.className = 'fn-header';
    hdr.innerHTML = `
      <span>func.func @${{esc(grp.name)}}</span>
      <span class="fn-count">${{grp.nodes.length}} nodes</span>
    `;
    section.appendChild(hdr);

    const body = document.createElement('div');
    body.className = 'fn-body';

    grp.nodes.forEach(n => {{
      const incoming = edges.filter(e => e.to === n.id);
      if (incoming.length > 0) {{
        const edgeLabel = incoming
          .map(e => formatEdgeSource(e, nodeById))
          .join(' | ');
        const arrow = document.createElement('div');
        arrow.className = 'edge-arrow';
        arrow.textContent = '↓ ' + edgeLabel;
        body.appendChild(arrow);
      }}
      const card = document.createElement('button');
      card.type = 'button';
      card.className = `node-card cat-${{esc(n.category)}}`;
      card.setAttribute('aria-pressed', 'false');
      const resNames = Array.isArray(n.result_names) ? n.result_names : [];
      const ssaHtml = resNames.length > 0
        ? `<span class="node-ssa">${{esc(resNames.join(', '))}}</span>`
        : '';
      const targetHtml = n.target_name
        ? `<span class="node-target">${{esc(n.target_name)}}</span>`
        : '';
      const resTypes = Array.isArray(n.result_types) ? n.result_types : [];
      const tyText = resTypes.length > 1
        ? `(${{resTypes.join(', ')}})`
        : (resTypes[0] || n.result_type || '()');
      card.innerHTML = `
        <span class="node-head">
          <span class="node-cat">${{esc(formatCategoryLabel(n.category))}}</span>
          ${{ssaHtml}}
        </span>
        <span class="node-body">
          <span class="node-op-row">
            <span class="node-op">${{esc(n.op_name)}}</span>
            ${{targetHtml}}
          </span>
          <span class="node-ty">${{esc(tyText)}}</span>
        </span>
      `;
      card.onclick = () => selectNode(n, card);
      body.appendChild(card);
    }});

    section.appendChild(body);
    canvas.appendChild(section);
  }});
}}

document.getElementById('prevBtn').onclick = () => selectStep(currentIdx - 1);
document.getElementById('nextBtn').onclick = () => selectStep(currentIdx + 1);
document.getElementById('diffToggleBtn').onclick = () => {{
  if (FRAMES.length === 0 || currentIdx === 0) return;
  showDiff = !showDiff;
  renderMlirPane(FRAMES[currentIdx]);
}};
window.addEventListener('keydown', e => {{
  const active = document.activeElement;
  if (active && (active.id === 'mlirCode' || active.closest('input, textarea, select'))) {{
    return;
  }}
  if (e.key === 'ArrowLeft') selectStep(currentIdx - 1);
  if (e.key === 'ArrowRight') selectStep(currentIdx + 1);
}});

selectStep(FRAMES.length - 1);
</script>
</body>
</html>"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diff_empty_and_identical_inputs() {
        let empty = diff_mlir_strings("", "");
        assert_eq!(
            empty,
            "--- a/module.mlir\n+++ b/module.mlir\n// Summary: -0 removed / +0 added lines\n"
        );

        let only_added = diff_mlir_strings("", "a\nb\n");
        assert_eq!(
            only_added,
            concat!(
                "--- a/module.mlir\n",
                "+++ b/module.mlir\n",
                "+ a\n",
                "+ b\n",
                "// Summary: -0 removed / +2 added lines\n",
            )
        );

        let only_removed = diff_mlir_strings("a\nb\n", "");
        assert_eq!(
            only_removed,
            concat!(
                "--- a/module.mlir\n",
                "+++ b/module.mlir\n",
                "- a\n",
                "- b\n",
                "// Summary: -2 removed / +0 added lines\n",
            )
        );

        let identical = diff_mlir_strings("a\nb\nc\n", "a\nb\nc\n");
        assert_eq!(
            identical,
            concat!(
                "--- a/module.mlir\n",
                "+++ b/module.mlir\n",
                "  a\n",
                "  b\n",
                "  c\n",
                "// Summary: -0 removed / +0 added lines\n",
            )
        );
    }

    #[test]
    fn diff_overlapping_prefix_suffix_and_lcs_alignment() {
        let dup = diff_mlir_strings("x\n", "x\nx\n");
        assert_eq!(
            dup,
            concat!(
                "--- a/module.mlir\n",
                "+++ b/module.mlir\n",
                "  x\n",
                "+ x\n",
                "// Summary: -0 removed / +1 added lines\n",
            )
        );

        let replaced = diff_mlir_strings("a\nold\nc\nd\n", "a\nnew\nc\nextra\nd\n");
        assert_eq!(
            replaced,
            concat!(
                "--- a/module.mlir\n",
                "+++ b/module.mlir\n",
                "  a\n",
                "- old\n",
                "+ new\n",
                "  c\n",
                "+ extra\n",
                "  d\n",
                "// Summary: -1 removed / +2 added lines\n",
            )
        );
    }

    #[test]
    fn diff_falls_back_linearly_beyond_edit_distance_cap() {
        let count = MAX_DIFF_EDIT_DISTANCE + 50;
        let mut before = String::from("header\n");
        let mut after = String::from("header\n");
        for i in 0..count {
            let _ = writeln!(before, "old_{i}");
            let _ = writeln!(after, "new_{i}");
        }
        before.push_str("footer\n");
        after.push_str("footer\n");

        let diff = diff_mlir_strings(&before, &after);
        assert!(diff.starts_with("--- a/module.mlir\n+++ b/module.mlir\n  header\n"));
        assert!(diff.contains("- old_0\n"));
        assert!(diff.contains("+ new_0\n"));
        assert!(diff.ends_with(&format!(
            "  footer\n// Summary: -{count} removed / +{count} added lines\n"
        )));
    }

    #[test]
    fn escape_json_for_html_script_escapes_special_chars_and_roundtrips() {
        let payload = serde_json::json!({
            "script": "</script><script>alert(1)</script>",
            "comment": "<!-- comment --> & entity",
            "separators": "a\u{2028}b\u{2029}c",
            "slashes": "\\".repeat(32),
        });
        let raw = serde_json::to_string(&payload).expect("serialize payload");
        let escaped = escape_json_for_html_script(&raw);

        assert!(!escaped.contains('<'));
        assert!(!escaped.contains('>'));
        assert!(!escaped.contains('&'));
        assert!(!escaped.contains('\u{2028}'));
        assert!(!escaped.contains('\u{2029}'));
        assert!(escaped.contains("\\u003c/script\\u003e"));
        assert!(escaped.contains("\\u003c!--"));
        assert!(escaped.contains("\\u0026"));
        assert!(escaped.contains("\\u2028"));
        assert!(escaped.contains("\\u2029"));

        let parsed: serde_json::Value =
            serde_json::from_str(&escaped).expect("escaped JSON must remain valid JSON");
        assert_eq!(parsed, payload);
    }
}
