//! Computation graph visualization exporter (Mermaid, Graphviz DOT, JSON, Interactive HTML
//! Pass Timeline Debugger) and IR snapshot diffing translators (`castforge::ir::viz`).

use crate::codegen::{MemoryPlan, build_memory_plan};
use crate::ir::{
    Attribute, BlockId, DType, GgmlBlockStorage, Module, OpId, Operation, TensorBacking,
    TensorEntry, ValueDef, ValueId, bf16_bits_to_f32, decode_ggml_blocks, f8e4m3fn_bits_to_f32,
    f8e5m2_bits_to_f32, f16_bits_to_f32, print_mlir,
};
use serde::Serialize;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VizFormat {
    Mermaid,
    Dot,
    Json,
    Html,
}

/// Graph layout orientation for Mermaid, Graphviz DOT, and interactive HTML exports.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum VizDirection {
    /// Top-to-bottom vertical flow (default).
    #[default]
    Td,
    /// Left-to-right horizontal flow.
    Lr,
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

/// Structured metadata for a `TensorStore` initializer referenced by a graph operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GraphInitializerJson {
    pub key: String,
    pub shape: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_elements: Option<u64>,
    pub storage_dtype: String,
    pub storage_bytes: usize,
    pub backing: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_offset: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zero_point: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ggml_type: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sample_values: Vec<String>,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub initializers: Vec<GraphInitializerJson>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GraphEdgeJson {
    pub from: String,
    pub to: String,
    pub ssa_name: String,
    pub tensor_type: String,
}

/// Immutable snapshot payload shared across unchanged timeline frames.
#[derive(Debug, Clone, Serialize)]
pub struct TimelineSnapshot {
    pub mlir_text: String,
    pub graph: GraphJson,
    pub memory_plan: MemoryPlan,
}

/// Frame passed to the interactive HTML Pass Timeline Debugger.
#[derive(Debug, Clone, Serialize)]
pub struct TimelineFrame {
    pub step_index: usize,
    pub pass_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    pub changed: bool,
    pub ops_removed: usize,
    pub ops_modified: usize,
    pub ops_created: usize,
    pub mlir_text: String,
    pub graph: GraphJson,
    pub memory_plan: MemoryPlan,
}

/// Frame backed by a shared [`Arc<TimelineSnapshot>`] for O(1) snapshot reuse across
/// unchanged pass steps in the interactive HTML Pass Timeline Debugger.
#[derive(Debug, Clone, Serialize)]
pub struct SharedTimelineFrame {
    pub step_index: usize,
    pub pass_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    pub changed: bool,
    pub ops_removed: usize,
    pub ops_modified: usize,
    pub ops_created: usize,
    pub snapshot: Arc<TimelineSnapshot>,
}

/// Render a single `Module` into Mermaid, Graphviz DOT, JSON, or standalone HTML.
pub fn render_module(module: &Module, format: VizFormat) -> String {
    render_module_inner(module, format, None)
}

/// Render a single `Module` into Mermaid, Graphviz DOT, JSON, or standalone HTML using an
/// explicit [`VizDirection`].
pub fn render_module_with_direction(
    module: &Module,
    format: VizFormat,
    direction: VizDirection,
) -> String {
    render_module_inner(module, format, Some(direction))
}

fn render_module_inner(
    module: &Module,
    format: VizFormat,
    direction: Option<VizDirection>,
) -> String {
    let dir = direction.unwrap_or_default();
    match format {
        VizFormat::Mermaid => render_mermaid_with_direction(module, dir),
        VizFormat::Dot => render_dot_with_direction(module, dir),
        VizFormat::Json => render_json(module),
        VizFormat::Html => {
            let frame = TimelineFrame {
                step_index: 0,
                pass_name: "Module Snapshot".to_string(),
                preset: None,
                changed: false,
                ops_removed: 0,
                ops_modified: 0,
                ops_created: 0,
                mlir_text: print_mlir(module),
                graph: build_graph_json(module),
                memory_plan: build_memory_plan(module),
            };
            render_timeline_html_with_direction(&[frame], direction)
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

const MAX_GRAPH_DENSE_LITERAL_CHARS: usize = 96;
const MAX_INITIALIZER_SAMPLE_VALUES: usize = 8;

fn format_sample_f32(v: f32) -> String {
    if !v.is_finite() {
        return v.to_string();
    }
    if v == 0.0 {
        return "0".to_string();
    }
    let abs = v.abs();
    if (1e-4..1e6).contains(&abs) {
        let s = format!("{v:.4}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" || trimmed.is_empty() {
            "0".to_string()
        } else {
            trimmed.to_string()
        }
    } else {
        format!("{v:.3e}")
    }
}

fn decode_raw_sample_values(bytes: &[u8], dtype: &DType, max_elems: usize) -> Vec<f32> {
    if max_elems == 0 {
        return Vec::new();
    }
    match dtype {
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .take(max_elems)
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        DType::F64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .take(max_elems)
            .map(|c| f64::from_le_bytes(*c) as f32)
            .collect(),
        DType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .take(max_elems)
            .map(|c| f16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        DType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .take(max_elems)
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        DType::F8E4M3FN => bytes
            .iter()
            .take(max_elems)
            .map(|&b| f8e4m3fn_bits_to_f32(b))
            .collect(),
        DType::F8E5M2 => bytes
            .iter()
            .take(max_elems)
            .map(|&b| f8e5m2_bits_to_f32(b))
            .collect(),
        DType::I32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .take(max_elems)
            .map(|c| i32::from_le_bytes(*c) as f32)
            .collect(),
        DType::U32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .take(max_elems)
            .map(|c| u32::from_le_bytes(*c) as f32)
            .collect(),
        DType::I64 | DType::Index => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .take(max_elems)
            .map(|c| i64::from_le_bytes(*c) as f32)
            .collect(),
        DType::U64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .take(max_elems)
            .map(|c| u64::from_le_bytes(*c) as f32)
            .collect(),
        DType::I16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .take(max_elems)
            .map(|c| f32::from(i16::from_le_bytes(*c)))
            .collect(),
        DType::U16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .take(max_elems)
            .map(|c| f32::from(u16::from_le_bytes(*c)))
            .collect(),
        DType::I8 | DType::I4 => bytes
            .iter()
            .take(max_elems)
            .map(|&b| f32::from(b as i8))
            .collect(),
        DType::U8 | DType::U4 | DType::I1 => bytes
            .iter()
            .take(max_elems)
            .map(|&b| f32::from(b))
            .collect(),
        DType::QuantUniform {
            storage_type,
            scale,
            zero_point,
            ..
        } => {
            let Ok(sc) = scale.parse::<f32>() else {
                return Vec::new();
            };
            let zp = *zero_point as f32;
            decode_raw_sample_values(bytes, storage_type, max_elems)
                .into_iter()
                .map(|v| (v - zp) * sc)
                .collect()
        }
    }
}

fn extract_initializer_samples(entry: &TensorEntry) -> Vec<String> {
    let target_elems = entry
        .ty
        .num_elements()
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(MAX_INITIALIZER_SAMPLE_VALUES)
        .min(MAX_INITIALIZER_SAMPLE_VALUES);
    if target_elems == 0 {
        return Vec::new();
    }
    let vals: Vec<f32> = match &entry.backing {
        TensorBacking::F32Data(v) => v.iter().copied().take(target_elems).collect(),
        TensorBacking::SplatF32(v) => vec![*v; target_elems],
        TensorBacking::QuantizedI8 {
            data,
            scale,
            zero_point,
        } => data
            .iter()
            .take(target_elems)
            .map(|&q| (i64::from(q) - *zero_point) as f32 * *scale)
            .collect(),
        TensorBacking::QuantizedBlocks { ggml_type, storage } => match storage {
            GgmlBlockStorage::InMemory(bytes) => {
                let block_elems = ggml_type.block_elements();
                let block_bytes = ggml_type.block_byte_size();
                let blocks_needed = target_elems.div_ceil(block_elems);
                let Some(prefix_bytes) = blocks_needed.checked_mul(block_bytes) else {
                    return Vec::new();
                };
                let Some(decode_elems) = blocks_needed.checked_mul(block_elems) else {
                    return Vec::new();
                };
                if bytes.len() < prefix_bytes {
                    return Vec::new();
                }
                decode_ggml_blocks(&bytes[..prefix_bytes], decode_elems, *ggml_type)
                    .map(|decoded| decoded.into_iter().take(target_elems).collect())
                    .unwrap_or_default()
            }
            GgmlBlockStorage::ExternalFile { .. } => Vec::new(),
        },
        TensorBacking::InMemory(bytes) => {
            decode_raw_sample_values(bytes, &entry.ty.dtype, target_elems)
        }
        TensorBacking::ExternalFile { .. } | TensorBacking::Symbolic => Vec::new(),
    };
    vals.into_iter().map(format_sample_f32).collect()
}

fn build_initializer_json(key: &str, entry: &TensorEntry) -> GraphInitializerJson {
    let shape: Vec<String> = entry.ty.shape.iter().map(ToString::to_string).collect();
    let num_elements = entry.ty.num_elements().and_then(|n| u64::try_from(n).ok());
    let backing = match &entry.backing {
        TensorBacking::InMemory(_) => "InMemory",
        TensorBacking::F32Data(_) => "F32Data",
        TensorBacking::SplatF32(_) => "SplatF32",
        TensorBacking::QuantizedI8 { .. } => "QuantizedI8",
        TensorBacking::QuantizedBlocks { .. } => "QuantizedBlocks",
        TensorBacking::ExternalFile { .. } => "ExternalFile",
        TensorBacking::Symbolic => "Symbolic",
    }
    .to_string();

    let (external_path, external_offset, external_length) = match &entry.backing {
        TensorBacking::ExternalFile {
            path,
            offset,
            length,
        }
        | TensorBacking::QuantizedBlocks {
            storage:
                GgmlBlockStorage::ExternalFile {
                    path,
                    offset,
                    length,
                },
            ..
        } => (
            Some(path.display().to_string()),
            Some(*offset),
            Some(*length),
        ),
        _ => (None, None, None),
    };

    let (mut scale, mut zero_point, ggml_type) = match &entry.backing {
        TensorBacking::QuantizedI8 {
            scale, zero_point, ..
        } => (Some(format!("{scale}")), Some(*zero_point), None),
        TensorBacking::QuantizedBlocks { ggml_type, .. } => {
            (None, None, Some(format!("{ggml_type:?}")))
        }
        _ => (None, None, None),
    };

    if scale.is_none()
        && let DType::QuantUniform {
            scale: q_scale,
            zero_point: q_zp,
            ..
        } = &entry.ty.dtype
    {
        scale = Some(q_scale.clone());
        zero_point = Some(*q_zp);
    }

    GraphInitializerJson {
        key: key.to_string(),
        shape,
        num_elements,
        storage_dtype: entry.storage_dtype_label(),
        storage_bytes: entry.storage_bytes(),
        backing,
        external_path,
        external_offset,
        external_length,
        scale,
        zero_point,
        ggml_type,
        sample_values: extract_initializer_samples(entry),
    }
}

fn collect_attr_tensor_refs(attr: &Attribute, out: &mut Vec<String>) {
    match attr {
        Attribute::TensorRef { key, .. } => out.push(key.clone()),
        Attribute::Dictionary(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for k in keys {
                if let Some(v) = map.get(k) {
                    collect_attr_tensor_refs(v, out);
                }
            }
        }
        Attribute::Array(items) => {
            for item in items {
                collect_attr_tensor_refs(item, out);
            }
        }
        _ => {}
    }
}

fn collect_op_initializers(module: &Module, op: &Operation) -> Vec<GraphInitializerJson> {
    let mut attr_keys: Vec<&String> = op.attributes.keys().collect();
    attr_keys.sort();
    let mut ref_keys = Vec::new();
    for k in attr_keys {
        if let Some(attr) = op.attributes.get(k) {
            collect_attr_tensor_refs(attr, &mut ref_keys);
        }
    }
    let mut seen = HashSet::new();
    let mut initializers = Vec::new();
    for key in ref_keys {
        if !seen.insert(key.clone()) {
            continue;
        }
        if let Some(entry) = module.tensor_store.get(&key) {
            initializers.push(build_initializer_json(&key, entry));
        }
    }
    initializers
}

fn format_graph_attribute(attr: &Attribute) -> String {
    match attr {
        Attribute::DenseElements { ty, raw_literal } => {
            if let Some((cutoff, _)) = raw_literal
                .char_indices()
                .nth(MAX_GRAPH_DENSE_LITERAL_CHARS)
                && raw_literal.len() > cutoff.saturating_add(32)
            {
                let prefix = raw_literal[..cutoff].trim_end();
                if let Some(elems) = ty.num_elements() {
                    format!(
                        "dense<{prefix}... ({elems} elems, {} bytes total)> : {ty}",
                        raw_literal.len()
                    )
                } else {
                    format!(
                        "dense<{prefix}... ({} bytes total)> : {ty}",
                        raw_literal.len()
                    )
                }
            } else {
                format!("dense<{raw_literal}> : {ty}")
            }
        }
        Attribute::Dictionary(map) => {
            let mut out = String::from("{");
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "{k} = {}", format_graph_attribute(v));
            }
            out.push('}');
            out
        }
        Attribute::Array(items) => {
            let mut out = String::from("[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&format_graph_attribute(item));
            }
            out.push(']');
            out
        }
        other => other.to_string(),
    }
}

pub fn build_graph_json(module: &Module) -> GraphJson {
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    let mut counter = 0usize;

    #[expect(clippy::too_many_arguments)]
    fn recurse_block(
        module: &Module,
        block_id: BlockId,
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
                initializers: Vec::new(),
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
                attrs.insert(k.clone(), format_graph_attribute(v));
            }
            let initializers = collect_op_initializers(module, op);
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
                initializers,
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

trait GraphEmitter {
    fn write_header(&self, out: &mut String, module: &Module);
    fn write_footer(&self, _out: &mut String) {}
    fn format_node_id(&self, counter: usize) -> String;
    fn func_subgraph_prefix(&self) -> &'static str;
    fn open_subgraph(&self, out: &mut String, indent: &str, id: &str, label: &str);
    fn close_subgraph(&self, out: &mut String, indent: &str);
    fn emit_arg(&self, out: &mut String, indent: &str, nid: &str, ssa: &str, ty: &str);
    fn emit_op(&self, out: &mut String, indent: &str, nid: &str, label: &str, cat: &str);
    fn emit_edge(&self, out: &mut String, indent: &str, src: &str, dst: &str, ty: &str);
}

struct MermaidEmitter {
    direction: VizDirection,
}

impl GraphEmitter for MermaidEmitter {
    fn write_header(&self, out: &mut String, _module: &Module) {
        let dir = match self.direction {
            VizDirection::Td => "TD",
            VizDirection::Lr => "LR",
        };
        let _ = writeln!(out, "flowchart {dir}");
        out.push_str(concat!(
            "  classDef arg fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e\n",
            "  classDef constant fill:#fef3c7,stroke:#d97706,color:#78350f\n",
            "  classDef shape fill:#f3e8ff,stroke:#9333ea,color:#581c87\n",
            "  classDef quant fill:#fce7f3,stroke:#db2777,color:#831843\n",
            "  classDef composite fill:#dcfce7,stroke:#16a34a,color:#14532d\n",
            "  classDef return fill:#e2e8f0,stroke:#475569,color:#0f172a\n",
            "  classDef compute fill:#f8fafc,stroke:#334155,color:#0f172a\n",
        ));
    }

    fn format_node_id(&self, counter: usize) -> String {
        format!("N{counter}")
    }

    fn func_subgraph_prefix(&self) -> &'static str {
        "fn_"
    }

    fn open_subgraph(&self, out: &mut String, indent: &str, id: &str, label: &str) {
        let esc = escape_mermaid_label(label);
        let _ = writeln!(out, "{indent}subgraph {id}[\"{esc}\"]");
    }

    fn close_subgraph(&self, out: &mut String, indent: &str) {
        let _ = writeln!(out, "{indent}end");
    }

    fn emit_arg(&self, out: &mut String, indent: &str, nid: &str, ssa: &str, ty: &str) {
        let (ssa, ty) = (escape_mermaid_label(ssa), escape_mermaid_label(ty));
        let _ = writeln!(out, "{indent}{nid}([\"%{ssa} : {ty}\"])");
        let _ = writeln!(out, "{indent}class {nid} arg");
    }

    fn emit_op(&self, out: &mut String, indent: &str, nid: &str, label: &str, cat: &str) {
        let esc = escape_mermaid_label(label);
        let _ = writeln!(out, "{indent}{nid}[\"{esc}\"]");
        let _ = writeln!(out, "{indent}class {nid} {cat}");
    }

    fn emit_edge(&self, out: &mut String, indent: &str, src: &str, dst: &str, ty: &str) {
        let ty = escape_mermaid_label(ty);
        let _ = writeln!(out, "{indent}{src} -->|\"{ty}\"| {dst}");
    }
}

struct DotEmitter {
    direction: VizDirection,
}

impl GraphEmitter for DotEmitter {
    fn write_header(&self, out: &mut String, module: &Module) {
        let mod_name = escape_dot_label(module.name.as_deref().unwrap_or("castforge_module"));
        let rankdir = match self.direction {
            VizDirection::Td => "TB",
            VizDirection::Lr => "LR",
        };
        let _ = writeln!(out, "digraph \"{mod_name}\" {{");
        let _ = writeln!(out, "  rankdir={rankdir};");
        out.push_str(concat!(
            "  node [shape=box, style=\"rounded,filled\", ",
            "fillcolor=\"#f8fafc\", fontname=\"monospace\"];\n",
            "  edge [fontname=\"monospace\", fontsize=10];\n",
        ));
    }

    fn write_footer(&self, out: &mut String) {
        let _ = writeln!(out, "}}");
    }

    fn format_node_id(&self, counter: usize) -> String {
        format!("n{counter}")
    }

    fn func_subgraph_prefix(&self) -> &'static str {
        "cluster_"
    }

    fn open_subgraph(&self, out: &mut String, indent: &str, id: &str, label: &str) {
        let esc = escape_dot_label(label);
        let _ = writeln!(out, "{indent}subgraph {id} {{");
        let _ = writeln!(out, "{indent}  label=\"{esc}\";");
    }

    fn close_subgraph(&self, out: &mut String, indent: &str) {
        let _ = writeln!(out, "{indent}}}");
    }

    fn emit_arg(&self, out: &mut String, indent: &str, nid: &str, ssa: &str, ty: &str) {
        let (ssa, ty) = (escape_dot_label(ssa), escape_dot_label(ty));
        let _ = writeln!(
            out,
            "{indent}{nid} [label=\"%{ssa}\\n{ty}\", shape=oval, fillcolor=\"#e0f2fe\"];"
        );
    }

    fn emit_op(&self, out: &mut String, indent: &str, nid: &str, label: &str, cat: &str) {
        let (fill, esc) = (dot_category_fillcolor(cat), escape_dot_label(label));
        let _ = writeln!(
            out,
            "{indent}{nid} [label=\"{esc}\", fillcolor=\"{fill}\"];"
        );
    }

    fn emit_edge(&self, out: &mut String, indent: &str, src: &str, dst: &str, ty: &str) {
        let ty = escape_dot_label(ty);
        let _ = writeln!(out, "{indent}{src} -> {dst} [label=\"{ty}\"];");
    }
}

struct GraphRenderState {
    out: String,
    op_node_ids: HashMap<OpId, String>,
    arg_node_ids: HashMap<ValueId, String>,
    counter: usize,
}

fn render_graph_block<E: GraphEmitter>(
    module: &Module,
    block_id: BlockId,
    indent: &str,
    emitter: &E,
    state: &mut GraphRenderState,
) {
    let block = &module.blocks[block_id];
    for &arg_id in &block.arguments {
        state.counter += 1;
        let nid = emitter.format_node_id(state.counter);
        let val = &module.values[arg_id];
        let ssa = val.ssa_name.as_deref().unwrap_or("arg");
        let ty_str = val.ty.to_string();
        emitter.emit_arg(&mut state.out, indent, &nid, ssa, &ty_str);
        state.arg_node_ids.insert(arg_id, nid);
    }

    for &op_id in &block.ops {
        state.counter += 1;
        let nid = emitter.format_node_id(state.counter);
        let op = &module.ops[op_id];
        let op_name = op.name.to_string();
        let category = classify_op_category(&op_name);
        let op_label = format_op_display_label(module, op_id);
        emitter.emit_op(&mut state.out, indent, &nid, &op_label, category);
        state.op_node_ids.insert(op_id, nid.clone());

        for &operand_val in &op.operands {
            let val = &module.values[operand_val];
            let src_nid = match val.def {
                ValueDef::BlockArgument { .. } => state.arg_node_ids.get(&operand_val),
                ValueDef::OpResult { op: prod_op, .. } => state.op_node_ids.get(&prod_op),
            };
            if let Some(src) = src_nid {
                let ty_str = val.ty.to_string();
                emitter.emit_edge(&mut state.out, indent, src, &nid, &ty_str);
            }
        }

        for &sub_reg in &op.regions {
            if let Some(reg) = module.regions.get(sub_reg) {
                for &sub_blk in &reg.blocks {
                    render_graph_block(module, sub_blk, indent, emitter, state);
                }
            }
        }
    }
}

fn render_graph<E: GraphEmitter>(module: &Module, emitter: &E) -> String {
    let mut state = GraphRenderState {
        out: String::new(),
        op_node_ids: HashMap::new(),
        arg_node_ids: HashMap::new(),
        counter: 0,
    };
    let mut used_ids: HashSet<String> = HashSet::new();

    emitter.write_header(&mut state.out, module);

    for func_op_id in module.functions() {
        let func_op = &module.ops[func_op_id];
        let fn_name = func_op
            .attributes
            .get("sym_name")
            .and_then(|a| a.as_str())
            .unwrap_or("main");
        let fn_id = unique_graph_id(
            &format!("{}{fn_name}", emitter.func_subgraph_prefix()),
            &mut used_ids,
        );

        emitter.open_subgraph(
            &mut state.out,
            "  ",
            &fn_id,
            &format!("func.func @{fn_name}"),
        );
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
                    emitter.open_subgraph(&mut state.out, "    ", &blk_sg_id, &blk_lbl);
                    render_graph_block(module, block_id, "      ", emitter, &mut state);
                    emitter.close_subgraph(&mut state.out, "    ");
                } else {
                    render_graph_block(module, block_id, "    ", emitter, &mut state);
                }
            }
        }

        emitter.close_subgraph(&mut state.out, "  ");
    }

    emitter.write_footer(&mut state.out);
    state.out
}

pub fn render_mermaid(module: &Module) -> String {
    render_mermaid_with_direction(module, VizDirection::Td)
}

pub fn render_mermaid_with_direction(module: &Module, direction: VizDirection) -> String {
    render_graph(module, &MermaidEmitter { direction })
}

pub fn render_dot(module: &Module) -> String {
    render_dot_with_direction(module, VizDirection::Td)
}

pub fn render_dot_with_direction(module: &Module, direction: VizDirection) -> String {
    render_graph(module, &DotEmitter { direction })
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

const TIMELINE_DIFF_CONTEXT: usize = 3;

/// Computes a bounded-context unified hunk diff between two MLIR text strings, emitting
/// standard `@@ -old_start,old_count +new_start,new_count @@` hunk headers with at most
/// `context` unchanged lines around each change plus the summary line.
pub fn diff_mlir_hunks(before_txt: &str, after_txt: &str, context: usize) -> String {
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

    if a_mid.is_empty() && b_mid.is_empty() {
        let _ = writeln!(out, "// Summary: -0 removed / +0 added lines");
        return out;
    }

    let lead_ctx = prefix.min(context);
    let trail_ctx = suffix.min(context);
    let mut window_ops: Vec<DiffOp<'_>> =
        Vec::with_capacity(lead_ctx + trail_ctx + a_mid.len() + b_mid.len());

    for &line in &a[prefix - lead_ctx..prefix] {
        window_ops.push(DiffOp::Equal(line));
    }

    if a_mid.is_empty() {
        for &line in b_mid {
            window_ops.push(DiffOp::Insert(line));
        }
    } else if b_mid.is_empty() {
        for &line in a_mid {
            window_ops.push(DiffOp::Delete(line));
        }
    } else if let Some(ops) = bounded_myers_diff(a_mid, b_mid, MAX_DIFF_EDIT_DISTANCE) {
        window_ops.extend(ops);
    } else {
        for &line in a_mid {
            window_ops.push(DiffOp::Delete(line));
        }
        for &line in b_mid {
            window_ops.push(DiffOp::Insert(line));
        }
    }

    let suffix_start = a.len() - suffix;
    for &line in &a[suffix_start..suffix_start + trail_ctx] {
        window_ops.push(DiffOp::Equal(line));
    }

    let mut coords: Vec<(usize, usize)> = Vec::with_capacity(window_ops.len());
    let mut old_line = prefix - lead_ctx + 1;
    let mut new_line = prefix - lead_ctx + 1;
    let mut removed = 0usize;
    let mut added = 0usize;
    let mut hunks: Vec<(usize, usize)> = Vec::new();

    for (idx, op) in window_ops.iter().enumerate() {
        coords.push((old_line, new_line));
        match op {
            DiffOp::Equal(_) => {
                old_line += 1;
                new_line += 1;
            }
            DiffOp::Delete(_) => {
                old_line += 1;
                removed += 1;
                let lo = idx.saturating_sub(context);
                let hi = (idx + context + 1).min(window_ops.len());
                if let Some(last) = hunks.last_mut()
                    && lo <= last.1
                {
                    last.1 = last.1.max(hi);
                } else {
                    hunks.push((lo, hi));
                }
            }
            DiffOp::Insert(_) => {
                new_line += 1;
                added += 1;
                let lo = idx.saturating_sub(context);
                let hi = (idx + context + 1).min(window_ops.len());
                if let Some(last) = hunks.last_mut()
                    && lo <= last.1
                {
                    last.1 = last.1.max(hi);
                } else {
                    hunks.push((lo, hi));
                }
            }
        }
    }

    for (lo, hi) in hunks {
        let mut old_count = 0usize;
        let mut new_count = 0usize;
        for op in &window_ops[lo..hi] {
            match op {
                DiffOp::Equal(_) => {
                    old_count += 1;
                    new_count += 1;
                }
                DiffOp::Delete(_) => old_count += 1,
                DiffOp::Insert(_) => new_count += 1,
            }
        }
        let (hunk_old, hunk_new) = coords[lo];
        let old_hdr = if old_count == 0 {
            hunk_old.saturating_sub(1)
        } else {
            hunk_old
        };
        let new_hdr = if new_count == 0 {
            hunk_new.saturating_sub(1)
        } else {
            hunk_new
        };
        fn has_symbol_prefix(tok: &str) -> bool {
            tok.strip_prefix('@').is_some_and(|rest| {
                rest.starts_with(|c: char| {
                    c.is_ascii_alphanumeric() || matches!(c, '_' | '$' | '.' | '-')
                })
            })
        }
        fn is_func_decl_line(trimmed: &str) -> bool {
            if trimmed.starts_with("//") {
                return false;
            }
            let mut tokens = trimmed.split_whitespace().peekable();
            while let Some(tok) = tokens.next() {
                if tok != "func.func" {
                    continue;
                }
                let Some(&next) = tokens.peek() else {
                    return false;
                };
                if has_symbol_prefix(next) {
                    return true;
                }
                if matches!(next, "private" | "public" | "nested") {
                    let _ = tokens.next();
                    if tokens.peek().is_some_and(|sym| has_symbol_prefix(sym)) {
                        return true;
                    }
                }
            }
            false
        }
        fn find_enclosing_fn<'a>(lines: &[&'a str], one_based_start: usize) -> Option<&'a str> {
            let end = one_based_start.min(lines.len());
            lines[..end].iter().rev().find_map(|line| {
                let trimmed = line.trim();
                is_func_decl_line(trimmed).then_some(trimmed)
            })
        }
        let fn_ctx = find_enclosing_fn(&b, hunk_new).or_else(|| find_enclosing_fn(&a, hunk_old));
        if let Some(ctx) = fn_ctx {
            let _ = writeln!(
                out,
                "@@ -{old_hdr},{old_count} +{new_hdr},{new_count} @@ {ctx}"
            );
        } else {
            let _ = writeln!(out, "@@ -{old_hdr},{old_count} +{new_hdr},{new_count} @@");
        }
        for op in &window_ops[lo..hi] {
            match op {
                DiffOp::Equal(line) => {
                    let _ = writeln!(out, "  {line}");
                }
                DiffOp::Delete(line) => {
                    let _ = writeln!(out, "- {line}");
                }
                DiffOp::Insert(line) => {
                    let _ = writeln!(out, "+ {line}");
                }
            }
        }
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
                Attribute::String(snap),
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
        } else if let Some(Attribute::String(s)) = snap_attr {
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

struct TimelineFrameView<'a> {
    step_index: usize,
    pass_name: &'a str,
    preset: Option<&'a str>,
    changed: bool,
    ops_removed: usize,
    ops_modified: usize,
    ops_created: usize,
    mlir_text: &'a str,
    graph: &'a GraphJson,
    memory_plan: &'a MemoryPlan,
    snapshot_ptr: Option<usize>,
}

/// Renders a self-contained, zero-dependency interactive HTML Pass Debugger
/// allowing users to scrub through each pass step, inspect the DAG, and diff MLIR code.
pub fn render_timeline_html(frames: &[TimelineFrame]) -> String {
    render_timeline_html_with_direction(frames, None)
}

/// Renders the interactive HTML Pass Debugger with an optional explicit initial layout direction.
pub fn render_timeline_html_with_direction(
    frames: &[TimelineFrame],
    initial_direction: Option<VizDirection>,
) -> String {
    let views: Vec<TimelineFrameView<'_>> = frames
        .iter()
        .map(|f| TimelineFrameView {
            step_index: f.step_index,
            pass_name: &f.pass_name,
            preset: f.preset.as_deref(),
            changed: f.changed,
            ops_removed: f.ops_removed,
            ops_modified: f.ops_modified,
            ops_created: f.ops_created,
            mlir_text: &f.mlir_text,
            graph: &f.graph,
            memory_plan: &f.memory_plan,
            snapshot_ptr: None,
        })
        .collect();
    render_timeline_html_views(&views, initial_direction)
}

/// Renders the interactive HTML Pass Debugger from frames sharing [`Arc<TimelineSnapshot>`]
/// payloads, fast-pathing identical snapshot pointers in O(1) without deep copies or hashing.
pub fn render_shared_timeline_html(frames: &[SharedTimelineFrame]) -> String {
    render_shared_timeline_html_with_direction(frames, None)
}

/// Renders the interactive HTML Pass Debugger from shared frames with an optional explicit
/// initial layout direction.
pub fn render_shared_timeline_html_with_direction(
    frames: &[SharedTimelineFrame],
    initial_direction: Option<VizDirection>,
) -> String {
    let views: Vec<TimelineFrameView<'_>> = frames
        .iter()
        .map(|f| TimelineFrameView {
            step_index: f.step_index,
            pass_name: &f.pass_name,
            preset: f.preset.as_deref(),
            changed: f.changed,
            ops_removed: f.ops_removed,
            ops_modified: f.ops_modified,
            ops_created: f.ops_created,
            mlir_text: &f.snapshot.mlir_text,
            graph: &f.snapshot.graph,
            memory_plan: &f.snapshot.memory_plan,
            snapshot_ptr: Some(Arc::as_ptr(&f.snapshot) as usize),
        })
        .collect();
    render_timeline_html_views(&views, initial_direction)
}

fn render_timeline_html_views(
    frames: &[TimelineFrameView<'_>],
    initial_direction: Option<VizDirection>,
) -> String {
    #[derive(PartialEq, Eq, Hash, Serialize)]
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
        #[serde(skip_serializing_if = "Option::is_none")]
        preset: Option<&'a str>,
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
        #[serde(skip_serializing_if = "Option::is_none")]
        initial_direction: Option<VizDirection>,
    }

    fn hash_snapshot_key(
        mlir_text: &str,
        graph: &GraphJson,
        memory_plan: &HtmlMemoryPlanSummary,
    ) -> u64 {
        let mut h = DefaultHasher::new();
        mlir_text.hash(&mut h);
        memory_plan.hash(&mut h);
        graph.module_name.hash(&mut h);
        graph.nodes.len().hash(&mut h);
        for node in &graph.nodes {
            node.id.hash(&mut h);
            node.label.hash(&mut h);
            node.op_name.hash(&mut h);
            node.category.hash(&mut h);
            node.result_type.hash(&mut h);
            node.result_names.hash(&mut h);
            node.result_types.hash(&mut h);
            node.target_name.hash(&mut h);
            node.function_name.hash(&mut h);
            node.attributes.len().hash(&mut h);
            let mut attr_acc = 0u64;
            for (k, v) in &node.attributes {
                let mut eh = DefaultHasher::new();
                k.hash(&mut eh);
                v.hash(&mut eh);
                attr_acc = attr_acc.wrapping_add(eh.finish());
            }
            attr_acc.hash(&mut h);
        }
        graph.edges.len().hash(&mut h);
        for edge in &graph.edges {
            edge.from.hash(&mut h);
            edge.to.hash(&mut h);
            edge.ssa_name.hash(&mut h);
            edge.tensor_type.hash(&mut h);
        }
        h.finish()
    }

    let mut snapshots: Vec<HtmlSnapshot<'_>> = Vec::new();
    let mut ptr_to_snapshot: HashMap<usize, usize> = HashMap::new();
    let mut hash_buckets: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut html_frames: Vec<HtmlTimelineFrame<'_>> = Vec::with_capacity(frames.len());

    for (idx, frame) in frames.iter().enumerate() {
        let snapshot_index = if let Some(ptr) = frame.snapshot_ptr
            && let Some(&existing) = ptr_to_snapshot.get(&ptr)
        {
            existing
        } else {
            let memory_plan = HtmlMemoryPlanSummary {
                total_constant_bytes: frame.memory_plan.total_constant_bytes,
                total_activation_bytes: frame.memory_plan.total_activation_bytes,
                naive_activation_bytes: frame.memory_plan.naive_activation_bytes,
                reusable_slot_count: frame.memory_plan.reusable_slot_count,
                arena_workspace_bytes: frame.memory_plan.arena_workspace_bytes,
                inplace_reuse_count: frame.memory_plan.inplace_reuse_count,
            };
            let key_hash = hash_snapshot_key(frame.mlir_text, frame.graph, &memory_plan);
            let existing = hash_buckets.get(&key_hash).and_then(|candidates| {
                candidates.iter().copied().find(|&cand_idx| {
                    let snap = &snapshots[cand_idx];
                    snap.mlir_text == frame.mlir_text
                        && snap.graph == frame.graph
                        && snap.memory_plan == memory_plan
                })
            });
            let resolved = if let Some(found) = existing {
                found
            } else {
                let new_idx = snapshots.len();
                snapshots.push(HtmlSnapshot {
                    mlir_text: frame.mlir_text,
                    graph: frame.graph,
                    memory_plan,
                });
                hash_buckets.entry(key_hash).or_default().push(new_idx);
                new_idx
            };
            if let Some(ptr) = frame.snapshot_ptr {
                ptr_to_snapshot.insert(ptr, resolved);
            }
            resolved
        };

        let mlir_diff = (idx > 0 && frame.changed).then(|| {
            diff_mlir_hunks(
                frames[idx - 1].mlir_text,
                frame.mlir_text,
                TIMELINE_DIFF_CONTEXT,
            )
        });

        html_frames.push(HtmlTimelineFrame {
            step_index: frame.step_index,
            pass_name: frame.pass_name,
            preset: frame.preset,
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
        initial_direction,
    };
    let raw_json = serde_json::to_string(&payload)
        .unwrap_or_else(|_| r#"{"snapshots":[],"frames":[]}"#.to_string());
    let payload_json = escape_json_for_html_script(&raw_json);

    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CastForge — Interactive Pass Timeline &amp; Graph Debugger</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0f172a;
    --panel: #1e293b;
    --surface-subtle: #0b1120;
    --header-bg: #020617;
    --code-bg: #0b1120;
    --code-bar-bg: #0a101d;
    --control-bg: #0b1120;
    --toolbar-bg: rgba(15, 23, 42, 0.94);
    --canvas-dot: #1e293b;
    --splitter-bg: #0b1120;
    --border: #334155;
    --border-interactive: #64748b;
    --text: #f8fafc;
    --text-secondary: #cbd5e1;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-hover: #7dd3fc;
    --accent-text: #7dd3fc;
    --accent-text-strong: #bae6fd;
    --accent-on-solid: #082f49;
    --accent-soft-bg: rgba(56, 189, 248, 0.14);
    --accent-soft-bg-strong: rgba(56, 189, 248, 0.22);
    --accent-border: rgba(56, 189, 248, 0.6);
    --hover-subtle: rgba(255, 255, 255, 0.04);
    --badge-bg: #0f172a;
    --fn-bg: rgba(15, 23, 42, 0.72);
    --fn-header-bg: rgba(30, 41, 59, 0.9);
    --strip-bg: rgba(9, 16, 29, 0.85);
    --arg-chip-bg: rgba(12, 42, 64, 0.82);
    --arg-chip-hover-bg: rgba(14, 65, 98, 0.9);
    --legend-bg: rgba(15, 23, 42, 0.9);
    --legend-chip-bg: rgba(30, 41, 59, 0.75);
    --empty-bg: rgba(30, 41, 59, 0.6);
    --edge-label-bg: #0b1326;
    --edge-label-text: #cbd5e1;
    --edge-label-active-bg: #082032;
    --minimap-bg: rgba(15, 23, 42, 0.94);
    --minimap-header-bg: rgba(30, 41, 59, 0.94);
    --minimap-body-bg: #080e1c;
    --minimap-match-fill: #7dd3fc;
    --minimap-active-fill: #fbbf24;
    --minimap-active-stroke: #fef3c7;
    --minimap-selected-stroke: #e0f2fe;
    --hint-bg: rgba(15, 23, 42, 0.84);
    --hint-border: rgba(51, 65, 85, 0.75);
    --toast-bg: rgba(15, 23, 42, 0.95);
    --toast-text: #f1f5f9;
    --toast-icon: #34d399;
    --toast-check-stroke: #0f172a;
    --banner-bg: rgba(15, 23, 42, 0.96);
    --banner-dot-bg: #fbbf24;
    --jump-btn-bg: rgba(12, 29, 46, 0.92);
    --jump-btn-hover-bg: rgba(17, 41, 64, 0.96);
    --jump-btn-disabled-bg: rgba(15, 23, 42, 0.6);
    --export-active-bg: #1e293b;
    --export-active-text: #e0f2fe;
    --diff-add-text: #4ade80;
    --diff-add-bg: rgba(74, 222, 128, 0.08);
    --diff-add-border: rgba(74, 222, 128, 0.7);
    --diff-del-text: #f87171;
    --diff-del-bg: rgba(248, 113, 113, 0.08);
    --diff-del-border: rgba(248, 113, 113, 0.7);
    --copied-border: #4ade80;
    --copied-bg: rgba(74, 222, 128, 0.16);
    --copied-text: #bbf7d0;
    --producer-bg: #451a03;
    --producer-hover-bg: #78350f;
    --producer-text: #fcd34d;
    --producer-border: rgba(245, 158, 11, 0.7);
    --producer-outline: #f59e0b;
    --consumer-bg: #064e3b;
    --consumer-hover-bg: #065f46;
    --consumer-text: #6ee7b7;
    --consumer-border: rgba(16, 185, 129, 0.7);
    --consumer-outline: #10b981;
    --delta-down-bg: rgba(6, 78, 59, 0.65);
    --delta-down-text: #34d399;
    --delta-down-border: #10b981;
    --delta-up-bg: rgba(69, 26, 3, 0.65);
    --delta-up-text: #fbbf24;
    --delta-up-border: #f59e0b;
    --notice-bg: rgba(245, 158, 11, 0.12);
    --notice-border: rgba(245, 158, 11, 0.55);
    --notice-text: #fde68a;
    --notice-btn-bg: rgba(245, 158, 11, 0.18);
    --notice-btn-hover-bg: rgba(245, 158, 11, 0.28);
    --notice-btn-text: #fef3c7;
    --node-card-bg: #1e293b;
    --node-head-bg: rgba(15, 23, 42, 0.55);
    --node-head-border: rgba(148, 163, 184, 0.22);
    --node-cat-bg: rgba(15, 23, 42, 0.72);
    --node-cat-border: rgba(248, 250, 252, 0.25);
    --node-target-bg: rgba(15, 23, 42, 0.72);
    --node-target-border: rgba(125, 211, 252, 0.35);
    --node-target-text: #bae6fd;
    --node-input-bg: rgba(15, 23, 42, 0.78);
    --node-input-border: rgba(148, 163, 184, 0.28);
    --node-input-text: #cbd5e1;
    --cat-arg-border: #38bdf8;
    --cat-arg-bg: #0c2a40;
    --cat-constant-border: #f59e0b;
    --cat-constant-bg: #382509;
    --cat-shape-border: #a855f7;
    --cat-shape-bg: #2a1442;
    --cat-quant-border: #ec4899;
    --cat-quant-bg: #3d122b;
    --cat-composite-border: #10b981;
    --cat-composite-bg: #093527;
    --cat-return-border: #64748b;
    --cat-return-bg: #1e293b;
    --cat-compute-border: #60a5fa;
    --cat-compute-bg: #172554;
    --shadow-card: 0 4px 12px rgba(0, 0, 0, 0.25);
    --shadow-float: 0 8px 24px rgba(2, 6, 23, 0.55);
    --dimmed-surface: #131c2e;
    --dimmed-surface-head: #0c1322;
    --dimmed-chip-bg: #0d1829;
    --dimmed-edge-bg: #0b1326;
    --dimmed-border: #64748b;
    --dimmed-text: #b6c4d6;
    --dimmed-text-muted: #94a3b8;
  }}
  :root[data-theme="light"] {{
    color-scheme: light;
    --bg: #f8fafc;
    --panel: #ffffff;
    --surface-subtle: #f1f5f9;
    --header-bg: #ffffff;
    --code-bg: #ffffff;
    --code-bar-bg: #f8fafc;
    --control-bg: #f1f5f9;
    --toolbar-bg: rgba(255, 255, 255, 0.96);
    --canvas-dot: #cbd5e1;
    --splitter-bg: #e2e8f0;
    --border: #cbd5e1;
    --border-interactive: #64748b;
    --text: #0f172a;
    --text-secondary: #334155;
    --muted: #4b5563;
    --accent: #0369a1;
    --accent-hover: #075985;
    --accent-text: #0369a1;
    --accent-text-strong: #075985;
    --accent-on-solid: #ffffff;
    --accent-soft-bg: rgba(3, 105, 161, 0.1);
    --accent-soft-bg-strong: rgba(3, 105, 161, 0.16);
    --accent-border: rgba(3, 105, 161, 0.45);
    --hover-subtle: rgba(15, 23, 42, 0.04);
    --badge-bg: #f1f5f9;
    --fn-bg: rgba(255, 255, 255, 0.9);
    --fn-header-bg: #f1f5f9;
    --strip-bg: #f1f5f9;
    --arg-chip-bg: #e0f2fe;
    --arg-chip-hover-bg: #bae6fd;
    --legend-bg: rgba(255, 255, 255, 0.94);
    --legend-chip-bg: #f8fafc;
    --empty-bg: rgba(241, 245, 249, 0.85);
    --edge-label-bg: #ffffff;
    --edge-label-text: #334155;
    --edge-label-active-bg: #e0f2fe;
    --minimap-bg: rgba(255, 255, 255, 0.96);
    --minimap-header-bg: #f1f5f9;
    --minimap-body-bg: #f8fafc;
    --minimap-match-fill: #0284c7;
    --minimap-active-fill: #d97706;
    --minimap-active-stroke: #78350f;
    --minimap-selected-stroke: #075985;
    --hint-bg: rgba(255, 255, 255, 0.94);
    --hint-border: #cbd5e1;
    --toast-bg: rgba(255, 255, 255, 0.98);
    --toast-text: #0f172a;
    --toast-icon: #16a34a;
    --toast-check-stroke: #ffffff;
    --banner-bg: rgba(255, 255, 255, 0.98);
    --banner-dot-bg: #b45309;
    --jump-btn-bg: #e0f2fe;
    --jump-btn-hover-bg: #bae6fd;
    --jump-btn-disabled-bg: #f1f5f9;
    --export-active-bg: #e0f2fe;
    --export-active-text: #075985;
    --diff-add-text: #166534;
    --diff-add-bg: rgba(22, 163, 74, 0.12);
    --diff-add-border: rgba(22, 163, 74, 0.65);
    --diff-del-text: #b91c1c;
    --diff-del-bg: rgba(220, 38, 38, 0.1);
    --diff-del-border: rgba(220, 38, 38, 0.65);
    --copied-border: #16a34a;
    --copied-bg: rgba(22, 163, 74, 0.14);
    --copied-text: #166534;
    --producer-bg: #fef3c7;
    --producer-hover-bg: #fde68a;
    --producer-text: #92400e;
    --producer-border: #d97706;
    --producer-outline: #b45309;
    --consumer-bg: #d1fae5;
    --consumer-hover-bg: #a7f3d0;
    --consumer-text: #065f46;
    --consumer-border: #059669;
    --consumer-outline: #047857;
    --delta-down-bg: #d1fae5;
    --delta-down-text: #065f46;
    --delta-down-border: #047857;
    --delta-up-bg: #fef3c7;
    --delta-up-text: #92400e;
    --delta-up-border: #b45309;
    --notice-bg: #fef3c7;
    --notice-border: #d97706;
    --notice-text: #78350f;
    --notice-btn-bg: #fde68a;
    --notice-btn-hover-bg: #fcd34d;
    --notice-btn-text: #78350f;
    --node-card-bg: #ffffff;
    --node-head-bg: rgba(15, 23, 42, 0.05);
    --node-head-border: rgba(100, 116, 139, 0.22);
    --node-cat-bg: rgba(255, 255, 255, 0.85);
    --node-cat-border: rgba(15, 23, 42, 0.16);
    --node-target-bg: #e0f2fe;
    --node-target-border: rgba(3, 105, 161, 0.35);
    --node-target-text: #075985;
    --node-input-bg: rgba(255, 255, 255, 0.85);
    --node-input-border: rgba(100, 116, 139, 0.3);
    --node-input-text: #334155;
    --cat-arg-border: #0284c7;
    --cat-arg-bg: #e0f2fe;
    --cat-constant-border: #d97706;
    --cat-constant-bg: #fef3c7;
    --cat-shape-border: #7c3aed;
    --cat-shape-bg: #f3e8ff;
    --cat-quant-border: #db2777;
    --cat-quant-bg: #fce7f3;
    --cat-composite-border: #059669;
    --cat-composite-bg: #d1fae5;
    --cat-return-border: #64748b;
    --cat-return-bg: #f1f5f9;
    --cat-compute-border: #2563eb;
    --cat-compute-bg: #dbeafe;
    --shadow-card: 0 2px 8px rgba(15, 23, 42, 0.08);
    --shadow-float: 0 8px 24px rgba(15, 23, 42, 0.14);
    --dimmed-surface: #f1f5f9;
    --dimmed-surface-head: #e2e8f0;
    --dimmed-chip-bg: #f1f5f9;
    --dimmed-edge-bg: #f1f5f9;
    --dimmed-border: #64748b;
    --dimmed-text: #334155;
    --dimmed-text-muted: #4b5563;
  }}
  @media (prefers-color-scheme: light) {{
    :root:not([data-theme="dark"]) {{
      color-scheme: light;
      --bg: #f8fafc;
      --panel: #ffffff;
      --surface-subtle: #f1f5f9;
      --header-bg: #ffffff;
      --code-bg: #ffffff;
      --code-bar-bg: #f8fafc;
      --control-bg: #f1f5f9;
      --toolbar-bg: rgba(255, 255, 255, 0.96);
      --canvas-dot: #cbd5e1;
      --splitter-bg: #e2e8f0;
      --border: #cbd5e1;
      --border-interactive: #64748b;
      --text: #0f172a;
      --text-secondary: #334155;
      --muted: #4b5563;
      --accent: #0369a1;
      --accent-hover: #075985;
      --accent-text: #0369a1;
      --accent-text-strong: #075985;
      --accent-on-solid: #ffffff;
      --accent-soft-bg: rgba(3, 105, 161, 0.1);
      --accent-soft-bg-strong: rgba(3, 105, 161, 0.16);
      --accent-border: rgba(3, 105, 161, 0.45);
      --hover-subtle: rgba(15, 23, 42, 0.04);
      --badge-bg: #f1f5f9;
      --fn-bg: rgba(255, 255, 255, 0.9);
      --fn-header-bg: #f1f5f9;
      --strip-bg: #f1f5f9;
      --arg-chip-bg: #e0f2fe;
      --arg-chip-hover-bg: #bae6fd;
      --legend-bg: rgba(255, 255, 255, 0.94);
      --legend-chip-bg: #f8fafc;
      --empty-bg: rgba(241, 245, 249, 0.85);
      --edge-label-bg: #ffffff;
      --edge-label-text: #334155;
      --edge-label-active-bg: #e0f2fe;
      --minimap-bg: rgba(255, 255, 255, 0.96);
      --minimap-header-bg: #f1f5f9;
      --minimap-body-bg: #f8fafc;
      --minimap-match-fill: #0284c7;
      --minimap-active-fill: #d97706;
      --minimap-active-stroke: #78350f;
      --minimap-selected-stroke: #075985;
      --hint-bg: rgba(255, 255, 255, 0.94);
      --hint-border: #cbd5e1;
      --toast-bg: rgba(255, 255, 255, 0.98);
      --toast-text: #0f172a;
      --toast-icon: #16a34a;
      --toast-check-stroke: #ffffff;
      --banner-bg: rgba(255, 255, 255, 0.98);
      --banner-dot-bg: #b45309;
      --jump-btn-bg: #e0f2fe;
      --jump-btn-hover-bg: #bae6fd;
      --jump-btn-disabled-bg: #f1f5f9;
      --export-active-bg: #e0f2fe;
      --export-active-text: #075985;
      --diff-add-text: #166534;
      --diff-add-bg: rgba(22, 163, 74, 0.12);
      --diff-add-border: rgba(22, 163, 74, 0.65);
      --diff-del-text: #b91c1c;
      --diff-del-bg: rgba(220, 38, 38, 0.1);
      --diff-del-border: rgba(220, 38, 38, 0.65);
      --copied-border: #16a34a;
      --copied-bg: rgba(22, 163, 74, 0.14);
      --copied-text: #166534;
      --producer-bg: #fef3c7;
      --producer-hover-bg: #fde68a;
      --producer-text: #92400e;
      --producer-border: #d97706;
      --producer-outline: #b45309;
      --consumer-bg: #d1fae5;
      --consumer-hover-bg: #a7f3d0;
      --consumer-text: #065f46;
      --consumer-border: #059669;
      --consumer-outline: #047857;
      --delta-down-bg: #d1fae5;
      --delta-down-text: #065f46;
      --delta-down-border: #047857;
      --delta-up-bg: #fef3c7;
      --delta-up-text: #92400e;
      --delta-up-border: #b45309;
      --notice-bg: #fef3c7;
      --notice-border: #d97706;
      --notice-text: #78350f;
      --notice-btn-bg: #fde68a;
      --notice-btn-hover-bg: #fcd34d;
      --notice-btn-text: #78350f;
      --node-card-bg: #ffffff;
      --node-head-bg: rgba(15, 23, 42, 0.05);
      --node-head-border: rgba(100, 116, 139, 0.22);
      --node-cat-bg: rgba(255, 255, 255, 0.85);
      --node-cat-border: rgba(15, 23, 42, 0.16);
      --node-target-bg: #e0f2fe;
      --node-target-border: rgba(3, 105, 161, 0.35);
      --node-target-text: #075985;
      --node-input-bg: rgba(255, 255, 255, 0.85);
      --node-input-border: rgba(100, 116, 139, 0.3);
      --node-input-text: #334155;
      --cat-arg-border: #0284c7;
      --cat-arg-bg: #e0f2fe;
      --cat-constant-border: #d97706;
      --cat-constant-bg: #fef3c7;
      --cat-shape-border: #7c3aed;
      --cat-shape-bg: #f3e8ff;
      --cat-quant-border: #db2777;
      --cat-quant-bg: #fce7f3;
      --cat-composite-border: #059669;
      --cat-composite-bg: #d1fae5;
      --cat-return-border: #64748b;
      --cat-return-bg: #f1f5f9;
      --cat-compute-border: #2563eb;
      --cat-compute-bg: #dbeafe;
      --shadow-card: 0 2px 8px rgba(15, 23, 42, 0.08);
      --shadow-float: 0 8px 24px rgba(15, 23, 42, 0.14);
      --dimmed-surface: #f1f5f9;
      --dimmed-surface-head: #e2e8f0;
      --dimmed-chip-bg: #f1f5f9;
      --dimmed-edge-bg: #f1f5f9;
      --dimmed-border: #64748b;
      --dimmed-text: #334155;
      --dimmed-text-muted: #4b5563;
    }}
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
    background: var(--header-bg);
    border-bottom: 1px solid var(--border);
    padding: 10px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }}
  header h1 {{ font-size: 16px; font-weight: 700; letter-spacing: 0.4px; color: var(--accent); }}
  .header-actions {{
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .controls {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .theme-switcher {{
    display: inline-flex;
    align-items: center;
    gap: 2px;
    padding: 2px;
    border-radius: 7px;
    border: 1px solid var(--border-interactive);
    background: var(--control-bg);
  }}
  .theme-btn {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
    min-height: 26px;
    padding: 3px 8px;
    border: 1px solid transparent;
    border-radius: 5px;
    background: transparent;
    color: var(--muted);
    font-size: 12px;
    font-weight: 500;
    line-height: 1.2;
    cursor: pointer;
    transition: background 0.15s, color 0.15s, border-color 0.15s;
  }}
  .theme-btn:hover:not(:disabled) {{
    color: var(--text);
    border-color: transparent;
    background: var(--hover-subtle);
  }}
  .theme-btn[aria-pressed="true"] {{
    background: var(--accent);
    color: var(--accent-on-solid);
    border-color: var(--accent);
    font-weight: 600;
  }}
  .theme-btn[aria-pressed="true"]:hover:not(:disabled) {{
    background: var(--accent-hover);
    color: var(--accent-on-solid);
    border-color: var(--accent-hover);
  }}
  .theme-btn-icon {{
    width: 13px;
    height: 13px;
    flex-shrink: 0;
  }}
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
  input:focus-visible,
  .step-item:focus-visible,
  .node-card:focus-visible,
  .arg-chip:focus-visible,
  .pane-splitter:focus-visible,
  #mlirCode:focus-visible,
  #graphViewport:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }}
  #graphViewport:focus-visible,
  #graphMinimapSvg:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: -2px;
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
  .pane-resize-controls {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }}
  .pane-resize-btn {{
    min-width: 24px;
    min-height: 24px;
    padding: 2px 6px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    line-height: 1;
  }}
  .mini-btn[aria-pressed="true"] {{
    border-color: var(--accent);
    background: var(--accent-soft-bg);
    color: var(--text);
  }}
  .mini-btn.copied {{
    border-color: var(--copied-border);
    background: var(--copied-bg);
    color: var(--copied-text);
  }}
  body.resizing-pane {{
    cursor: col-resize;
    user-select: none;
  }}
  body.resizing-inspector {{
    cursor: row-resize;
    user-select: none;
  }}
  .workspace {{
    flex: 1;
    display: grid;
    grid-template-columns:
      clamp(180px, 18vw, 250px)
      minmax(0, 1fr);
    min-height: 0;
  }}
  .workspace.single-frame {{
    grid-template-columns: minmax(0, 1fr);
  }}
  .workspace-main {{
    display: grid;
    grid-template-columns:
      minmax(420px, 1fr)
      6px
      var(--code-pane-width, clamp(280px, 27vw, 420px));
    min-height: 0;
    min-width: 0;
  }}
  .workspace.single-frame .workspace-main {{
    grid-template-columns:
      minmax(420px, 1fr)
      6px
      var(--code-pane-width, clamp(280px, 30vw, 440px));
  }}
  .pane-splitter {{
    width: 6px;
    cursor: col-resize;
    background: var(--splitter-bg);
    border-left: 1px solid var(--border-interactive);
    display: flex;
    align-items: center;
    justify-content: center;
    user-select: none;
    touch-action: none;
    transition: background 0.15s;
  }}
  .pane-splitter-grip {{
    width: 2px;
    height: 32px;
    border-radius: 999px;
    background: var(--muted);
    transition: background 0.15s;
  }}
  .pane-splitter:hover,
  .pane-splitter.dragging {{
    background: var(--accent-soft-bg);
  }}
  .pane-splitter:hover .pane-splitter-grip,
  .pane-splitter.dragging .pane-splitter-grip {{
    background: var(--accent);
  }}
  .inspector-splitter {{
    height: 6px;
    flex-shrink: 0;
    cursor: row-resize;
    background: var(--splitter-bg);
    border-top: 1px solid var(--border-interactive);
    border-bottom: 1px solid var(--border-interactive);
    display: flex;
    align-items: center;
    justify-content: center;
    user-select: none;
    touch-action: none;
    transition: background 0.15s;
  }}
  .inspector-splitter-grip {{
    width: 32px;
    height: 2px;
    border-radius: 999px;
    background: var(--muted);
    transition: background 0.15s;
  }}
  .inspector-splitter:hover,
  .inspector-splitter.dragging {{
    background: var(--accent-soft-bg);
  }}
  .inspector-splitter:hover .inspector-splitter-grip,
  .inspector-splitter.dragging .inspector-splitter-grip {{
    background: var(--accent);
  }}
  .inspector-splitter:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: -2px;
  }}
  .single-frame .sidebar {{
    display: none;
  }}
  .sidebar-header-actions {{
    display: flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
  }}
  .sidebar-toggle-btn {{
    display: none;
  }}
  .compact-tabs {{
    display: none;
  }}
  .sidebar {{
    background: var(--panel);
    border-right: 1px solid var(--border);
    overflow-y: auto;
    padding: 12px;
    min-width: 0;
  }}
  .sidebar-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    padding-bottom: 10px;
    margin-bottom: 10px;
    border-bottom: 1px solid var(--border);
  }}
  #changedOnlyBtn {{
    white-space: nowrap;
  }}
  .sidebar-title {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--muted);
  }}
  .filter-dot {{
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--muted);
    margin-right: 5px;
    vertical-align: middle;
  }}
  .mini-btn[aria-pressed="true"] .filter-dot {{
    background: var(--diff-add-text);
  }}
  .sidebar-empty {{
    padding: 14px 10px;
    text-align: center;
    font-size: 12px;
    color: var(--muted);
    border: 1px dashed var(--border);
    border-radius: 8px;
  }}
  .sidebar-reset-btn {{
    margin-top: 8px;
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
  .step-item:hover {{ background: var(--hover-subtle); }}
  .step-item.active {{
    background: var(--accent-soft-bg);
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
  .badge {{ padding: 2px 6px; border-radius: 4px; background: var(--badge-bg); }}
  .badge.changed {{ color: var(--diff-add-text); }}
  .badge.baseline {{
    color: var(--text-secondary);
    border: 1px solid var(--border);
  }}
  .badge.pinned {{
    margin-left: auto;
    color: var(--muted);
    background: transparent;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.05em;
  }}
  .badge.preset {{
    color: var(--text-secondary);
    border: 1px solid var(--border);
    font-weight: 600;
  }}
  .canvas-pane {{
    position: relative;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    background: radial-gradient(var(--canvas-dot) 1px, transparent 1px);
    background-size: 20px 20px;
    padding: 0;
    min-width: 0;
    min-height: 0;
  }}
  .graph-toolbar {{
    width: 100%;
    margin: 0;
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    background: var(--toolbar-bg);
    display: flex;
    flex-direction: column;
    gap: 8px;
    flex-shrink: 0;
    z-index: 2;
  }}
  .graph-toolbar-row {{
    width: min(980px, 100%);
    margin: 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .graph-search-group {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    flex: 1 1 320px;
    min-width: 0;
  }}
  .graph-search-row {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    flex: 1 1 320px;
    min-width: 0;
    max-width: min(560px, 100%);
    padding: 3px 6px 3px 10px;
    border-radius: 8px;
    border: 1px solid var(--border-interactive);
    background: var(--control-bg);
    transition: border-color 0.15s, box-shadow 0.15s;
  }}
  .search-esc-hint {{
    font-size: 11px;
    color: var(--muted);
    white-space: nowrap;
    flex-shrink: 0;
  }}
  .search-esc-hint[hidden] {{
    display: none;
  }}
  .graph-search-row:focus-within {{
    border-color: var(--accent);
    box-shadow: 0 0 0 2px var(--accent-soft-bg-strong);
  }}
  .graph-search-field {{
    display: flex;
    align-items: center;
    gap: 6px;
    flex: 1 1 170px;
    min-width: 140px;
    max-width: min(420px, 100%);
  }}
  .graph-search-input {{
    flex: 1;
    min-width: 0;
    background: transparent;
    border: none;
    color: var(--text);
    font-size: 12px;
    outline: none;
  }}
  .graph-search-input::placeholder {{
    color: var(--muted);
  }}
  .graph-match-count {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    color: var(--muted);
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
    padding: 0 2px;
  }}
  .search-nav-controls {{
    display: inline-flex;
    align-items: center;
    border-radius: 6px;
    border: 1px solid var(--border-interactive);
    background: var(--panel);
    overflow: hidden;
    flex-shrink: 0;
  }}
  .search-nav-btn {{
    min-height: 26px;
    min-width: 26px;
    padding: 3px 7px;
    border: none;
    border-radius: 0;
    background: transparent;
    color: var(--text);
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s, color 0.15s, opacity 0.15s;
  }}
  .search-nav-btn:hover:not(:disabled) {{
    background: var(--accent-soft-bg);
    color: var(--accent-text-strong);
  }}
  .search-nav-btn:disabled {{
    opacity: 0.38;
    cursor: default;
  }}
  .search-nav-btn:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: -2px;
  }}
  .search-nav-btn-sep {{
    border-left: 1px solid var(--border);
  }}
  .search-filter-btn {{
    min-height: 26px;
    padding: 3px 8px;
    flex-shrink: 0;
    white-space: nowrap;
  }}
  .graph-actions {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    flex: 0 1 auto;
    min-width: 0;
    max-width: 100%;
  }}
  .zoom-controls {{
    display: inline-flex;
    align-items: center;
    flex-wrap: wrap;
    max-width: 100%;
    border-radius: 6px;
    border: 1px solid var(--border-interactive);
    background: var(--control-bg);
    overflow: hidden;
  }}
  .zoom-btn {{
    min-height: 28px;
    min-width: 28px;
    padding: 4px 9px;
    border: none;
    border-radius: 0;
    background: transparent;
    color: var(--text);
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s, color 0.15s;
  }}
  .zoom-btn:hover:not(:disabled) {{
    background: var(--accent-soft-bg);
    color: var(--accent-text-strong);
  }}
  .zoom-btn:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: -2px;
  }}
  .zoom-btn-sep {{
    border-left: 1px solid var(--border);
  }}
  .zoom-level {{
    padding: 0 8px;
    min-width: 48px;
    text-align: center;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    color: var(--text);
    border-left: 1px solid var(--border);
    border-right: 1px solid var(--border);
    font-variant-numeric: tabular-nums;
    user-select: none;
  }}
  .export-controls {{
    display: inline-flex;
    align-items: center;
    flex-wrap: wrap;
    max-width: 100%;
    gap: 6px;
  }}
  .export-btn {{
    min-height: 28px;
    padding: 4px 10px;
    font-size: 11.5px;
    font-weight: 600;
  }}
  .export-btn.is-exported {{
    background: var(--export-active-bg);
    border-color: var(--accent);
    color: var(--export-active-text);
    box-shadow: 0 0 0 2px var(--accent-soft-bg-strong);
  }}
  .layout-toggle-group {{
    display: inline-flex;
    align-items: center;
    border-radius: 6px;
    border: 1px solid var(--border-interactive);
    background: var(--control-bg, #0b1120);
    padding: 2px;
    gap: 2px;
    flex-shrink: 0;
  }}
  .layout-toggle-btn {{
    min-height: 24px;
    padding: 3px 9px;
    border: none;
    border-radius: 4px;
    background: transparent;
    color: var(--muted);
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s, color 0.15s;
  }}
  .layout-toggle-btn:hover:not(:disabled) {{
    color: var(--text);
    background: var(--accent-soft-bg, rgba(56, 189, 248, 0.14));
  }}
  .layout-toggle-btn:disabled {{
    opacity: 0.45;
    cursor: not-allowed;
  }}
  .layout-toggle-btn:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: -2px;
  }}
  .layout-toggle-btn[aria-pressed="true"] {{
    background: var(--accent);
    color: var(--accent-on-solid, #082f49);
  }}
  .layout-toggle-btn[aria-pressed="true"]:hover {{
    background: var(--accent-hover, #7dd3fc);
    color: var(--accent-on-solid, #082f49);
  }}
  .edge-labels-btn {{
    min-height: 28px;
    padding: 4px 10px;
    font-size: 11.5px;
    font-weight: 600;
  }}
  .edge-labels-btn[aria-pressed="true"] {{
    background: var(--accent);
    border-color: var(--accent);
    color: var(--accent-on-solid);
  }}
  .edge-labels-btn[aria-pressed="true"]:hover {{
    background: var(--accent-hover);
    border-color: var(--accent-hover);
    color: var(--accent-on-solid);
  }}
  .graph-viewport-shell {{
    flex: 1;
    min-height: 0;
    min-width: 0;
    position: relative;
    overflow: clip;
    display: flex;
    flex-direction: column;
  }}
  .graph-viewport {{
    flex: 1;
    min-height: 0;
    min-width: 0;
    width: 100%;
    height: 100%;
    position: relative;
    overflow: clip;
    cursor: grab;
    touch-action: none;
  }}
  .graph-viewport.is-panning {{
    cursor: grabbing;
    user-select: none;
  }}
  .graph-viewport.has-overlay {{
    cursor: default;
    overflow: clip;
  }}
  .graph-viewport-hint {{
    position: absolute;
    left: 14px;
    bottom: 12px;
    z-index: 4;
    max-width: calc(100% - 238px);
    overflow: hidden;
    text-overflow: ellipsis;
    padding: 4px 10px;
    border-radius: 6px;
    border: 1px solid var(--hint-border);
    background: var(--hint-bg);
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    line-height: 1.3;
    white-space: nowrap;
    pointer-events: none;
    user-select: none;
    box-shadow: var(--shadow-card);
  }}
  .graph-viewport-shell.minimap-collapsed .graph-viewport-hint,
  .graph-viewport.minimap-collapsed .graph-viewport-hint {{
    max-width: calc(100% - 134px);
  }}
  .graph-viewport-shell.has-overlay .graph-viewport-hint,
  .graph-viewport-shell.has-overlay .graph-minimap,
  .graph-viewport.has-overlay .graph-viewport-hint,
  .graph-viewport.has-overlay .graph-minimap {{
    display: none;
  }}
  .graph-minimap {{
    position: absolute;
    right: 14px;
    bottom: 12px;
    z-index: 5;
    width: 198px;
    border-radius: 8px;
    border: 1px solid var(--border-interactive);
    background: var(--minimap-bg);
    box-shadow: var(--shadow-float);
    overflow: hidden;
    user-select: none;
  }}
  .graph-minimap.is-collapsed {{
    width: auto;
  }}
  .graph-minimap-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    min-height: 28px;
    padding: 2px 6px 2px 10px;
    background: var(--minimap-header-bg);
    border-bottom: 1px solid var(--border);
  }}
  .graph-minimap.is-collapsed .graph-minimap-header {{
    padding: 2px;
    border-bottom: none;
  }}
  .graph-minimap-title {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: var(--text);
  }}
  .graph-minimap.is-collapsed .graph-minimap-title {{
    display: none;
  }}
  .graph-minimap-toggle {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
    min-width: 24px;
    min-height: 24px;
    padding: 2px 5px;
    border-radius: 5px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted);
    font-size: 11px;
    font-weight: 600;
    line-height: 1;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s, color 0.15s;
  }}
  .graph-minimap.is-collapsed .graph-minimap-toggle {{
    padding: 4px 8px;
    color: var(--text);
  }}
  .graph-minimap-toggle:hover {{
    color: var(--text);
    background: rgba(148, 163, 184, 0.14);
    border-color: var(--border-interactive);
  }}
  .graph-minimap-toggle:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: -2px;
  }}
  .graph-minimap-chip-label {{
    display: none;
  }}
  .graph-minimap.is-collapsed .graph-minimap-chip-label {{
    display: inline;
  }}
  .graph-minimap-chevron {{
    width: 14px;
    height: 14px;
    flex-shrink: 0;
    transition: transform 0.15s ease;
  }}
  .graph-minimap.is-collapsed .graph-minimap-chevron {{
    transform: rotate(180deg);
  }}
  .graph-minimap-body {{
    padding: 6px;
    background: var(--minimap-body-bg);
  }}
  .graph-minimap-body[hidden] {{
    display: none;
  }}
  .graph-minimap-svg {{
    display: block;
    width: 100%;
    height: 112px;
    cursor: crosshair;
    touch-action: none;
  }}
  .graph-minimap-svg.is-dragging {{
    cursor: grabbing;
  }}
  .minimap-node {{
    opacity: 0.88;
  }}
  .minimap-node.is-dimmed {{
    opacity: 0.22;
  }}
  .minimap-node.is-search-match {{
    fill: var(--minimap-match-fill);
    opacity: 1;
  }}
  .minimap-node.is-search-active {{
    fill: var(--minimap-active-fill);
    stroke: var(--minimap-active-stroke);
    stroke-width: 1.2;
    opacity: 1;
  }}
  .minimap-node.is-selected {{
    fill: var(--accent);
    stroke: var(--minimap-selected-stroke);
    stroke-width: 1.3;
    opacity: 1;
  }}
  .minimap-viewport-rect {{
    fill: var(--accent-soft-bg);
    stroke: var(--accent);
    stroke-width: 1.5;
    pointer-events: none;
  }}
  .graph-viewport-shell.has-search-banner .graph-stage,
  .graph-viewport.has-search-banner .graph-stage {{
    padding-top: 64px;
  }}
  .search-zero-match-banner {{
    position: absolute;
    top: 10px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 4;
    width: min(680px, calc(100% - 24px));
    padding: 6px 12px;
    border-radius: 8px;
    border: 1px solid transparent;
    background:
      linear-gradient(var(--banner-bg), var(--banner-bg)) padding-box,
      linear-gradient(90deg, var(--accent), var(--producer-outline)) border-box;
    box-shadow: var(--shadow-float);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .search-zero-match-banner[hidden] {{
    display: none;
  }}
  .search-banner-msg {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
    font-size: 12px;
    color: var(--text);
    overflow-wrap: anywhere;
  }}
  .search-banner-dot {{
    width: 8px;
    height: 8px;
    border-radius: 999px;
    background: var(--banner-dot-bg);
    flex-shrink: 0;
  }}
  .search-banner-query {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    color: var(--accent-text);
  }}
  .search-banner-actions {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    flex-shrink: 0;
  }}
  .search-banner-kbd {{
    padding: 2px 6px;
    border-radius: 4px;
    border: 1px solid var(--border-interactive);
    background: var(--panel);
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 10px;
    line-height: 1.2;
  }}
  .search-banner-clear-btn {{
    min-height: 26px;
    padding: 4px 10px;
    border-radius: 6px;
    border: 1px solid var(--accent);
    background: var(--accent);
    color: var(--accent-on-solid);
    font-size: 11px;
    font-weight: 700;
    white-space: nowrap;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
  }}
  .search-banner-clear-btn:hover {{
    background: var(--accent-hover);
    border-color: var(--accent-hover);
  }}
  .export-toast {{
    position: absolute;
    right: 14px;
    bottom: 176px;
    z-index: 6;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    max-width: calc(100% - 28px);
    padding: 7px 10px 7px 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--toast-bg);
    color: var(--toast-text);
    font-size: 12px;
    font-weight: 500;
    line-height: 1.3;
    box-shadow: var(--shadow-float);
  }}
  .graph-viewport-shell.minimap-collapsed .export-toast,
  .graph-viewport.minimap-collapsed .export-toast {{
    bottom: 52px;
  }}
  .graph-viewport-shell.has-overlay .export-toast,
  .graph-viewport.has-overlay .export-toast {{
    bottom: 16px;
  }}
  .export-toast[hidden] {{
    display: none;
  }}
  .export-toast-icon {{
    width: 16px;
    height: 16px;
    color: var(--toast-icon);
    flex-shrink: 0;
  }}
  .export-toast-msg {{
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }}
  .export-toast-close {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    margin-left: 2px;
    padding: 0;
    border: none;
    border-radius: 4px;
    background: transparent;
    color: var(--muted);
    cursor: pointer;
    flex-shrink: 0;
  }}
  .export-toast-close:hover {{
    color: var(--text);
    background: var(--hover-subtle);
  }}
  .graph-stage {{
    position: relative;
    transform-origin: 0 0;
    will-change: transform;
    padding: 20px 24px 36px;
    width: 100%;
    min-width: 0;
  }}
  .graph-stage[hidden] {{
    display: none;
  }}
  .graph-overlay {{
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 24px;
    z-index: 5;
  }}
  .graph-overlay[hidden] {{
    display: none;
  }}
  .graph-overlay .empty-state {{
    margin: 0;
    max-width: 100%;
  }}
  #canvasContent {{
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 18px;
    width: 100%;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 6px 8px;
    padding: 8px 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--legend-bg);
    font-size: 11px;
    color: var(--muted);
    max-width: 100%;
    flex-shrink: 0;
  }}
  .legend-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid var(--border-interactive);
    background: var(--legend-chip-bg);
    color: var(--text);
    font-size: 11px;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s, color 0.15s;
  }}
  .legend-chip:hover {{
    border-color: var(--accent);
  }}
  .legend-chip[aria-pressed="true"] {{
    border-color: var(--accent);
    background: var(--accent-soft-bg-strong);
    color: var(--text);
  }}
  .legend-chip.dimmed {{
    background: transparent;
    border-style: dashed;
    color: var(--muted);
  }}
  .legend-chip.dimmed:hover {{
    color: var(--text);
  }}
  .legend-chip-count {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 10px;
    color: var(--muted);
  }}
  .legend-swatch {{
    width: 10px;
    height: 10px;
    border-radius: 3px;
    border: 1.5px solid var(--border);
    display: inline-block;
  }}
  .fn-section {{
    width: min(1080px, 100%);
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--fn-bg);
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
    background: var(--fn-header-bg);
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
    position: relative;
    display: flex;
    flex-direction: column;
    align-items: stretch;
    gap: 24px;
    padding: 18px 20px 22px;
  }}
  .edge-overlay {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 0;
    overflow: visible;
  }}
  .edge-label-overlay {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 2;
    overflow: visible;
  }}
  .edge-path {{
    fill: none;
    stroke: var(--border-interactive);
    stroke-width: 1.75;
    stroke-linecap: round;
    pointer-events: none;
    transition: stroke 0.15s, opacity 0.15s, stroke-width 0.15s;
  }}
  .edge-path.is-hovered,
  .edge-path.is-active {{
    stroke: var(--accent);
    stroke-width: 2.35;
    opacity: 1;
    filter: drop-shadow(0 0 5px var(--accent-border));
  }}
  .edge-path.is-search-match {{
    stroke: var(--accent);
    stroke-width: 2.1;
    opacity: 0.95;
  }}
  .edge-path.is-dimmed {{
    stroke: var(--border);
    opacity: 0.25;
  }}
  .edge-hit {{
    fill: none;
    stroke: transparent;
    stroke-width: 14;
    stroke-linecap: round;
    pointer-events: stroke;
    cursor: pointer;
  }}
  .edge-label {{
    pointer-events: all;
    cursor: pointer;
    transition: opacity 0.15s;
  }}
  .edge-label.is-hidden {{
    display: none;
  }}
  .edge-label-bg {{
    fill: var(--edge-label-bg);
    stroke: var(--border-interactive);
    stroke-width: 1;
    transition: stroke 0.15s, fill 0.15s, filter 0.15s;
  }}
  .edge-label-text {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 10.5px;
    font-weight: 500;
    fill: var(--edge-label-text);
    user-select: none;
  }}
  .edge-label.is-dimmed .edge-label-bg {{
    fill: var(--dimmed-edge-bg);
    stroke: var(--dimmed-border);
    stroke-dasharray: 3 2;
  }}
  .edge-label.is-dimmed .edge-label-text {{
    fill: var(--dimmed-text-muted);
  }}
  .edge-label:hover .edge-label-bg,
  .edge-label.is-hovered .edge-label-bg,
  .edge-label.is-active .edge-label-bg {{
    fill: var(--edge-label-active-bg);
    stroke: var(--accent);
    stroke-width: 1.5;
    stroke-dasharray: none;
    filter: drop-shadow(0 0 6px var(--accent-border));
  }}
  .edge-label:hover .edge-label-text,
  .edge-label.is-hovered .edge-label-text,
  .edge-label.is-active .edge-label-text {{
    fill: var(--accent-text);
    font-weight: 600;
  }}
  .edge-label:focus-visible {{
    outline: none;
  }}
  .edge-label:focus-visible .edge-label-bg {{
    stroke: var(--accent);
    stroke-width: 2;
    stroke-dasharray: none;
    filter: drop-shadow(0 0 6px var(--accent-border));
  }}
  .inputs-strip {{
    position: relative;
    z-index: 1;
    pointer-events: none;
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 10px 12px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--strip-bg);
  }}
  .inputs-strip-header {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--muted);
  }}
  .inputs-chip-list {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 14px 12px;
    padding-top: 6px;
  }}
  .arg-chip {{
    position: relative;
    pointer-events: auto;
    display: inline-flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    max-width: 100%;
    padding: 4px 10px;
    border-radius: 6px;
    border: 1px solid var(--accent-border);
    background: var(--arg-chip-bg);
    color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
    line-height: 1.3;
    cursor: pointer;
    overflow-wrap: anywhere;
    transition: border-color 0.15s, background 0.15s, box-shadow 0.15s;
  }}
  .arg-chip:hover {{
    border-color: var(--accent);
    background: var(--arg-chip-hover-bg);
  }}
  .arg-chip.selected {{
    border-color: var(--accent);
    box-shadow: 0 0 0 2px var(--accent), 0 4px 12px var(--accent-soft-bg-strong);
  }}
  .arg-chip.is-producer {{
    outline: 2px dashed var(--producer-outline);
    outline-offset: 2px;
  }}
  .arg-chip.is-consumer {{
    outline: 2px dashed var(--consumer-outline);
    outline-offset: 2px;
  }}
  .arg-chip.is-producer:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 4px;
    box-shadow: 0 0 0 2px var(--producer-outline), 0 4px 12px rgba(0,0,0,0.25);
  }}
  .arg-chip.is-consumer:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 4px;
    box-shadow: 0 0 0 2px var(--consumer-outline), 0 4px 12px rgba(0,0,0,0.25);
  }}
  .arg-chip-ssa {{
    font-weight: 700;
    color: var(--accent-text);
  }}
  .arg-chip:hover .arg-chip-ssa {{
    color: var(--accent-text-strong);
  }}
  .arg-chip-ty {{
    font-size: 11px;
    color: var(--text-secondary);
  }}
  .rank-rows {{
    position: relative;
    z-index: 1;
    display: flex;
    flex-direction: column;
    gap: 28px;
    width: 100%;
    pointer-events: none;
  }}
  .rank-row {{
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    align-items: stretch;
    gap: 14px;
    width: 100%;
    pointer-events: none;
  }}
  #canvasContent[data-layout="lr"] {{
    width: max-content;
    min-width: 100%;
  }}
  #canvasContent[data-layout="lr"] .fn-section {{
    width: max-content;
    min-width: min(820px, 100%);
  }}
  #canvasContent[data-layout="lr"] .fn-body {{
    flex-direction: row;
    align-items: center;
    gap: 124px;
    padding: 38px 24px 42px;
  }}
  #canvasContent[data-layout="lr"] .inputs-strip {{
    flex-shrink: 0;
    align-self: center;
    min-width: 170px;
    max-width: 240px;
  }}
  #canvasContent[data-layout="lr"] .inputs-chip-list {{
    flex-direction: column;
    flex-wrap: nowrap;
    align-items: stretch;
    gap: 10px;
  }}
  #canvasContent[data-layout="lr"] .rank-rows {{
    flex-direction: row;
    align-items: center;
    gap: 124px;
    width: auto;
  }}
  #canvasContent[data-layout="lr"] .rank-row {{
    flex-direction: column;
    flex-wrap: nowrap;
    justify-content: center;
    align-items: stretch;
    gap: 16px;
    width: auto;
    flex-shrink: 0;
  }}
  #canvasContent[data-layout="lr"] .rank-row .node-card {{
    flex: 0 0 auto;
    min-width: 268px;
    width: max-content;
    max-width: 320px;
  }}
  .empty-state {{
    margin: 24px auto;
    padding: 18px 22px;
    border-radius: 8px;
    border: 1px dashed var(--border);
    background: var(--empty-bg);
    color: var(--muted);
    font-size: 13px;
    text-align: center;
    white-space: normal;
    font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
  }}
  .code-pane {{
    background: var(--code-bg);
    border-left: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
    min-width: 0;
  }}
  .mlir-section {{
    display: flex;
    flex-direction: column;
    flex: 1;
    min-height: 0;
    min-width: 0;
    overflow: hidden;
  }}
  .inspector-section {{
    display: flex;
    flex-direction: column;
    flex-shrink: 0;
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
    flex-wrap: wrap;
    gap: 8px;
    flex-shrink: 0;
  }}
  .pane-header-title {{
    margin: 0;
    font-size: inherit;
    font-weight: inherit;
    color: inherit;
  }}
  .pane-header-actions {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    min-width: 0;
  }}
  .mlir-action-bar {{
    padding: 6px 14px;
    min-height: 36px;
    background: var(--code-bar-bg);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-shrink: 0;
  }}
  .mlir-action-bar.is-idle .mlir-action-target {{
    color: var(--muted);
  }}
  .mlir-action-target {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    color: var(--text-secondary);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    min-width: 0;
  }}
  .mlir-jump-btn {{
    flex-shrink: 0;
    background: var(--jump-btn-bg);
    border-color: var(--accent-border);
    color: var(--accent-text);
    font-weight: 600;
  }}
  .mlir-jump-btn:hover:not(:disabled) {{
    background: var(--jump-btn-hover-bg);
    border-color: var(--accent);
    color: var(--accent-text-strong);
  }}
  .mlir-jump-btn:disabled {{
    opacity: 0.45;
    cursor: default;
    border-color: var(--border);
    color: var(--muted);
    background: var(--jump-btn-disabled-bg);
  }}
  .diff-summary-bar {{
    padding: 6px 14px;
    background: var(--code-bar-bg);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 11px;
    flex-shrink: 0;
  }}
  .diff-summary-bar[hidden] {{ display: none; }}
  .diff-counts {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    color: var(--muted);
  }}
  .diff-count-del {{ color: var(--diff-del-text); font-weight: 600; }}
  .diff-count-add {{ color: var(--diff-add-text); font-weight: 600; }}
  .diff-nav {{
    display: flex;
    align-items: center;
    gap: 6px;
  }}
  .diff-nav-pos {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    color: var(--muted);
    font-size: 11px;
  }}
  pre {{
    flex: 1;
    min-height: 0;
    max-width: 100%;
    padding: 10px 0;
    overflow: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
    line-height: 1.55;
  }}
  .mlir-code-track {{
    display: block;
    min-width: 100%;
    width: max-content;
  }}
  pre.wrap-lines {{
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    word-break: break-word;
    overflow-x: hidden;
  }}
  pre.wrap-lines .mlir-code-track {{
    width: 100%;
    min-width: 0;
  }}
  pre.wrap-lines .code-line,
  pre.wrap-lines .diff-add,
  pre.wrap-lines .diff-del,
  pre.wrap-lines .diff-ctx,
  pre.wrap-lines .diff-meta,
  pre.wrap-lines .diff-hunk {{
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    word-break: break-word;
  }}
  pre.wrap-lines .mlir-line-text {{
    flex: 1 1 0;
    min-width: 0;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    word-break: break-word;
  }}
  pre.wrap-lines .mlir-line-gutter {{
    align-items: flex-start;
    padding-top: 3px;
  }}
  .code-line,
  .diff-add,
  .diff-del,
  .diff-meta,
  .diff-hunk,
  .diff-ctx {{
    display: flex;
    align-items: stretch;
    width: 100%;
    min-height: 24px;
  }}
  .mlir-line-gutter {{
    position: sticky;
    left: 0;
    z-index: 1;
    flex: 0 0 24px;
    width: 24px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: var(--code-bg);
    border-left: 2px solid transparent;
    color: var(--accent);
    user-select: none;
    pointer-events: none;
  }}
  .mlir-line-gutter-icon {{
    width: 12px;
    height: 12px;
    opacity: 0;
    transition: opacity 0.12s;
  }}
  .mlir-line-text {{
    flex: 1 0 auto;
    white-space: pre;
    padding: 3px 14px 3px 4px;
  }}
  .diff-add {{
    color: var(--diff-add-text);
    background: var(--diff-add-bg);
  }}
  .diff-add .mlir-line-gutter {{
    border-left-color: var(--diff-add-border);
    background: linear-gradient(var(--diff-add-bg), var(--diff-add-bg)), var(--code-bg);
  }}
  .diff-del {{
    color: var(--diff-del-text);
    background: var(--diff-del-bg);
  }}
  .diff-del .mlir-line-gutter {{
    border-left-color: var(--diff-del-border);
    background: linear-gradient(var(--diff-del-bg), var(--diff-del-bg)), var(--code-bg);
  }}
  .diff-meta {{ color: var(--accent); }}
  .diff-hunk {{
    color: var(--accent);
    margin-top: 6px;
    background: var(--accent-soft-bg);
    font-weight: 600;
  }}
  .diff-hunk .mlir-line-gutter {{
    border-left-color: var(--accent);
    background: linear-gradient(var(--accent-soft-bg), var(--accent-soft-bg)), var(--code-bg);
  }}
  .diff-hunk .mlir-line-text {{
    padding: 3px 14px 3px 4px;
  }}
  .diff-ctx {{
    color: var(--text);
  }}
  .diff-fold-btn {{
    display: block;
    width: 100%;
    text-align: left;
    margin: 4px 0;
    padding: 3px 14px 3px 28px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    color: var(--muted);
    background: var(--surface-subtle);
    border: 1px dashed var(--border-interactive);
    border-left: none;
    border-right: none;
  }}
  .diff-fold-btn:hover {{
    color: var(--text);
    border-color: var(--accent);
  }}
  .diff-active-change {{
    box-shadow: inset 0 0 0 1px rgba(245, 158, 11, 0.55);
  }}
  .diff-active-change .mlir-line-gutter {{
    box-shadow: inset 0 1px 0 rgba(245, 158, 11, 0.55),
      inset 0 -1px 0 rgba(245, 158, 11, 0.55);
  }}
  .mlir-line-match {{
    background: var(--accent-soft-bg-strong);
    box-shadow: inset 0 0 0 1px var(--accent-border);
  }}
  .mlir-line-match .mlir-line-gutter {{
    border-left-color: var(--accent);
    background:
      linear-gradient(var(--accent-soft-bg-strong), var(--accent-soft-bg-strong)),
      var(--code-bg);
    box-shadow: inset 0 1px 0 var(--accent-border),
      inset 0 -1px 0 var(--accent-border);
  }}
  .mlir-linkable {{
    cursor: pointer;
    min-height: 24px;
    min-width: 24px;
    transition: background 0.12s;
  }}
  .mlir-linkable:hover {{
    background: var(--accent-soft-bg);
  }}
  .mlir-linkable:hover .mlir-line-gutter {{
    background: linear-gradient(var(--accent-soft-bg), var(--accent-soft-bg)), var(--code-bg);
  }}
  .mlir-linkable.mlir-line-match:hover {{
    background: var(--accent-soft-bg-strong);
  }}
  .mlir-linkable.mlir-line-match:hover .mlir-line-gutter {{
    background:
      linear-gradient(var(--accent-soft-bg-strong), var(--accent-soft-bg-strong)),
      var(--code-bg);
  }}
  .mlir-linkable:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: -2px;
  }}
  .mlir-linkable:hover .mlir-line-gutter-icon,
  .mlir-linkable:focus-visible .mlir-line-gutter-icon,
  .mlir-linkable.mlir-line-match .mlir-line-gutter-icon {{
    opacity: 1;
  }}
  .arena-toggle-btn {{
    min-width: 24px;
    min-height: 24px;
    padding: 2px 6px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    line-height: 1;
  }}
  .arena-toggle-icon {{
    display: inline-block;
    transition: transform 0.15s ease;
  }}
  .arena-toggle-btn[aria-expanded="false"] .arena-toggle-icon {{
    transform: rotate(-90deg);
  }}
  .arena-panel {{
    padding: 10px 12px;
    font-size: 12px;
    flex-shrink: 0;
    border-bottom: 1px solid var(--border);
  }}
  .arena-panel[hidden] {{
    display: none;
  }}
  .arena-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px;
    font-variant-numeric: tabular-nums;
  }}
  .arena-metric {{
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 7px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-width: 0;
  }}
  .arena-metric.span-2 {{
    grid-column: 1 / -1;
    flex-direction: row;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .arena-metric-label {{
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.2px;
    color: var(--muted);
  }}
  .arena-metric-values {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 6px;
    margin-top: 3px;
    flex-wrap: wrap;
  }}
  .arena-metric.span-2 .arena-metric-values {{
    margin-top: 0;
  }}
  .arena-metric-val {{
    font-size: 12px;
    font-weight: 600;
    color: var(--text);
    white-space: nowrap;
  }}
  .arena-delta {{
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 600;
    line-height: 1.3;
    white-space: nowrap;
  }}
  .arena-delta.down {{
    background: var(--delta-down-bg);
    color: var(--delta-down-text);
    border: 1px solid var(--delta-down-border);
  }}
  .arena-delta.up {{
    background: var(--delta-up-bg);
    color: var(--delta-up-text);
    border: 1px solid var(--delta-up-border);
  }}
  .arena-reuse-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 4px 4px;
    margin-top: 8px;
    padding: 0 2px;
    font-size: 10.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .arena-reuse-item {{
    white-space: nowrap;
  }}
  .arena-reuse-val {{
    color: var(--text-secondary);
    font-weight: 600;
  }}
  .arena-reuse-sep {{
    color: var(--border);
  }}
  .inspector {{
    padding: 10px 14px;
    font-size: 12px;
    background: var(--panel);
    height: var(--inspector-height, clamp(180px, 28vh, 260px));
    min-height: 135px;
    overflow-y: auto;
    flex-shrink: 0;
    word-break: break-word;
  }}
  .inspector code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11.5px;
  }}
  .inspector-clear-btn {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .inspector-clear-btn[hidden] {{ display: none; }}
  .kbd-hint {{
    padding: 0 4px;
    border-radius: 3px;
    background: var(--badge-bg);
    border: 1px solid var(--border);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 9.5px;
    color: var(--muted);
    line-height: 1.4;
  }}
  .inspector-row {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 6px;
  }}
  .inspector-cat-badge {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 4px;
    background: var(--badge-bg);
    border: 1px solid var(--border);
    font-size: 10.5px;
    color: var(--muted);
  }}
  .inspector-fn {{ color: var(--muted); }}
  .inspector-rel-row {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 6px;
  }}
  .inspector-rel-label {{
    font-weight: 600;
    color: var(--text);
    white-space: nowrap;
  }}
  .inspector-rel-empty {{
    color: var(--muted);
    font-size: 11.5px;
  }}
  .jump-pill {{
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    line-height: 1.35;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
  }}
  .jump-pill.producer {{
    background: var(--producer-bg);
    color: var(--producer-text);
    border: 1px solid var(--producer-border);
  }}
  .jump-pill.producer:hover {{
    background: var(--producer-hover-bg);
    border-color: #d97706;
  }}
  .jump-pill.consumer {{
    background: var(--consumer-bg);
    color: var(--consumer-text);
    border: 1px solid var(--consumer-border);
  }}
  .jump-pill.consumer:hover {{
    background: var(--consumer-hover-bg);
    border-color: #059669;
  }}
  .inspector-rel-item {{
    display: inline-flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 4px;
    max-width: 100%;
  }}
  .inspector-edge-btn {{
    display: inline-flex;
    align-items: center;
    padding: 2px 7px;
    border-radius: 6px;
    background: var(--accent-soft-bg);
    color: var(--accent-text-strong);
    border: 1px solid var(--accent-border);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 10.5px;
    line-height: 1.35;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s, color 0.15s;
  }}
  .inspector-edge-btn:hover {{
    background: var(--accent-soft-bg-strong);
    border-color: var(--accent);
    color: var(--text);
  }}
  .inspector-edge-btn:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 2px;
    border-color: var(--accent);
  }}
  .inspector-attrs {{
    margin-top: 2px;
    font-size: 11.5px;
  }}
  .inspector-copy-btn:not(.copied) {{
    border-color: var(--accent-border, rgba(56, 189, 248, 0.5));
    color: var(--accent);
  }}
  .inspector-copy-btn:not(.copied):hover:not(:disabled) {{
    background: var(--accent-soft-bg, rgba(56, 189, 248, 0.14));
    border-color: var(--accent);
    color: var(--accent-text-strong, var(--text));
  }}
  .inspector-section-title {{
    margin: 10px 0 6px;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--muted);
  }}
  .inspector-initializers {{
    margin-bottom: 8px;
  }}
  .inspector-init-card {{
    background: var(--surface-subtle, var(--bg));
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
    margin-bottom: 6px;
  }}
  .inspector-init-head {{
    padding-bottom: 6px;
    margin-bottom: 6px;
    border-bottom: 1px solid var(--node-head-border, rgba(148, 163, 184, 0.18));
  }}
  .inspector-init-key {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--text);
    word-break: break-all;
  }}
  .inspector-init-shape {{
    margin-top: 2px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 10.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}
  .inspector-init-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px 10px;
    font-size: 11px;
  }}
  .inspector-init-kv {{
    display: flex;
    flex-direction: column;
    min-width: 0;
  }}
  .inspector-init-k {{
    font-size: 10px;
    color: var(--muted);
  }}
  .inspector-init-v {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    font-weight: 500;
    color: var(--text);
    font-variant-numeric: tabular-nums;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }}
  .inspector-init-v.accent {{
    color: var(--accent);
  }}
  .inspector-init-preview {{
    margin-top: 8px;
    padding-top: 6px;
    border-top: 1px solid var(--node-head-border, rgba(148, 163, 184, 0.18));
  }}
  .inspector-init-preview > summary {{
    cursor: pointer;
    font-size: 10.5px;
    color: var(--muted);
    user-select: none;
  }}
  .inspector-init-preview > summary:hover {{
    color: var(--text);
  }}
  .inspector-init-values {{
    margin-top: 5px;
    padding: 5px 7px;
    border-radius: 4px;
    background: var(--bg);
    border: 1px solid var(--border);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    color: var(--text);
    font-variant-numeric: tabular-nums;
    word-break: break-word;
    line-height: 1.45;
  }}
  .inspector-edge-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
  }}
  .inspector-edge-badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    background: var(--accent-soft-bg);
    border: 1px solid var(--accent-border);
    color: var(--accent-text);
    font-size: 10.5px;
    font-weight: 600;
  }}
  .inspector-edge-ssa {{
    color: var(--accent-text);
    font-weight: 700;
  }}
  .inspector-type-box {{
    padding: 7px 9px;
    margin-bottom: 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--surface-subtle);
  }}
  .inspector-type-label {{
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 3px;
  }}
  .inspector-type-val {{
    display: block;
    color: var(--text);
    word-break: break-all;
  }}
  .inspector-edge-endpoint {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 5px 8px;
    margin-bottom: 6px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--surface-subtle);
  }}
  .inspector-notice {{
    padding: 8px 10px;
    border-radius: 6px;
    border: 1px solid var(--notice-border);
    background: var(--notice-bg);
    color: var(--notice-text);
    font-size: 12px;
  }}
  .inspector-notice.hidden-selection-notice {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }}
  .inspector-notice-text {{
    flex: 1 1 160px;
    min-width: 0;
    line-height: 1.4;
  }}
  .inspector-notice-btn {{
    flex-shrink: 0;
    border-color: var(--notice-border);
    background: var(--notice-btn-bg);
    color: var(--notice-btn-text);
  }}
  .inspector-notice-btn:hover {{
    background: var(--notice-btn-hover-bg);
    border-color: #d97706;
  }}
  .node-card {{
    position: relative;
    pointer-events: auto;
    display: flex;
    flex-direction: column;
    flex: 1 1 190px;
    max-width: 340px;
    min-width: 0;
    width: 100%;
    color: inherit;
    font: inherit;
    border-radius: 8px;
    padding: 0;
    margin: 0;
    border: 1.5px solid var(--border);
    background: var(--node-card-bg);
    cursor: pointer;
    text-align: center;
    overflow: hidden;
    box-shadow: var(--shadow-card);
    transition: border-color 0.15s, box-shadow 0.15s;
  }}
  .node-card:hover {{ border-color: var(--accent); }}
  .node-card.search-match,
  .arg-chip.search-match {{
    border-color: var(--accent);
    box-shadow: 0 0 0 1px var(--accent-border), 0 4px 12px var(--accent-soft-bg);
  }}
  .node-card.selected {{
    border-color: var(--accent);
    box-shadow: 0 0 0 2px var(--accent), 0 6px 16px var(--accent-soft-bg-strong);
  }}
  .node-card.search-dimmed,
  .arg-chip.search-dimmed {{
    transition: border-color 0.15s, background 0.15s, box-shadow 0.15s, color 0.15s;
  }}
  .node-card.search-dimmed:not(
    :hover, :focus-visible, .selected, .is-producer, .is-consumer
  ) {{
    background: var(--dimmed-surface);
    border-color: var(--dimmed-border);
    border-style: dashed;
    box-shadow: none;
  }}
  .node-card.search-dimmed:not(
    :hover, :focus-visible, .selected, .is-producer, .is-consumer
  ) .node-head {{
    background: var(--dimmed-surface-head);
    border-bottom-color: rgba(100, 116, 139, 0.35);
  }}
  .node-card.search-dimmed:not(
    :hover, :focus-visible, .selected, .is-producer, .is-consumer
  ) .node-cat {{
    background: var(--dimmed-surface-head);
    border-color: var(--dimmed-border);
    color: var(--dimmed-text);
  }}
  .node-card.search-dimmed:not(
    :hover, :focus-visible, .selected, .is-producer, .is-consumer
  ) .node-ssa,
  .node-card.search-dimmed:not(
    :hover, :focus-visible, .selected, .is-producer, .is-consumer
  ) .node-op {{
    color: var(--dimmed-text);
  }}
  .node-card.search-dimmed:not(
    :hover, :focus-visible, .selected, .is-producer, .is-consumer
  ) .node-target {{
    background: var(--dimmed-surface-head);
    border-color: var(--dimmed-border);
    color: var(--dimmed-text);
  }}
  .node-card.search-dimmed:not(
    :hover, :focus-visible, .selected, .is-producer, .is-consumer
  ) .node-ty {{
    color: var(--dimmed-text-muted);
  }}
  .node-card.search-dimmed:not(
    :hover, :focus-visible, .selected, .is-producer, .is-consumer
  ) .node-input-pill {{
    background: var(--dimmed-surface-head);
    border-color: var(--dimmed-border);
    color: var(--dimmed-text-muted);
  }}
  .arg-chip.search-dimmed:not(
    :hover, :focus-visible, .selected, .is-producer, .is-consumer
  ) {{
    background: var(--dimmed-chip-bg);
    border-color: var(--dimmed-border);
    border-style: dashed;
    box-shadow: none;
  }}
  .arg-chip.search-dimmed:not(
    :hover, :focus-visible, .selected, .is-producer, .is-consumer
  ) .arg-chip-ssa {{
    color: var(--dimmed-text);
  }}
  .arg-chip.search-dimmed:not(
    :hover, :focus-visible, .selected, .is-producer, .is-consumer
  ) .arg-chip-ty {{
    color: var(--dimmed-text-muted);
  }}
  .node-card.search-active-match,
  .arg-chip.search-active-match {{
    border-color: var(--accent);
    box-shadow: 0 0 0 3px var(--accent-soft-bg-strong), 0 0 16px var(--accent-border);
    z-index: 2;
  }}
  .node-card.is-producer {{
    outline: 2px dashed var(--producer-outline);
    outline-offset: 3px;
  }}
  .node-card.is-consumer {{
    outline: 2px dashed var(--consumer-outline);
    outline-offset: 3px;
  }}
  .node-card.is-producer:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 4px;
    box-shadow: 0 0 0 2px var(--producer-outline), 0 4px 12px rgba(0,0,0,0.25);
  }}
  .node-card.is-consumer:focus-visible {{
    outline: 2px solid var(--accent);
    outline-offset: 4px;
    box-shadow: 0 0 0 2px var(--consumer-outline), 0 4px 12px rgba(0,0,0,0.25);
  }}
  .rel-tag {{
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    flex-shrink: 0;
  }}
  .rel-tag.producer {{
    background: var(--producer-bg);
    color: var(--producer-text);
    border: 1px solid var(--producer-border);
  }}
  .rel-tag.consumer {{
    background: var(--consumer-bg);
    color: var(--consumer-text);
    border: 1px solid var(--consumer-border);
  }}
  .arg-chip > .rel-tag {{
    position: absolute;
    top: -9px;
    right: -4px;
    z-index: 2;
    pointer-events: none;
    line-height: 1.1;
    white-space: nowrap;
    box-shadow: var(--shadow-card);
  }}
  .cat-arg {{ border-color: var(--cat-arg-border); background: var(--cat-arg-bg); }}
  .cat-constant {{ border-color: var(--cat-constant-border); background: var(--cat-constant-bg); }}
  .cat-shape {{ border-color: var(--cat-shape-border); background: var(--cat-shape-bg); }}
  .cat-quant {{ border-color: var(--cat-quant-border); background: var(--cat-quant-bg); }}
  .cat-composite {{
    border-color: var(--cat-composite-border);
    background: var(--cat-composite-bg);
  }}
  .cat-return {{ border-color: var(--cat-return-border); background: var(--cat-return-bg); }}
  .cat-compute {{ border-color: var(--cat-compute-border); background: var(--cat-compute-bg); }}
  .node-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    padding: 6px 12px;
    background: var(--node-head-bg);
    border-bottom: 1px solid var(--node-head-border);
  }}
  .node-cat {{
    display: inline-block;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--text);
    background: var(--node-cat-bg);
    border: 1px solid var(--node-cat-border);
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
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    flex: 1;
    gap: 6px;
    padding: 8px 12px 10px;
  }}
  .node-main {{
    display: block;
  }}
  .node-op-row {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .node-op {{
    display: inline-block;
    font-family: monospace;
    font-weight: 700;
    font-size: 12.5px;
    overflow-wrap: anywhere;
  }}
  .node-target {{
    display: inline-block;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 10.5px;
    font-weight: 600;
    color: var(--node-target-text);
    background: var(--node-target-bg);
    border: 1px solid var(--node-target-border);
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
  .node-inputs {{
    display: flex;
    justify-content: center;
    padding-top: 6px;
    border-top: 1px solid var(--node-head-border);
  }}
  .node-input-pill {{
    display: inline-block;
    max-width: 100%;
    padding: 2px 8px;
    border-radius: 5px;
    border: 1px solid var(--node-input-border);
    background: var(--node-input-bg);
    color: var(--node-input-text);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    line-height: 1.35;
    overflow-wrap: anywhere;
  }}
  @media (max-width: 640px) {{
    .graph-toolbar {{
      padding: 8px 10px;
    }}
    .graph-stage {{
      width: 100%;
      min-width: 0;
      padding: 12px 10px 24px;
    }}
    .fn-body {{
      padding: 12px 10px 16px;
    }}
    .rank-row .node-card {{
      flex: 1 1 100%;
      max-width: 100%;
    }}
    #canvasContent[data-layout="lr"],
    #canvasContent[data-layout="lr"] .fn-section {{
      width: 100%;
      min-width: 0;
    }}
    #canvasContent[data-layout="lr"] .fn-body {{
      flex-direction: column;
      align-items: stretch;
      gap: 20px;
      padding: 12px 10px 16px;
    }}
    #canvasContent[data-layout="lr"] .inputs-strip {{
      align-self: stretch;
      min-width: 0;
      max-width: 100%;
    }}
    #canvasContent[data-layout="lr"] .inputs-chip-list {{
      flex-direction: row;
      flex-wrap: wrap;
      align-items: center;
    }}
    #canvasContent[data-layout="lr"] .rank-rows {{
      flex-direction: column;
      align-items: stretch;
      gap: 24px;
      width: 100%;
    }}
    #canvasContent[data-layout="lr"] .rank-row {{
      flex-direction: row;
      flex-wrap: wrap;
      width: 100%;
    }}
    #canvasContent[data-layout="lr"] .rank-row .node-card {{
      flex: 1 1 100%;
      min-width: 0;
      width: 100%;
      max-width: 100%;
    }}
  }}
  @media (max-width: 1024px) {{
    body {{
      height: auto;
      min-height: 100vh;
      min-height: 100dvh;
      overflow-y: auto;
      overflow-x: hidden;
    }}
    header {{
      flex-shrink: 0;
      padding: 10px 14px;
    }}
    .workspace,
    .workspace.single-frame {{
      display: flex;
      flex-direction: column;
      flex: 1 0 auto;
      min-height: 0;
      overflow: visible;
    }}
    .workspace-main {{
      display: flex;
      flex-direction: column;
      flex: 1 0 auto;
      min-height: 0;
      overflow: visible;
    }}
    .sidebar {{
      flex-shrink: 0;
      border-right: none;
      border-bottom: 1px solid var(--border);
      padding: 8px 12px;
      overflow: hidden;
    }}
    .workspace.single-frame .sidebar {{
      display: none;
    }}
    .sidebar.collapsed .sidebar-header {{
      padding-bottom: 0;
      margin-bottom: 0;
      border-bottom: none;
    }}
    .sidebar.collapsed #sidebarList {{
      display: none;
    }}
    #sidebarList {{
      max-height: 180px;
      overflow-y: auto;
    }}
    .sidebar-toggle-btn {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }}
    .compact-tabs {{
      display: flex;
      align-items: stretch;
      gap: 4px;
      padding: 6px 12px;
      background: var(--header-bg);
      border-bottom: 1px solid var(--border);
      flex-shrink: 0;
    }}
    .compact-tab {{
      flex: 1;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      padding: 7px 10px;
      border-radius: 6px;
      border: 1px solid var(--border-interactive);
      background: var(--panel);
      color: var(--muted);
      font-size: 12px;
      font-weight: 600;
      min-width: 0;
    }}
    .compact-tab:hover {{
      color: var(--text);
      border-color: var(--accent);
    }}
    .compact-tab:focus-visible {{
      outline: 2px solid var(--accent);
      outline-offset: -2px;
    }}
    .compact-tab[aria-selected="true"] {{
      border-color: var(--accent);
      background: var(--accent-soft-bg);
      color: var(--text);
    }}
    .compact-tab.has-selection {{
      color: var(--text);
    }}
    .tab-badge {{
      display: inline-block;
      max-width: 110px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      padding: 1px 6px;
      border-radius: 999px;
      border: 1px solid var(--accent-border);
      background: var(--accent-soft-bg-strong);
      color: var(--accent-text-strong);
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 10px;
      font-weight: 600;
    }}
    .tab-badge[hidden] {{
      display: none;
    }}
    .canvas-pane {{
      flex: 1;
      min-height: 220px;
      overflow: auto;
      padding: 0;
    }}
    .graph-viewport-shell {{
      flex: 0 0 auto;
      height: clamp(320px, 60vh, 620px);
      height: clamp(320px, 60dvh, 620px);
      max-width: 100%;
      margin: 8px 10px 10px;
      border-radius: 10px;
      border: 1px solid var(--border-interactive);
      overflow: clip;
    }}
    .graph-viewport {{
      flex: 1 1 auto;
      height: 100%;
      min-height: 0;
      max-height: 100%;
      max-width: 100%;
      overflow: auto;
      touch-action: pan-x pan-y;
    }}
    .graph-viewport-hint {{
      left: 10px;
      bottom: 10px;
      max-width: calc(100% - 204px);
    }}
    .graph-viewport-shell.minimap-collapsed .graph-viewport-hint,
    .graph-viewport.minimap-collapsed .graph-viewport-hint {{
      max-width: calc(100% - 120px);
    }}
    .export-toast {{
      right: 10px;
      bottom: 160px;
      max-width: calc(100% - 20px);
    }}
    .graph-viewport-shell.minimap-collapsed .export-toast,
    .graph-viewport.minimap-collapsed .export-toast {{
      bottom: 48px;
    }}
    .graph-minimap {{
      right: 10px;
      bottom: 10px;
      width: 174px;
      max-width: calc(100% - 20px);
    }}
    .graph-minimap.is-collapsed {{
      width: auto;
    }}
    .graph-minimap-svg {{
      width: 100%;
      height: 98px;
    }}
    .pane-splitter {{
      display: none;
    }}
    .inspector-splitter {{
      display: none;
    }}
    .inspector-expand-btn {{
      display: none;
    }}
    .pane-resize-controls {{
      display: none;
    }}
    .code-pane {{
      flex: 1;
      min-height: 220px;
      border-left: none;
      overflow: hidden;
    }}
    .workspace[data-active-pane="graph"] .code-pane {{
      display: none;
    }}
    .workspace[data-active-pane="mlir"] .canvas-pane,
    .workspace[data-active-pane="mlir"] .inspector-section {{
      display: none;
    }}
    .workspace[data-active-pane="mlir"] .mlir-section {{
      display: flex;
      flex: 1;
      min-height: 220px;
    }}
    .workspace[data-active-pane="inspector"] .canvas-pane,
    .workspace[data-active-pane="inspector"] .mlir-section {{
      display: none;
    }}
    .workspace[data-active-pane="inspector"] .inspector-section {{
      display: flex;
      flex: 1;
      min-height: 220px;
      overflow-y: auto;
    }}
    pre {{
      min-height: 0;
      max-height: none;
    }}
    .inspector {{
      flex: 1;
      height: auto;
      min-height: 0;
      max-height: none;
    }}
  }}
  @media (max-width: 640px) {{
    .graph-viewport-shell {{
      height: clamp(280px, 44vh, 420px);
      height: clamp(280px, 44dvh, 420px);
    }}
  }}
  @media (max-height: 500px) {{
    body {{
      height: auto;
      min-height: 100vh;
      min-height: 100dvh;
      overflow-y: auto;
      overflow-x: hidden;
    }}
    .workspace,
    .workspace.single-frame {{
      flex: 1 0 auto;
      overflow: visible;
    }}
  }}
</style>
</head>
<body>
<div
  id="vizStatusAnnouncer"
  class="sr-only"
  role="status"
  aria-live="polite"
  aria-atomic="true"
></div>
<div
  id="vizAlertAnnouncer"
  class="sr-only"
  role="alert"
  aria-live="assertive"
  aria-atomic="true"
></div>
<header>
  <h1>CastForge Pass Timeline &amp; IR Debugger</h1>
  <div class="header-actions">
    <div class="controls" id="timelineControls">
      <button id="prevBtn" type="button">&#8592; Prev Pass</button>
      <span id="stepIndicator" role="status" aria-live="polite" aria-atomic="true">Step 0</span>
      <button id="nextBtn" type="button">Next Pass &#8594;</button>
    </div>
    <div class="theme-switcher" id="themeSwitcher" role="group" aria-label="Color theme">
      <button
        id="themeSystemBtn"
        type="button"
        class="theme-btn"
        data-theme-mode="system"
        aria-pressed="true"
        title="Follow system color scheme"
      >System</button>
      <button
        id="themeLightBtn"
        type="button"
        class="theme-btn"
        data-theme-mode="light"
        aria-pressed="false"
        title="Switch to light theme"
      >
        <svg class="theme-btn-icon" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <circle cx="8" cy="8" r="3" stroke="currentColor" stroke-width="1.5" />
          <path
            d="M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1"
            stroke="currentColor"
            stroke-width="1.4"
            stroke-linecap="round"
          />
          <path
            d="M12.6 3.4l-1.1 1.1M4.5 11.5l-1.1 1.1"
            stroke="currentColor"
            stroke-width="1.4"
            stroke-linecap="round"
          />
        </svg>
        <span>Light</span>
      </button>
      <button
        id="themeDarkBtn"
        type="button"
        class="theme-btn"
        data-theme-mode="dark"
        aria-pressed="false"
        title="Switch to dark theme"
      >
        <svg class="theme-btn-icon" viewBox="0 0 16 16" fill="none" aria-hidden="true">
          <path
            d="M12.8 10.2A5.5 5.5 0 0 1 5.8 3.2a5.5 5.5 0 1 0 7 7z"
            stroke="currentColor"
            stroke-width="1.4"
            stroke-linejoin="round"
          />
        </svg>
        <span>Dark</span>
      </button>
    </div>
  </div>
</header>
<div class="workspace" id="workspace" data-active-pane="graph">
  <nav class="sidebar collapsed" id="sidebar" aria-label="Pass timeline">
    <div class="sidebar-header">
      <h2 class="sidebar-title">Pass Timeline</h2>
      <div class="sidebar-header-actions">
        <button id="changedOnlyBtn" type="button" class="mini-btn" aria-pressed="false">
          <span class="filter-dot" aria-hidden="true"></span><span
            id="changedOnlyLabel"
          >Changed only</span>
        </button>
        <button
          id="timelineToggleBtn"
          type="button"
          class="mini-btn sidebar-toggle-btn"
          aria-expanded="false"
          aria-controls="sidebarList"
        >Passes <span aria-hidden="true">&#9662;</span></button>
      </div>
    </div>
    <div id="sidebarList"></div>
  </nav>
  <main class="workspace-main" id="workspaceMain">
    <div class="compact-tabs" id="compactTabs" role="tablist" aria-label="Debugger panes">
      <button
        id="tabGraph"
        type="button"
        class="compact-tab"
        role="tab"
        aria-selected="true"
        aria-controls="canvasPane"
        data-pane="graph"
        tabindex="0"
      >Graph</button>
      <button
        id="tabMlir"
        type="button"
        class="compact-tab"
        role="tab"
        aria-selected="false"
        aria-controls="mlirPanel"
        data-pane="mlir"
        tabindex="-1"
      >MLIR</button>
      <button
        id="tabInspector"
        type="button"
        class="compact-tab"
        role="tab"
        aria-selected="false"
        aria-controls="inspectorPanel"
        data-pane="inspector"
        tabindex="-1"
      >Inspector<span id="inspectorTabBadge" class="tab-badge" hidden></span></button>
    </div>
    <section class="canvas-pane" id="canvasPane" aria-label="Computation graph">
      <h2 class="sr-only">Computation Graph</h2>
      <div class="graph-toolbar" id="graphToolbar">
        <div class="graph-toolbar-row">
          <div class="graph-search-group">
            <div class="graph-search-row">
              <div class="graph-search-field">
                <input
                  id="graphSearchInput"
                  class="graph-search-input"
                  type="search"
                  placeholder="Find ops, SSA, types, attrs, or weights (Ctrl+F)"
                  aria-label="Find or filter graph nodes"
                  aria-keyshortcuts="Control+F Meta+F"
                />
              </div>
              <span
                id="graphMatchCount"
                class="graph-match-count"
                role="status"
                aria-live="polite"
                aria-atomic="true"
              >0 matching nodes</span>
              <div class="search-nav-controls" role="group" aria-label="Search match navigation">
                <button
                  id="searchPrevBtn"
                  type="button"
                  class="search-nav-btn"
                  aria-label="Previous match"
                  title="Previous match (Shift+Enter)"
                  disabled
                >&uarr;</button>
                <button
                  id="searchNextBtn"
                  type="button"
                  class="search-nav-btn search-nav-btn-sep"
                  aria-label="Next match"
                  title="Next match (Enter)"
                  disabled
                >&darr;</button>
              </div>
              <button
                id="searchFilterOnlyBtn"
                type="button"
                class="mini-btn search-filter-btn"
                aria-pressed="false"
                title="Show only matching nodes"
              >Filter only</button>
            </div>
            <span id="searchEscHint" class="search-esc-hint" hidden>Esc to clear</span>
          </div>
          <div class="graph-actions">
            <div class="zoom-controls pan-controls" role="group" aria-label="Graph pan controls">
              <button
                id="panLeftBtn"
                type="button"
                class="zoom-btn"
                aria-label="Pan graph left"
                title="Pan graph left"
              >&larr;</button>
              <button
                id="panUpBtn"
                type="button"
                class="zoom-btn zoom-btn-sep"
                aria-label="Pan graph up"
                title="Pan graph up"
              >&uarr;</button>
              <button
                id="panDownBtn"
                type="button"
                class="zoom-btn zoom-btn-sep"
                aria-label="Pan graph down"
                title="Pan graph down"
              >&darr;</button>
              <button
                id="panRightBtn"
                type="button"
                class="zoom-btn zoom-btn-sep"
                aria-label="Pan graph right"
                title="Pan graph right"
              >&rarr;</button>
            </div>
            <div class="zoom-controls" role="group" aria-label="Graph zoom controls">
              <button
                id="zoomOutBtn"
                type="button"
                class="zoom-btn"
                aria-label="Zoom out"
                aria-keyshortcuts="Control+- Meta+-"
                title="Zoom out (Ctrl/Cmd + - or Ctrl/Cmd + scroll)"
              >&minus;</button>
              <span
                id="zoomLevelLabel"
                class="zoom-level"
                aria-live="polite"
                title="Current zoom level (Ctrl/Cmd + scroll to zoom)"
              >100%</span>
              <button
                id="zoomInBtn"
                type="button"
                class="zoom-btn"
                aria-label="Zoom in"
                aria-keyshortcuts="Control+Plus Control+= Meta+Plus Meta+="
                title="Zoom in (Ctrl/Cmd + + or Ctrl/Cmd + scroll)"
              >+</button>
              <button
                id="zoomFitBtn"
                type="button"
                class="zoom-btn zoom-btn-sep"
                aria-label="Fit graph to view"
                aria-keyshortcuts="Control+Shift+1 Meta+Shift+1"
                title="Fit graph to view (Ctrl/Cmd + Shift + 1)"
              >Fit</button>
              <button
                id="zoomResetBtn"
                type="button"
                class="zoom-btn zoom-btn-sep"
                aria-label="Reset zoom and pan"
                aria-keyshortcuts="Control+0 Meta+0 Backspace"
                title="Reset zoom and pan to 100% (Ctrl/Cmd + 0 or Backspace)"
              >Reset</button>
            </div>
            <div
              class="layout-toggle-group"
              id="layoutToggleGroup"
              role="group"
              aria-label="Graph layout direction"
            >
              <button
                id="layoutVerticalBtn"
                type="button"
                class="layout-toggle-btn"
                data-direction="td"
                aria-pressed="true"
                aria-keyshortcuts="Control+Shift+L Meta+Shift+L"
                title="Vertical top-to-bottom layout (Ctrl/Cmd + Shift + L to toggle)"
              >Vertical</button>
              <button
                id="layoutHorizontalBtn"
                type="button"
                class="layout-toggle-btn"
                data-direction="lr"
                aria-pressed="false"
                aria-keyshortcuts="Control+Shift+L Meta+Shift+L"
                title="Horizontal left-to-right layout (Ctrl/Cmd + Shift + L to toggle)"
              >Horizontal</button>
            </div>
            <button
              id="edgeLabelsToggleBtn"
              type="button"
              class="mini-btn edge-labels-btn"
              aria-pressed="true"
              title="Toggle tensor shape labels on graph edges"
            >Edge Labels</button>
            <div class="export-controls" role="group" aria-label="Graph export">
              <button
                id="exportSvgBtn"
                type="button"
                class="mini-btn export-btn"
                title="Export graph as standalone SVG (Ctrl+Shift+E)"
                aria-keyshortcuts="Control+Shift+E"
              >Export SVG</button>
              <button
                id="exportPngBtn"
                type="button"
                class="mini-btn export-btn"
                title="Export graph as 2x PNG image"
              >Export PNG</button>
            </div>
          </div>
        </div>
        <div id="legendHost"></div>
      </div>
      <div class="graph-viewport-shell" id="graphViewportShell">
        <div
          class="search-zero-match-banner"
          id="searchZeroMatchBanner"
          hidden
        >
          <span class="search-banner-msg">
            <span class="search-banner-dot" aria-hidden="true"></span>
            <span id="searchZeroMatchText"></span>
          </span>
          <span class="search-banner-actions">
            <kbd class="search-banner-kbd" aria-hidden="true">Esc</kbd>
            <button
              id="clearSearchBannerBtn"
              type="button"
              class="search-banner-clear-btn"
            >Clear search</button>
          </span>
        </div>
        <div
          class="graph-viewport"
          id="graphViewport"
          tabindex="0"
          role="region"
          aria-label="IR graph viewport"
        >
          <div class="graph-stage" id="graphStage">
            <div id="canvasContent"></div>
          </div>
          <div class="graph-overlay" id="graphOverlay" hidden></div>
        </div>
        <div
          class="export-toast"
          id="exportToast"
          hidden
        >
          <svg
            class="export-toast-icon"
            viewBox="0 0 20 20"
            fill="none"
            aria-hidden="true"
          >
            <circle cx="10" cy="10" r="8" fill="currentColor" />
            <path
              d="M7 10.3l2 2 4-4.5"
              stroke="var(--toast-check-stroke)"
              stroke-width="1.8"
              stroke-linecap="round"
              stroke-linejoin="round"
            />
          </svg>
          <span class="export-toast-msg" id="exportToastMsg"></span>
          <button
            id="exportToastClose"
            type="button"
            class="export-toast-close"
            aria-label="Dismiss export notification"
          >&times;</button>
        </div>
        <div
          class="graph-viewport-hint"
          id="graphViewportHint"
          aria-hidden="true"
        >Scroll to pan &middot; Ctrl/Cmd + scroll to zoom &middot; Drag any card</div>
        <aside
          class="graph-minimap"
          id="graphMinimap"
          aria-label="Graph overview minimap"
        >
          <div class="graph-minimap-header">
            <span class="graph-minimap-title">Overview</span>
            <button
              id="minimapToggleBtn"
              type="button"
              class="graph-minimap-toggle"
              aria-expanded="true"
              aria-controls="graphMinimapBody"
              aria-label="Collapse overview minimap"
              title="Collapse overview minimap"
            >
              <span class="graph-minimap-chip-label" aria-hidden="true">Minimap</span>
              <svg
                class="graph-minimap-chevron"
                viewBox="0 0 16 16"
                fill="none"
                aria-hidden="true"
              >
                <path
                  d="M4 6l4 4 4-4"
                  stroke="currentColor"
                  stroke-width="1.6"
                  stroke-linecap="round"
                  stroke-linejoin="round"
                />
              </svg>
            </button>
          </div>
          <div class="graph-minimap-body" id="graphMinimapBody">
            <svg
              id="graphMinimapSvg"
              class="graph-minimap-svg"
              viewBox="0 0 184 112"
              role="application"
              tabindex="0"
              aria-roledescription="interactive minimap"
              aria-label="Graph overview: click, drag, arrow keys, Page Up/Down, or Home to pan."
            >
              <g id="minimapNodes"></g>
              <rect
                id="minimapViewportRect"
                class="minimap-viewport-rect"
                x="0"
                y="0"
                width="0"
                height="0"
                rx="2"
              />
            </svg>
          </div>
        </aside>
      </div>
    </section>
    <div
      id="paneSplitter"
      class="pane-splitter"
      role="separator"
      aria-orientation="vertical"
      aria-label="Resize MLIR code pane"
      aria-controls="codePane"
      aria-valuemin="280"
      aria-valuemax="800"
      aria-valuenow="400"
      tabindex="0"
      title="Drag or use Left/Right arrows to resize MLIR pane (double-click to reset)"
    >
      <span class="pane-splitter-grip" aria-hidden="true"></span>
    </div>
    <section class="code-pane" id="codePane" aria-label="IR and operation inspector">
      <div class="mlir-section" id="mlirPanel">
        <div class="pane-header">
          <h2 id="mlirHeaderTitle" class="pane-header-title">MLIR IR Snapshot</h2>
          <div class="pane-header-actions">
            <div class="pane-resize-controls" role="group" aria-label="MLIR pane width">
              <button
                id="narrowPaneBtn"
                type="button"
                class="mini-btn pane-resize-btn"
                aria-label="Narrow MLIR pane"
                title="Narrow MLIR pane"
              >&minus;</button>
              <button
                id="widenPaneBtn"
                type="button"
                class="mini-btn pane-resize-btn"
                aria-label="Widen MLIR pane"
                title="Widen MLIR pane"
              >+</button>
              <button
                id="resetPaneBtn"
                type="button"
                class="mini-btn pane-resize-btn"
                aria-label="Reset MLIR pane width"
                title="Reset MLIR pane width"
              >&#8634;</button>
            </div>
            <button
              id="wrapToggleBtn"
              type="button"
              class="mini-btn"
              aria-pressed="false"
              title="Toggle soft line wrapping in MLIR pane"
            >Wrap</button>
            <button
              id="copyMlirBtn"
              type="button"
              class="mini-btn"
              title="Copy active MLIR text to clipboard"
            >Copy</button>
            <button id="diffToggleBtn" type="button" class="mini-btn" aria-pressed="false">
              Show Diff
            </button>
          </div>
        </div>
        <div id="mlirActionBar" class="mlir-action-bar is-idle">
          <span id="mlirActionTarget" class="mlir-action-target"
          >Hover or select a linked MLIR line to jump</span>
          <button
            id="mlirJumpBtn"
            type="button"
            class="mini-btn mlir-jump-btn"
            disabled
          >Jump to node</button>
        </div>
        <div id="diffSummaryBar" class="diff-summary-bar" hidden>
          <span class="diff-counts">
            <span id="diffCountDel" class="diff-count-del">-0 removed</span>
            /
            <span id="diffCountAdd" class="diff-count-add">+0 added</span>
          </span>
          <span class="diff-nav">
            <span
              id="diffNavPos"
              class="diff-nav-pos"
              role="status"
              aria-live="polite"
              aria-atomic="true"
            ></span>
            <button id="prevChangeBtn" type="button" class="mini-btn">Prev Change</button>
            <button id="nextChangeBtn" type="button" class="mini-btn">Next Change</button>
          </span>
        </div>
        <pre id="mlirCode" tabindex="0" role="region" aria-labelledby="mlirHeaderTitle"></pre>
      </div>
      <div
        id="inspectorSplitter"
        class="inspector-splitter"
        role="separator"
        aria-orientation="horizontal"
        aria-label="Resize selected operation inspector"
        aria-controls="inspector"
        aria-valuemin="135"
        aria-valuemax="500"
        aria-valuenow="240"
        tabindex="0"
        title="Drag or use Up/Down arrows to resize inspector (double-click to reset)"
      >
        <span class="inspector-splitter-grip" aria-hidden="true"></span>
      </div>
      <div class="inspector-section" id="inspectorPanel">
        <div class="pane-header arena-header" id="arenaHeader">
          <h2 class="pane-header-title">Arena Memory &amp; Liveness Summary</h2>
          <button
            id="arenaToggleBtn"
            type="button"
            class="mini-btn arena-toggle-btn"
            aria-expanded="true"
            aria-controls="arenaPanel"
            aria-label="Arena Memory & Liveness Summary"
            title="Collapse Arena Memory & Liveness Summary"
          ><span class="arena-toggle-icon" aria-hidden="true">&#9662;</span></button>
        </div>
        <div id="arenaPanel" class="arena-panel"></div>
        <div class="pane-header">
          <h2 class="pane-header-title">Selected Operation Inspector</h2>
          <div class="pane-header-actions">
            <button
              id="copyNodeJsonBtn"
              type="button"
              class="mini-btn inspector-copy-btn"
              title="Copy selected node metadata and initializers as JSON"
              hidden
            >Copy JSON</button>
            <button
              id="clearSelectionBtn"
              type="button"
              class="mini-btn inspector-clear-btn"
              title="Clear selection (Esc)"
              aria-keyshortcuts="Escape"
              hidden
            >
              <span>Clear</span>
              <kbd class="kbd-hint" aria-hidden="true">Esc</kbd>
            </button>
            <div class="pane-resize-controls" role="group" aria-label="Inspector height">
              <button
                id="shrinkInspectorBtn"
                type="button"
                class="mini-btn pane-resize-btn"
                aria-label="Shrink inspector"
                title="Shrink inspector"
              >&minus;</button>
              <button
                id="growInspectorBtn"
                type="button"
                class="mini-btn pane-resize-btn"
                aria-label="Grow inspector"
                title="Grow inspector"
              >+</button>
              <button
                id="resetInspectorBtn"
                type="button"
                class="mini-btn pane-resize-btn"
                aria-label="Reset inspector height"
                title="Reset inspector height"
              >&#8634;</button>
            </div>
            <button
              id="inspectorExpandBtn"
              type="button"
              class="mini-btn inspector-expand-btn"
              aria-pressed="false"
              title="Expand inspector height"
            >Expand</button>
          </div>
        </div>
        <div class="inspector" id="inspector" aria-live="polite">
          Click any node or edge in the graph to inspect its tensor types and attributes.
        </div>
      </div>
    </section>
  </main>
</div>
<script>
const THEME_STORAGE_KEY = 'castforge-viz-theme';
const prefersLightQuery = typeof window.matchMedia === 'function'
  ? window.matchMedia('(prefers-color-scheme: light)')
  : null;
let themePreference = 'system';
let themeInitialized = false;

function readStoredTheme() {{
  try {{
    const val = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (val === 'light' || val === 'dark' || val === 'system') return val;
  }} catch (_err) {{}}
  return 'system';
}}

function writeStoredTheme(mode) {{
  try {{
    window.localStorage.setItem(THEME_STORAGE_KEY, mode);
  }} catch (_err) {{}}
}}

function resolveEffectiveTheme(mode) {{
  const pref = mode || themePreference;
  if (pref === 'light' || pref === 'dark') return pref;
  return (prefersLightQuery && prefersLightQuery.matches) ? 'light' : 'dark';
}}

function syncThemeButtons() {{
  const switcher = document.getElementById('themeSwitcher');
  if (!switcher) return;
  switcher.querySelectorAll('[data-theme-mode]').forEach(btn => {{
    const active = btn.dataset.themeMode === themePreference;
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  }});
}}

function applyTheme(mode, persist) {{
  const next = (mode === 'light' || mode === 'dark') ? mode : 'system';
  themePreference = next;
  if (next === 'light' || next === 'dark') {{
    document.documentElement.setAttribute('data-theme', next);
  }} else {{
    document.documentElement.removeAttribute('data-theme');
  }}
  if (persist) writeStoredTheme(next);
  syncThemeButtons();
  if (themeInitialized) {{
    renderEdgeOverlays();
    if (!minimapCollapsed) renderMinimap();
  }}
}}

function setupThemeSwitcher() {{
  const switcher = document.getElementById('themeSwitcher');
  if (switcher) {{
    switcher.querySelectorAll('[data-theme-mode]').forEach(btn => {{
      btn.addEventListener('click', () => {{
        applyTheme(btn.dataset.themeMode || 'system', true);
        const eff = resolveEffectiveTheme();
        announceStatus(`Theme set to ${{themePreference}} (${{eff}} mode).`);
      }});
    }});
  }}
  if (prefersLightQuery) {{
    const onSchemeChange = () => {{
      if (themePreference !== 'system') return;
      renderEdgeOverlays();
      if (!minimapCollapsed) renderMinimap();
    }};
    if (typeof prefersLightQuery.addEventListener === 'function') {{
      prefersLightQuery.addEventListener('change', onSchemeChange);
    }} else if (typeof prefersLightQuery.addListener === 'function') {{
      prefersLightQuery.addListener(onSchemeChange);
    }}
  }}
  syncThemeButtons();
}}

applyTheme(readStoredTheme(), false);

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
  'Click any node or edge in the graph to inspect its tensor types and attributes.';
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
const DIFF_CONTEXT = 3;
const MATCH_COUNT_DEBOUNCE_MS = 200;
const MIN_CODE_PANE_WIDTH = 280;
const MIN_CANVAS_WIDTH = 420;
const SPLITTER_WIDTH = 6;
const SPLITTER_STEP = 32;
const MIN_INSPECTOR_HEIGHT = 135;
const MIN_MLIR_PANE_HEIGHT = 140;
const INSPECTOR_SPLITTER_HEIGHT = 6;
const INSPECTOR_SPLITTER_STEP = 32;
const INSPECTOR_HEIGHT_STORAGE_KEY = 'castforge-viz-inspector-height';
const ARENA_COLLAPSED_STORAGE_KEY = 'castforge-viz-arena-collapsed';
const COPY_FEEDBACK_MS = 1600;
const SVG_NS = 'http://www.w3.org/2000/svg';
const MIN_ZOOM = 0.25;
const MAX_ZOOM = 2.5;
const ZOOM_BUTTON_FACTOR = 1.2;
const PAN_STEP_PX = 80;
const PAN_SHIFT_STEP_PX = 240;
const PAN_DRAG_THRESHOLD_PX = 5;
const EDGE_LABEL_MIN_ZOOM = 0.65;
const HORIZONTAL_INITIAL_MIN_ZOOM = 0.7;
const EDGE_LABEL_MAX_CHARS = 24;
const EDGE_LABELS_DEFAULT_TITLE = 'Toggle tensor shape labels on graph edges';
const EDGE_LABELS_ZOOM_HIDDEN_TITLE =
  'Edge labels hidden below 65% zoom (zoom in or select an edge/node to show)';
const HORIZONTAL_LAYOUT_TITLE =
  'Horizontal left-to-right layout (Ctrl/Cmd + Shift + L to toggle)';
const HORIZONTAL_NARROW_TITLE =
  'Horizontal layout requires a wider viewport (> 640px)';
const MINIMAP_W = 184;
const MINIMAP_H = 112;
const MINIMAP_PAD = 6;
const LAYOUT_STORAGE_KEY = 'castforge.viz.layoutDirection';
const CLI_INITIAL_DIRECTION =
  TIMELINE_DATA.initial_direction === 'lr' || TIMELINE_DATA.initial_direction === 'td'
    ? TIMELINE_DATA.initial_direction
    : null;
const fnDeclRe = /\bfunc\.func\s+(?:private\s+|public\s+|nested\s+)?@([A-Za-z0-9_$.-]+)/;
const ssaDefRe = /^\s*(%[A-Za-z0-9_$.-]+(?:\s*,\s*%[A-Za-z0-9_$.-]+)*)\s*=/;
let currentIdx = FRAMES.length > 0 ? FRAMES.length - 1 : 0;
let showDiff = false;
let wrapMlir = false;
let changedOnly = false;
let searchQuery = '';
let searchFilterOnly = false;
let searchMatchIds = [];
let activeMatchIdx = -1;
const activeCategories = new Set();
let selectedNodeKey = null;
let selectedNodeId = null;
let selectedEdgeKey = null;
let selectedEdgeInfo = null;
let selectedEdgePresent = false;
let hoveredEdgeKey = null;
const edgeOverlayObstacleBoxes = new Map();
let showEdgeLabels = true;
let layoutDirection = 'td';
let lastEdgeLabelBelowMinZoom = null;
let hoveredMlirNodeId = null;
let focusedMlirNodeId = null;
let diffChangeEls = [];
let currentChangeIdx = -1;
let matchCountTimer = null;
let copyFeedbackTimer = null;
let copyNodeJsonFeedbackTimer = null;
let activeCompactPane = 'graph';
let compactTimelineOpen = false;
let zoomScale = 1;
let panX = 0;
let panY = 0;
let edgeOverlayRaf = null;
let minimapCollapsed = false;
let minimapUserToggled = false;
const minimapState = {{
  worldX: 0,
  worldY: 0,
  worldW: 1,
  worldH: 1,
  scale: 1,
  offsetX: 0,
  offsetY: 0,
  hasNodes: false
}};

function updateInspectorTabBadge(label) {{
  const tab = document.getElementById('tabInspector');
  const badge = document.getElementById('inspectorTabBadge');
  if (!tab || !badge) return;
  const text = label ? String(label).trim() : '';
  if (text) {{
    badge.textContent = text;
    badge.hidden = false;
    tab.classList.add('has-selection');
  }} else {{
    badge.textContent = '';
    badge.hidden = true;
    tab.classList.remove('has-selection');
  }}
}}

const compactViewportQuery = window.matchMedia
  ? window.matchMedia('(max-width: 1024px)')
  : null;
const narrowViewportQuery = window.matchMedia
  ? window.matchMedia('(max-width: 640px)')
  : null;

function isNarrowViewport() {{
  return Boolean(narrowViewportQuery && narrowViewportQuery.matches);
}}

function isHorizontalLayoutActive() {{
  return layoutDirection === 'lr' && !isNarrowViewport();
}}

function syncLayoutToggleState() {{
  const narrow = isNarrowViewport();
  const effectiveDir = !narrow && layoutDirection === 'lr' ? 'lr' : 'td';
  const canvas = document.getElementById('canvasContent');
  if (canvas) canvas.dataset.layout = effectiveDir;
  const pane = document.getElementById('canvasPane');
  if (pane) pane.dataset.layout = effectiveDir;
  const vertBtn = document.getElementById('layoutVerticalBtn');
  const horizBtn = document.getElementById('layoutHorizontalBtn');
  if (vertBtn) {{
    vertBtn.setAttribute('aria-pressed', effectiveDir === 'td' ? 'true' : 'false');
  }}
  if (horizBtn) {{
    horizBtn.disabled = narrow;
    horizBtn.setAttribute('aria-pressed', effectiveDir === 'lr' ? 'true' : 'false');
    horizBtn.title = narrow ? HORIZONTAL_NARROW_TITLE : HORIZONTAL_LAYOUT_TITLE;
  }}
}}

function resolveInitialLayoutDirection() {{
  if (CLI_INITIAL_DIRECTION) return CLI_INITIAL_DIRECTION;
  try {{
    const saved = window.localStorage
      ? window.localStorage.getItem(LAYOUT_STORAGE_KEY)
      : null;
    if (saved === 'lr' || saved === 'td') return saved;
  }} catch (_err) {{}}
  return 'td';
}}

function setLayoutDirection(dir, options = {{}}) {{
  const next = dir === 'lr' ? 'lr' : 'td';
  if (next === 'lr' && isNarrowViewport() && options.allowWhenNarrow !== true) {{
    syncLayoutToggleState();
    return;
  }}
  const wasHorizontal = isHorizontalLayoutActive();
  layoutDirection = next;
  syncLayoutToggleState();
  if (options.persist !== false) {{
    try {{
      if (window.localStorage) {{
        window.localStorage.setItem(LAYOUT_STORAGE_KEY, next);
      }}
    }} catch (_err) {{}}
  }}
  if (options.relayout !== false) {{
    renderEdgeOverlays();
    if (isHorizontalLayoutActive()) {{
      frameHorizontalViewport();
    }} else {{
      fitGraphToViewport();
    }}
    scheduleEdgeOverlayUpdate();
  }}
  const isHorizontalNow = isHorizontalLayoutActive();
  if (options.announce && wasHorizontal !== isHorizontalNow) {{
    announceStatus(
      isHorizontalNow
        ? 'Switched graph layout to horizontal'
        : 'Switched graph layout to vertical'
    );
  }}
}}

function toggleLayoutDirection() {{
  if (isNarrowViewport()) {{
    syncLayoutToggleState();
    return;
  }}
  setLayoutDirection(layoutDirection === 'lr' ? 'td' : 'lr', {{
    persist: true,
    relayout: true,
    announce: true
  }});
}}

function isCompactViewport() {{
  return Boolean(compactViewportQuery && compactViewportQuery.matches);
}}

function syncCompactTabpanelSemantics() {{
  const isCompact = isCompactViewport();
  const panels = [
    ['canvasPane', 'tabGraph'],
    ['mlirPanel', 'tabMlir'],
    ['inspectorPanel', 'tabInspector']
  ];
  panels.forEach(([panelId, tabId]) => {{
    const panel = document.getElementById(panelId);
    if (!panel) return;
    if (isCompact) {{
      panel.setAttribute('role', 'tabpanel');
      panel.setAttribute('aria-labelledby', tabId);
    }} else {{
      panel.removeAttribute('role');
      panel.removeAttribute('aria-labelledby');
    }}
  }});
  const hint = document.getElementById('graphViewportHint');
  if (hint) {{
    hint.textContent = isCompact
      ? 'Ctrl/Cmd + scroll to zoom'
      : 'Scroll to pan \u00b7 Ctrl/Cmd + scroll to zoom \u00b7 Drag any card';
  }}
  if (!isCompact) {{
    const vp = document.getElementById('graphViewport');
    if (vp && (vp.scrollLeft !== 0 || vp.scrollTop !== 0)) {{
      vp.scrollLeft = 0;
      vp.scrollTop = 0;
      updateMinimapViewport();
    }}
  }}
  if (!minimapUserToggled) {{
    setMinimapCollapsed(isCompact, false);
  }}
}}

function setActiveCompactPane(pane, shouldFocus) {{
  const valid = pane === 'mlir' || pane === 'inspector' ? pane : 'graph';
  activeCompactPane = valid;
  const ws = document.getElementById('workspace');
  if (ws) ws.setAttribute('data-active-pane', valid);
  const tabs = Array.from(document.querySelectorAll('#compactTabs [role="tab"]'));
  tabs.forEach(tab => {{
    const isActive = tab.dataset.pane === valid;
    tab.setAttribute('aria-selected', isActive ? 'true' : 'false');
    tab.tabIndex = isActive ? 0 : -1;
    if (isActive && shouldFocus) tab.focus();
  }});
  if (valid === 'mlir') {{
    const codeEl = document.getElementById('mlirCode');
    if (codeEl) {{
      const match = codeEl.querySelector('.mlir-line-match')
        || (showDiff ? codeEl.querySelector('.diff-active-change') : null);
      if (match) scrollCodeElIntoView(codeEl, match);
    }}
  }} else if (valid === 'graph') {{
    ensureGraphVisibleInViewport();
    scheduleEdgeOverlayUpdate();
  }}
}}

function setCompactTimelineOpen(open) {{
  compactTimelineOpen = Boolean(open);
  const sb = document.getElementById('sidebar');
  const btn = document.getElementById('timelineToggleBtn');
  if (sb) sb.classList.toggle('collapsed', !compactTimelineOpen);
  if (btn) {{
    btn.setAttribute('aria-expanded', compactTimelineOpen ? 'true' : 'false');
    const count = FRAMES.length;
    const arrow = compactTimelineOpen ? '\u25b4' : '\u25be';
    btn.textContent = '';
    btn.appendChild(document.createTextNode(`Passes (${{count}}) `));
    const icon = document.createElement('span');
    icon.setAttribute('aria-hidden', 'true');
    icon.textContent = arrow;
    btn.appendChild(icon);
  }}
}}

function setStatusText(el, text) {{
  if (el && el.textContent !== text) {{
    el.textContent = text;
  }}
}}

let statusAnnouncerTimer = null;
let alertAnnouncerTimer = null;

function announceLiveRegion(elementId, message, timerGetter, timerSetter) {{
  const el = document.getElementById(elementId);
  const prev = timerGetter();
  if (prev !== null) {{
    clearTimeout(prev);
    timerSetter(null);
  }}
  if (!el) return;
  const text = typeof message === 'string' ? message.trim() : '';
  el.textContent = '';
  if (!text) return;
  timerSetter(setTimeout(() => {{
    timerSetter(null);
    el.textContent = text;
  }}, 10));
}}

function announceStatus(message) {{
  announceLiveRegion(
    'vizStatusAnnouncer',
    message,
    () => statusAnnouncerTimer,
    (t) => {{ statusAnnouncerTimer = t; }}
  );
}}

function announceAlert(message) {{
  announceLiveRegion(
    'vizAlertAnnouncer',
    message,
    () => alertAnnouncerTimer,
    (t) => {{ alertAnnouncerTimer = t; }}
  );
}}

function formatGraphMatchCount(filteredCount, totalCount, activeIdx, matchCount, hasQuery) {{
  if (hasQuery) {{
    if (!matchCount || matchCount <= 0) return '0 / 0';
    const pos = activeIdx >= 0 && activeIdx < matchCount ? activeIdx + 1 : 1;
    return `${{pos}} / ${{matchCount}}`;
  }}
  if (filteredCount === 0) return '0 matching nodes';
  const unit = totalCount === 1 ? 'node' : 'nodes';
  return `${{filteredCount}} of ${{totalCount}} ${{unit}}`;
}}

function syncSearchControls() {{
  const hasQuery = searchQuery.trim().length > 0;
  const hasMatches = hasQuery && searchMatchIds.length > 0;
  const prevBtn = document.getElementById('searchPrevBtn');
  const nextBtn = document.getElementById('searchNextBtn');
  const filterBtn = document.getElementById('searchFilterOnlyBtn');
  const escHint = document.getElementById('searchEscHint');
  if (prevBtn) prevBtn.disabled = !hasMatches;
  if (nextBtn) nextBtn.disabled = !hasMatches;
  if (filterBtn) {{
    filterBtn.setAttribute('aria-pressed', searchFilterOnly ? 'true' : 'false');
  }}
  if (escHint) escHint.hidden = !hasQuery;
}}

let zeroMatchBannerTimer = null;

function syncZeroMatchBanner(hasQuery, rawQuery, matchCount, renderedCount, debounce = false) {{
  const banner = document.getElementById('searchZeroMatchBanner');
  const textEl = document.getElementById('searchZeroMatchText');
  const vp = document.getElementById('graphViewport');
  const shell = document.getElementById('graphViewportShell');
  const show = Boolean(hasQuery && matchCount === 0 && !searchFilterOnly && renderedCount > 0);
  if (zeroMatchBannerTimer) {{
    clearTimeout(zeroMatchBannerTimer);
    zeroMatchBannerTimer = null;
  }}
  if (banner) banner.hidden = !show;
  if (vp) vp.classList.toggle('has-search-banner', show);
  if (shell) shell.classList.toggle('has-search-banner', show);
  if (show && textEl) {{
    const noun = renderedCount === 1 ? 'node is' : 'nodes are';
    const suffix = ` \u2014 all ${{renderedCount}} ${{noun}} dimmed.`;
    const message = `No matches for "${{rawQuery}}"${{suffix}}`;
    const applyText = () => {{
      textEl.textContent = '';
      textEl.appendChild(document.createTextNode('No matches for '));
      const qSpan = document.createElement('span');
      qSpan.className = 'search-banner-query';
      qSpan.textContent = `"${{rawQuery}}"`;
      textEl.appendChild(qSpan);
      textEl.appendChild(document.createTextNode(suffix));
      announceStatus(message);
    }};
    if (debounce) {{
      zeroMatchBannerTimer = setTimeout(() => {{
        zeroMatchBannerTimer = null;
        applyText();
      }}, 180);
    }} else {{
      applyText();
    }}
  }} else if (textEl) {{
    textEl.textContent = '';
  }}
}}

function clearGraphSearch(focusSelector) {{
  const inp = document.getElementById('graphSearchInput');
  searchQuery = '';
  activeMatchIdx = -1;
  searchMatchIds = [];
  if (inp) inp.value = '';
  renderGraph(false);
  if (focusSelector) {{
    const target = document.querySelector(focusSelector);
    if (target && typeof target.focus === 'function') {{
      target.focus({{ preventScroll: true }});
    }}
  }}
}}

function focusGraphSearch() {{
  if (compactViewportQuery && compactViewportQuery.matches && activeCompactPane !== 'graph') {{
    setActiveCompactPane('graph', false);
  }}
  const inp = document.getElementById('graphSearchInput');
  if (!inp) return;
  inp.focus();
  if (typeof inp.select === 'function') inp.select();
}}

function syncActiveSearchMatch(shouldPan) {{
  const activeId = (activeMatchIdx >= 0 && activeMatchIdx < searchMatchIds.length)
    ? searchMatchIds[activeMatchIdx]
    : null;
  document.querySelectorAll('.node-card, .arg-chip').forEach(el => {{
    el.classList.toggle('search-active-match', Boolean(activeId && el.dataset.nodeId === activeId));
  }});
  updateMinimapHighlights();
  const f = FRAMES[currentIdx];
  const nodes = (f && f.graph && f.graph.nodes) ? f.graph.nodes : [];
  const hasQuery = searchQuery.trim().length > 0;
  updateGraphMatchCount(
    formatGraphMatchCount(
      nodes.length,
      nodes.length,
      activeMatchIdx,
      searchMatchIds.length,
      hasQuery
    ),
    false
  );
  syncSearchControls();
  if (activeId) {{
    const card = findRenderedCardById(activeId);
    const target = nodes.find(n => n.id === activeId) || null;
    if (target) {{
      const prevFocus = document.activeElement;
      selectNode(target, card, false);
      const keepSearchFocus = Boolean(
        prevFocus
        && (
          prevFocus.id === 'graphSearchInput'
          || prevFocus.id === 'searchPrevBtn'
          || prevFocus.id === 'searchNextBtn'
          || prevFocus.id === 'searchFilterOnlyBtn'
        )
      );
      if (
        keepSearchFocus
        && document.activeElement !== prevFocus
        && typeof prevFocus.focus === 'function'
      ) {{
        prevFocus.focus({{ preventScroll: true }});
      }}
    }}
    if (shouldPan) {{
      if (card) ensureCardInViewport(card);
    }}
  }}
}}

function stepSearchMatch(delta) {{
  const total = searchMatchIds.length;
  if (total === 0) return;
  if (activeMatchIdx < 0 || activeMatchIdx >= total) {{
    activeMatchIdx = delta < 0 ? total - 1 : 0;
  }} else {{
    activeMatchIdx = (activeMatchIdx + delta + total) % total;
  }}
  syncActiveSearchMatch(true);
}}

function updateGraphMatchCount(text, debounce) {{
  if (matchCountTimer !== null) {{
    clearTimeout(matchCountTimer);
    matchCountTimer = null;
  }}
  const matchCountEl = document.getElementById('graphMatchCount');
  if (debounce) {{
    matchCountTimer = setTimeout(() => {{
      matchCountTimer = null;
      setStatusText(matchCountEl, text);
    }}, MATCH_COUNT_DEBOUNCE_MS);
  }} else {{
    setStatusText(matchCountEl, text);
  }}
}}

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

function setClearBtnVisible(visible) {{
  const clearBtn = document.getElementById('clearSelectionBtn');
  if (clearBtn) clearBtn.hidden = !visible;
}}

function setInspectorCopyBtnVisible(visible) {{
  const copyBtn = document.getElementById('copyNodeJsonBtn');
  if (copyBtn) copyBtn.hidden = !visible;
}}

function resetInspector() {{
  document.getElementById('inspector').textContent = INSPECTOR_PLACEHOLDER;
  setClearBtnVisible(false);
  setInspectorCopyBtnVisible(false);
  updateInspectorTabBadge('');
}}

function getPrimarySsa(node, edges) {{
  if (node.category === 'arg') {{
    return (node.label || '').replace(/^%/, '');
  }}
  const out = edges.find(e => e.from === node.id && e.ssa_name);
  if (out) return out.ssa_name.replace(/^%/, '');
  const resNames = Array.isArray(node.result_names) ? node.result_names : [];
  if (resNames.length > 0 && resNames[0]) {{
    return String(resNames[0]).replace(/^%/, '');
  }}
  return '';
}}

function getNodeOccurrence(node, nodes) {{
  const fn = node.function_name || 'main';
  let occ = 0;
  for (const n of nodes) {{
    if (n.id === node.id) return occ;
    if ((n.function_name || 'main') === fn && n.op_name === node.op_name) occ++;
  }}
  return occ;
}}

function makeNodeKey(node, nodes, edges) {{
  return {{
    function_name: node.function_name || 'main',
    ssa_name: getPrimarySsa(node, edges),
    op_name: node.op_name,
    label: node.label,
    result_type: node.result_type,
    occurrence: getNodeOccurrence(node, nodes)
  }};
}}

function findMatchingNode(key, nodes, edges) {{
  if (!key) return null;
  const sameFn = nodes.filter(n => (n.function_name || 'main') === key.function_name);
  if (key.ssa_name) {{
    const bySsa = sameFn.filter(n => getPrimarySsa(n, edges) === key.ssa_name);
    if (bySsa.length === 1) return bySsa[0];
    const exact = bySsa.find(n => n.op_name === key.op_name);
    if (exact) return exact;
    if (bySsa.length > 0) return bySsa[0];
  }}
  const byOp = sameFn.filter(n => n.op_name === key.op_name);
  if (byOp.length === 0) return null;
  const byType = byOp.filter(n => n.result_type === key.result_type);
  if (byType.length === 1) return byType[0];
  if (key.occurrence < byOp.length) return byOp[key.occurrence];
  return byType[0] || byOp[0];
}}

function scrollCodeElIntoView(codeEl, targetEl) {{
  if (!codeEl || !targetEl) return;
  const cRect = codeEl.getBoundingClientRect();
  const tRect = targetEl.getBoundingClientRect();
  const relTop = tRect.top - cRect.top + codeEl.scrollTop;
  const targetScroll = Math.max(0, relTop - Math.floor(codeEl.clientHeight / 3));
  codeEl.scrollTop = targetScroll;
}}

function extractFunctionName(rawLine) {{
  const m = String(rawLine || '').match(fnDeclRe);
  return m ? m[1] : null;
}}

function getCurrentGraphData() {{
  const f = FRAMES[currentIdx];
  const nodes = (f && f.graph && f.graph.nodes) ? f.graph.nodes : [];
  const edges = (f && f.graph && f.graph.edges) ? f.graph.edges : [];
  return {{ nodes, edges }};
}}

function resolveNodeForMlirLine(rawLine, fnName, nodes, edges) {{
  const raw = String(rawLine || '');
  if (!raw.trim() || !nodes || nodes.length === 0) return null;
  const scoped = fnName
    ? nodes.filter(n => (n.function_name || 'main') === fnName)
    : nodes;
  if (scoped.length === 0) return null;

  const defMatch = raw.match(ssaDefRe);
  if (defMatch) {{
    const defs = defMatch[1].split(',').map(s => s.trim().replace(/^%/, ''));
    for (const n of scoped) {{
      if (n.category === 'arg') continue;
      const primary = getPrimarySsa(n, edges);
      if (primary && defs.includes(primary)) return n;
      const resNames = Array.isArray(n.result_names) ? n.result_names : [];
      if (resNames.some(r => defs.includes(String(r || '').replace(/^%/, '')))) {{
        return n;
      }}
    }}
  }}

  if (fnDeclRe.test(raw) || /^\s*\^/.test(raw)) {{
    for (const n of scoped) {{
      if (n.category === 'arg') {{
        const tok = n.label || '';
        if (tok && (raw.includes(tok + ':') || raw.includes(tok + ' :'))) return n;
      }}
    }}
  }}

  for (const n of scoped) {{
    if (n.category === 'arg') continue;
    const primary = getPrimarySsa(n, edges);
    if (
      !primary
      && (
        (n.op_name && raw.includes(n.op_name))
        || (n.op_name === 'func.return' && /^\s*return\b/.test(raw))
      )
    ) {{
      return n;
    }}
  }}
  return null;
}}

function annotateMlirLine(span, rawLine, fnName, diffType, nodes, edges) {{
  span.dataset.rawLine = rawLine;
  span.dataset.fn = fnName || '';
  if (diffType) span.dataset.diffType = diffType;
  if (diffType === 'del') return;
  const matched = resolveNodeForMlirLine(rawLine, fnName, nodes, edges);
  if (!matched) return;
  span.dataset.nodeId = matched.id;
  span.classList.add('mlir-linkable');
  span.tabIndex = 0;
  span.setAttribute('role', 'button');
  span.title = 'Click or press Enter to jump to graph node';
}}

function parseUnifiedDiff(diffText) {{
  const rawLines = diffText.split('\n');
  if (rawLines.length > 0 && rawLines[rawLines.length - 1] === '') rawLines.pop();
  const headers = [];
  const body = [];
  let removed = 0;
  let added = 0;
  let currentFn = '';
  for (const line of rawLines) {{
    if (line.startsWith('---') || line.startsWith('+++')) {{
      headers.push(line);
    }} else if (line.startsWith('// Summary:')) {{
      continue;
    }} else if (line.startsWith('@@ ')) {{
      const headerFn = extractFunctionName(line);
      if (headerFn) currentFn = headerFn;
      body.push({{ type: 'hunk', text: line }});
    }} else {{
      const raw = line.length >= 2 ? line.slice(2) : line;
      const declaredFn = extractFunctionName(raw);
      if (declaredFn) currentFn = declaredFn;
      if (line.startsWith('+ ')) {{
        added++;
        body.push({{ type: 'add', text: line, fn: currentFn }});
      }} else if (line.startsWith('- ')) {{
        removed++;
        body.push({{ type: 'del', text: line, fn: currentFn }});
      }} else {{
        body.push({{ type: 'ctx', text: line, fn: currentFn }});
      }}
    }}
  }}
  return {{ headers, body, removed, added }};
}}

function buildMlirLineContent(span, text, isLinkable) {{
  const gutter = document.createElement('span');
  gutter.className = 'mlir-line-gutter';
  gutter.setAttribute('aria-hidden', 'true');
  if (isLinkable) {{
    gutter.innerHTML = '<svg class="mlir-line-gutter-icon" viewBox="0 0 16 16" fill="none"'
      + ' stroke="currentColor" stroke-width="1.8" stroke-linecap="round"'
      + ' stroke-linejoin="round" aria-hidden="true">'
      + '<path d="M4.5 11.5L11.5 4.5"></path>'
      + '<path d="M6 4.5H11.5V10"></path></svg>';
  }}
  const content = document.createElement('span');
  content.className = 'mlir-line-text';
  content.textContent = text;
  span.appendChild(gutter);
  span.appendChild(content);
}}

function updateMlirActionBar() {{
  const bar = document.getElementById('mlirActionBar');
  const targetEl = document.getElementById('mlirActionTarget');
  const jumpBtn = document.getElementById('mlirJumpBtn');
  if (!bar || !targetEl || !jumpBtn) return;
  const setIdle = () => {{
    bar.classList.add('is-idle');
    targetEl.textContent = 'Hover or select a linked MLIR line to jump';
    targetEl.removeAttribute('title');
    jumpBtn.dataset.nodeId = '';
    jumpBtn.disabled = true;
    jumpBtn.removeAttribute('aria-label');
  }};
  const edgeProducerId = (selectedEdgePresent && selectedEdgeInfo)
    ? selectedEdgeInfo.from
    : null;
  const activeId = hoveredMlirNodeId || focusedMlirNodeId || selectedNodeId || edgeProducerId;
  if (!activeId || FRAMES.length === 0) {{
    setIdle();
    return;
  }}
  const {{ nodes, edges }} = getCurrentGraphData();
  const node = nodes.find(n => n.id === activeId);
  if (!node) {{
    setIdle();
    return;
  }}
  const label = formatJumpPillLabel(node, edges);
  bar.classList.remove('is-idle');
  targetEl.textContent = label;
  targetEl.title = label;
  jumpBtn.dataset.nodeId = node.id;
  jumpBtn.disabled = false;
  jumpBtn.setAttribute('aria-label', 'Jump to node ' + label);
}}

function createDiffLineSpan(entry, nodes, edges) {{
  const span = document.createElement('span');
  if (entry.type === 'add') span.className = 'diff-add';
  else if (entry.type === 'del') span.className = 'diff-del';
  else if (entry.type === 'hunk') span.className = 'diff-hunk';
  else span.className = 'diff-ctx';
  if (entry.type === 'hunk') {{
    span.dataset.diffType = 'hunk';
    buildMlirLineContent(span, entry.text, false);
    return span;
  }}
  const raw = entry.text.slice(2);
  annotateMlirLine(span, raw, entry.fn || '', entry.type, nodes, edges);
  buildMlirLineContent(span, entry.text, Boolean(span.dataset.nodeId));
  return span;
}}

function jumpToDiffChange(index) {{
  const codeEl = document.getElementById('mlirCode');
  if (diffChangeEls.length === 0) return;
  const clamped = Math.max(0, Math.min(diffChangeEls.length - 1, index));
  currentChangeIdx = clamped;
  diffChangeEls.forEach((el, i) => {{
    el.classList.toggle('diff-active-change', i === clamped);
  }});
  scrollCodeElIntoView(codeEl, diffChangeEls[clamped]);
  updateDiffNavButtons();
}}

function isFocusableElement(el) {{
  if (!el || !el.isConnected || el.disabled) return false;
  if (el.hidden || el.closest('[hidden]')) return false;
  const style = window.getComputedStyle(el);
  if (style.display === 'none' || style.visibility === 'hidden') return false;
  return el.getClientRects().length > 0;
}}

function resolveFallbackTarget(entry) {{
  if (!entry) return null;
  if (typeof entry === 'string') return document.querySelector(entry);
  return entry;
}}

function withFocusHandoff(target, mutate, fallbacks) {{
  const hadFocus = Boolean(target && document.activeElement === target);
  const result = mutate();
  if (hadFocus && !isFocusableElement(target)) {{
    for (const entry of (fallbacks || [])) {{
      const candidate = resolveFallbackTarget(entry);
      if (isFocusableElement(candidate)) {{
        candidate.focus();
        break;
      }}
    }}
  }}
  return result;
}}

function updateDiffNavButtons() {{
  const prevC = document.getElementById('prevChangeBtn');
  const nextC = document.getElementById('nextChangeBtn');
  const pos = document.getElementById('diffNavPos');
  const total = diffChangeEls.length;
  const text = total > 0 ? `Change ${{currentChangeIdx + 1}} of ${{total}}` : 'No changes';
  setStatusText(pos, text);
  const disablePrev = total === 0 || currentChangeIdx <= 0;
  const disableNext = total === 0 || currentChangeIdx >= total - 1;
  const apply = () => {{
    if (prevC) prevC.disabled = disablePrev;
    if (nextC) nextC.disabled = disableNext;
  }};
  if (prevC && document.activeElement === prevC) {{
    withFocusHandoff(prevC, apply, [nextC, '#diffToggleBtn', '#mlirCode']);
  }} else if (nextC && document.activeElement === nextC) {{
    withFocusHandoff(nextC, apply, [prevC, '#diffToggleBtn', '#mlirCode']);
  }} else {{
    apply();
  }}
}}

function renderSnapshotLines(codeEl, text, nodes, edges) {{
  codeEl.innerHTML = '';
  const track = document.createElement('span');
  track.className = 'mlir-code-track';
  const lines = (text || '').split('\n');
  const frag = document.createDocumentFragment();
  let currentFn = '';
  lines.forEach((line, idx) => {{
    const declaredFn = extractFunctionName(line);
    if (declaredFn) currentFn = declaredFn;
    const span = document.createElement('span');
    span.className = 'code-line';
    span.dataset.lineIdx = String(idx);
    annotateMlirLine(span, line, currentFn, '', nodes, edges);
    buildMlirLineContent(span, line, Boolean(span.dataset.nodeId));
    frag.appendChild(span);
  }});
  track.appendChild(frag);
  codeEl.appendChild(track);
}}

function expandFoldButton(btn) {{
  if (!btn || !btn._hiddenEntries || !btn.parentNode) return [];
  const codeEl = document.getElementById('mlirCode');
  const {{ nodes, edges }} = getCurrentGraphData();
  const folds = codeEl
    ? Array.from(codeEl.querySelectorAll('.diff-fold-btn'))
    : [];
  const idx = folds.indexOf(btn);
  const nextFold = idx >= 0 && idx + 1 < folds.length ? folds[idx + 1] : null;
  return withFocusHandoff(
    btn,
    () => {{
      const frag = document.createDocumentFragment();
      const inserted = [];
      btn._hiddenEntries.forEach(entry => {{
        const sp = createDiffLineSpan(entry, nodes, edges);
        inserted.push(sp);
        frag.appendChild(sp);
      }});
      btn.parentNode.replaceChild(frag, btn);
      return inserted;
    }},
    [nextFold, '#mlirCode']
  );
}}

function setMlirWrap(enabled) {{
  wrapMlir = Boolean(enabled);
  const codeEl = document.getElementById('mlirCode');
  const btn = document.getElementById('wrapToggleBtn');
  if (codeEl) codeEl.classList.toggle('wrap-lines', wrapMlir);
  if (btn) btn.setAttribute('aria-pressed', wrapMlir ? 'true' : 'false');
}}

function getActiveMlirCopyText() {{
  if (FRAMES.length === 0) return '';
  const f = FRAMES[currentIdx];
  if (!f) return '';
  const isSingle = FRAMES.length <= 1;
  const hasDiff = !isSingle && currentIdx > 0 && typeof f.mlir_diff === 'string';
  if (showDiff && hasDiff) return f.mlir_diff || '';
  return f.mlir_text || '';
}}

function showCopyFeedback(ok) {{
  const btn = document.getElementById('copyMlirBtn');
  if (copyFeedbackTimer !== null) {{
    clearTimeout(copyFeedbackTimer);
    copyFeedbackTimer = null;
  }}
  if (btn) {{
    btn.textContent = ok ? 'Copied' : 'Copy failed';
    btn.classList.toggle('copied', ok);
  }}
  announceStatus(ok ? 'Copied MLIR to clipboard' : 'Failed to copy MLIR');
  copyFeedbackTimer = setTimeout(() => {{
    copyFeedbackTimer = null;
    if (btn) {{
      btn.textContent = 'Copy';
      btn.classList.remove('copied');
    }}
  }}, COPY_FEEDBACK_MS);
}}

function fallbackCopyText(text) {{
  const prevFocus = document.activeElement;
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.readOnly = true;
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  ta.style.pointerEvents = 'none';
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {{
    ok = document.execCommand('copy');
  }} catch (_err) {{
    ok = false;
  }}
  document.body.removeChild(ta);
  if (prevFocus && typeof prevFocus.focus === 'function') {{
    prevFocus.focus({{ preventScroll: true }});
  }}
  return ok;
}}

function copyActiveMlir() {{
  const text = getActiveMlirCopyText();
  if (!text) return;
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {{
    navigator.clipboard.writeText(text).then(
      () => showCopyFeedback(true),
      () => showCopyFeedback(fallbackCopyText(text))
    );
  }} else {{
    showCopyFeedback(fallbackCopyText(text));
  }}
}}

function buildSelectedNodeJsonPayload(node) {{
  const payload = {{
    id: node.id,
    label: node.label,
    op_name: node.op_name,
    category: node.category,
    function_name: node.function_name || 'main',
    result_type: node.result_type || '()',
    result_names: Array.isArray(node.result_names) ? node.result_names : [],
    result_types: Array.isArray(node.result_types) ? node.result_types : [],
    attributes: (node.attributes && typeof node.attributes === 'object') ? node.attributes : {{}}
  }};
  if (node.target_name) payload.target_name = node.target_name;
  if (Array.isArray(node.initializers) && node.initializers.length > 0) {{
    payload.initializers = node.initializers;
  }}
  return payload;
}}

function showNodeJsonCopyFeedback(ok) {{
  const btn = document.getElementById('copyNodeJsonBtn');
  if (copyNodeJsonFeedbackTimer !== null) {{
    clearTimeout(copyNodeJsonFeedbackTimer);
    copyNodeJsonFeedbackTimer = null;
  }}
  if (btn) {{
    btn.textContent = ok ? 'Copied!' : 'Copy failed';
    btn.classList.toggle('copied', ok);
  }}
  announceStatus(ok ? 'Copied node JSON to clipboard' : 'Failed to copy node JSON');
  copyNodeJsonFeedbackTimer = setTimeout(() => {{
    copyNodeJsonFeedbackTimer = null;
    if (btn) {{
      btn.textContent = 'Copy JSON';
      btn.classList.remove('copied');
    }}
  }}, COPY_FEEDBACK_MS);
}}

function copySelectedNodeJson() {{
  const f = FRAMES[currentIdx];
  const nodes = (f && f.graph && f.graph.nodes) ? f.graph.nodes : [];
  const node = selectedNodeId ? nodes.find(n => n.id === selectedNodeId) : null;
  if (!node) return;
  const text = JSON.stringify(buildSelectedNodeJsonPayload(node), null, 2);
  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {{
    navigator.clipboard.writeText(text).then(
      () => showNodeJsonCopyFeedback(true),
      () => showNodeJsonCopyFeedback(fallbackCopyText(text))
    );
  }} else {{
    showNodeJsonCopyFeedback(fallbackCopyText(text));
  }}
}}

function renderMlirPane(f, autoScrollDiff) {{
  const codeEl = document.getElementById('mlirCode');
  const titleEl = document.getElementById('mlirHeaderTitle');
  const diffBtn = document.getElementById('diffToggleBtn');
  const copyBtn = document.getElementById('copyMlirBtn');
  const summaryBar = document.getElementById('diffSummaryBar');
  const isSingle = FRAMES.length <= 1;
  const hasDiff = !isSingle && currentIdx > 0 && typeof f.mlir_diff === 'string';
  const nodes = (f && f.graph && f.graph.nodes) ? f.graph.nodes : [];
  const edges = (f && f.graph && f.graph.edges) ? f.graph.edges : [];
  diffChangeEls = [];
  currentChangeIdx = -1;
  hoveredMlirNodeId = null;
  focusedMlirNodeId = null;
  if (copyBtn) copyBtn.disabled = false;

  if (isSingle) {{
    diffBtn.hidden = true;
  }} else {{
    diffBtn.hidden = false;
  }}

  if (!hasDiff) {{
    diffBtn.disabled = true;
    diffBtn.setAttribute('aria-pressed', 'false');
    diffBtn.textContent = 'Show Diff';
    diffBtn.title = currentIdx === 0
      ? 'No previous pass step to diff against'
      : 'No IR changes in this pass step';
    summaryBar.hidden = true;
    setStatusText(document.getElementById('diffNavPos'), '');
    titleEl.textContent = 'MLIR IR Snapshot';
    renderSnapshotLines(codeEl, f.mlir_text || '', nodes, edges);
    updateMlirActionBar();
    return;
  }}

  diffBtn.disabled = false;
  if (showDiff) {{
    diffBtn.setAttribute('aria-pressed', 'true');
    diffBtn.textContent = 'Show Diff';
    diffBtn.title = 'Return to MLIR IR snapshot';
    titleEl.textContent = 'MLIR Unified Diff';
    const parsed = parseUnifiedDiff(f.mlir_diff);
    summaryBar.hidden = false;
    const delEl = document.getElementById('diffCountDel');
    const addEl = document.getElementById('diffCountAdd');
    if (delEl) delEl.textContent = `-${{parsed.removed}} removed`;
    if (addEl) addEl.textContent = `+${{parsed.added}} added`;

    codeEl.innerHTML = '';
    if (parsed.removed === 0 && parsed.added === 0) {{
      const empty = document.createElement('div');
      empty.className = 'empty-state';
      empty.textContent = 'No MLIR changes in this pass step.';
      codeEl.appendChild(empty);
      updateDiffNavButtons();
      return;
    }}

    const visible = new Array(parsed.body.length).fill(false);
    for (let i = 0; i < parsed.body.length; i++) {{
      const t = parsed.body[i].type;
      if (t === 'hunk') {{
        visible[i] = true;
      }} else if (t === 'add' || t === 'del') {{
        const lo = Math.max(0, i - DIFF_CONTEXT);
        const hi = Math.min(parsed.body.length - 1, i + DIFF_CONTEXT);
        for (let k = lo; k <= hi; k++) visible[k] = true;
      }}
    }}

    const track = document.createElement('span');
    track.className = 'mlir-code-track';
    const frag = document.createDocumentFragment();
    parsed.headers.forEach(h => {{
      const sp = document.createElement('span');
      sp.className = 'diff-meta';
      buildMlirLineContent(sp, h, false);
      frag.appendChild(sp);
    }});

    let i = 0;
    let inChangeBlock = false;
    while (i < parsed.body.length) {{
      if (visible[i]) {{
        const entry = parsed.body[i];
        const sp = createDiffLineSpan(entry, nodes, edges);
        if (entry.type === 'add' || entry.type === 'del') {{
          if (!inChangeBlock) {{
            diffChangeEls.push(sp);
            inChangeBlock = true;
          }}
        }} else {{
          inChangeBlock = false;
        }}
        frag.appendChild(sp);
        i++;
      }} else {{
        inChangeBlock = false;
        const hidden = [];
        while (i < parsed.body.length && !visible[i]) {{
          hidden.push(parsed.body[i]);
          i++;
        }}
        const foldBtn = document.createElement('button');
        foldBtn.type = 'button';
        foldBtn.className = 'diff-fold-btn';
        const unit = hidden.length === 1 ? 'line' : 'lines';
        foldBtn.textContent = `⋮ Show ${{hidden.length}} unchanged ${{unit}}`;
        const foldFns = Array.from(new Set(hidden.map(e => e.fn).filter(Boolean)));
        foldBtn.dataset.fns = foldFns.join(',');
        foldBtn._hiddenEntries = hidden;
        foldBtn.onclick = () => expandFoldButton(foldBtn);
        frag.appendChild(foldBtn);
      }}
    }}
    track.appendChild(frag);
    codeEl.appendChild(track);
    if (diffChangeEls.length > 0) {{
      currentChangeIdx = 0;
      diffChangeEls[0].classList.add('diff-active-change');
      updateDiffNavButtons();
      if (autoScrollDiff) {{
        scrollCodeElIntoView(codeEl, diffChangeEls[0]);
      }}
    }} else {{
      updateDiffNavButtons();
    }}
    updateMlirActionBar();
  }} else {{
    diffBtn.setAttribute('aria-pressed', 'false');
    diffBtn.textContent = 'Show Diff';
    diffBtn.title = 'Show unified MLIR diff against previous pass step';
    summaryBar.hidden = true;
    setStatusText(document.getElementById('diffNavPos'), '');
    titleEl.textContent = 'MLIR IR Snapshot';
    renderSnapshotLines(codeEl, f.mlir_text || '', nodes, edges);
    updateMlirActionBar();
  }}
}}

function lineMatchesNode(raw, node, ssa) {{
  if (node.category === 'arg') {{
    if (!fnDeclRe.test(raw) && !/^\s*\^/.test(raw)) return false;
    const tok = node.label || '';
    return Boolean(tok && (raw.includes(tok + ':') || raw.includes(tok + ' :')));
  }}
  if (ssa) {{
    const defTok = '%' + ssa;
    return raw.includes(defTok + ' =') || raw.includes(defTok + ',');
  }}
  if (node.op_name && raw.includes(node.op_name)) return true;
  if (node.op_name === 'func.return' && /^\s*return\b/.test(raw)) return true;
  return false;
}}

function highlightMlirForNode(node, edges, shouldScroll) {{
  const codeEl = document.getElementById('mlirCode');
  codeEl.querySelectorAll('.mlir-line-match').forEach(el => {{
    el.classList.remove('mlir-line-match');
  }});
  if (!node) return;
  const ssa = getPrimarySsa(node, edges);
  const targetFn = node.function_name || 'main';
  const allSpans = Array.from(codeEl.querySelectorAll('[data-raw-line]'));
  const allFolds = Array.from(codeEl.querySelectorAll('.diff-fold-btn'));
  const docHasFn = allSpans.some(sp => Boolean(sp.dataset.fn))
    || allFolds.some(fold => Boolean(fold.dataset.fns));

  const findInSpans = (spans) => {{
    let preferred = null;
    let fallback = null;
    for (const sp of spans) {{
      const spFn = sp.dataset.fn || '';
      if (docHasFn && spFn !== targetFn) continue;
      const raw = sp.dataset.rawLine || '';
      if (!lineMatchesNode(raw, node, ssa)) continue;
      const dt = sp.dataset.diffType || '';
      if (dt === 'del') {{
        if (!fallback) fallback = sp;
      }} else {{
        preferred = sp;
        break;
      }}
    }}
    return preferred || fallback;
  }};

  let match = findInSpans(allSpans);
  if (!match) {{
    const entryMatches = (e) => {{
      const eFn = e.fn || '';
      if (docHasFn && eFn !== targetFn) return false;
      return lineMatchesNode(e.text.slice(2), node, ssa);
    }};
    for (const fold of allFolds) {{
      const entries = fold._hiddenEntries || [];
      if (entries.some(entryMatches)) {{
        const expanded = expandFoldButton(fold);
        match = findInSpans(expanded);
        if (match) break;
      }}
    }}
  }}
  if (match) {{
    match.classList.add('mlir-line-match');
    if (shouldScroll) scrollCodeElIntoView(codeEl, match);
  }}
}}

function clearNodeHighlights() {{
  document.querySelectorAll('.node-card, .arg-chip').forEach(el => {{
    el.classList.remove('selected', 'is-producer', 'is-consumer');
    el.setAttribute('aria-pressed', 'false');
    el.querySelectorAll('.rel-tag').forEach(tag => tag.remove());
  }});
  updateEdgeSelectionStyles();
  scheduleEdgeOverlayUpdate();
}}

function findRenderedCardById(nodeId) {{
  if (!nodeId) return null;
  const cards = document.querySelectorAll('.node-card, .arg-chip');
  for (const el of cards) {{
    if (el.dataset.nodeId === nodeId) return el;
  }}
  return null;
}}

function findRenderedEdgeLabelByKey(edgeKey) {{
  if (!edgeKey) return null;
  const labels = document.querySelectorAll('#canvasContent g.edge-label');
  for (const el of labels) {{
    if ((el.dataset.edgeKey || '') === edgeKey && !el.classList.contains('is-hidden')) {{
      return el;
    }}
  }}
  return null;
}}

function clearSelection() {{
  const prevId = selectedNodeId;
  selectedNodeId = null;
  selectedNodeKey = null;
  selectedEdgeKey = null;
  selectedEdgeInfo = null;
  selectedEdgePresent = false;
  hoveredEdgeKey = null;
  hoveredMlirNodeId = null;
  focusedMlirNodeId = null;
  clearNodeHighlights();
  updateMinimapHighlights();
  const codeEl = document.getElementById('mlirCode');
  if (codeEl) {{
    codeEl.querySelectorAll('.mlir-line-match').forEach(el => {{
      el.classList.remove('mlir-line-match');
    }});
  }}
  const clearBtn = document.getElementById('clearSelectionBtn');
  const copyJsonBtn = document.getElementById('copyNodeJsonBtn');
  const jumpBtn = document.getElementById('mlirJumpBtn');
  const inspector = document.getElementById('inspector');
  const prevCard = findRenderedCardById(prevId);
  const active = document.activeElement;
  const prevEdgeLabel = (active && typeof active.closest === 'function')
    ? active.closest('.edge-label')
    : null;
  const focusTarget = (active && clearBtn && active === clearBtn)
    ? clearBtn
    : (active && copyJsonBtn && active === copyJsonBtn)
      ? copyJsonBtn
      : (active && jumpBtn && active === jumpBtn)
        ? jumpBtn
        : (active && inspector && inspector.contains(active))
          ? active
          : prevEdgeLabel;
  if (focusTarget) {{
    withFocusHandoff(
      focusTarget,
      () => {{
        resetInspector();
        updateMlirActionBar();
      }},
      [prevCard, '#graphSearchInput', '#mlirCode', '#tabInspector']
    );
  }} else {{
    resetInspector();
    updateMlirActionBar();
  }}
}}

function formatJumpPillLabel(target, edges) {{
  const ssa = getPrimarySsa(target, edges);
  return ssa ? `%${{ssa}} · ${{target.op_name}}` : target.op_name;
}}

function jumpToNodeById(targetId) {{
  const f = FRAMES[currentIdx];
  const nodes = (f && f.graph && f.graph.nodes) ? f.graph.nodes : [];
  const edges = (f && f.graph && f.graph.edges) ? f.graph.edges : [];
  const target = nodes.find(n => n.id === targetId);
  if (!target) return;
  selectedEdgeKey = null;
  selectedEdgeInfo = null;
  selectedEdgePresent = false;
  let card = findRenderedCardById(targetId);
  if (!card) {{
    const q = searchQuery.trim().toLowerCase();
    if (q && !nodeMatchesSearch(target, q, edges)) {{
      searchQuery = '';
      activeMatchIdx = -1;
      const inp = document.getElementById('graphSearchInput');
      if (inp) inp.value = '';
    }}
    if (activeCategories.size > 0 && !activeCategories.has(target.category)) {{
      activeCategories.clear();
    }}
    selectedNodeId = null;
    selectedNodeKey = null;
    renderGraph();
    card = findRenderedCardById(targetId);
  }}
  selectNode(target, card, true);
  if (card && isFocusableElement(card)) {{
    ensureCardInViewport(card);
    card.focus({{ preventScroll: true }});
  }} else {{
    const fallback = ['#clearSelectionBtn', '#tabInspector']
      .map(resolveFallbackTarget)
      .find(isFocusableElement);
    if (fallback) fallback.focus({{ preventScroll: true }});
  }}
}}

function renderJumpPillsHtml(relNodes, relClass, emptyText, edges) {{
  if (relNodes.length === 0) {{
    return `<span class="inspector-rel-empty">${{esc(emptyText)}}</span>`;
  }}
  return relNodes.map(target => {{
    const label = formatJumpPillLabel(target, edges);
    return `<button type="button" class="jump-pill ${{relClass}}" `
      + `data-target-id="${{esc(target.id)}}" `
      + `title="Jump to ${{esc(label)}}">${{esc(label)}}</button>`;
  }}).join('');
}}

function renderNodeRelItemsHtml(relNodes, relClass, emptyText, edges, node, edgesByPeerId) {{
  if (relNodes.length === 0) {{
    return `<span class="inspector-rel-empty">${{esc(emptyText)}}</span>`;
  }}
  return relNodes.map(target => {{
    const label = formatJumpPillLabel(target, edges);
    const jumpBtn = `<button type="button" class="jump-pill ${{relClass}}" `
      + `data-target-id="${{esc(target.id)}}" `
      + `title="Jump to ${{esc(label)}}">${{esc(label)}}</button>`;
    const peerEdges = edgesByPeerId ? (edgesByPeerId.get(target.id) || []) : [];
    if (peerEdges.length === 0) return jumpBtn;
    const fromNode = relClass === 'producer' ? target : node;
    const toNode = relClass === 'producer' ? node : target;
    const edgeBtns = peerEdges.map(edge => {{
      const edgeKey = makeEdgeKey(edge);
      const ssa = formatEdgeSsa(edge);
      const shortType = formatEdgePillType(edge.tensor_type);
      const edgeText = shortType || ssa || edgeKey;
      const fromName = fromNode ? fromNode.op_name : edge.from;
      const toName = toNode ? toNode.op_name : edge.to;
      const fullType = edge.tensor_type || '';
      const edgeDesc = ssa && fullType
        ? `${{ssa}} : ${{fullType}}`
        : (fullType || ssa || edgeKey);
      const ariaLabel = formatEdgeLabelAria(edgeText, edgeDesc, fromName, toName);
      return `<button type="button" class="inspector-edge-btn" `
        + `data-edge-key="${{esc(edgeKey)}}" `
        + `aria-label="${{esc(ariaLabel)}}" `
        + `title="${{esc(ariaLabel)}}">${{esc(edgeText)}}</button>`;
    }}).join('');
    return `<span class="inspector-rel-item">${{jumpBtn}}${{edgeBtns}}</span>`;
  }}).join('');
}}

function formatExternalSourceLabel(init) {{
  if (!init || !init.external_path) return null;
  const rawPath = String(init.external_path);
  const parts = rawPath.split(/[\\/]/);
  const fileName = parts[parts.length - 1] || rawPath;
  const offset = Number(init.external_offset);
  const length = Number(init.external_length);
  const offsetHex = Number.isFinite(offset) ? '0x' + offset.toString(16) : '';
  const shortText = offsetHex ? `${{fileName}} (offset ${{offsetHex}})` : fileName;
  const lenText = Number.isFinite(length) ? `, ${{formatBytes(length)}}` : '';
  const fullTitle = offsetHex
    ? `${{rawPath}} (offset ${{offsetHex}}${{lenText}})`
    : rawPath;
  return {{ shortText, fullTitle }};
}}

function renderInitializersHtml(initializers) {{
  if (!Array.isArray(initializers) || initializers.length === 0) return '';
  const cards = initializers.map(init => {{
    const shapeList = Array.isArray(init.shape) ? init.shape : [];
    const shapeStr = shapeList.length > 0 ? shapeList.join(' x ') : 'scalar';
    const hasElems = typeof init.num_elements === 'number' && Number.isFinite(init.num_elements);
    const elemsStr = hasElems ? ` (${{init.num_elements.toLocaleString()}} elems)` : '';
    const bytesNum = Number(init.storage_bytes);
    const byteLabel = formatBytes(bytesNum);
    const byteTitle = Number.isFinite(bytesNum)
      ? `${{bytesNum.toLocaleString()}} bytes`
      : byteLabel;
    const rows = [
      {{ k: 'Storage Dtype', v: init.storage_dtype || 'unknown' }},
      {{ k: 'Byte Size', v: byteLabel, title: byteTitle }},
      {{ k: 'Backing', v: init.backing || 'unknown' }}
    ];
    if (init.ggml_type) {{
      rows.push({{ k: 'GGML Type', v: init.ggml_type }});
    }}
    if (init.scale !== undefined && init.scale !== null && init.scale !== '') {{
      rows.push({{ k: 'Scale', v: String(init.scale) }});
    }}
    if (init.zero_point !== undefined && init.zero_point !== null) {{
      rows.push({{ k: 'Zero Point', v: String(init.zero_point) }});
    }}
    if (hasElems && init.num_elements > 0 && Number.isFinite(bytesNum) && bytesNum > 0) {{
      const f32Bytes = init.num_elements * 4;
      if (f32Bytes > bytesNum) {{
        const ratio = (f32Bytes / bytesNum).toFixed(1);
        rows.push({{ k: 'Compression', v: `${{ratio}}x vs f32`, accent: true }});
      }}
    }}
    const src = formatExternalSourceLabel(init);
    if (src) {{
      rows.push({{ k: 'Source', v: src.shortText, title: src.fullTitle }});
    }}
    const gridHtml = rows.map(r => {{
      const cls = r.accent ? 'inspector-init-v accent' : 'inspector-init-v';
      const titleAttr = r.title ? ` title="${{esc(r.title)}}"` : '';
      return `<div class="inspector-init-kv">`
        + `<span class="inspector-init-k">${{esc(r.k)}}</span>`
        + `<span class="${{cls}}"${{titleAttr}}>${{esc(r.v)}}</span>`
        + `</div>`;
    }}).join('');
    const samples = Array.isArray(init.sample_values) ? init.sample_values : [];
    const previewHtml = samples.length > 0
      ? `<details class="inspector-init-preview" open>`
        + `<summary>Sample Values (first ${{samples.length}})</summary>`
        + `<div class="inspector-init-values">[${{esc(samples.join(', '))}}]</div>`
        + `</details>`
      : '';
    return `
      <div class="inspector-init-card">
        <div class="inspector-init-head">
          <div class="inspector-init-key">${{esc(init.key || '')}}</div>
          <div class="inspector-init-shape">${{esc(shapeStr + elemsStr)}}</div>
        </div>
        <div class="inspector-init-grid">${{gridHtml}}</div>
        ${{previewHtml}}
      </div>
    `;
  }}).join('');
  return `
    <div class="inspector-initializers">
      <div class="inspector-section-title">Initializers (${{initializers.length}})</div>
      ${{cards}}
    </div>
  `;
}}

function selectNode(node, cardEl, shouldScroll) {{
  const f = FRAMES[currentIdx];
  const nodes = (f && f.graph && f.graph.nodes) ? f.graph.nodes : [];
  const edges = (f && f.graph && f.graph.edges) ? f.graph.edges : [];
  selectedEdgeKey = null;
  selectedEdgeInfo = null;
  selectedEdgePresent = false;
  selectedNodeId = node.id;
  selectedNodeKey = makeNodeKey(node, nodes, edges);

  clearNodeHighlights();
  if (cardEl) {{
    cardEl.classList.add('selected');
    cardEl.setAttribute('aria-pressed', 'true');
  }}

  const producerIds = new Set(edges.filter(e => e.to === node.id).map(e => e.from));
  const consumerIds = new Set(edges.filter(e => e.from === node.id).map(e => e.to));
  document.querySelectorAll('.node-card, .arg-chip').forEach(el => {{
    const nid = el.dataset.nodeId;
    if (!nid || nid === node.id) return;
    const tagHost = el.querySelector('.node-head') || el;
    if (producerIds.has(nid)) {{
      el.classList.add('is-producer');
      const tag = document.createElement('span');
      tag.className = 'rel-tag producer';
      tag.textContent = 'Producer';
      tagHost.appendChild(tag);
    }} else if (consumerIds.has(nid)) {{
      el.classList.add('is-consumer');
      const tag = document.createElement('span');
      tag.className = 'rel-tag consumer';
      tag.textContent = 'Consumer';
      tagHost.appendChild(tag);
    }}
  }});

  const nodeById = new Map();
  nodes.forEach(n => nodeById.set(n.id, n));
  const producerNodes = Array.from(producerIds)
    .map(id => nodeById.get(id))
    .filter(n => n && n.id !== node.id);
  const consumerNodes = Array.from(consumerIds)
    .map(id => nodeById.get(id))
    .filter(n => n && n.id !== node.id);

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
    const ssaName = raw ? (raw.startsWith('%') ? raw : '%' + raw) : `%${{i}}`;
    const ty = resTypes[i] || node.result_type || '()';
    resItems.push(`<code>${{esc(ssaName)}} : ${{esc(ty)}}</code>`);
  }}
  const resultsBlock = resItems.length > 0
    ? `<div class="inspector-row"><b>Results:</b> ${{resItems.join(', ')}}</div>`
    : `<div class="inspector-row">`
      + `<b>Result Type:</b> <code>${{esc(node.result_type || '()')}}</code></div>`;
  const targetRow = node.target_name
    ? `<div class="inspector-row"><b>Target:</b> <code>${{esc(node.target_name)}}</code></div>`
    : '';
  const incidentEdgesByKey = new Map();
  const producerEdgesById = new Map();
  const consumerEdgesById = new Map();
  const seenProducerKeys = new Set();
  const seenConsumerKeys = new Set();
  edges.forEach(e => {{
    const key = makeEdgeKey(e);
    if (e.to === node.id && e.from !== node.id && !seenProducerKeys.has(key)) {{
      seenProducerKeys.add(key);
      if (!producerEdgesById.has(e.from)) producerEdgesById.set(e.from, []);
      producerEdgesById.get(e.from).push(e);
      incidentEdgesByKey.set(key, e);
    }}
    if (e.from === node.id && e.to !== node.id && !seenConsumerKeys.has(key)) {{
      seenConsumerKeys.add(key);
      if (!consumerEdgesById.has(e.to)) consumerEdgesById.set(e.to, []);
      consumerEdgesById.get(e.to).push(e);
      incidentEdgesByKey.set(key, e);
    }}
  }});
  const producerPills = renderNodeRelItemsHtml(
    producerNodes,
    'producer',
    'None',
    edges,
    node,
    producerEdgesById
  );
  const emptyConsumerText = node.category === 'return' ? 'None' : 'None (dead op)';
  const consumerPills = renderNodeRelItemsHtml(
    consumerNodes,
    'consumer',
    emptyConsumerText,
    edges,
    node,
    consumerEdgesById
  );
  const ssa = getPrimarySsa(node, edges);
  const nodeLabel = ssa ? '%' + ssa : (node.label || node.op_name);
  const hiddenNoticeHtml = cardEl
    ? ''
    : `
      <div class="inspector-notice hidden-selection-notice">
        <span class="inspector-notice-text">
          <code>${{esc(nodeLabel)}}</code> is hidden by the current graph filter.
        </span>
        <button
          id="showHiddenNodeBtn"
          type="button"
          class="mini-btn inspector-notice-btn"
        >Show in graph</button>
      </div>
    `;
  const initializersHtml = renderInitializersHtml(node.initializers);
  const inspector = document.getElementById('inspector');
  inspector.innerHTML = `
    ${{hiddenNoticeHtml}}
    <div class="inspector-row">
      <b>Op:</b>
      <code>${{esc(node.op_name)}}</code>
      <span class="inspector-cat-badge">${{esc(node.category)}}</span>
      <code class="inspector-fn">@${{esc(fnName)}}</code>
    </div>
    ${{targetRow}}
    ${{resultsBlock}}
    <div class="inspector-rel-row">
      <span class="inspector-rel-label">Producers (${{producerNodes.length}})</span>
      ${{producerPills}}
    </div>
    <div class="inspector-rel-row">
      <span class="inspector-rel-label">Consumers (${{consumerNodes.length}})</span>
      ${{consumerPills}}
    </div>
    ${{initializersHtml}}
    <div class="inspector-attrs">${{attrs || fallback}}</div>
  `;
  const showBtn = document.getElementById('showHiddenNodeBtn');
  if (showBtn) {{
    showBtn.onclick = () => {{
      if (compactViewportQuery && compactViewportQuery.matches) {{
        setActiveCompactPane('graph', false);
      }}
      jumpToNodeById(node.id);
    }};
  }}
  inspector.querySelectorAll('.jump-pill[data-target-id]').forEach(btn => {{
    btn.onclick = () => jumpToNodeById(btn.dataset.targetId);
  }});
  inspector.querySelectorAll('.inspector-edge-btn[data-edge-key]').forEach(btn => {{
    btn.onclick = () => {{
      const edge = incidentEdgesByKey.get(btn.dataset.edgeKey);
      if (!edge) return;
      withFocusHandoff(
        btn,
        () => selectEdge(edge, true),
        ['#inspector .jump-pill', '#clearSelectionBtn', '#tabInspector']
      );
      ensureEdgeInViewport(edge);
    }};
  }});
  setClearBtnVisible(true);
  setInspectorCopyBtnVisible(true);
  highlightMlirForNode(node, edges, shouldScroll !== false);
  updateMlirActionBar();
  updateInspectorTabBadge(ssa ? '%' + ssa : (node.op_name || '1'));
  updateEdgeSelectionStyles();
  updateMinimapHighlights();
  scheduleEdgeOverlayUpdate();
}}

function makeEdgeKey(edge) {{
  return `${{edge.from}}->${{edge.to}}`;
}}

function formatEdgeSsa(edge) {{
  const raw = String((edge && edge.ssa_name) || '').trim();
  if (!raw) return '';
  return raw.startsWith('%') ? raw : '%' + raw;
}}

function formatEdgePillType(ty) {{
  const raw = String(ty || '').trim();
  if (!raw) return '';
  let formatted = raw;
  if (raw.startsWith('tensor<') && raw.endsWith('>')) {{
    const inner = raw.slice(7, -1).trim();
    let depth = 0;
    let topComma = -1;
    for (let i = 0; i < inner.length; i++) {{
      const ch = inner[i];
      if (ch === '<') depth++;
      else if (ch === '>' && depth > 0) depth--;
      else if (ch === ',' && depth === 0) {{
        topComma = i;
        break;
      }}
    }}
    const core = topComma >= 0 ? inner.slice(0, topComma).trim() : inner;
    const dims = [];
    let rest = core;
    while (true) {{
      const m = rest.match(/^(\d+|\?|\*)x/);
      if (!m) break;
      dims.push(m[1]);
      rest = rest.slice(m[0].length);
    }}
    if (dims.length > 0 && rest) {{
      let dtype = rest;
      const qm = dtype.match(/^!quant\.uniform<([^,>]+)/);
      if (qm) dtype = `quant<${{qm[1]}}>`;
      formatted = `${{dtype}}[${{dims.join(',')}}]`;
    }} else if (core) {{
      formatted = core;
    }}
  }}
  return truncateSvgText(formatted, EDGE_LABEL_MAX_CHARS);
}}

function formatEdgeLabelAria(pillText, tipText, prodName, consName) {{
  const label = String(pillText || '').trim();
  const detail = String(tipText || '').trim();
  if (!label) {{
    return detail
      ? `Edge ${{detail}} from ${{prodName}} to ${{consName}}`
      : `Edge from ${{prodName}} to ${{consName}}`;
  }}
  if (detail && detail !== label) {{
    return `${{label}}, edge ${{detail}} from ${{prodName}} to ${{consName}}`;
  }}
  return `${{label}}, edge from ${{prodName}} to ${{consName}}`;
}}

function findMatchingEdge(edgeKey, edgeInfo, edges) {{
  if (!edgeKey || !edgeInfo || !Array.isArray(edges)) return null;
  if (edgeInfo.ssa_name) {{
    return edges.find(
      e => makeEdgeKey(e) === edgeKey && e.ssa_name === edgeInfo.ssa_name
    ) || edges.find(
      e => e.ssa_name === edgeInfo.ssa_name
        && (e.from === edgeInfo.from || e.to === edgeInfo.to)
    ) || edges.find(e => e.ssa_name === edgeInfo.ssa_name) || null;
  }}
  return edges.find(e => makeEdgeKey(e) === edgeKey) || null;
}}

function showEdgeInGraph(edge) {{
  if (!edge) return;
  const f = FRAMES[currentIdx];
  const nodes = (f && f.graph && f.graph.nodes) ? f.graph.nodes : [];
  const edges = (f && f.graph && f.graph.edges) ? f.graph.edges : [];
  const endpoints = [
    nodes.find(n => n.id === edge.from),
    nodes.find(n => n.id === edge.to)
  ].filter(Boolean);
  const q = searchQuery.trim().toLowerCase();
  if (
    q
    && searchFilterOnly
    && endpoints.some(ep => !nodeMatchesSearch(ep, q, edges))
  ) {{
    searchQuery = '';
    activeMatchIdx = -1;
    const inp = document.getElementById('graphSearchInput');
    if (inp) inp.value = '';
  }}
  if (
    activeCategories.size > 0
    && endpoints.some(ep => !activeCategories.has(ep.category))
  ) {{
    activeCategories.clear();
  }}
  if (compactViewportQuery && compactViewportQuery.matches) {{
    setActiveCompactPane('graph', false);
  }}
  renderGraph();
  const matched = findMatchingEdge(makeEdgeKey(edge), edge, edges) || edge;
  selectEdge(matched, true);
  ensureEdgeInViewport(matched);
  const pill = findRenderedEdgeLabelByKey(makeEdgeKey(matched));
  if (pill && isFocusableElement(pill)) {{
    pill.focus({{ preventScroll: true }});
  }} else {{
    const fallback = ['#inspector .jump-pill', '#clearSelectionBtn', '#tabInspector']
      .map(resolveFallbackTarget)
      .find(isFocusableElement);
    if (fallback) fallback.focus({{ preventScroll: true }});
  }}
}}

function selectEdge(edge, shouldScroll) {{
  const f = FRAMES[currentIdx];
  const nodes = (f && f.graph && f.graph.nodes) ? f.graph.nodes : [];
  const edges = (f && f.graph && f.graph.edges) ? f.graph.edges : [];
  selectedNodeId = null;
  selectedNodeKey = null;
  selectedEdgeKey = makeEdgeKey(edge);
  selectedEdgeInfo = {{
    from: edge.from,
    to: edge.to,
    ssa_name: edge.ssa_name || '',
    tensor_type: edge.tensor_type || ''
  }};
  selectedEdgePresent = true;

  clearNodeHighlights();
  document.querySelectorAll('.node-card, .arg-chip').forEach(el => {{
    const nid = el.dataset.nodeId;
    if (!nid) return;
    const tagHost = el.querySelector('.node-head') || el;
    if (nid === edge.from) {{
      el.classList.add('is-producer');
      const tag = document.createElement('span');
      tag.className = 'rel-tag producer';
      tag.textContent = 'Producer';
      tagHost.appendChild(tag);
    }} else if (nid === edge.to) {{
      el.classList.add('is-consumer');
      const tag = document.createElement('span');
      tag.className = 'rel-tag consumer';
      tag.textContent = 'Consumer';
      tagHost.appendChild(tag);
    }}
  }});

  const nodeById = new Map();
  nodes.forEach(n => nodeById.set(n.id, n));
  const prodNode = nodeById.get(edge.from) || null;
  const consNode = nodeById.get(edge.to) || null;
  const ssa = formatEdgeSsa(edge);
  const fullType = edge.tensor_type || '()';
  const prodHtml = prodNode
    ? renderJumpPillsHtml([prodNode], 'producer', 'Unknown', edges)
    : `<span class="inspector-rel-empty">${{esc(edge.from)}}</span>`;
  const consHtml = consNode
    ? renderJumpPillsHtml([consNode], 'consumer', 'Unknown', edges)
    : `<span class="inspector-rel-empty">${{esc(edge.to)}}</span>`;
  const isEdgeVisible = Boolean(
    findRenderedCardById(edge.from) && findRenderedCardById(edge.to)
  );
  const edgeLabel = ssa || selectedEdgeKey;
  const hiddenNoticeHtml = isEdgeVisible
    ? ''
    : `
      <div class="inspector-notice hidden-selection-notice">
        <span class="inspector-notice-text">
          Edge <code>${{esc(edgeLabel)}}</code> is hidden by the current graph filter.
        </span>
        <button
          id="showHiddenEdgeBtn"
          type="button"
          class="mini-btn inspector-notice-btn"
        >Show in graph</button>
      </div>
    `;

  const inspector = document.getElementById('inspector');
  inspector.innerHTML = `
    ${{hiddenNoticeHtml}}
    <div class="inspector-edge-header">
      <span class="inspector-edge-badge">Tensor Edge</span>
      <code class="inspector-edge-ssa">${{esc(ssa ? 'SSA ' + ssa : 'Edge')}}</code>
    </div>
    <div class="inspector-type-box">
      <div class="inspector-type-label">Full Type</div>
      <code class="inspector-type-val">${{esc(fullType)}}</code>
    </div>
    <div class="inspector-edge-endpoint">
      <span class="inspector-rel-label">Producer</span>
      ${{prodHtml}}
    </div>
    <div class="inspector-edge-endpoint">
      <span class="inspector-rel-label">Consumer</span>
      ${{consHtml}}
    </div>
  `;
  const showEdgeBtn = document.getElementById('showHiddenEdgeBtn');
  if (showEdgeBtn) {{
    showEdgeBtn.onclick = () => showEdgeInGraph(edge);
  }}
  inspector.querySelectorAll('.jump-pill[data-target-id]').forEach(btn => {{
    btn.onclick = () => jumpToNodeById(btn.dataset.targetId);
  }});
  setClearBtnVisible(true);
  setInspectorCopyBtnVisible(false);
  highlightMlirForNode(prodNode, edges, shouldScroll !== false);
  updateMlirActionBar();
  updateInspectorTabBadge(ssa || 'Edge');
  updateEdgeSelectionStyles();
}}

function renderLegend(counts) {{
  const legend = document.createElement('div');
  legend.className = 'legend';
  legend.setAttribute('role', 'group');
  legend.setAttribute('aria-label', 'Operation category filters');
  const hasActive = activeCategories.size > 0;
  CATEGORIES.forEach(([cls, label]) => {{
    const btn = document.createElement('button');
    btn.type = 'button';
    const isSelected = activeCategories.has(cls);
    const count = counts ? (counts.get(cls) || 0) : 0;
    btn.className = 'legend-chip' + (hasActive && !isSelected ? ' dimmed' : '');
    btn.dataset.cat = cls;
    btn.setAttribute('aria-pressed', isSelected ? 'true' : 'false');
    btn.innerHTML = `
      <span class="legend-swatch cat-${{cls}}"></span>
      <span>${{label}}</span>
      <span class="legend-chip-count">${{count}}</span>
    `;
    btn.onclick = () => {{
      if (activeCategories.has(cls)) activeCategories.delete(cls);
      else activeCategories.add(cls);
      activeMatchIdx = -1;
      renderGraph();
      const nextChip = document.querySelector(
        '#legendHost .legend-chip[data-cat="' + cls + '"]'
      );
      if (nextChip) nextChip.focus();
    }};
    legend.appendChild(btn);
  }});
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

function formatEdgeInputLabel(edge, nodeById) {{
  if (edge.ssa_name) {{
    return edge.ssa_name.startsWith('%') ? edge.ssa_name : '%' + edge.ssa_name;
  }}
  const src = nodeById.get(edge.from);
  return src ? (src.label || src.op_name) : edge.from;
}}

function formatCompactType(ty) {{
  const raw = String(ty || '()').trim();
  if (raw.startsWith('tensor<') && raw.endsWith('>')) {{
    return raw.slice(7, -1);
  }}
  return raw;
}}

function computeTopologicalRanks(opNodes, edges) {{
  if (opNodes.length === 0) return [];
  const opIndex = new Map();
  const preds = new Map();
  const succs = new Map();
  const inDeg = new Map();
  const rank = new Map();
  opNodes.forEach((n, i) => {{
    opIndex.set(n.id, i);
    preds.set(n.id, new Set());
    succs.set(n.id, new Set());
    inDeg.set(n.id, 0);
    rank.set(n.id, 0);
  }});
  edges.forEach(e => {{
    if (!opIndex.has(e.from) || !opIndex.has(e.to) || e.from === e.to) return;
    const s = succs.get(e.from);
    if (!s.has(e.to)) {{
      s.add(e.to);
      preds.get(e.to).add(e.from);
      inDeg.set(e.to, inDeg.get(e.to) + 1);
    }}
  }});
  const queue = [];
  opNodes.forEach(n => {{
    if (inDeg.get(n.id) === 0) queue.push(n.id);
  }});
  const visited = new Set();
  let head = 0;
  let maxVisitedRank = -1;
  while (head < queue.length) {{
    const id = queue[head++];
    visited.add(id);
    const r = rank.get(id);
    if (r > maxVisitedRank) maxVisitedRank = r;
    succs.get(id).forEach(nextId => {{
      if (r + 1 > rank.get(nextId)) rank.set(nextId, r + 1);
      const deg = inDeg.get(nextId) - 1;
      inDeg.set(nextId, deg);
      if (deg === 0) queue.push(nextId);
    }});
  }}
  if (visited.size < opNodes.length) {{
    const fallbackRank = maxVisitedRank + 1;
    opNodes.forEach(n => {{
      if (visited.has(n.id)) return;
      let predMax = -1;
      preds.get(n.id).forEach(p => {{
        if (visited.has(p) && rank.get(p) > predMax) predMax = rank.get(p);
      }});
      rank.set(n.id, predMax >= 0 ? predMax + 1 : fallbackRank);
    }});
  }}
  const buckets = new Map();
  opNodes.forEach(n => {{
    const r = rank.get(n.id) || 0;
    if (!buckets.has(r)) buckets.set(r, []);
    buckets.get(r).push(n);
  }});
  return Array.from(buckets.keys())
    .sort((a, b) => a - b)
    .map(r => buckets.get(r));
}}

function getVisibleFrameIndices() {{
  const indices = [];
  for (let i = 0; i < FRAMES.length; i++) {{
    if (!changedOnly || i === 0 || FRAMES[i].changed === true) {{
      indices.push(i);
    }}
  }}
  return indices;
}}

function findNearestVisibleIndex(visible, targetIdx) {{
  if (visible.length === 0) return null;
  if (visible.includes(targetIdx)) return targetIdx;
  let nearestPreceding = null;
  for (const idx of visible) {{
    if (idx < targetIdx) {{
      nearestPreceding = idx;
    }} else {{
      break;
    }}
  }}
  return nearestPreceding !== null ? nearestPreceding : visible[0];
}}

function stepVisible(delta) {{
  const visible = getVisibleFrameIndices();
  if (visible.length === 0) return;
  const pos = visible.indexOf(currentIdx);
  if (pos === -1) {{
    const snap = findNearestVisibleIndex(visible, currentIdx);
    if (snap !== null) selectStep(snap);
    return;
  }}
  const nextPos = pos + delta;
  if (nextPos < 0 || nextPos >= visible.length) return;
  selectStep(visible[nextPos]);
}}

function updateChangedOnlyButton() {{
  const changedBtn = document.getElementById('changedOnlyBtn');
  if (!changedBtn) return;
  changedBtn.setAttribute('aria-pressed', changedOnly ? 'true' : 'false');
  const labelEl = document.getElementById('changedOnlyLabel');
  const changedCount = FRAMES.filter((f, i) => i > 0 && f.changed === true).length;
  const totalPasses = Math.max(0, FRAMES.length - 1);
  const labelText = `Changed only (${{changedCount}}/${{totalPasses}})`;
  if (labelEl) {{
    labelEl.textContent = labelText;
  }}
}}

function selectStep(idx) {{
  if (FRAMES.length === 0) {{
    currentIdx = 0;
    selectedNodeId = null;
    resetInspector();
    renderSidebar();
    renderMain();
    return;
  }}
  currentIdx = Math.max(0, Math.min(FRAMES.length - 1, idx));
  activeMatchIdx = -1;
  hoveredEdgeKey = null;
  renderSidebar();
  renderMain();
}}

function renderSidebar() {{
  const sb = document.getElementById('sidebarList');
  updateChangedOnlyButton();
  const activeEl = document.activeElement;
  const wasResetBtn = Boolean(activeEl && activeEl.id === 'showAllPassesBtn');
  const hadSidebarFocus = !wasResetBtn && sb.contains(activeEl);
  sb.innerHTML = '';
  let activeBtn = null;
  const visibleIndices = getVisibleFrameIndices();
  visibleIndices.forEach(idx => {{
    const f = FRAMES[idx];
    const btn = document.createElement('button');
    const isActive = idx === currentIdx;
    btn.type = 'button';
    btn.className = 'step-item' + (isActive ? ' active' : '');
    if (isActive) {{
      btn.setAttribute('aria-current', 'step');
      activeBtn = btn;
    }}
    btn.onclick = () => selectStep(idx);
    const isBaseline = idx === 0;
    let badgesHtml = '';
    if (isBaseline) {{
      const pinnedHtml = changedOnly ? '<span class="badge pinned">PINNED</span>' : '';
      badgesHtml = `<span class="badge baseline">BASELINE</span>${{pinnedHtml}}`;
    }} else {{
      const presetHtml = f.preset
        ? `<span class="badge preset" title="From preset ${{esc(f.preset)}}">`
          + `${{esc(f.preset)}}</span>`
        : '';
      const statusCls = f.changed ? 'changed' : '';
      const statusTxt = f.changed ? 'CHANGED' : 'NO-OP';
      badgesHtml = `
        ${{presetHtml}}
        <span class="badge ${{statusCls}}">${{statusTxt}}</span>
        <span class="badge">-${{f.ops_removed}}</span>
        <span class="badge">~${{f.ops_modified}}</span>
        <span class="badge">+${{f.ops_created}}</span>
      `;
    }}
    btn.innerHTML = `
      <span class="step-title">
        <span>#${{f.step_index}} ${{esc(f.pass_name)}}</span>
        <span>${{f.graph.nodes.length}} nodes</span>
      </span>
      <span class="badges">${{badgesHtml}}</span>
    `;
    sb.appendChild(btn);
  }});
  if (changedOnly && FRAMES.length > 1 && visibleIndices.length <= 1) {{
    const empty = document.createElement('div');
    empty.className = 'sidebar-empty';
    empty.setAttribute('role', 'status');
    const msg = document.createElement('div');
    msg.textContent = 'No passes modified the IR.';
    const resetBtn = document.createElement('button');
    resetBtn.id = 'showAllPassesBtn';
    resetBtn.type = 'button';
    resetBtn.className = 'mini-btn sidebar-reset-btn';
    resetBtn.textContent = 'Show all passes';
    resetBtn.onclick = () => {{
      withFocusHandoff(
        resetBtn,
        () => {{
          changedOnly = false;
          renderSidebar();
          renderMain();
        }},
        ['#changedOnlyBtn', '#sidebarList .step-item.active']
      );
    }};
    empty.appendChild(msg);
    empty.appendChild(resetBtn);
    sb.appendChild(empty);
  }}
  if (hadSidebarFocus && activeBtn) activeBtn.focus();
}}

function nodeMatchesSearch(n, q, edges) {{
  if (!q) return true;
  const hay = [
    n.op_name,
    n.label,
    n.category,
    n.result_type,
    n.function_name,
    n.target_name
  ];
  if (Array.isArray(n.result_names)) {{
    n.result_names.forEach(r => {{
      if (r) {{
        const clean = String(r).replace(/^%/, '');
        hay.push('%' + clean, clean);
      }}
    }});
  }}
  if (n.attributes && typeof n.attributes === 'object') {{
    Object.entries(n.attributes).forEach(([k, v]) => {{
      hay.push(k, v);
    }});
  }}
  if (Array.isArray(n.initializers)) {{
    n.initializers.forEach(init => {{
      if (!init) return;
      hay.push(
        init.key,
        init.storage_dtype,
        init.backing,
        init.ggml_type,
        init.external_path
      );
    }});
  }}
  edges.forEach(e => {{
    if (e.from === n.id || e.to === n.id) {{
      if (e.ssa_name) hay.push('%' + e.ssa_name, e.ssa_name);
      if (e.tensor_type) hay.push(e.tensor_type);
    }}
  }});
  return hay.some(v => String(v || '').toLowerCase().includes(q));
}}

function renderGraph(debounceCount = false) {{
  const canvas = document.getElementById('canvasContent');
  const legendHost = document.getElementById('legendHost');
  const f = FRAMES[currentIdx];
  const nodes = (f && f.graph && f.graph.nodes) ? f.graph.nodes : [];
  const edges = (f && f.graph && f.graph.edges) ? f.graph.edges : [];
  hoveredEdgeKey = null;

  const q = searchQuery.trim().toLowerCase();
  const hasQuery = q.length > 0;
  const searchMatched = nodes.filter(n => nodeMatchesSearch(n, q, edges));
  const catCounts = new Map();
  searchMatched.forEach(n => {{
    catCounts.set(n.category, (catCounts.get(n.category) || 0) + 1);
  }});
  legendHost.innerHTML = '';
  legendHost.appendChild(renderLegend(catCounts));

  const categoryVisible = nodes.filter(n => {{
    return activeCategories.size === 0 || activeCategories.has(n.category);
  }});
  const matchedNodes = hasQuery
    ? categoryVisible.filter(n => nodeMatchesSearch(n, q, edges))
    : [];
  const matchIdSet = new Set(matchedNodes.map(n => n.id));
  const renderedNodes = (hasQuery && searchFilterOnly)
    ? matchedNodes
    : categoryVisible;

  canvas.innerHTML = '';
  if (nodes.length === 0) {{
    searchMatchIds = [];
    activeMatchIdx = -1;
    updateGraphMatchCount(
      formatGraphMatchCount(0, 0, activeMatchIdx, 0, hasQuery),
      Boolean(debounceCount)
    );
    syncSearchControls();
    syncZeroMatchBanner(false, '', 0, 0);
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    empty.textContent = 'No graph operations in this pass step.';
    showGraphOverlay(empty);
    reconcileSelectionAfterGraphRender(f, nodes, edges, new Map());
    syncExportButtonsState(false);
    return;
  }}

  if (renderedNodes.length === 0) {{
    searchMatchIds = [];
    activeMatchIdx = -1;
    updateGraphMatchCount(
      formatGraphMatchCount(0, nodes.length, activeMatchIdx, 0, hasQuery),
      Boolean(debounceCount)
    );
    syncSearchControls();
    syncZeroMatchBanner(false, '', 0, 0);
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    empty.innerHTML = '<div>No matching nodes for current filter.</div>';
    const clr = document.createElement('button');
    clr.id = 'clearFiltersBtn';
    clr.type = 'button';
    clr.className = 'mini-btn';
    clr.style.marginTop = '10px';
    clr.textContent = 'Clear filters';
    clr.onclick = () => {{
      withFocusHandoff(
        clr,
        () => {{
          searchQuery = '';
          searchFilterOnly = false;
          activeMatchIdx = -1;
          searchMatchIds = [];
          activeCategories.clear();
          const inp = document.getElementById('graphSearchInput');
          if (inp) inp.value = '';
          syncSearchControls();
          renderGraph();
          fitGraphToViewport();
        }},
        ['#graphSearchInput', '#changedOnlyBtn']
      );
    }};
    empty.appendChild(clr);
    showGraphOverlay(empty);
    reconcileSelectionAfterGraphRender(f, nodes, edges, new Map());
    syncExportButtonsState(false);
    return;
  }}

  clearGraphOverlay();

  const nodeById = new Map();
  nodes.forEach(n => nodeById.set(n.id, n));
  const cardById = new Map();
  const orderedMatchIds = [];

  const groups = [];
  const groupByName = new Map();
  renderedNodes.forEach(n => {{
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
    body.dataset.fnIndex = String(idx);

    const argNodes = grp.nodes.filter(n => n.category === 'arg');
    const opNodes = grp.nodes.filter(n => n.category !== 'arg');

    if (argNodes.length > 0) {{
      const strip = document.createElement('div');
      strip.className = 'inputs-strip';
      const stripHdr = document.createElement('div');
      stripHdr.className = 'inputs-strip-header';
      stripHdr.textContent = `Inputs (${{argNodes.length}})`;
      strip.appendChild(stripHdr);

      const chipList = document.createElement('div');
      chipList.className = 'inputs-chip-list';
      argNodes.forEach(n => {{
        const chip = document.createElement('button');
        chip.type = 'button';
        const isMatch = hasQuery && matchIdSet.has(n.id);
        const searchCls = hasQuery
          ? (isMatch ? ' search-match' : ' search-dimmed')
          : '';
        if (isMatch) orderedMatchIds.push(n.id);
        chip.className = `arg-chip cat-arg${{searchCls}}`;
        chip.dataset.nodeId = n.id;
        chip.setAttribute('aria-pressed', 'false');
        const resNames = Array.isArray(n.result_names) ? n.result_names : [];
        const ssaText = resNames[0] || n.label || n.id;
        const fullTy = n.result_type || '()';
        chip.title = `${{ssaText}} : ${{fullTy}}`;
        chip.innerHTML = `
          <span class="arg-chip-ssa">${{esc(ssaText)}}</span>
          <span class="arg-chip-ty">${{esc(formatCompactType(fullTy))}}</span>
        `;
        chip.onclick = () => {{
          if (selectedNodeId === n.id) {{
            clearSelection();
          }} else {{
            selectNode(n, chip, true);
          }}
        }};
        cardById.set(n.id, chip);
        chipList.appendChild(chip);
      }});
      strip.appendChild(chipList);
      body.appendChild(strip);
    }}

    if (opNodes.length > 0) {{
      const rankRows = document.createElement('div');
      rankRows.className = 'rank-rows';
      const rows = computeTopologicalRanks(opNodes, edges);
      rows.forEach((rowNodes, rankIdx) => {{
        const rowEl = document.createElement('div');
        rowEl.className = 'rank-row';
        rowEl.dataset.rank = String(rankIdx);

        rowNodes.forEach(n => {{
          const incoming = edges.filter(e => e.to === n.id);
          let inputsHtml = '';
          if (incoming.length > 0) {{
            const seen = new Set();
            const inputLabels = [];
            incoming.forEach(e => {{
              const lbl = formatEdgeInputLabel(e, nodeById);
              if (!seen.has(lbl)) {{
                seen.add(lbl);
                inputLabels.push(lbl);
              }}
            }});
            const fullTitle = incoming
              .map(e => formatEdgeSource(e, nodeById))
              .join(' | ');
            inputsHtml = `
              <span class="node-inputs">
                <span class="node-input-pill" title="${{esc(fullTitle)}}">`
                  + `&#8592; ${{esc(inputLabels.join(', '))}}</span>
              </span>
            `;
          }}
          const card = document.createElement('button');
          card.type = 'button';
          const isMatch = hasQuery && matchIdSet.has(n.id);
          const searchCls = hasQuery
            ? (isMatch ? ' search-match' : ' search-dimmed')
            : '';
          if (isMatch) orderedMatchIds.push(n.id);
          card.className = `node-card cat-${{esc(n.category)}}${{searchCls}}`;
          card.dataset.nodeId = n.id;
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
              <span class="node-main">
                <span class="node-op-row">
                  <span class="node-op">${{esc(n.op_name)}}</span>
                  ${{targetHtml}}
                </span>
                <span class="node-ty">${{esc(tyText)}}</span>
              </span>
              ${{inputsHtml}}
            </span>
          `;
          card.onclick = () => {{
            if (selectedNodeId === n.id) {{
              clearSelection();
            }} else {{
              selectNode(n, card, true);
            }}
          }};
          cardById.set(n.id, card);
          rowEl.appendChild(card);
        }});

        rankRows.appendChild(rowEl);
      }});
      body.appendChild(rankRows);
    }}

    section.appendChild(body);
    canvas.appendChild(section);
  }});

  searchMatchIds = orderedMatchIds;
  if (!hasQuery || searchMatchIds.length === 0) {{
    activeMatchIdx = -1;
  }} else if (activeMatchIdx < 0 || activeMatchIdx >= searchMatchIds.length) {{
    activeMatchIdx = 0;
  }}
  if (activeMatchIdx >= 0) {{
    const activeCard = cardById.get(searchMatchIds[activeMatchIdx]);
    if (activeCard) activeCard.classList.add('search-active-match');
  }}
  updateGraphMatchCount(
    formatGraphMatchCount(
      renderedNodes.length,
      nodes.length,
      activeMatchIdx,
      searchMatchIds.length,
      hasQuery
    ),
    Boolean(debounceCount)
  );
  syncSearchControls();
  syncZeroMatchBanner(
    hasQuery,
    searchQuery.trim(),
    searchMatchIds.length,
    renderedNodes.length,
    Boolean(debounceCount)
  );

  reconcileSelectionAfterGraphRender(f, nodes, edges, cardById);
  syncExportButtonsState(true);
  ensureGraphVisibleInViewport();
  renderEdgeOverlays();
  scheduleEdgeOverlayUpdate();
}}

function isGraphOverlayActive() {{
  const overlay = document.getElementById('graphOverlay');
  return Boolean(overlay && !overlay.hidden);
}}

function showGraphOverlay(content) {{
  const overlay = document.getElementById('graphOverlay');
  const stage = document.getElementById('graphStage');
  const vp = document.getElementById('graphViewport');
  const shell = document.getElementById('graphViewportShell');
  if (overlay) {{
    overlay.innerHTML = '';
    if (content) overlay.appendChild(content);
    overlay.hidden = false;
  }}
  if (stage) stage.hidden = true;
  if (vp) vp.classList.add('has-overlay');
  if (shell) shell.classList.add('has-overlay');
}}

function clearGraphOverlay() {{
  const overlay = document.getElementById('graphOverlay');
  const stage = document.getElementById('graphStage');
  const vp = document.getElementById('graphViewport');
  const shell = document.getElementById('graphViewportShell');
  if (overlay) {{
    overlay.innerHTML = '';
    overlay.hidden = true;
  }}
  if (stage) stage.hidden = false;
  if (vp) vp.classList.remove('has-overlay');
  if (shell) shell.classList.remove('has-overlay');
}}

function ensureGraphVisibleInViewport() {{
  const vp = document.getElementById('graphViewport');
  const canvas = document.getElementById('canvasContent');
  if (!vp || !canvas || isGraphOverlayActive()) return false;
  const vpRect = vp.getBoundingClientRect();
  if (vpRect.width <= 0 || vpRect.height <= 0) return false;

  const margin = 24;
  const padX = vpRect.width > margin * 2 ? margin : 0;
  const padY = vpRect.height > margin * 2 ? margin : 0;
  const visLeft = vpRect.left + padX;
  const visRight = vpRect.right - padX;
  const visTop = vpRect.top + padY;
  const visBottom = vpRect.bottom - padY;

  const items = canvas.querySelectorAll('.node-card, .arg-chip');
  const targets = items.length > 0 ? items : [canvas];
  let hasVisible = false;
  targets.forEach(el => {{
    if (hasVisible) return;
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    if (r.right > visLeft && r.left < visRight
      && r.bottom > visTop && r.top < visBottom) {{
      hasVisible = true;
    }}
  }});
  if (hasVisible) return false;
  fitGraphToViewport();
  return true;
}}

function clampZoom(val) {{
  return Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, val));
}}

function applyViewportTransform() {{
  const stage = document.getElementById('graphStage');
  if (stage) {{
    stage.style.transform = `translate(${{panX}}px, ${{panY}}px) scale(${{zoomScale}})`;
  }}
  const lbl = document.getElementById('zoomLevelLabel');
  if (lbl) {{
    lbl.textContent = `${{Math.round(zoomScale * 100)}}%`;
  }}
  const belowMinZoom = zoomScale < EDGE_LABEL_MIN_ZOOM;
  syncEdgeLabelsToggleTitle();
  if (showEdgeLabels && belowMinZoom !== lastEdgeLabelBelowMinZoom) {{
    updateEdgeLabelVisibility();
  }}
  updateMinimapViewport();
}}

function zoomAroundPoint(nextScale, viewX, viewY) {{
  const clamped = clampZoom(nextScale);
  if (Math.abs(clamped - zoomScale) < 0.0005) return;
  const worldX = (viewX - panX) / zoomScale;
  const worldY = (viewY - panY) / zoomScale;
  zoomScale = clamped;
  panX = viewX - worldX * zoomScale;
  panY = viewY - worldY * zoomScale;
  applyViewportTransform();
}}

function zoomByFactor(factor) {{
  if (isGraphOverlayActive()) return;
  const vp = document.getElementById('graphViewport');
  if (!vp) {{
    zoomScale = clampZoom(zoomScale * factor);
    applyViewportTransform();
    return;
  }}
  const rect = vp.getBoundingClientRect();
  zoomAroundPoint(zoomScale * factor, rect.width / 2, rect.height / 2);
}}

function measureGraphContentBounds() {{
  const stage = document.getElementById('graphStage');
  const canvas = document.getElementById('canvasContent');
  const fallbackW = stage
    ? Math.max(1, stage.scrollWidth, stage.offsetWidth)
    : 1;
  const fallbackH = stage
    ? Math.max(1, stage.scrollHeight, stage.offsetHeight)
    : 1;
  const fallback = {{
    x: 0,
    y: 0,
    width: fallbackW,
    height: fallbackH,
    hasContent: false
  }};
  if (!stage || !canvas) return fallback;
  const stRect = stage.getBoundingClientRect();
  if (stRect.width <= 0 || stRect.height <= 0) return fallback;
  const safeZoom = Math.max(MIN_ZOOM, zoomScale || 1);
  const sx = stage.offsetWidth > 0 ? stRect.width / stage.offsetWidth : safeZoom;
  const sy = stage.offsetHeight > 0 ? stRect.height / stage.offsetHeight : safeZoom;
  const items = canvas.querySelectorAll('.fn-section, .node-card, .arg-chip');
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  items.forEach(el => {{
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    const left = (r.left - stRect.left) / sx;
    const top = (r.top - stRect.top) / sy;
    const right = (r.right - stRect.left) / sx;
    const bottom = (r.bottom - stRect.top) / sy;
    if (left < minX) minX = left;
    if (top < minY) minY = top;
    if (right > maxX) maxX = right;
    if (bottom > maxY) maxY = bottom;
  }});
  if (!Number.isFinite(minX) || !Number.isFinite(minY)) return fallback;
  return {{
    x: minX,
    y: minY,
    width: Math.max(1, maxX - minX),
    height: Math.max(1, maxY - minY),
    hasContent: true
  }};
}}

function fitGraphToViewport() {{
  if (isGraphOverlayActive()) return;
  const vp = document.getElementById('graphViewport');
  const stage = document.getElementById('graphStage');
  if (!vp || !stage) {{
    zoomScale = 1;
    panX = 0;
    panY = 0;
    applyViewportTransform();
    return;
  }}
  vp.scrollLeft = 0;
  vp.scrollTop = 0;
  const vpRect = vp.getBoundingClientRect();
  const bounds = measureGraphContentBounds();
  const cw = Math.max(1, bounds.width);
  const ch = Math.max(1, bounds.height);
  const pad = 16;
  const availW = Math.max(60, vpRect.width - pad * 2);
  const availH = Math.max(60, vpRect.height - pad * 2);
  zoomScale = clampZoom(Math.min(availW / cw, availH / ch, 1));
  const scaledW = cw * zoomScale;
  const scaledH = ch * zoomScale;
  panX = Math.round((vpRect.width - scaledW) / 2 - bounds.x * zoomScale);
  const targetTop = scaledH < availH
    ? (vpRect.height - scaledH) / 2
    : pad;
  panY = Math.round(targetTop - bounds.y * zoomScale);
  applyViewportTransform();
}}

function resetViewport() {{
  if (isGraphOverlayActive()) return;
  const vp = document.getElementById('graphViewport');
  const stage = document.getElementById('graphStage');
  zoomScale = 1;
  if (vp && stage) {{
    vp.scrollLeft = 0;
    vp.scrollTop = 0;
    const vpRect = vp.getBoundingClientRect();
    const bounds = measureGraphContentBounds();
    const pad = 16;
    if (isHorizontalLayoutActive() && bounds.hasContent) {{
      const availW = Math.max(60, vpRect.width - pad * 2);
      const availH = Math.max(60, vpRect.height - pad * 2);
      panX = bounds.width > availW
        ? Math.round(pad - bounds.x)
        : Math.round((vpRect.width - bounds.width) / 2 - bounds.x);
      const targetTop = bounds.height < availH
        ? (vpRect.height - bounds.height) / 2
        : pad;
      panY = Math.round(targetTop - bounds.y);
    }} else {{
      const centerX = bounds.x + bounds.width / 2;
      panX = vpRect.width > 0 ? Math.round(vpRect.width / 2 - centerX) : 0;
      panY = bounds.hasContent ? Math.round(pad - bounds.y) : 0;
    }}
  }} else {{
    panX = 0;
    panY = 0;
  }}
  applyViewportTransform();
}}

function frameHorizontalViewport() {{
  if (isGraphOverlayActive()) return;
  const vp = document.getElementById('graphViewport');
  const stage = document.getElementById('graphStage');
  if (!vp || !stage) {{
    resetViewport();
    return;
  }}
  vp.scrollLeft = 0;
  vp.scrollTop = 0;
  const vpRect = vp.getBoundingClientRect();
  const bounds = measureGraphContentBounds();
  const cw = Math.max(1, bounds.width);
  const ch = Math.max(1, bounds.height);
  const pad = 16;
  const availW = Math.max(60, vpRect.width - pad * 2);
  const availH = Math.max(60, vpRect.height - pad * 2);
  const fitScale = clampZoom(Math.min(availW / cw, availH / ch, 1));
  zoomScale = fitScale < EDGE_LABEL_MIN_ZOOM
    ? clampZoom(Math.max(fitScale, HORIZONTAL_INITIAL_MIN_ZOOM))
    : fitScale;
  const scaledW = cw * zoomScale;
  const scaledH = ch * zoomScale;
  panX = scaledW > availW
    ? Math.round(pad - bounds.x * zoomScale)
    : Math.round((vpRect.width - scaledW) / 2 - bounds.x * zoomScale);
  const targetTop = scaledH < availH
    ? (vpRect.height - scaledH) / 2
    : pad;
  panY = Math.round(targetTop - bounds.y * zoomScale);
  applyViewportTransform();
}}

function frameInitialViewport() {{
  if (isGraphOverlayActive()) return;
  if (isHorizontalLayoutActive()) {{
    frameHorizontalViewport();
    return;
  }}
  const vp = document.getElementById('graphViewport');
  const stage = document.getElementById('graphStage');
  if (!vp || !stage) {{
    resetViewport();
    return;
  }}
  vp.scrollLeft = 0;
  vp.scrollTop = 0;
  const vpRect = vp.getBoundingClientRect();
  const bounds = measureGraphContentBounds();
  const pad = 16;
  const availW = Math.max(60, vpRect.width - pad * 2);
  zoomScale = bounds.hasContent && bounds.width > availW
    ? clampZoom(availW / bounds.width)
    : 1;
  const scaledW = bounds.width * zoomScale;
  panX = vpRect.width > 0
    ? Math.round((vpRect.width - scaledW) / 2 - bounds.x * zoomScale)
    : 0;
  panY = bounds.hasContent
    ? Math.round(pad - bounds.y * zoomScale)
    : 0;
  applyViewportTransform();
}}

function panBy(dx, dy) {{
  if (isGraphOverlayActive()) return;
  panX += dx;
  panY += dy;
  applyViewportTransform();
}}

function getVisibleMinimapObstacle(pad) {{
  const mm = document.getElementById('graphMinimap');
  if (!mm) return null;
  const style = window.getComputedStyle ? window.getComputedStyle(mm) : null;
  if (style && (style.display === 'none' || style.visibility === 'hidden')) {{
    return null;
  }}
  const rect = mm.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  return {{
    left: rect.left - pad,
    right: rect.right + pad,
    top: rect.top - pad,
    bottom: rect.bottom + pad
  }};
}}

function rectsIntersect(a, b) {{
  return a.right > b.left && a.left < b.right
    && a.bottom > b.top && a.top < b.bottom;
}}

function ensureRectInViewportSafeArea(vp, targetRect) {{
  if (!vp || !targetRect) return;
  let rect = targetRect;
  let hadDesktopScroll = false;
  if (!isCompactViewport() && (vp.scrollLeft !== 0 || vp.scrollTop !== 0)) {{
    const prevLeft = vp.scrollLeft;
    const prevTop = vp.scrollTop;
    vp.scrollLeft = 0;
    vp.scrollTop = 0;
    hadDesktopScroll = true;
    rect = {{
      left: targetRect.left + prevLeft,
      right: targetRect.right + prevLeft,
      top: targetRect.top + prevTop,
      bottom: targetRect.bottom + prevTop,
      width: targetRect.width,
      height: targetRect.height
    }};
  }}
  const vpRect = vp.getBoundingClientRect();
  if (vpRect.width <= 0 || vpRect.height <= 0) return;
  if (rect.width <= 0 || rect.height <= 0) return;
  const margin = 24;
  const safeLeft = vpRect.left + margin;
  const safeRight = vpRect.right - margin;
  const safeTop = vpRect.top + margin;
  const safeBottom = vpRect.bottom - margin;
  const outX = rect.left < safeLeft || rect.right > safeRight;
  const outY = rect.top < safeTop || rect.bottom > safeBottom;
  const minimapObs = getVisibleMinimapObstacle(12);
  const hitsMinimap = Boolean(minimapObs && rectsIntersect(rect, minimapObs));
  if (!outX && !outY && !hitsMinimap) {{
    if (hadDesktopScroll) updateMinimapViewport();
    return;
  }}

  let dx = 0;
  let dy = 0;
  const targetCx = rect.left + rect.width / 2;
  const targetCy = rect.top + rect.height / 2;
  const vpCx = vpRect.left + vpRect.width / 2;
  const vpCy = vpRect.top + vpRect.height / 2;
  if (outX) {{
    dx = rect.width > (safeRight - safeLeft)
      ? safeLeft - rect.left
      : vpCx - targetCx;
  }}
  if (outY) {{
    dy = rect.height > (safeBottom - safeTop)
      ? safeTop - rect.top
      : vpCy - targetCy;
  }}

  if (minimapObs) {{
    const nextRect = {{
      left: rect.left + dx,
      right: rect.right + dx,
      top: rect.top + dy,
      bottom: rect.bottom + dy
    }};
    if (rectsIntersect(nextRect, minimapObs)) {{
      const shiftUp = minimapObs.top - nextRect.bottom;
      const shiftLeft = minimapObs.left - nextRect.right;
      const fitsUp = nextRect.top + shiftUp >= safeTop;
      const fitsLeft = nextRect.left + shiftLeft >= safeLeft;
      if (fitsUp && fitsLeft) {{
        if (Math.abs(shiftUp) <= Math.abs(shiftLeft)) {{
          dy += shiftUp;
        }} else {{
          dx += shiftLeft;
        }}
      }} else if (fitsUp) {{
        dy += shiftUp;
      }} else if (fitsLeft) {{
        dx += shiftLeft;
      }} else {{
        dx = safeLeft - rect.left;
        dy = safeTop - rect.top;
      }}
    }}
  }}
  if (dx === 0 && dy === 0) {{
    if (hadDesktopScroll) updateMinimapViewport();
    return;
  }}
  panX += dx;
  panY += dy;
  applyViewportTransform();
}}

function ensureCardInViewport(card) {{
  const vp = document.getElementById('graphViewport');
  if (!vp || !card) return;
  ensureRectInViewportSafeArea(vp, card.getBoundingClientRect());
}}

function ensureEdgeInViewport(edge) {{
  const vp = document.getElementById('graphViewport');
  if (!vp || !edge || isGraphOverlayActive()) return;

  let targetRect = null;
  const pill = findRenderedEdgeLabelByKey(makeEdgeKey(edge));
  if (pill) {{
    const pillRect = pill.getBoundingClientRect();
    if (pillRect.width > 0 && pillRect.height > 0) {{
      targetRect = pillRect;
    }}
  }}
  if (!targetRect) {{
    const cards = [
      findRenderedCardById(edge.from),
      findRenderedCardById(edge.to)
    ].filter(Boolean);
    const rects = cards
      .map(c => c.getBoundingClientRect())
      .filter(r => r.width > 0 && r.height > 0);
    if (rects.length === 0) return;
    const left = Math.min(...rects.map(r => r.left));
    const right = Math.max(...rects.map(r => r.right));
    const top = Math.min(...rects.map(r => r.top));
    const bottom = Math.max(...rects.map(r => r.bottom));
    targetRect = {{
      left,
      right,
      top,
      bottom,
      width: right - left,
      height: bottom - top
    }};
  }}
  ensureRectInViewportSafeArea(vp, targetRect);
}}

function setupViewportPanZoom() {{
  const vp = document.getElementById('graphViewport');
  if (!vp) return;
  let pointerPending = false;
  let isPanning = false;
  let suppressClick = false;
  let activePointerId = null;
  let startX = 0;
  let startY = 0;
  let startPanX = 0;
  let startPanY = 0;

  vp.addEventListener('wheel', e => {{
    if (isGraphOverlayActive()) return;
    if (e.ctrlKey || e.metaKey) {{
      e.preventDefault();
      const rect = vp.getBoundingClientRect();
      const vx = e.clientX - rect.left;
      const vy = e.clientY - rect.top;
      const factor = Math.exp(-e.deltaY * 0.0015);
      zoomAroundPoint(zoomScale * factor, vx, vy);
      return;
    }}
    if (compactViewportQuery && compactViewportQuery.matches) {{
      return;
    }}
    e.preventDefault();
    const deltaScale = e.deltaMode === 1
      ? 16
      : (e.deltaMode === 2 ? Math.max(1, vp.clientHeight) : 1);
    panX -= e.deltaX * deltaScale;
    panY -= e.deltaY * deltaScale;
    applyViewportTransform();
  }}, {{ passive: false }});

  vp.addEventListener('click', e => {{
    if (!suppressClick) return;
    suppressClick = false;
    e.preventDefault();
    e.stopPropagation();
  }}, true);

  const stopPan = (e) => {{
    if (
      activePointerId !== null
      && e
      && e.pointerId !== undefined
      && e.pointerId !== activePointerId
    ) {{
      return;
    }}
    const wasPanning = isPanning;
    pointerPending = false;
    isPanning = false;
    activePointerId = null;
    if (!wasPanning) return;
    vp.classList.remove('is-panning');
    if (e && typeof vp.releasePointerCapture === 'function') {{
      try {{ vp.releasePointerCapture(e.pointerId); }} catch (_err) {{}}
    }}
    setTimeout(() => {{ suppressClick = false; }}, 0);
  }};

  vp.addEventListener('pointerdown', e => {{
    if (e.button !== 0 || isGraphOverlayActive()) return;
    if (
      e.pointerType === 'touch'
      && compactViewportQuery
      && compactViewportQuery.matches
    ) {{
      return;
    }}
    let onNodeTrigger = false;
    if (e.target && typeof e.target.closest === 'function') {{
      if (e.target.closest('#searchZeroMatchBanner, #exportToast')) return;
      if (e.target.closest('#graphMinimap')) return;
      if (e.target.closest('input, textarea, select, a')) return;
      const btn = e.target.closest('button');
      if (btn) {{
        if (!btn.matches('.node-card, .arg-chip')) return;
        onNodeTrigger = true;
      }} else if (e.target.closest('.edge-label, .edge-hit')) {{
        onNodeTrigger = true;
      }}
    }}
    if (!onNodeTrigger) {{
      e.preventDefault();
    }}
    pointerPending = true;
    isPanning = false;
    suppressClick = false;
    activePointerId = e.pointerId;
    startX = e.clientX;
    startY = e.clientY;
    startPanX = panX;
    startPanY = panY;
  }});
  vp.addEventListener('pointermove', e => {{
    if (!pointerPending) return;
    if (activePointerId !== null && e.pointerId !== activePointerId) return;
    if (e.pointerType === 'mouse' && (e.buttons & 1) === 0) {{
      stopPan(e);
      return;
    }}
    const dx = e.clientX - startX;
    const dy = e.clientY - startY;
    if (!isPanning) {{
      if (Math.hypot(dx, dy) <= PAN_DRAG_THRESHOLD_PX) return;
      isPanning = true;
      suppressClick = true;
      vp.classList.add('is-panning');
      if (typeof vp.setPointerCapture === 'function') {{
        try {{ vp.setPointerCapture(e.pointerId); }} catch (_err) {{}}
      }}
    }}
    panX = startPanX + dx;
    panY = startPanY + dy;
    applyViewportTransform();
  }});
  vp.addEventListener('pointerup', stopPan);
  vp.addEventListener('pointercancel', stopPan);
  vp.addEventListener('lostpointercapture', stopPan);
  window.addEventListener('pointerup', stopPan);
  window.addEventListener('pointercancel', stopPan);
  window.addEventListener('blur', stopPan);

  vp.addEventListener('keydown', e => {{
    if (isGraphOverlayActive()) return;
    if (handleGraphZoomKey(e)) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target && typeof e.target.closest === 'function') {{
      if (e.target.closest('input, textarea, select')) return;
    }}
    const step = e.shiftKey ? PAN_SHIFT_STEP_PX : PAN_STEP_PX;
    if (e.key === 'ArrowLeft') {{
      e.preventDefault();
      e.stopPropagation();
      panBy(step, 0);
    }} else if (e.key === 'ArrowRight') {{
      e.preventDefault();
      e.stopPropagation();
      panBy(-step, 0);
    }} else if (e.key === 'ArrowUp') {{
      e.preventDefault();
      e.stopPropagation();
      panBy(0, step);
    }} else if (e.key === 'ArrowDown') {{
      e.preventDefault();
      e.stopPropagation();
      panBy(0, -step);
    }}
  }});

  vp.addEventListener('focusin', e => {{
    const target = e.target && typeof e.target.closest === 'function'
      ? e.target.closest('.node-card, .arg-chip, .edge-label')
      : null;
    if (target && vp.contains(target)) {{
      if (!isCompactViewport()) {{
        vp.scrollLeft = 0;
        vp.scrollTop = 0;
      }}
      try {{
        if (!target.matches(':focus-visible')) return;
      }} catch (_) {{}}
      ensureCardInViewport(target);
    }}
  }});

  const panLeftBtn = document.getElementById('panLeftBtn');
  const panUpBtn = document.getElementById('panUpBtn');
  const panDownBtn = document.getElementById('panDownBtn');
  const panRightBtn = document.getElementById('panRightBtn');
  if (panLeftBtn) panLeftBtn.onclick = () => panBy(PAN_STEP_PX, 0);
  if (panUpBtn) panUpBtn.onclick = () => panBy(0, PAN_STEP_PX);
  if (panDownBtn) panDownBtn.onclick = () => panBy(0, -PAN_STEP_PX);
  if (panRightBtn) panRightBtn.onclick = () => panBy(-PAN_STEP_PX, 0);

  const zoomInBtn = document.getElementById('zoomInBtn');
  const zoomOutBtn = document.getElementById('zoomOutBtn');
  const zoomFitBtn = document.getElementById('zoomFitBtn');
  const zoomResetBtn = document.getElementById('zoomResetBtn');
  if (zoomInBtn) zoomInBtn.onclick = () => zoomByFactor(ZOOM_BUTTON_FACTOR);
  if (zoomOutBtn) zoomOutBtn.onclick = () => zoomByFactor(1 / ZOOM_BUTTON_FACTOR);
  if (zoomFitBtn) zoomFitBtn.onclick = () => fitGraphToViewport();
  if (zoomResetBtn) zoomResetBtn.onclick = () => resetViewport();
  applyViewportTransform();
}}

function isEventInTextInput(e) {{
  const target = e && e.target && typeof e.target.closest === 'function' ? e.target : null;
  if (target && (target.closest('input, textarea, select') || target.isContentEditable)) {{
    return true;
  }}
  const active = document.activeElement;
  return Boolean(
    active
    && typeof active.closest === 'function'
    && (active.closest('input, textarea, select') || active.isContentEditable)
  );
}}

function handleGraphZoomKey(e) {{
  if (e.defaultPrevented) return false;
  if (isGraphOverlayActive()) return false;
  if (e.altKey) return false;
  if (
    compactViewportQuery
    && compactViewportQuery.matches
    && activeCompactPane !== 'graph'
  ) {{
    return false;
  }}
  if (isEventInTextInput(e)) return false;
  const key = String(e.key || '');
  const hasMod = Boolean(e.ctrlKey || e.metaKey);
  if (hasMod && (key === '+' || key === '=')) {{
    e.preventDefault();
    e.stopPropagation();
    zoomByFactor(ZOOM_BUTTON_FACTOR);
    return true;
  }}
  if (hasMod && key === '-' && !e.shiftKey) {{
    e.preventDefault();
    e.stopPropagation();
    zoomByFactor(1 / ZOOM_BUTTON_FACTOR);
    return true;
  }}
  if (
    (hasMod && key === '0' && !e.shiftKey)
    || (key === 'Backspace' && !hasMod && !e.shiftKey)
  ) {{
    e.preventDefault();
    e.stopPropagation();
    resetViewport();
    return true;
  }}
  if (
    hasMod
    && e.shiftKey
    && (key === '!' || key === '1' || e.code === 'Digit1')
  ) {{
    e.preventDefault();
    e.stopPropagation();
    fitGraphToViewport();
    return true;
  }}
  return false;
}}

function setMinimapCollapsed(collapsed, fromUser) {{
  minimapCollapsed = Boolean(collapsed);
  if (fromUser) minimapUserToggled = true;
  const vp = document.getElementById('graphViewport');
  const shell = document.getElementById('graphViewportShell');
  const card = document.getElementById('graphMinimap');
  const body = document.getElementById('graphMinimapBody');
  const btn = document.getElementById('minimapToggleBtn');
  if (vp) vp.classList.toggle('minimap-collapsed', minimapCollapsed);
  if (shell) shell.classList.toggle('minimap-collapsed', minimapCollapsed);
  if (card) card.classList.toggle('is-collapsed', minimapCollapsed);
  if (body) body.hidden = minimapCollapsed;
  if (btn) {{
    btn.setAttribute('aria-expanded', minimapCollapsed ? 'false' : 'true');
    const lbl = minimapCollapsed ? 'Expand overview minimap' : 'Collapse overview minimap';
    btn.setAttribute('aria-label', lbl);
    btn.title = lbl;
  }}
  if (!minimapCollapsed) {{
    renderMinimap();
  }}
}}

function updateMinimapHighlights() {{
  const group = document.getElementById('minimapNodes');
  if (!group) return;
  const activeId = (activeMatchIdx >= 0 && activeMatchIdx < searchMatchIds.length)
    ? searchMatchIds[activeMatchIdx]
    : null;
  const matchSet = new Set(searchMatchIds);
  const hasQuery = searchQuery.trim().length > 0;
  group.querySelectorAll('rect.minimap-node').forEach(rect => {{
    const nid = rect.dataset.nodeId || '';
    const isSel = Boolean(selectedNodeId && nid === selectedNodeId);
    const isActiveMatch = Boolean(activeId && nid === activeId);
    const isMatch = Boolean(hasQuery && matchSet.has(nid));
    const isDim = Boolean(hasQuery && !isMatch && !isSel);
    rect.classList.toggle('is-selected', isSel);
    rect.classList.toggle('is-search-active', isActiveMatch && !isSel);
    rect.classList.toggle('is-search-match', isMatch && !isActiveMatch && !isSel);
    rect.classList.toggle('is-dimmed', isDim);
  }});
}}

function updateMinimapViewport() {{
  const vp = document.getElementById('graphViewport');
  const rectEl = document.getElementById('minimapViewportRect');
  if (!vp || !rectEl) return;
  if (!minimapState.hasNodes || isGraphOverlayActive()) {{
    rectEl.setAttribute('width', '0');
    rectEl.setAttribute('height', '0');
    return;
  }}
  const vpRect = vp.getBoundingClientRect();
  if (vpRect.width <= 0 || vpRect.height <= 0) return;
  const safeZoom = Math.max(MIN_ZOOM, zoomScale || 1);
  const visWorldX = (vp.scrollLeft - panX) / safeZoom;
  const visWorldY = (vp.scrollTop - panY) / safeZoom;
  const visWorldW = vpRect.width / safeZoom;
  const visWorldH = vpRect.height / safeZoom;
  const rawX = minimapState.offsetX
    + (visWorldX - minimapState.worldX) * minimapState.scale;
  const rawY = minimapState.offsetY
    + (visWorldY - minimapState.worldY) * minimapState.scale;
  const rawW = visWorldW * minimapState.scale;
  const rawH = visWorldH * minimapState.scale;
  const x1 = Math.max(1, Math.min(MINIMAP_W - 7, rawX));
  const y1 = Math.max(1, Math.min(MINIMAP_H - 7, rawY));
  const x2 = Math.max(x1 + 6, Math.min(MINIMAP_W - 1, rawX + rawW));
  const y2 = Math.max(y1 + 6, Math.min(MINIMAP_H - 1, rawY + rawH));
  rectEl.setAttribute('x', x1.toFixed(1));
  rectEl.setAttribute('y', y1.toFixed(1));
  rectEl.setAttribute('width', (x2 - x1).toFixed(1));
  rectEl.setAttribute('height', (y2 - y1).toFixed(1));
}}

function renderMinimap() {{
  const group = document.getElementById('minimapNodes');
  const stage = document.getElementById('graphStage');
  const canvas = document.getElementById('canvasContent');
  if (!group || !stage || !canvas) return;
  group.innerHTML = '';
  if (isGraphOverlayActive()) {{
    minimapState.hasNodes = false;
    updateMinimapViewport();
    return;
  }}
  const items = canvas.querySelectorAll('.node-card, .arg-chip');
  const stRect = stage.getBoundingClientRect();
  if (items.length === 0 || stRect.width <= 0 || stRect.height <= 0) {{
    minimapState.hasNodes = false;
    updateMinimapViewport();
    return;
  }}
  const bounds = measureGraphContentBounds();
  const worldX = bounds.x;
  const worldY = bounds.y;
  const worldW = Math.max(1, bounds.width);
  const worldH = Math.max(1, bounds.height);
  const sx = stage.offsetWidth > 0 ? stRect.width / stage.offsetWidth : (zoomScale || 1);
  const sy = stage.offsetHeight > 0 ? stRect.height / stage.offsetHeight : (zoomScale || 1);
  const availW = MINIMAP_W - MINIMAP_PAD * 2;
  const availH = MINIMAP_H - MINIMAP_PAD * 2;
  const mmScale = Math.min(availW / worldW, availH / worldH);
  const offsetX = (MINIMAP_W - worldW * mmScale) / 2;
  const offsetY = (MINIMAP_H - worldH * mmScale) / 2;
  minimapState.worldX = worldX;
  minimapState.worldY = worldY;
  minimapState.worldW = worldW;
  minimapState.worldH = worldH;
  minimapState.scale = mmScale;
  minimapState.offsetX = offsetX;
  minimapState.offsetY = offsetY;
  minimapState.hasNodes = true;

  const frag = document.createDocumentFragment();
  items.forEach(el => {{
    const nid = el.dataset.nodeId || '';
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return;
    const wx = (r.left - stRect.left) / sx;
    const wy = (r.top - stRect.top) / sy;
    const ww = r.width / sx;
    const wh = r.height / sy;
    const catMatch = (el.className || '').match(/\bcat-([a-z]+)\b/);
    const catKey = el.classList.contains('arg-chip')
      ? 'arg'
      : (catMatch ? catMatch[1] : 'compute');
    const activeCats = getActiveExportTheme().cats;
    const palette = activeCats[catKey] || activeCats.compute;
    const rect = document.createElementNS(SVG_NS, 'rect');
    rect.setAttribute('class', 'minimap-node');
    if (nid) rect.dataset.nodeId = nid;
    rect.setAttribute('x', (offsetX + (wx - worldX) * mmScale).toFixed(1));
    rect.setAttribute('y', (offsetY + (wy - worldY) * mmScale).toFixed(1));
    rect.setAttribute('width', Math.max(3, ww * mmScale).toFixed(1));
    rect.setAttribute('height', Math.max(2.5, wh * mmScale).toFixed(1));
    rect.setAttribute('rx', '1.5');
    rect.setAttribute('fill', palette.stroke);
    frag.appendChild(rect);
  }});
  group.appendChild(frag);
  updateMinimapHighlights();
  updateMinimapViewport();
}}

function panViewportFromMinimapEvent(e) {{
  const svg = document.getElementById('graphMinimapSvg');
  const vp = document.getElementById('graphViewport');
  if (!svg || !vp || !minimapState.hasNodes || isGraphOverlayActive()) return;
  const svgRect = svg.getBoundingClientRect();
  if (svgRect.width <= 0 || svgRect.height <= 0) return;
  const mx = ((e.clientX - svgRect.left) / svgRect.width) * MINIMAP_W;
  const my = ((e.clientY - svgRect.top) / svgRect.height) * MINIMAP_H;
  const wx = minimapState.worldX + (mx - minimapState.offsetX) / minimapState.scale;
  const wy = minimapState.worldY + (my - minimapState.offsetY) / minimapState.scale;
  const vpRect = vp.getBoundingClientRect();
  vp.scrollLeft = 0;
  vp.scrollTop = 0;
  panX = vpRect.width / 2 - wx * zoomScale;
  panY = vpRect.height / 2 - wy * zoomScale;
  applyViewportTransform();
}}

function setupMinimap() {{
  const btn = document.getElementById('minimapToggleBtn');
  const svg = document.getElementById('graphMinimapSvg');
  if (btn) {{
    btn.onclick = () => setMinimapCollapsed(!minimapCollapsed, true);
  }}
  if (svg) {{
    let dragging = false;
    let activeId = null;
    const stopDrag = (e) => {{
      if (activeId !== null && e && e.pointerId !== undefined && e.pointerId !== activeId) {{
        return;
      }}
      if (!dragging) return;
      dragging = false;
      activeId = null;
      svg.classList.remove('is-dragging');
      if (e && typeof svg.releasePointerCapture === 'function') {{
        try {{ svg.releasePointerCapture(e.pointerId); }} catch (_err) {{}}
      }}
    }};
    svg.addEventListener('pointerdown', e => {{
      if (e.button !== 0 || isGraphOverlayActive()) return;
      e.preventDefault();
      e.stopPropagation();
      dragging = true;
      activeId = e.pointerId;
      svg.classList.add('is-dragging');
      if (typeof svg.setPointerCapture === 'function') {{
        try {{ svg.setPointerCapture(e.pointerId); }} catch (_err) {{}}
      }}
      panViewportFromMinimapEvent(e);
    }});
    svg.addEventListener('pointermove', e => {{
      if (!dragging) return;
      if (activeId !== null && e.pointerId !== activeId) return;
      if (e.pointerType === 'mouse' && (e.buttons & 1) === 0) {{
        stopDrag(e);
        return;
      }}
      e.preventDefault();
      e.stopPropagation();
      panViewportFromMinimapEvent(e);
    }});
    svg.addEventListener('pointerup', stopDrag);
    svg.addEventListener('pointercancel', stopDrag);
    svg.addEventListener('lostpointercapture', stopDrag);
    svg.addEventListener('keydown', e => {{
      if (isGraphOverlayActive() || !minimapState.hasNodes) return;
      if (handleGraphZoomKey(e)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const step = e.shiftKey ? PAN_SHIFT_STEP_PX : PAN_STEP_PX;
      const pageStep = e.shiftKey ? PAN_SHIFT_STEP_PX * 2 : PAN_SHIFT_STEP_PX;
      if (e.key === 'ArrowLeft') {{
        e.preventDefault();
        e.stopPropagation();
        panBy(step, 0);
      }} else if (e.key === 'ArrowRight') {{
        e.preventDefault();
        e.stopPropagation();
        panBy(-step, 0);
      }} else if (e.key === 'ArrowUp') {{
        e.preventDefault();
        e.stopPropagation();
        panBy(0, step);
      }} else if (e.key === 'ArrowDown') {{
        e.preventDefault();
        e.stopPropagation();
        panBy(0, -step);
      }} else if (e.key === 'PageUp') {{
        e.preventDefault();
        e.stopPropagation();
        panBy(0, pageStep);
      }} else if (e.key === 'PageDown') {{
        e.preventDefault();
        e.stopPropagation();
        panBy(0, -pageStep);
      }} else if (e.key === 'Home') {{
        e.preventDefault();
        e.stopPropagation();
        fitGraphToViewport();
      }}
    }});
  }}
  const vp = document.getElementById('graphViewport');
  if (vp) {{
    vp.addEventListener('scroll', () => {{
      if (!isCompactViewport() && (vp.scrollLeft !== 0 || vp.scrollTop !== 0)) {{
        vp.scrollLeft = 0;
        vp.scrollTop = 0;
      }}
      if (!minimapCollapsed) updateMinimapViewport();
    }}, {{ passive: true }});
  }}
  window.addEventListener('resize', () => {{
    if (!minimapCollapsed) renderMinimap();
  }});
}}

function scheduleEdgeOverlayUpdate() {{
  if (edgeOverlayRaf !== null) {{
    cancelAnimationFrame(edgeOverlayRaf);
  }}
  edgeOverlayRaf = requestAnimationFrame(() => {{
    edgeOverlayRaf = null;
    renderEdgeOverlays();
  }});
}}

const DEFAULT_EDGE_COLOR = '#64748b';

function resolveDefaultEdgeColor() {{
  const val = typeof getComputedStyle === 'function'
    ? getComputedStyle(document.documentElement)
        .getPropertyValue('--border-interactive')
        .trim()
    : '';
  return val || DEFAULT_EDGE_COLOR;
}}

function createSvgArrowMarker(id, color) {{
  const marker = document.createElementNS(SVG_NS, 'marker');
  marker.setAttribute('id', id);
  marker.setAttribute('viewBox', '0 0 10 10');
  marker.setAttribute('refX', '8');
  marker.setAttribute('refY', '5');
  marker.setAttribute('markerWidth', '6');
  marker.setAttribute('markerHeight', '6');
  marker.setAttribute('orient', 'auto-start-reverse');
  const tip = document.createElementNS(SVG_NS, 'path');
  tip.setAttribute('d', 'M 0 1.5 L 8.5 5 L 0 8.5 z');
  tip.setAttribute('fill', color);
  marker.appendChild(tip);
  return marker;
}}

function cubicBezierMidpoint(x0, y0, cx1, cy1, cx2, cy2, x3, y3) {{
  return {{
    midX: 0.125 * x0 + 0.375 * cx1 + 0.375 * cx2 + 0.125 * x3,
    midY: 0.125 * y0 + 0.375 * cy1 + 0.375 * cy2 + 0.125 * y3
  }};
}}

function buildEdgeBezierGeometry(
  srcBox,
  dstBox,
  srcFrac,
  dstFrac,
  allBoxes,
  bodyW,
  bodyH = 0,
  isHorizontal = false
) {{
  if (isHorizontal) {{
    const x1 = srcBox.left + srcBox.width;
    const y1 = srcBox.top + srcBox.height * srcFrac;
    const x2 = dstBox.left - 2;
    const y2 = dstBox.top + dstBox.height * dstFrac;
    const dx = x2 - x1;
    let sx = x1;
    let sy = y1;
    let cx1 = x1;
    let cy1 = y1;
    let cx2 = x2;
    let cy2 = y2;
    let ex = x2;
    let ey = y2;
    if (dx <= 6) {{
      const sideY = Math.max(srcBox.top + srcBox.height, dstBox.top + dstBox.height) + 36;
      const clampedY = bodyH > 0 ? Math.min(bodyH - 8, sideY) : sideY;
      cx1 = x1 + 24;
      cy1 = clampedY;
      cx2 = x2 - 24;
      cy2 = clampedY;
    }} else {{
      let blocked = false;
      let minObstTop = bodyH > 0 ? bodyH : Infinity;
      let maxObstBot = 0;
      const midMinY = Math.min(y1, y2) - 12;
      const midMaxY = Math.max(y1, y2) + 12;
      for (const b of allBoxes) {{
        if (b === srcBox || b === dstBox) continue;
        const bRight = b.left + b.width;
        const bBot = b.top + b.height;
        if (bRight > x1 + 8 && b.left < x2 - 8 && bBot > midMinY && b.top < midMaxY) {{
          blocked = true;
          if (b.top < minObstTop) minObstTop = b.top;
          if (bBot > maxObstBot) maxObstBot = bBot;
        }}
      }}
      if (blocked) {{
        const goTop = bodyH > 0 ? ((y1 + y2) / 2 <= bodyH / 2) : true;
        const obstGutterY = goTop
          ? Math.max(12, minObstTop - 36)
          : (bodyH > 0 ? Math.min(bodyH - 12, maxObstBot + 36) : maxObstBot + 36);
        const crossesSrc = goTop
          ? obstGutterY >= srcBox.top - 8
          : obstGutterY <= srcBox.top + srcBox.height + 8;
        ex = dstBox.left + dstBox.width * 0.5;
        ey = goTop ? dstBox.top - 2 : dstBox.top + dstBox.height + 2;
        if (srcBox.isArg || crossesSrc) {{
          sx = x1;
          sy = y1;
          const arcY = goTop
            ? Math.max(12, Math.min(sy - 24, minObstTop - 32))
            : (bodyH > 0
              ? Math.min(bodyH - 12, Math.max(sy + 24, maxObstBot + 32))
              : Math.max(sy + 24, maxObstBot + 32));
          const ctrlX = Math.min(44, Math.max(16, (ex - sx) * 0.25));
          cx1 = sx + ctrlX;
          cy1 = arcY;
          cx2 = ex - ctrlX;
          cy2 = arcY;
        }} else {{
          sx = srcBox.left + srcBox.width * 0.5;
          sy = goTop ? srcBox.top : srcBox.top + srcBox.height;
          cx1 = sx + 18;
          cy1 = obstGutterY;
          cx2 = ex - 18;
          cy2 = obstGutterY;
        }}
      }} else {{
        const ctrl = Math.max(22, Math.min(84, dx * 0.48));
        cx1 = x1 + ctrl;
        cy1 = y1;
        cx2 = x2 - ctrl;
        cy2 = y2;
      }}
    }}
    const d = `M ${{sx.toFixed(1)}} ${{sy.toFixed(1)}} `
      + `C ${{cx1.toFixed(1)}} ${{cy1.toFixed(1)}}, `
      + `${{cx2.toFixed(1)}} ${{cy2.toFixed(1)}}, `
      + `${{ex.toFixed(1)}} ${{ey.toFixed(1)}}`;
    const mid = cubicBezierMidpoint(sx, sy, cx1, cy1, cx2, cy2, ex, ey);
    return {{ d, midX: mid.midX, midY: mid.midY }};
  }}
  const x1 = srcBox.left + srcBox.width * srcFrac;
  const y1 = srcBox.top + srcBox.height;
  const x2 = dstBox.left + dstBox.width * dstFrac;
  const y2 = dstBox.top - 2;
  const dy = y2 - y1;
  let sx = x1;
  let sy = y1;
  let cx1 = x1;
  let cy1 = y1;
  let cx2 = x2;
  let cy2 = y2;
  let ex = x2;
  let ey = y2;
  if (dy <= 6) {{
    const sideX = Math.max(srcBox.left + srcBox.width, dstBox.left + dstBox.width) + 36;
    const clampedX = Math.min(bodyW - 8, sideX);
    cx1 = clampedX;
    cy1 = y1 + 24;
    cx2 = clampedX;
    cy2 = y2 - 24;
  }} else {{
    let blocked = false;
    let minObstLeft = bodyW;
    let maxObstRight = 0;
    const midMinX = Math.min(x1, x2) - 12;
    const midMaxX = Math.max(x1, x2) + 12;
    for (const b of allBoxes) {{
      if (b === srcBox || b === dstBox) continue;
      const bBot = b.top + b.height;
      const bRight = b.left + b.width;
      if (bBot > y1 + 8 && b.top < y2 - 8 && bRight > midMinX && b.left < midMaxX) {{
        blocked = true;
        if (b.left < minObstLeft) minObstLeft = b.left;
        if (bRight > maxObstRight) maxObstRight = bRight;
      }}
    }}
    if (blocked) {{
      const goLeft = (x1 + x2) / 2 <= bodyW / 2;
      const obstGutterX = goLeft
        ? Math.max(12, minObstLeft - 44)
        : Math.min(bodyW - 12, maxObstRight + 44);
      const crossesSrc = goLeft
        ? obstGutterX >= srcBox.left - 8
        : obstGutterX <= srcBox.left + srcBox.width + 8;
      ex = goLeft ? dstBox.left - 2 : dstBox.left + dstBox.width + 2;
      ey = dstBox.top + dstBox.height * 0.5;
      if (srcBox.isArg || crossesSrc) {{
        sx = x1;
        sy = y1;
        const arcX = goLeft
          ? Math.max(12, Math.min(sx - 24, minObstLeft - 36))
          : Math.min(bodyW - 12, Math.max(sx + 24, maxObstRight + 36));
        const ctrlY = Math.min(44, Math.max(16, (ey - sy) * 0.25));
        cx1 = arcX;
        cy1 = sy + ctrlY;
        cx2 = arcX;
        cy2 = ey - ctrlY;
      }} else {{
        sx = goLeft ? srcBox.left : srcBox.left + srcBox.width;
        sy = srcBox.top + srcBox.height * 0.5;
        cx1 = obstGutterX;
        cy1 = sy + 18;
        cx2 = obstGutterX;
        cy2 = ey - 18;
      }}
    }} else {{
      const ctrl = Math.max(22, Math.min(84, dy * 0.48));
      cx1 = x1;
      cy1 = y1 + ctrl;
      cx2 = x2;
      cy2 = y2 - ctrl;
    }}
  }}
  const d = `M ${{sx.toFixed(1)}} ${{sy.toFixed(1)}} `
    + `C ${{cx1.toFixed(1)}} ${{cy1.toFixed(1)}}, `
    + `${{cx2.toFixed(1)}} ${{cy2.toFixed(1)}}, `
    + `${{ex.toFixed(1)}} ${{ey.toFixed(1)}}`;
  const mid = cubicBezierMidpoint(sx, sy, cx1, cy1, cx2, cy2, ex, ey);
  return {{ d, midX: mid.midX, midY: mid.midY }};
}}

function buildEdgeBezierPath(
  srcBox,
  dstBox,
  srcFrac,
  dstFrac,
  allBoxes,
  bodyW,
  bodyH = 0,
  isHorizontal = false
) {{
  return buildEdgeBezierGeometry(
    srcBox,
    dstBox,
    srcFrac,
    dstFrac,
    allBoxes,
    bodyW,
    bodyH,
    isHorizontal
  ).d;
}}

function renderEdgeOverlays() {{
  const f = FRAMES[currentIdx];
  const nodes = (f && f.graph && f.graph.nodes) ? f.graph.nodes : [];
  const edges = (f && f.graph && f.graph.edges) ? f.graph.edges : [];
  const nodeById = new Map();
  nodes.forEach(n => nodeById.set(n.id, n));
  const activeEl = document.activeElement;
  const prevFocusedEdge = activeEl && typeof activeEl.closest === 'function'
    ? activeEl.closest('.edge-label')
    : null;
  const prevFocusedEdgeKey = prevFocusedEdge
    ? (prevFocusedEdge.dataset.edgeKey || '')
    : '';
  edgeOverlayObstacleBoxes.clear();
  lastEdgeLabelBelowMinZoom = null;
  const defaultEdgeColor = resolveDefaultEdgeColor();
  const bodies = document.querySelectorAll('#canvasContent .fn-body');
  bodies.forEach((body, idx) => {{
    const oldSvg = body.querySelector(':scope > svg.edge-overlay');
    if (oldSvg) oldSvg.remove();
    const oldLabelSvg = body.querySelector(':scope > svg.edge-label-overlay');
    if (oldLabelSvg) oldLabelSvg.remove();
    const bodyW = body.offsetWidth;
    const bodyH = body.offsetHeight;
    if (bodyW <= 0 || bodyH <= 0) return;

    const bodyRect = body.getBoundingClientRect();
    const scaleX = bodyRect.width > 0 ? bodyRect.width / bodyW : 1;
    const scaleY = bodyRect.height > 0 ? bodyRect.height / bodyH : 1;

    const boxById = new Map();
    const allBoxes = [];
    body.querySelectorAll('.node-card, .arg-chip').forEach(el => {{
      const nid = el.dataset.nodeId;
      if (!nid) return;
      const r = el.getBoundingClientRect();
      const box = {{
        id: nid,
        isArg: el.classList.contains('arg-chip'),
        left: (r.left - bodyRect.left) / scaleX,
        top: (r.top - bodyRect.top) / scaleY,
        width: r.width / scaleX,
        height: r.height / scaleY
      }};
      boxById.set(nid, box);
      allBoxes.push(box);
    }});
    edgeOverlayObstacleBoxes.set(
      String(idx),
      allBoxes.map(b => ({{ x: b.left, y: b.top, w: b.width, h: b.height }}))
    );

    const seenPairs = new Set();
    const visibleEdges = [];
    edges.forEach(e => {{
      if (!boxById.has(e.from) || !boxById.has(e.to)) return;
      const key = makeEdgeKey(e);
      if (seenPairs.has(key)) return;
      seenPairs.add(key);
      visibleEdges.push(e);
    }});

    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('class', 'edge-overlay');
    svg.setAttribute('role', 'group');
    svg.setAttribute('aria-label', 'Graph edges');
    svg.setAttribute('width', String(Math.ceil(bodyW)));
    svg.setAttribute('height', String(Math.ceil(bodyH)));
    svg.setAttribute('viewBox', `0 0 ${{Math.ceil(bodyW)}} ${{Math.ceil(bodyH)}}`);
    svg.dataset.fnIndex = String(idx);

    const labelSvg = document.createElementNS(SVG_NS, 'svg');
    labelSvg.setAttribute('class', 'edge-label-overlay');
    labelSvg.setAttribute('role', 'group');
    labelSvg.setAttribute('aria-label', 'Edge tensor labels');
    labelSvg.setAttribute('width', String(Math.ceil(bodyW)));
    labelSvg.setAttribute('height', String(Math.ceil(bodyH)));
    labelSvg.setAttribute('viewBox', `0 0 ${{Math.ceil(bodyW)}} ${{Math.ceil(bodyH)}}`);
    labelSvg.dataset.fnIndex = String(idx);

    const defs = document.createElementNS(SVG_NS, 'defs');
    const defId = `edge-arrow-default-${{idx}}`;
    const actId = `edge-arrow-active-${{idx}}`;
    const dimId = `edge-arrow-dim-${{idx}}`;
    const rootStyle = typeof getComputedStyle === 'function'
      ? getComputedStyle(document.documentElement)
      : null;
    const activeEdgeColor = (rootStyle && rootStyle.getPropertyValue('--accent').trim())
      || '#38bdf8';
    const dimEdgeColor = (rootStyle && rootStyle.getPropertyValue('--border').trim())
      || '#334155';
    defs.appendChild(createSvgArrowMarker(defId, defaultEdgeColor));
    defs.appendChild(createSvgArrowMarker(actId, activeEdgeColor));
    defs.appendChild(createSvgArrowMarker(dimId, dimEdgeColor));
    svg.appendChild(defs);

    const outLists = new Map();
    const inLists = new Map();
    visibleEdges.forEach(e => {{
      if (!outLists.has(e.from)) outLists.set(e.from, []);
      if (!inLists.has(e.to)) inLists.set(e.to, []);
      outLists.get(e.from).push(e);
      inLists.get(e.to).push(e);
    }});
    const horizontal = isHorizontalLayoutActive();
    outLists.forEach(list => {{
      list.sort((a, b) => (
        horizontal
          ? boxById.get(a.to).top - boxById.get(b.to).top
          : boxById.get(a.to).left - boxById.get(b.to).left
      ));
    }});
    inLists.forEach(list => {{
      list.sort((a, b) => (
        horizontal
          ? boxById.get(a.from).top - boxById.get(b.from).top
          : boxById.get(a.from).left - boxById.get(b.from).left
      ));
    }});

    const labelLayer = document.createElementNS(SVG_NS, 'g');
    labelLayer.setAttribute('class', 'edge-label-layer');

    const wireEdgeHandlers = (el, edge, edgeKey) => {{
      el.addEventListener('mouseenter', () => {{
        hoveredEdgeKey = edgeKey;
        updateEdgeSelectionStyles();
      }});
      el.addEventListener('mouseleave', () => {{
        if (hoveredEdgeKey === edgeKey) {{
          hoveredEdgeKey = null;
          updateEdgeSelectionStyles();
        }}
      }});
      el.addEventListener('click', ev => {{
        ev.stopPropagation();
        if (selectedEdgePresent && selectedEdgeKey === edgeKey) {{
          clearSelection();
        }} else {{
          selectEdge(edge, true);
        }}
      }});
    }};

    visibleEdges.forEach(e => {{
      const srcBox = boxById.get(e.from);
      const dstBox = boxById.get(e.to);
      const oList = outLists.get(e.from) || [e];
      const iList = inLists.get(e.to) || [e];
      const oIdx = oList.indexOf(e);
      const iIdx = iList.indexOf(e);
      const srcFrac = oList.length <= 1 ? 0.5 : 0.25 + (0.5 * oIdx) / (oList.length - 1);
      const dstFrac = iList.length <= 1 ? 0.5 : 0.25 + (0.5 * iIdx) / (iList.length - 1);
      const geom = buildEdgeBezierGeometry(
        srcBox,
        dstBox,
        srcFrac,
        dstFrac,
        allBoxes,
        bodyW,
        bodyH,
        horizontal
      );
      const edgeKey = makeEdgeKey(e);
      const ssa = formatEdgeSsa(e);
      const fullType = e.tensor_type || '';
      const tipText = ssa && fullType
        ? `${{ssa}} : ${{fullType}}`
        : (fullType || ssa || edgeKey);

      const path = document.createElementNS(SVG_NS, 'path');
      path.setAttribute('class', 'edge-path');
      path.setAttribute('d', geom.d);
      path.setAttribute('marker-end', `url(#${{defId}})`);
      path.dataset.from = e.from;
      path.dataset.to = e.to;
      path.dataset.edgeKey = edgeKey;
      path.dataset.fnIndex = String(idx);
      svg.appendChild(path);

      const hit = document.createElementNS(SVG_NS, 'path');
      hit.setAttribute('class', 'edge-hit');
      hit.setAttribute('d', geom.d);
      hit.dataset.from = e.from;
      hit.dataset.to = e.to;
      hit.dataset.edgeKey = edgeKey;
      const hitTitle = document.createElementNS(SVG_NS, 'title');
      hitTitle.textContent = tipText;
      hit.appendChild(hitTitle);
      wireEdgeHandlers(hit, e, edgeKey);
      svg.appendChild(hit);

      const pillText = formatEdgePillType(fullType) || ssa;
      if (pillText) {{
        const pillH = 18;
        const pillW = Math.max(40, Math.round(pillText.length * 6.5 + 16));
        const clampedCx = Math.max(
          pillW / 2 + 4,
          Math.min(bodyW - pillW / 2 - 4, geom.midX)
        );
        const clampedCy = Math.max(
          pillH / 2 + 4,
          Math.min(bodyH - pillH / 2 - 4, geom.midY)
        );
        const rx = clampedCx - pillW / 2;
        const ry = clampedCy - pillH / 2;
        const prod = nodeById.get(e.from);
        const cons = nodeById.get(e.to);
        const prodName = prod ? prod.op_name : e.from;
        const consName = cons ? cons.op_name : e.to;

        const grp = document.createElementNS(SVG_NS, 'g');
        grp.setAttribute('class', 'edge-label');
        grp.setAttribute('tabindex', '0');
        grp.setAttribute('role', 'button');
        grp.setAttribute(
          'aria-pressed',
          selectedEdgePresent && selectedEdgeKey === edgeKey ? 'true' : 'false'
        );
        grp.setAttribute(
          'aria-label',
          formatEdgeLabelAria(pillText, tipText, prodName, consName)
        );
        grp.dataset.from = e.from;
        grp.dataset.to = e.to;
        grp.dataset.edgeKey = edgeKey;
        grp.dataset.x = rx.toFixed(1);
        grp.dataset.y = ry.toFixed(1);
        grp.dataset.w = String(pillW);
        grp.dataset.h = String(pillH);

        const lblTitle = document.createElementNS(SVG_NS, 'title');
        lblTitle.textContent = tipText;
        grp.appendChild(lblTitle);

        const bg = document.createElementNS(SVG_NS, 'rect');
        bg.setAttribute('class', 'edge-label-bg');
        bg.setAttribute('x', rx.toFixed(1));
        bg.setAttribute('y', ry.toFixed(1));
        bg.setAttribute('width', String(pillW));
        bg.setAttribute('height', String(pillH));
        bg.setAttribute('rx', '9');
        grp.appendChild(bg);

        const txt = document.createElementNS(SVG_NS, 'text');
        txt.setAttribute('class', 'edge-label-text');
        txt.setAttribute('x', clampedCx.toFixed(1));
        txt.setAttribute('y', clampedCy.toFixed(1));
        txt.setAttribute('text-anchor', 'middle');
        txt.setAttribute('dominant-baseline', 'central');
        txt.textContent = pillText;
        grp.appendChild(txt);

        wireEdgeHandlers(grp, e, edgeKey);
        grp.addEventListener('keydown', ev => {{
          if (ev.key !== 'Enter' && ev.key !== ' ') return;
          ev.preventDefault();
          ev.stopPropagation();
          if (selectedEdgePresent && selectedEdgeKey === edgeKey) {{
            clearSelection();
          }} else {{
            selectEdge(e, true);
          }}
        }});
        grp.addEventListener('focus', () => {{
          updateEdgeLabelVisibility();
        }});
        grp.addEventListener('blur', () => {{
          const active = document.activeElement;
          if (active && (active === grp || grp.contains(active))) {{
            queueMicrotask(updateEdgeLabelVisibility);
          }} else {{
            updateEdgeLabelVisibility();
          }}
        }});
        labelLayer.appendChild(grp);
      }}
    }});

    labelSvg.appendChild(labelLayer);
    body.insertBefore(svg, body.firstChild);
    body.appendChild(labelSvg);
  }});
  const match = prevFocusedEdgeKey
    ? Array.from(document.querySelectorAll('#canvasContent g.edge-label'))
      .find(el => (el.dataset.edgeKey || '') === prevFocusedEdgeKey)
    : null;
  if (showEdgeLabels && match) {{
    try {{ match.focus({{ preventScroll: true }}); }} catch (_) {{}}
  }}
  updateEdgeSelectionStyles();
  if (prevFocusedEdgeKey) {{
    const active = document.activeElement;
    const focusRestored = Boolean(
      match
      && !match.classList.contains('is-hidden')
      && (active === match || (active && match.contains(active)))
    );
    if (!focusRestored) {{
      const fallback = ['#clearSelectionBtn', '#tabInspector', '#graphViewport']
        .map(resolveFallbackTarget)
        .find(isFocusableElement);
      if (fallback) fallback.focus({{ preventScroll: true }});
    }}
  }}
  renderMinimap();
}}

function isEdgeLabelPriority(el) {{
  if (
    document.activeElement === el
    || (document.activeElement && el.contains(document.activeElement))
  ) {{
    return true;
  }}
  const key = el.dataset.edgeKey || '';
  if (key && ((selectedEdgePresent && key === selectedEdgeKey) || key === hoveredEdgeKey)) {{
    return true;
  }}
  if (selectedNodeId) {{
    return el.dataset.from === selectedNodeId || el.dataset.to === selectedNodeId;
  }}
  return false;
}}

function rectsOverlap(a, b, pad) {{
  return a.x - pad < b.x + b.w
    && a.x + a.w + pad > b.x
    && a.y - pad < b.y + b.h
    && a.y + a.h + pad > b.y;
}}

function syncEdgeLabelsToggleTitle() {{
  const btn = document.getElementById('edgeLabelsToggleBtn');
  if (!btn) return;
  const hiddenByZoom = showEdgeLabels && zoomScale < EDGE_LABEL_MIN_ZOOM;
  btn.title = hiddenByZoom
    ? EDGE_LABELS_ZOOM_HIDDEN_TITLE
    : EDGE_LABELS_DEFAULT_TITLE;
}}

function updateEdgeLabelVisibility() {{
  const belowMinZoom = zoomScale < EDGE_LABEL_MIN_ZOOM;
  lastEdgeLabelBelowMinZoom = showEdgeLabels ? belowMinZoom : null;
  syncEdgeLabelsToggleTitle();
  const labelOverlays = document.querySelectorAll('#canvasContent svg.edge-label-overlay');
  labelOverlays.forEach(svg => {{
    const labels = Array.from(svg.querySelectorAll('g.edge-label'));
    if (!showEdgeLabels) {{
      const active = document.activeElement;
      const focusedLabel = active && svg.contains(active) && active.closest
        ? active.closest('g.edge-label')
        : null;
      const hideLabels = () => {{
        labels.forEach(lbl => lbl.classList.add('is-hidden'));
      }};
      if (focusedLabel) {{
        withFocusHandoff(active, hideLabels, ['#graphViewport']);
      }} else {{
        hideLabels();
      }}
      return;
    }}
    if (belowMinZoom) {{
      labels.forEach(lbl => {{
        lbl.classList.toggle('is-hidden', !isEdgeLabelPriority(lbl));
      }});
      return;
    }}
    const obstacles = edgeOverlayObstacleBoxes.get(svg.dataset.fnIndex || '0') || [];
    const placed = [];
    const priority = [];
    const regular = [];
    labels.forEach(lbl => {{
      if (isEdgeLabelPriority(lbl)) priority.push(lbl);
      else regular.push(lbl);
    }});
    const readBox = lbl => ({{
      x: parseFloat(lbl.dataset.x || '0'),
      y: parseFloat(lbl.dataset.y || '0'),
      w: parseFloat(lbl.dataset.w || '0'),
      h: parseFloat(lbl.dataset.h || '0')
    }});
    priority.forEach(lbl => {{
      lbl.classList.remove('is-hidden');
      placed.push(readBox(lbl));
    }});
    regular.forEach(lbl => {{
      const box = readBox(lbl);
      const collidesLabel = placed.some(prev => rectsOverlap(box, prev, 4));
      const collidesBox = obstacles.some(prev => rectsOverlap(box, prev, 2));
      const collides = collidesLabel || collidesBox;
      lbl.classList.toggle('is-hidden', collides);
      if (!collides) placed.push(box);
    }});
  }});
}}

function updateEdgeSelectionStyles() {{
  const overlays = document.querySelectorAll('#canvasContent svg.edge-overlay');
  const hasSearch = searchQuery.trim().length > 0 && !searchFilterOnly;
  const matchSet = hasSearch ? new Set(searchMatchIds) : null;
  overlays.forEach(svg => {{
    const idx = svg.dataset.fnIndex || '0';
    const defUrl = `url(#edge-arrow-default-${{idx}})`;
    const actUrl = `url(#edge-arrow-active-${{idx}})`;
    const dimUrl = `url(#edge-arrow-dim-${{idx}})`;
    const labelLayer = svg.querySelector(':scope > g.edge-label-layer');
    const body = svg.parentElement;
    const labelSvg = body ? body.querySelector(':scope > svg.edge-label-overlay') : null;
    const activePaths = [];
    const activeEdgeKey = selectedEdgePresent ? selectedEdgeKey : null;
    const hasSelection = Boolean(selectedNodeId || activeEdgeKey);

    svg.querySelectorAll('path.edge-path').forEach(p => {{
      p.classList.remove(
        'is-active',
        'is-hovered',
        'is-incoming',
        'is-outgoing',
        'is-search-match',
        'is-dimmed'
      );
      const key = p.dataset.edgeKey || '';
      const isHover = Boolean(hoveredEdgeKey && key === hoveredEdgeKey);
      const isSelEdge = Boolean(activeEdgeKey && key === activeEdgeKey);
      const isIn = Boolean(selectedNodeId && p.dataset.to === selectedNodeId);
      const isOut = Boolean(selectedNodeId && p.dataset.from === selectedNodeId);

      // Precedence: hasSelection > hoveredEdgeKey > hasSearch
      if (hasSelection) {{
        if (isSelEdge || isIn || isOut) {{
          p.classList.add('is-active');
          if (isIn) p.classList.add('is-incoming');
          if (isOut) p.classList.add('is-outgoing');
          if (isHover) p.classList.add('is-hovered');
          p.setAttribute('marker-end', actUrl);
          activePaths.push(p);
        }} else if (isHover) {{
          p.classList.add('is-hovered');
          p.setAttribute('marker-end', actUrl);
        }} else {{
          p.classList.add('is-dimmed');
          p.setAttribute('marker-end', dimUrl);
        }}
      }} else if (isHover) {{
        p.classList.add('is-hovered');
        p.setAttribute('marker-end', actUrl);
        activePaths.push(p);
      }} else if (matchSet) {{
        const fromMatch = matchSet.has(p.dataset.from);
        const toMatch = matchSet.has(p.dataset.to);
        if (fromMatch && toMatch) {{
          p.classList.add('is-search-match');
          p.setAttribute('marker-end', actUrl);
          activePaths.push(p);
        }} else if (fromMatch || toMatch) {{
          p.setAttribute('marker-end', defUrl);
        }} else {{
          p.classList.add('is-dimmed');
          p.setAttribute('marker-end', dimUrl);
        }}
      }} else {{
        p.setAttribute('marker-end', defUrl);
      }}
    }});
    activePaths.forEach(p => {{
      if (labelLayer) svg.insertBefore(p, labelLayer);
      else svg.appendChild(p);
    }});

    const labelHost = labelSvg || svg;
    labelHost.querySelectorAll('g.edge-label').forEach(lbl => {{
      lbl.classList.remove('is-active', 'is-hovered', 'is-dimmed');
      const key = lbl.dataset.edgeKey || '';
      const isHover = Boolean(hoveredEdgeKey && key === hoveredEdgeKey);
      const isSelEdge = Boolean(activeEdgeKey && key === activeEdgeKey);
      const isNodeEdge = Boolean(
        selectedNodeId
        && (lbl.dataset.from === selectedNodeId || lbl.dataset.to === selectedNodeId)
      );
      lbl.setAttribute('aria-pressed', isSelEdge ? 'true' : 'false');
      if (hasSelection) {{
        if (isSelEdge || isNodeEdge) {{
          lbl.classList.add('is-active');
          if (isHover) lbl.classList.add('is-hovered');
        }} else if (isHover) {{
          lbl.classList.add('is-hovered');
        }} else {{
          lbl.classList.add('is-dimmed');
        }}
      }} else if (isHover) {{
        lbl.classList.add('is-hovered');
      }} else if (matchSet) {{
        const fromMatch = matchSet.has(lbl.dataset.from);
        const toMatch = matchSet.has(lbl.dataset.to);
        if (!fromMatch && !toMatch) {{
          lbl.classList.add('is-dimmed');
        }}
      }}
    }});
  }});
  updateEdgeLabelVisibility();
}}

function syncExportButtonsState(enabled) {{
  const svgBtn = document.getElementById('exportSvgBtn');
  const pngBtn = document.getElementById('exportPngBtn');
  if (svgBtn) svgBtn.disabled = !enabled;
  if (pngBtn) pngBtn.disabled = !enabled;
}}

function xmlEsc(str) {{
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}}

function truncateSvgText(text, maxChars) {{
  const s = String(text || '');
  if (s.length <= maxChars) return s;
  return s.slice(0, Math.max(1, maxChars - 1)) + '\u2026';
}}

const EXPORT_CAT_COLORS = {{
  dark: {{
    arg: {{ fill: '#0c2a40', stroke: '#38bdf8' }},
    constant: {{ fill: '#382509', stroke: '#f59e0b' }},
    shape: {{ fill: '#2a1442', stroke: '#a855f7' }},
    quant: {{ fill: '#3d122b', stroke: '#ec4899' }},
    composite: {{ fill: '#093527', stroke: '#10b981' }},
    return: {{ fill: '#1e293b', stroke: '#64748b' }},
    compute: {{ fill: '#172554', stroke: '#60a5fa' }}
  }},
  light: {{
    arg: {{ fill: '#e0f2fe', stroke: '#0284c7' }},
    constant: {{ fill: '#fef3c7', stroke: '#d97706' }},
    shape: {{ fill: '#f3e8ff', stroke: '#7c3aed' }},
    quant: {{ fill: '#fce7f3', stroke: '#db2777' }},
    composite: {{ fill: '#d1fae5', stroke: '#059669' }},
    return: {{ fill: '#f1f5f9', stroke: '#64748b' }},
    compute: {{ fill: '#dbeafe', stroke: '#2563eb' }}
  }}
}};

const EXPORT_THEMES = {{
  dark: {{
    canvasBg: '#0d1322',
    fnBg: '#0f172a',
    fnBorder: '#334155',
    fnHeaderBg: '#1e293b',
    fnTitle: '#38bdf8',
    fnCount: '#94a3b8',
    stripBg: '#09101d',
    stripBorder: '#334155',
    stripHeader: '#94a3b8',
    chipBg: '#0c2a40',
    chipText: '#e2e8f0',
    nodeHeadBg: 'rgba(15,23,42,0.55)',
    nodeHeadBorder: 'rgba(148,163,184,0.25)',
    nodeCat: '#f1f5f9',
    nodeSsa: '#f1f5f9',
    nodeOp: '#f8fafc',
    nodeTargetBg: 'rgba(15,23,42,0.72)',
    nodeTargetBorder: 'rgba(125,211,252,0.35)',
    nodeTargetText: '#bae6fd',
    nodeTy: '#94a3b8',
    nodeInputSep: 'rgba(148,163,184,0.2)',
    nodeInputBg: 'rgba(15,23,42,0.78)',
    nodeInputBorder: 'rgba(148,163,184,0.28)',
    nodeInputText: '#cbd5e1',
    edgeLabelBg: '#0b1326',
    edgeLabelBorder: '#64748b',
    edgeLabelText: '#cbd5e1',
    cats: EXPORT_CAT_COLORS.dark
  }},
  light: {{
    canvasBg: '#f8fafc',
    fnBg: '#ffffff',
    fnBorder: '#cbd5e1',
    fnHeaderBg: '#f1f5f9',
    fnTitle: '#0369a1',
    fnCount: '#4b5563',
    stripBg: '#f1f5f9',
    stripBorder: '#cbd5e1',
    stripHeader: '#4b5563',
    chipBg: '#e0f2fe',
    chipText: '#075985',
    nodeHeadBg: 'rgba(15,23,42,0.05)',
    nodeHeadBorder: 'rgba(100,116,139,0.22)',
    nodeCat: '#0f172a',
    nodeSsa: '#0f172a',
    nodeOp: '#0f172a',
    nodeTargetBg: '#e0f2fe',
    nodeTargetBorder: 'rgba(3,105,161,0.35)',
    nodeTargetText: '#075985',
    nodeTy: '#4b5563',
    nodeInputSep: 'rgba(100,116,139,0.22)',
    nodeInputBg: '#ffffff',
    nodeInputBorder: '#cbd5e1',
    nodeInputText: '#334155',
    edgeLabelBg: '#ffffff',
    edgeLabelBorder: '#64748b',
    edgeLabelText: '#334155',
    cats: EXPORT_CAT_COLORS.light
  }}
}};

function getActiveExportTheme() {{
  return resolveEffectiveTheme() === 'light' ? EXPORT_THEMES.light : EXPORT_THEMES.dark;
}}

function buildExportFilename(ext) {{
  const f = FRAMES[currentIdx];
  const raw = f
    ? `castforge-step-${{f.step_index}}-${{f.pass_name || 'graph'}}`
    : 'castforge-graph';
  const safe = raw
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 64);
  return `${{safe || 'castforge-graph'}}.${{ext}}`;
}}

function triggerBlobDownload(blob, filename) {{
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}}

function collectExportEdgeLabels(labelOverlay) {{
  if (!labelOverlay || !showEdgeLabels) return [];
  const labels = Array.from(labelOverlay.querySelectorAll('g.edge-label'));
  if (labels.length === 0) return [];
  const obstacles = edgeOverlayObstacleBoxes.get(labelOverlay.dataset.fnIndex || '0') || [];
  const placed = [];
  const accepted = [];
  labels.forEach(lbl => {{
    const box = {{
      x: parseFloat(lbl.dataset.x || '0'),
      y: parseFloat(lbl.dataset.y || '0'),
      w: parseFloat(lbl.dataset.w || '0'),
      h: parseFloat(lbl.dataset.h || '0')
    }};
    const collidesLabel = placed.some(prev => rectsOverlap(box, prev, 4));
    const collidesBox = obstacles.some(prev => rectsOverlap(box, prev, 2));
    if (!collidesLabel && !collidesBox) {{
      placed.push(box);
      accepted.push(lbl);
    }}
  }});
  return accepted;
}}

function serializeGraphToSvg() {{
  renderEdgeOverlays();
  const canvas = document.getElementById('canvasContent');
  if (!canvas) return null;
  const sections = Array.from(canvas.querySelectorAll('.fn-section'));
  if (sections.length === 0) return null;

  const canvasRect = canvas.getBoundingClientRect();
  const scaleX = canvas.offsetWidth > 0 ? canvasRect.width / canvas.offsetWidth : 1;
  const scaleY = canvas.offsetHeight > 0 ? canvasRect.height / canvas.offsetHeight : 1;
  const pad = 24;
  let originLeft = Infinity;
  let originTop = Infinity;
  sections.forEach(sec => {{
    const sr = sec.getBoundingClientRect();
    if (sr.left < originLeft) originLeft = sr.left;
    if (sr.top < originTop) originTop = sr.top;
  }});
  const baseLeft = Number.isFinite(originLeft) ? originLeft : canvasRect.left;
  const baseTop = Number.isFinite(originTop) ? originTop : canvasRect.top;
  let maxX = 0;
  let maxY = 0;
  let nodeCount = 0;
  let labelCount = 0;
  const defaultEdgeStroke = resolveDefaultEdgeColor();
  const expTheme = getActiveExportTheme();

  const parts = [];
  sections.forEach((sec, secIdx) => {{
    const sr = sec.getBoundingClientRect();
    const sx = (sr.left - baseLeft) / scaleX + pad;
    const sy = (sr.top - baseTop) / scaleY + pad;
    const sw = sr.width / scaleX;
    const sh = sr.height / scaleY;
    if (sx + sw > maxX) maxX = sx + sw;
    if (sy + sh > maxY) maxY = sy + sh;

    parts.push(
      `<rect x="${{sx.toFixed(1)}}" y="${{sy.toFixed(1)}}" `
      + `width="${{sw.toFixed(1)}}" height="${{sh.toFixed(1)}}" `
      + `rx="10" fill="${{expTheme.fnBg}}" stroke="${{expTheme.fnBorder}}" stroke-width="1"/>`
    );

    const hdr = sec.querySelector('.fn-header');
    if (hdr) {{
      const hr = hdr.getBoundingClientRect();
      const hx = (hr.left - baseLeft) / scaleX + pad;
      const hy = (hr.top - baseTop) / scaleY + pad;
      const hw = hr.width / scaleX;
      const hh = hr.height / scaleY;
      parts.push(
        `<rect x="${{hx.toFixed(1)}}" y="${{hy.toFixed(1)}}" `
        + `width="${{hw.toFixed(1)}}" height="${{hh.toFixed(1)}}" `
        + `rx="10" fill="${{expTheme.fnHeaderBg}}"/>`
        + `<line x1="${{hx.toFixed(1)}}" y1="${{(hy + hh).toFixed(1)}}" `
        + `x2="${{(hx + hw).toFixed(1)}}" y2="${{(hy + hh).toFixed(1)}}" `
        + `stroke="${{expTheme.fnBorder}}" stroke-width="1"/>`
      );
      const spans = hdr.querySelectorAll('span');
      const fnLabel = spans[0] ? spans[0].textContent : 'func.func';
      const countLabel = spans[1] ? spans[1].textContent : '';
      parts.push(
        `<text x="${{(hx + 14).toFixed(1)}}" y="${{(hy + hh / 2 + 4).toFixed(1)}}" `
        + `class="svg-fn-title">${{xmlEsc(fnLabel)}}</text>`
      );
      if (countLabel) {{
        parts.push(
          `<text x="${{(hx + hw - 14).toFixed(1)}}" y="${{(hy + hh / 2 + 4).toFixed(1)}}" `
          + `text-anchor="end" class="svg-fn-count">${{xmlEsc(countLabel)}}</text>`
        );
      }}
    }}

    const body = sec.querySelector('.fn-body');
    if (!body) return;
    const br = body.getBoundingClientRect();
    const bx = (br.left - baseLeft) / scaleX + pad;
    const by = (br.top - baseTop) / scaleY + pad;

    const strip = body.querySelector('.inputs-strip');
    if (strip) {{
      const stR = strip.getBoundingClientRect();
      const stX = (stR.left - baseLeft) / scaleX + pad;
      const stY = (stR.top - baseTop) / scaleY + pad;
      const stW = stR.width / scaleX;
      const stH = stR.height / scaleY;
      parts.push(
        `<rect x="${{stX.toFixed(1)}}" y="${{stY.toFixed(1)}}" `
        + `width="${{stW.toFixed(1)}}" height="${{stH.toFixed(1)}}" `
        + `rx="8" fill="${{expTheme.stripBg}}" stroke="${{expTheme.stripBorder}}" `
        + `stroke-width="1"/>`
      );
      const stripHdr = strip.querySelector('.inputs-strip-header');
      if (stripHdr) {{
        parts.push(
          `<text x="${{(stX + 12).toFixed(1)}}" y="${{(stY + 18).toFixed(1)}}" `
          + `class="svg-strip-hdr">${{xmlEsc(stripHdr.textContent)}}</text>`
        );
      }}
    }}

    const overlay = body.querySelector(':scope > svg.edge-overlay');
    if (overlay) {{
      parts.push(`<g transform="translate(${{bx.toFixed(1)}}, ${{by.toFixed(1)}})">`);
      overlay.querySelectorAll('path.edge-path').forEach(p => {{
        const d = p.getAttribute('d') || '';
        const mk = `url(#exp-arrow-default-${{secIdx}})`;
        parts.push(
          `<path d="${{xmlEsc(d)}}" fill="none" stroke="${{xmlEsc(defaultEdgeStroke)}}" `
          + `stroke-width="1.75" stroke-linecap="round" opacity="1" `
          + `marker-end="${{mk}}"/>`
        );
      }});
      parts.push('</g>');
    }}

    body.querySelectorAll('.arg-chip').forEach(chip => {{
      nodeCount += 1;
      const cr = chip.getBoundingClientRect();
      const cx = (cr.left - baseLeft) / scaleX + pad;
      const cy = (cr.top - baseTop) / scaleY + pad;
      const cw = cr.width / scaleX;
      const ch = cr.height / scaleY;
      const stroke = expTheme.cats.arg.stroke;
      parts.push(
        `<rect x="${{cx.toFixed(1)}}" y="${{cy.toFixed(1)}}" `
        + `width="${{cw.toFixed(1)}}" height="${{ch.toFixed(1)}}" `
        + `rx="6" fill="${{expTheme.chipBg}}" stroke="${{stroke}}" stroke-width="1"/>`
      );
      const ssaEl = chip.querySelector('.arg-chip-ssa');
      const tyEl = chip.querySelector('.arg-chip-ty');
      const label = [ssaEl ? ssaEl.textContent : '', tyEl ? tyEl.textContent : '']
        .filter(Boolean)
        .join(' ');
      const maxCh = Math.max(8, Math.floor((cw - 14) / 6.8));
      parts.push(
        `<text x="${{(cx + cw / 2).toFixed(1)}}" y="${{(cy + ch / 2 + 4).toFixed(1)}}" `
        + `text-anchor="middle" class="svg-chip-txt">`
        + `${{xmlEsc(truncateSvgText(label, maxCh))}}</text>`
      );
    }});

    body.querySelectorAll('.node-card').forEach(card => {{
      nodeCount += 1;
      const cr = card.getBoundingClientRect();
      const cx = (cr.left - baseLeft) / scaleX + pad;
      const cy = (cr.top - baseTop) / scaleY + pad;
      const cw = cr.width / scaleX;
      const ch = cr.height / scaleY;
      const catMatch = (card.className || '').match(/\bcat-([a-z]+)\b/);
      const catKey = catMatch ? catMatch[1] : 'compute';
      const palette = expTheme.cats[catKey] || expTheme.cats.compute;
      parts.push(
        `<rect x="${{cx.toFixed(1)}}" y="${{cy.toFixed(1)}}" `
        + `width="${{cw.toFixed(1)}}" height="${{ch.toFixed(1)}}" `
        + `rx="8" fill="${{palette.fill}}" stroke="${{palette.stroke}}" stroke-width="1.5"/>`
      );
      const headEl = card.querySelector('.node-head');
      const headRect = headEl ? headEl.getBoundingClientRect() : null;
      const headH = (headRect && headRect.height > 0)
        ? headRect.height / scaleY
        : Math.min(26, ch * 0.34);
      parts.push(
        `<rect x="${{(cx + 1).toFixed(1)}}" y="${{(cy + 1).toFixed(1)}}" `
        + `width="${{(cw - 2).toFixed(1)}}" height="${{headH.toFixed(1)}}" `
        + `rx="7" fill="${{expTheme.nodeHeadBg}}"/>`
        + `<line x1="${{cx.toFixed(1)}}" y1="${{(cy + headH).toFixed(1)}}" `
        + `x2="${{(cx + cw).toFixed(1)}}" y2="${{(cy + headH).toFixed(1)}}" `
        + `stroke="${{expTheme.nodeHeadBorder}}" stroke-width="1"/>`
      );
      const catEl = card.querySelector('.node-cat');
      const ssaEl = card.querySelector('.node-ssa');
      const opEl = card.querySelector('.node-op');
      const targetEl = card.querySelector('.node-target');
      const tyEl = card.querySelector('.node-ty');
      const inputsEl = card.querySelector('.node-inputs');
      const inputPillEl = card.querySelector('.node-input-pill');
      const maxCh = Math.max(10, Math.floor((cw - 22) / 6.8));
      if (catEl) {{
        parts.push(
          `<text x="${{(cx + 10).toFixed(1)}}" y="${{(cy + headH / 2 + 3.5).toFixed(1)}}" `
          + `class="svg-node-cat">${{xmlEsc(catEl.textContent)}}</text>`
        );
      }}
      if (ssaEl) {{
        parts.push(
          `<text x="${{(cx + cw - 10).toFixed(1)}}" y="${{(cy + headH / 2 + 4).toFixed(1)}}" `
          + `text-anchor="end" class="svg-node-ssa">`
          + `${{xmlEsc(truncateSvgText(ssaEl.textContent, Math.floor(maxCh * 0.6)))}}</text>`
        );
      }}
      if (opEl) {{
        const opR = opEl.getBoundingClientRect();
        if (opR.width > 0 && opR.height > 0) {{
          const opX = (opR.left - baseLeft) / scaleX + pad;
          const opY = (opR.top - baseTop) / scaleY + pad;
          const opW = opR.width / scaleX;
          const opH = opR.height / scaleY;
          const opMaxCh = Math.max(6, Math.floor((opW - 4) / 6.4));
          parts.push(
            `<text x="${{(opX + opW / 2).toFixed(1)}}" y="${{(opY + opH / 2).toFixed(1)}}" `
            + `text-anchor="middle" dominant-baseline="central" class="svg-node-op">`
            + `${{xmlEsc(truncateSvgText(opEl.textContent, opMaxCh))}}</text>`
          );
        }} else {{
          parts.push(
            `<text x="${{(cx + cw / 2).toFixed(1)}}" y="${{(cy + headH + 20).toFixed(1)}}" `
            + `text-anchor="middle" class="svg-node-op">`
            + `${{xmlEsc(truncateSvgText(opEl.textContent, maxCh))}}</text>`
          );
        }}
      }}
      if (targetEl) {{
        const tgR = targetEl.getBoundingClientRect();
        if (tgR.width > 0 && tgR.height > 0) {{
          const tgX = (tgR.left - baseLeft) / scaleX + pad;
          const tgY = (tgR.top - baseTop) / scaleY + pad;
          const tgW = tgR.width / scaleX;
          const tgH = tgR.height / scaleY;
          const tgMaxCh = Math.max(6, Math.floor((tgW - 8) / 5.8));
          parts.push(
            `<rect x="${{tgX.toFixed(1)}}" y="${{tgY.toFixed(1)}}" `
            + `width="${{tgW.toFixed(1)}}" height="${{tgH.toFixed(1)}}" `
            + `rx="4" fill="${{expTheme.nodeTargetBg}}" `
            + `stroke="${{expTheme.nodeTargetBorder}}" stroke-width="1"/>`
            + `<text x="${{(tgX + tgW / 2).toFixed(1)}}" y="${{(tgY + tgH / 2).toFixed(1)}}" `
            + `text-anchor="middle" dominant-baseline="central" class="svg-node-target">`
            + `${{xmlEsc(truncateSvgText(targetEl.textContent, tgMaxCh))}}</text>`
          );
        }}
      }}
      if (tyEl) {{
        const tyR = tyEl.getBoundingClientRect();
        if (tyR.width > 0 && tyR.height > 0) {{
          const tyX = (tyR.left - baseLeft) / scaleX + pad;
          const tyY = (tyR.top - baseTop) / scaleY + pad;
          const tyW = tyR.width / scaleX;
          const tyH = tyR.height / scaleY;
          parts.push(
            `<text x="${{(tyX + tyW / 2).toFixed(1)}}" y="${{(tyY + tyH / 2).toFixed(1)}}" `
            + `text-anchor="middle" dominant-baseline="central" class="svg-node-ty">`
            + `${{xmlEsc(truncateSvgText(tyEl.textContent, maxCh + 6))}}</text>`
          );
        }} else {{
          parts.push(
            `<text x="${{(cx + cw / 2).toFixed(1)}}" y="${{(cy + headH + 36).toFixed(1)}}" `
            + `text-anchor="middle" class="svg-node-ty">`
            + `${{xmlEsc(truncateSvgText(tyEl.textContent, maxCh + 4))}}</text>`
          );
        }}
      }}
      if (inputsEl) {{
        const inR = inputsEl.getBoundingClientRect();
        if (inR.width > 0 && inR.height > 0) {{
          const inX = (inR.left - baseLeft) / scaleX + pad;
          const inY = (inR.top - baseTop) / scaleY + pad;
          const inW = inR.width / scaleX;
          parts.push(
            `<line x1="${{inX.toFixed(1)}}" y1="${{inY.toFixed(1)}}" `
            + `x2="${{(inX + inW).toFixed(1)}}" y2="${{inY.toFixed(1)}}" `
            + `stroke="${{expTheme.nodeInputSep}}" stroke-width="1"/>`
          );
        }}
      }}
      if (inputPillEl) {{
        const ipR = inputPillEl.getBoundingClientRect();
        if (ipR.width > 0 && ipR.height > 0) {{
          const ipX = (ipR.left - baseLeft) / scaleX + pad;
          const ipY = (ipR.top - baseTop) / scaleY + pad;
          const ipW = ipR.width / scaleX;
          const ipH = ipR.height / scaleY;
          const ipMaxCh = Math.max(6, Math.floor((ipW - 10) / 6.0));
          parts.push(
            `<rect x="${{ipX.toFixed(1)}}" y="${{ipY.toFixed(1)}}" `
            + `width="${{ipW.toFixed(1)}}" height="${{ipH.toFixed(1)}}" `
            + `rx="5" fill="${{expTheme.nodeInputBg}}" `
            + `stroke="${{expTheme.nodeInputBorder}}" stroke-width="1"/>`
            + `<text x="${{(ipX + ipW / 2).toFixed(1)}}" y="${{(ipY + ipH / 2).toFixed(1)}}" `
            + `text-anchor="middle" dominant-baseline="central" class="svg-node-input-pill">`
            + `${{xmlEsc(truncateSvgText(inputPillEl.textContent, ipMaxCh))}}</text>`
          );
        }}
      }}
    }});

    const labelOverlay = body.querySelector(':scope > svg.edge-label-overlay') || overlay;
    const exportLabels = collectExportEdgeLabels(labelOverlay);
    if (exportLabels.length > 0) {{
      parts.push(`<g transform="translate(${{bx.toFixed(1)}}, ${{by.toFixed(1)}})">`);
      exportLabels.forEach(lbl => {{
        const bg = lbl.querySelector('rect.edge-label-bg');
        const txt = lbl.querySelector('text.edge-label-text');
        if (!bg || !txt) return;
        labelCount += 1;
        const x = bg.getAttribute('x') || '0';
        const y = bg.getAttribute('y') || '0';
        const w = bg.getAttribute('width') || '40';
        const h = bg.getAttribute('height') || '18';
        const tx = txt.getAttribute('x') || '0';
        const ty = txt.getAttribute('y') || '0';
        parts.push(
          `<g opacity="1">`
          + `<rect x="${{xmlEsc(x)}}" y="${{xmlEsc(y)}}" `
          + `width="${{xmlEsc(w)}}" height="${{xmlEsc(h)}}" `
          + `rx="9" fill="${{expTheme.edgeLabelBg}}" `
          + `stroke="${{expTheme.edgeLabelBorder}}" stroke-width="1"/>`
          + `<text x="${{xmlEsc(tx)}}" y="${{xmlEsc(ty)}}" `
          + `text-anchor="middle" dominant-baseline="central" `
          + `class="svg-edge-label-txt">${{xmlEsc(txt.textContent || '')}}</text>`
          + `</g>`
        );
      }});
      parts.push('</g>');
    }}
  }});

  const totalW = Math.max(320, Math.ceil(maxX + pad));
  const totalH = Math.max(180, Math.ceil(maxY + pad));
  const defsParts = sections.map((_, secIdx) =>
    `<marker id="exp-arrow-default-${{secIdx}}" viewBox="0 0 10 10" refX="8" refY="5" `
    + `markerWidth="6" markerHeight="6" orient="auto-start-reverse">`
    + `<path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="${{xmlEsc(defaultEdgeStroke)}}"/></marker>`
  ).join('');

  const svg = `<?xml version="1.0" encoding="UTF-8"?>\n`
    + `<svg xmlns="http://www.w3.org/2000/svg" width="${{totalW}}" height="${{totalH}}" `
    + `viewBox="0 0 ${{totalW}} ${{totalH}}">`
    + `<defs>${{defsParts}}</defs>`
    + `<style>`
    + `.svg-fn-title{{font:700 12px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;`
    + `fill:${{expTheme.fnTitle}};}}`
    + `.svg-fn-count{{font:500 11px ui-sans-serif,system-ui,-apple-system,sans-serif;`
    + `fill:${{expTheme.fnCount}};}}`
    + `.svg-strip-hdr{{font:700 10px ui-sans-serif,system-ui,-apple-system,sans-serif;`
    + `fill:${{expTheme.stripHeader}};letter-spacing:0.06em;text-transform:uppercase;}}`
    + `.svg-chip-txt{{font:600 11.5px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;`
    + `fill:${{expTheme.chipText}};}}`
    + `.svg-node-cat{{font:700 9.5px ui-sans-serif,system-ui,-apple-system,sans-serif;`
    + `fill:${{expTheme.nodeCat}};letter-spacing:0.05em;text-transform:uppercase;}}`
    + `.svg-node-ssa{{font:700 11.5px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;`
    + `fill:${{expTheme.nodeSsa}};}}`
    + `.svg-node-op{{font:700 12.5px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;`
    + `fill:${{expTheme.nodeOp}};}}`
    + `.svg-node-target{{font:600 10.5px ui-monospace,SFMono-Regular,Menlo,Consolas,`
    + `monospace;fill:${{expTheme.nodeTargetText}};}}`
    + `.svg-node-ty{{font:400 11px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;`
    + `fill:${{expTheme.nodeTy}};}}`
    + `.svg-node-input-pill{{font:500 11px ui-monospace,SFMono-Regular,Menlo,Consolas,`
    + `monospace;fill:${{expTheme.nodeInputText}};}}`
    + `.svg-edge-label-txt{{font:500 10.5px ui-monospace,SFMono-Regular,Menlo,Consolas,`
    + `monospace;fill:${{expTheme.edgeLabelText}};}}`
    + `</style>`
    + `<rect width="100%" height="100%" fill="${{expTheme.canvasBg}}"/>`
    + parts.join('')
    + `</svg>`;
  return {{ svg, width: totalW, height: totalH, nodeCount, labelCount }};
}}

function hideExportToast() {{
  const toast = document.getElementById('exportToast');
  const active = document.activeElement;
  const insideToast = Boolean(toast && active && toast.contains(active));
  if (insideToast) {{
    withFocusHandoff(
      active,
      () => {{ if (toast) toast.hidden = true; }},
      ['#exportSvgBtn', '#exportPngBtn', '#graphViewport']
    );
  }} else if (toast) {{
    toast.hidden = true;
  }}
  ['exportSvgBtn', 'exportPngBtn'].forEach(id => {{
    const btn = document.getElementById(id);
    if (btn) btn.classList.remove('is-exported');
  }});
}}

function showExportToast(formatLabel, nodeCount, labelCount, triggerBtnId) {{
  const toast = document.getElementById('exportToast');
  const msgEl = document.getElementById('exportToastMsg');
  if (!toast || !msgEl) return;
  const nodeWord = nodeCount === 1 ? 'node' : 'nodes';
  const labelWord = labelCount === 1 ? 'label' : 'labels';
  const message = `Exported clean ${{formatLabel}} \u00b7 `
    + `${{nodeCount}} ${{nodeWord}} \u00b7 ${{labelCount}} ${{labelWord}}`;
  msgEl.textContent = message;
  ['exportSvgBtn', 'exportPngBtn'].forEach(id => {{
    const btn = document.getElementById(id);
    if (btn) btn.classList.toggle('is-exported', id === triggerBtnId);
  }});
  toast.hidden = false;
  announceStatus(message);
}}

function exportGraphSvg() {{
  const payload = serializeGraphToSvg();
  if (!payload) return;
  const blob = new Blob([payload.svg], {{ type: 'image/svg+xml;charset=utf-8' }});
  triggerBlobDownload(blob, buildExportFilename('svg'));
  showExportToast('SVG', payload.nodeCount, payload.labelCount, 'exportSvgBtn');
}}

function exportGraphPng() {{
  const payload = serializeGraphToSvg();
  if (!payload) return;
  const scale = 2;
  const svgBlob = new Blob([payload.svg], {{ type: 'image/svg+xml;charset=utf-8' }});
  const url = URL.createObjectURL(svgBlob);
  const img = new Image();
  img.onload = () => {{
    try {{
      const canvas = document.createElement('canvas');
      canvas.width = Math.ceil(payload.width * scale);
      canvas.height = Math.ceil(payload.height * scale);
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.scale(scale, scale);
      ctx.fillStyle = getActiveExportTheme().canvasBg;
      ctx.fillRect(0, 0, payload.width, payload.height);
      ctx.drawImage(img, 0, 0, payload.width, payload.height);
      if (typeof canvas.toBlob === 'function') {{
        canvas.toBlob(pngBlob => {{
          if (!pngBlob) return;
          triggerBlobDownload(pngBlob, buildExportFilename('png'));
          showExportToast('PNG', payload.nodeCount, payload.labelCount, 'exportPngBtn');
        }}, 'image/png');
      }} else {{
        const dataUrl = canvas.toDataURL('image/png');
        const a = document.createElement('a');
        a.href = dataUrl;
        a.download = buildExportFilename('png');
        document.body.appendChild(a);
        a.click();
        a.remove();
        showExportToast('PNG', payload.nodeCount, payload.labelCount, 'exportPngBtn');
      }}
    }} finally {{
      URL.revokeObjectURL(url);
    }}
  }};
  img.onerror = () => {{
    URL.revokeObjectURL(url);
  }};
  img.src = url;
}}

function setupGraphExportControls() {{
  const svgBtn = document.getElementById('exportSvgBtn');
  const pngBtn = document.getElementById('exportPngBtn');
  const closeBtn = document.getElementById('exportToastClose');
  if (svgBtn) svgBtn.onclick = () => exportGraphSvg();
  if (pngBtn) pngBtn.onclick = () => exportGraphPng();
  if (closeBtn) closeBtn.onclick = () => hideExportToast();
}}

function reconcileSelectionAfterGraphRender(f, nodes, edges, cardById) {{
  if (!selectedNodeKey && selectedEdgeKey && selectedEdgeInfo) {{
    const matchedEdge = findMatchingEdge(selectedEdgeKey, selectedEdgeInfo, edges);
    if (matchedEdge) {{
      selectEdge(matchedEdge, !showDiff);
    }} else {{
      selectedEdgePresent = false;
      clearNodeHighlights();
      const codeEl = document.getElementById('mlirCode');
      if (codeEl) {{
        codeEl.querySelectorAll('.mlir-line-match').forEach(el => {{
          el.classList.remove('mlir-line-match');
        }});
      }}
      updateInspectorTabBadge('');
      updateMlirActionBar();
      const label = formatEdgeSsa(selectedEdgeInfo) || selectedEdgeKey;
      document.getElementById('inspector').innerHTML = `
        <div class="inspector-notice">
          Selected edge <code>${{esc(label)}}</code> is not present in
          step #${{f.step_index}} (<code>${{esc(f.pass_name)}}</code>).
        </div>
      `;
      setClearBtnVisible(true);
      setInspectorCopyBtnVisible(false);
    }}
    return;
  }}
  if (!selectedNodeKey) {{
    updateMlirActionBar();
    return;
  }}
  const matched = findMatchingNode(selectedNodeKey, nodes, edges);
  if (matched) {{
    const card = cardById.get(matched.id) || null;
    selectNode(matched, card, !showDiff);
  }} else {{
    selectedNodeId = null;
    clearNodeHighlights();
    updateInspectorTabBadge('');
    updateMlirActionBar();
    const label = selectedNodeKey.ssa_name
      ? '%' + selectedNodeKey.ssa_name
      : selectedNodeKey.label;
    document.getElementById('inspector').innerHTML = `
      <div class="inspector-notice">
        Selected node <code>${{esc(label)}}</code>
        (<code>${{esc(selectedNodeKey.op_name)}}</code>) is not present in
        step #${{f.step_index}} (<code>${{esc(f.pass_name)}}</code>).
      </div>
    `;
    setClearBtnVisible(true);
    setInspectorCopyBtnVisible(false);
  }}
}}

function formatBytes(bytes) {{
  const raw = Number(bytes);
  const val = Number.isFinite(raw) ? Math.max(0, raw) : 0;
  if (val < 1024) return `${{Math.round(val)}} B`;
  const units = ['KiB', 'MiB', 'GiB'];
  let scaled = val / 1024;
  let idx = 0;
  while (scaled >= 1024 && idx < units.length - 1) {{
    scaled /= 1024;
    idx++;
  }}
  const digits = scaled >= 100 ? 0 : scaled >= 10 ? 1 : 2;
  const formatted = Number(scaled.toFixed(digits)).toString();
  return `${{formatted}} ${{units[idx]}}`;
}}

function formatByteDelta(cur, prev) {{
  if (prev === null || prev === undefined) return null;
  const curVal = Number.isFinite(Number(cur)) ? Math.max(0, Number(cur)) : 0;
  const prevVal = Number.isFinite(Number(prev)) ? Math.max(0, Number(prev)) : 0;
  const delta = curVal - prevVal;
  if (!Number.isFinite(delta) || delta === 0) return null;
  const sign = delta > 0 ? '+' : '-';
  const absDelta = Math.abs(delta);
  return {{
    text: `${{sign}}${{formatBytes(absDelta)}}`,
    cls: delta > 0 ? 'up' : 'down',
    title: `${{sign}}${{Math.round(absDelta)}} B vs previous pass`
  }};
}}

function renderArenaMetric(label, bytes, prevBytes, spanTwo) {{
  const val = Number.isFinite(Number(bytes)) ? Math.max(0, Number(bytes)) : 0;
  const exactTitle = `${{Math.round(val)}} B`;
  const delta = formatByteDelta(val, prevBytes);
  const deltaHtml = delta
    ? `<span class="arena-delta ${{delta.cls}}" title="${{delta.title}}">${{delta.text}}</span>`
    : '';
  const cls = spanTwo ? 'arena-metric span-2' : 'arena-metric';
  return `<div class="${{cls}}">`
    + `<span class="arena-metric-label">${{label}}</span>`
    + `<div class="arena-metric-values">`
    + `<span class="arena-metric-val" title="${{exactTitle}}">${{formatBytes(val)}}</span>`
    + `${{deltaHtml}}`
    + `</div>`
    + `</div>`;
}}

function renderArenaPanel(frame, prevFrame) {{
  const panel = document.getElementById('arenaPanel');
  if (!panel) return;
  const mp = (frame && frame.memory_plan) || {{}};
  const prevMp = prevFrame ? (prevFrame.memory_plan || {{}}) : null;
  const weights = mp.total_constant_bytes ?? 0;
  const workspace = mp.arena_workspace_bytes ?? 0;
  const totalAct = mp.total_activation_bytes ?? 0;
  const naive = mp.naive_activation_bytes ?? 0;
  const saved = Math.max(0, naive - totalAct);
  const slots = mp.reusable_slot_count ?? 0;
  const inplace = mp.inplace_reuse_count ?? 0;
  const prevWeights = prevMp ? (prevMp.total_constant_bytes ?? 0) : null;
  const prevWorkspace = prevMp ? (prevMp.arena_workspace_bytes ?? 0) : null;
  const prevTotalAct = prevMp ? (prevMp.total_activation_bytes ?? 0) : null;
  const naiveVal = Number.isFinite(Number(naive)) ? Math.max(0, Number(naive)) : 0;
  const savedVal = Number.isFinite(Number(saved)) ? Math.max(0, Number(saved)) : 0;
  const slotsVal = Number.isFinite(Number(slots)) ? Math.max(0, Math.trunc(Number(slots))) : 0;
  const inplaceVal = Number.isFinite(Number(inplace))
    ? Math.max(0, Math.trunc(Number(inplace)))
    : 0;
  const sep = '<span class="arena-reuse-sep" aria-hidden="true">|</span>';

  panel.innerHTML =
    `<div class="arena-grid">`
    + renderArenaMetric('Weights', weights, prevWeights, false)
    + renderArenaMetric('Arena Workspace', workspace, prevWorkspace, false)
    + renderArenaMetric('Total Activations', totalAct, prevTotalAct, true)
    + `</div>`
    + `<div class="arena-reuse-row">`
    + `<span class="arena-reuse-item">Naive: `
    + `<span class="arena-reuse-val" title="${{Math.round(naiveVal)}} B">`
    + `${{formatBytes(naiveVal)}}</span></span>`
    + sep
    + `<span class="arena-reuse-item">Saved: `
    + `<span class="arena-reuse-val" title="${{Math.round(savedVal)}} B">`
    + `${{formatBytes(savedVal)}}</span></span>`
    + sep
    + `<span class="arena-reuse-item">Slots: `
    + `<span class="arena-reuse-val">${{slotsVal}}</span></span>`
    + sep
    + `<span class="arena-reuse-item">In-place: `
    + `<span class="arena-reuse-val">${{inplaceVal}}</span></span>`
    + `</div>`;
}}

function renderMain() {{
  const ws = document.getElementById('workspace');
  const prevBtn = document.getElementById('prevBtn');
  const nextBtn = document.getElementById('nextBtn');
  const diffBtn = document.getElementById('diffToggleBtn');
  const canvas = document.getElementById('canvasContent');
  const isSingle = FRAMES.length <= 1;

  ws.classList.toggle('single-frame', isSingle);
  prevBtn.hidden = isSingle;
  nextBtn.hidden = isSingle;

  if (FRAMES.length === 0) {{
    prevBtn.disabled = true;
    nextBtn.disabled = true;
    diffBtn.disabled = true;
    diffBtn.hidden = true;
    diffBtn.setAttribute('aria-pressed', 'false');
    diffBtn.textContent = 'Show Diff';
    const copyBtn = document.getElementById('copyMlirBtn');
    if (copyBtn) copyBtn.disabled = true;
    document.getElementById('diffSummaryBar').hidden = true;
    hoveredMlirNodeId = null;
    focusedMlirNodeId = null;
    updateMlirActionBar();
    setStatusText(document.getElementById('diffNavPos'), '');
    document.getElementById('stepIndicator').textContent = 'No frames';
    document.getElementById('mlirCode').textContent = '';
    document.getElementById('arenaPanel').textContent = '';
    searchMatchIds = [];
    activeMatchIdx = -1;
    updateGraphMatchCount(
      formatGraphMatchCount(0, 0, -1, 0, searchQuery.trim().length > 0),
      false
    );
    syncSearchControls();
    const legendHost = document.getElementById('legendHost');
    legendHost.innerHTML = '';
    legendHost.appendChild(renderLegend(new Map()));
    canvas.innerHTML = '';
    const empty = document.createElement('div');
    empty.className = 'empty-state';
    empty.textContent = 'No timeline frames.';
    showGraphOverlay(empty);
    syncExportButtonsState(false);
    syncSplitterAria();
    return;
  }}

  const f = FRAMES[currentIdx];
  const total = FRAMES.length - 1;
  const visible = getVisibleFrameIndices();
  const visiblePos = visible.indexOf(currentIdx);
  const disablePrev = visiblePos <= 0;
  const disableNext = visiblePos === -1 || visiblePos >= visible.length - 1;
  const ind = document.getElementById('stepIndicator');
  if (isSingle) {{
    setStatusText(ind, f.pass_name);
  }} else if (changedOnly) {{
    const changedCount = Math.max(0, visible.length - 1);
    const prefix = currentIdx === 0 || visiblePos <= 0
      ? `Baseline (${{changedCount}} changed)`
      : `Baseline + ${{visiblePos}} / ${{changedCount}} changed`;
    setStatusText(ind, `${{prefix}} · Step #${{f.step_index}}: ${{f.pass_name}}`);
  }} else {{
    setStatusText(ind, `Step ${{f.step_index}} / ${{total}}: ${{f.pass_name}}`);
  }}
  const applyNavState = () => {{
    prevBtn.disabled = disablePrev;
    nextBtn.disabled = disableNext;
  }};
  if (!isSingle && document.activeElement === prevBtn) {{
    withFocusHandoff(
      prevBtn,
      applyNavState,
      [nextBtn, '#sidebarList .step-item.active', '#changedOnlyBtn']
    );
  }} else if (!isSingle && document.activeElement === nextBtn) {{
    withFocusHandoff(
      nextBtn,
      applyNavState,
      [prevBtn, '#sidebarList .step-item.active', '#changedOnlyBtn']
    );
  }} else {{
    applyNavState();
  }}

  renderMlirPane(f, showDiff);

  const prevFrame = !isSingle && currentIdx > 0 ? FRAMES[currentIdx - 1] : null;
  renderArenaPanel(f, prevFrame);

  if (!selectedNodeKey && !selectedEdgeKey) resetInspector();
  renderGraph();
  syncSplitterAria();
  clampInspectorHeightIfSet();
}}

function getCodePaneBounds() {{
  const ws = document.getElementById('workspace');
  const sb = document.getElementById('sidebar');
  if (!ws) return {{ min: MIN_CODE_PANE_WIDTH, max: 600 }};
  const wsWidth = ws.getBoundingClientRect().width;
  const sbWidth = (sb && !ws.classList.contains('single-frame'))
    ? sb.getBoundingClientRect().width
    : 0;
  const available = Math.floor(wsWidth - sbWidth - MIN_CANVAS_WIDTH - SPLITTER_WIDTH);
  const max = Math.max(MIN_CODE_PANE_WIDTH, available);
  return {{ min: MIN_CODE_PANE_WIDTH, max }};
}}

function syncPaneResizeButtons(clamped, bounds) {{
  const ws = document.getElementById('workspace');
  const narrowBtn = document.getElementById('narrowPaneBtn');
  const widenBtn = document.getElementById('widenPaneBtn');
  const resetBtn = document.getElementById('resetPaneBtn');
  const disableNarrow = clamped <= bounds.min;
  const disableWiden = clamped >= bounds.max;
  const disableReset = !(ws && ws.style.getPropertyValue('--code-pane-width'));
  if (narrowBtn) {{
    withFocusHandoff(
      narrowBtn,
      () => {{ narrowBtn.disabled = disableNarrow; }},
      [widenBtn, resetBtn, '#paneSplitter', '#wrapToggleBtn']
    );
  }}
  if (widenBtn) {{
    withFocusHandoff(
      widenBtn,
      () => {{ widenBtn.disabled = disableWiden; }},
      [narrowBtn, resetBtn, '#paneSplitter', '#wrapToggleBtn']
    );
  }}
  if (resetBtn) {{
    withFocusHandoff(
      resetBtn,
      () => {{ resetBtn.disabled = disableReset; }},
      [narrowBtn, widenBtn, '#paneSplitter', '#wrapToggleBtn']
    );
  }}
}}

function syncSplitterAria() {{
  const splitter = document.getElementById('paneSplitter');
  const codePane = document.getElementById('codePane');
  if (!splitter || !codePane) return;
  const bounds = getCodePaneBounds();
  const cur = Math.round(codePane.getBoundingClientRect().width || bounds.min);
  const clamped = Math.max(bounds.min, Math.min(bounds.max, cur));
  splitter.setAttribute('aria-valuemin', String(bounds.min));
  splitter.setAttribute('aria-valuemax', String(bounds.max));
  splitter.setAttribute('aria-valuenow', String(clamped));
  syncPaneResizeButtons(clamped, bounds);
}}

function applyCodePaneWidth(px) {{
  const ws = document.getElementById('workspace');
  const splitter = document.getElementById('paneSplitter');
  if (!ws) return;
  const bounds = getCodePaneBounds();
  const clamped = Math.round(Math.max(bounds.min, Math.min(bounds.max, px)));
  ws.style.setProperty('--code-pane-width', clamped + 'px');
  if (splitter) {{
    splitter.setAttribute('aria-valuemin', String(bounds.min));
    splitter.setAttribute('aria-valuemax', String(bounds.max));
    splitter.setAttribute('aria-valuenow', String(clamped));
  }}
  syncPaneResizeButtons(clamped, bounds);
  clampInspectorHeightIfSet();
  scheduleEdgeOverlayUpdate();
}}

function resetCodePaneWidth() {{
  const ws = document.getElementById('workspace');
  if (!ws) return;
  ws.style.removeProperty('--code-pane-width');
  syncSplitterAria();
  clampInspectorHeightIfSet();
  scheduleEdgeOverlayUpdate();
}}

function setupPaneSplitter() {{
  const splitter = document.getElementById('paneSplitter');
  const codePane = document.getElementById('codePane');
  if (!splitter || !codePane) return;
  let dragging = false;
  let startX = 0;
  let startWidth = 0;

  const stopDrag = (e) => {{
    if (!dragging) return;
    dragging = false;
    splitter.classList.remove('dragging');
    document.body.classList.remove('resizing-pane');
    if (e && typeof splitter.releasePointerCapture === 'function') {{
      try {{ splitter.releasePointerCapture(e.pointerId); }} catch (_err) {{}}
    }}
  }};

  splitter.addEventListener('pointerdown', e => {{
    if (e.button !== 0) return;
    e.preventDefault();
    dragging = true;
    startX = e.clientX;
    startWidth = codePane.getBoundingClientRect().width;
    splitter.classList.add('dragging');
    document.body.classList.add('resizing-pane');
    if (typeof splitter.setPointerCapture === 'function') {{
      try {{ splitter.setPointerCapture(e.pointerId); }} catch (_err) {{}}
    }}
  }});
  splitter.addEventListener('pointermove', e => {{
    if (!dragging) return;
    applyCodePaneWidth(startWidth + (startX - e.clientX));
  }});
  splitter.addEventListener('pointerup', stopDrag);
  splitter.addEventListener('pointercancel', stopDrag);
  splitter.addEventListener('lostpointercapture', stopDrag);
  splitter.addEventListener('dblclick', () => resetCodePaneWidth());
  splitter.addEventListener('keydown', e => {{
    const bounds = getCodePaneBounds();
    const cur = codePane.getBoundingClientRect().width;
    const step = e.shiftKey ? SPLITTER_STEP * 2 : SPLITTER_STEP;
    if (e.key === 'ArrowLeft') {{
      e.preventDefault();
      e.stopPropagation();
      applyCodePaneWidth(cur + step);
    }} else if (e.key === 'ArrowRight') {{
      e.preventDefault();
      e.stopPropagation();
      applyCodePaneWidth(cur - step);
    }} else if (e.key === 'Home') {{
      e.preventDefault();
      e.stopPropagation();
      applyCodePaneWidth(bounds.min);
    }} else if (e.key === 'End') {{
      e.preventDefault();
      e.stopPropagation();
      applyCodePaneWidth(bounds.max);
    }}
  }});
  const narrowBtn = document.getElementById('narrowPaneBtn');
  const widenBtn = document.getElementById('widenPaneBtn');
  const resetBtn = document.getElementById('resetPaneBtn');
  if (narrowBtn) {{
    narrowBtn.addEventListener('click', () => {{
      const cur = codePane.getBoundingClientRect().width;
      applyCodePaneWidth(cur - SPLITTER_STEP);
    }});
  }}
  if (widenBtn) {{
    widenBtn.addEventListener('click', () => {{
      const cur = codePane.getBoundingClientRect().width;
      applyCodePaneWidth(cur + SPLITTER_STEP);
    }});
  }}
  if (resetBtn) {{
    resetBtn.addEventListener('click', () => resetCodePaneWidth());
  }}
  window.addEventListener('resize', () => {{
    scheduleEdgeOverlayUpdate();
    if (compactViewportQuery && compactViewportQuery.matches) return;
    const ws = document.getElementById('workspace');
    if (ws && ws.style.getPropertyValue('--code-pane-width')) {{
      const cur = parseFloat(ws.style.getPropertyValue('--code-pane-width'));
      if (!Number.isNaN(cur)) applyCodePaneWidth(cur);
    }} else {{
      syncSplitterAria();
    }}
    clampInspectorHeightIfSet();
  }});
  syncSplitterAria();
}}

let arenaCollapsed = false;
let inspectorExpanded = false;
let inspectorHeightBeforeExpand = null;
let arenaAutoCollapsedByExpand = false;

function readStoredInspectorHeight() {{
  try {{
    const raw = window.localStorage.getItem(INSPECTOR_HEIGHT_STORAGE_KEY);
    if (raw === null || raw === '') return null;
    const num = Number(raw);
    return Number.isFinite(num) && num > 0 ? num : null;
  }} catch (_err) {{}}
  return null;
}}

function writeStoredInspectorHeight(px) {{
  try {{
    if (px === null) {{
      window.localStorage.removeItem(INSPECTOR_HEIGHT_STORAGE_KEY);
    }} else {{
      window.localStorage.setItem(INSPECTOR_HEIGHT_STORAGE_KEY, String(Math.round(px)));
    }}
  }} catch (_err) {{}}
}}

function readStoredArenaCollapsed() {{
  try {{
    return window.localStorage.getItem(ARENA_COLLAPSED_STORAGE_KEY) === '1';
  }} catch (_err) {{}}
  return false;
}}

function writeStoredArenaCollapsed(collapsed) {{
  try {{
    window.localStorage.setItem(ARENA_COLLAPSED_STORAGE_KEY, collapsed ? '1' : '0');
  }} catch (_err) {{}}
}}

function getInspectorBounds() {{
  const codePane = document.getElementById('codePane');
  const inspectorPanel = document.getElementById('inspectorPanel');
  const inspector = document.getElementById('inspector');
  const splitter = document.getElementById('inspectorSplitter');
  if (!codePane || !inspectorPanel || !inspector) {{
    return {{ min: MIN_INSPECTOR_HEIGHT, max: 500 }};
  }}
  const paneH = codePane.getBoundingClientRect().height;
  const splitterH = splitter
    ? (splitter.getBoundingClientRect().height || INSPECTOR_SPLITTER_HEIGHT)
    : INSPECTOR_SPLITTER_HEIGHT;
  const panelH = inspectorPanel.getBoundingClientRect().height;
  const inspH = inspector.getBoundingClientRect().height;
  const chromeH = Math.max(0, panelH - inspH);
  const available = Math.floor(paneH - MIN_MLIR_PANE_HEIGHT - splitterH - chromeH);
  const max = Math.max(MIN_INSPECTOR_HEIGHT, available);
  return {{ min: MIN_INSPECTOR_HEIGHT, max }};
}}

function syncInspectorExpandButton() {{
  const btn = document.getElementById('inspectorExpandBtn');
  if (!btn) return;
  btn.setAttribute('aria-pressed', inspectorExpanded ? 'true' : 'false');
  btn.title = inspectorExpanded ? 'Restore previous inspector height' : 'Expand inspector height';
}}

function syncInspectorResizeButtons(clamped, bounds) {{
  const codePane = document.getElementById('codePane');
  const shrinkBtn = document.getElementById('shrinkInspectorBtn');
  const growBtn = document.getElementById('growInspectorBtn');
  const resetBtn = document.getElementById('resetInspectorBtn');
  const disableShrink = clamped <= bounds.min;
  const disableGrow = clamped >= bounds.max;
  const disableReset = !(codePane && codePane.style.getPropertyValue('--inspector-height'));
  if (shrinkBtn) {{
    withFocusHandoff(
      shrinkBtn,
      () => {{ shrinkBtn.disabled = disableShrink; }},
      [growBtn, resetBtn, '#inspectorSplitter', '#inspectorExpandBtn']
    );
  }}
  if (growBtn) {{
    withFocusHandoff(
      growBtn,
      () => {{ growBtn.disabled = disableGrow; }},
      [shrinkBtn, resetBtn, '#inspectorSplitter', '#inspectorExpandBtn']
    );
  }}
  if (resetBtn) {{
    withFocusHandoff(
      resetBtn,
      () => {{ resetBtn.disabled = disableReset; }},
      [shrinkBtn, growBtn, '#inspectorSplitter', '#inspectorExpandBtn']
    );
  }}
}}

function syncInspectorSplitterAria() {{
  const splitter = document.getElementById('inspectorSplitter');
  const inspector = document.getElementById('inspector');
  if (!splitter || !inspector) return;
  const bounds = getInspectorBounds();
  const cur = Math.round(inspector.getBoundingClientRect().height || bounds.min);
  const clamped = Math.max(bounds.min, Math.min(bounds.max, cur));
  splitter.setAttribute('aria-valuemin', String(bounds.min));
  splitter.setAttribute('aria-valuemax', String(bounds.max));
  splitter.setAttribute('aria-valuenow', String(clamped));
  syncInspectorResizeButtons(clamped, bounds);
  syncInspectorExpandButton();
}}

function applyInspectorHeight(px, persist) {{
  const codePane = document.getElementById('codePane');
  const splitter = document.getElementById('inspectorSplitter');
  if (!codePane) return;
  const bounds = getInspectorBounds();
  const clamped = Math.round(Math.max(bounds.min, Math.min(bounds.max, px)));
  codePane.style.setProperty('--inspector-height', clamped + 'px');
  if (splitter) {{
    splitter.setAttribute('aria-valuemin', String(bounds.min));
    splitter.setAttribute('aria-valuemax', String(bounds.max));
    splitter.setAttribute('aria-valuenow', String(clamped));
  }}
  if (persist) writeStoredInspectorHeight(clamped);
  syncInspectorResizeButtons(clamped, bounds);
  syncInspectorExpandButton();
}}

function resetInspectorHeight(persist) {{
  const codePane = document.getElementById('codePane');
  if (!codePane) return;
  codePane.style.removeProperty('--inspector-height');
  inspectorExpanded = false;
  inspectorHeightBeforeExpand = null;
  arenaAutoCollapsedByExpand = false;
  if (persist !== false) writeStoredInspectorHeight(null);
  syncInspectorSplitterAria();
}}

function clampInspectorHeightIfSet() {{
  if (isCompactViewport()) return;
  const codePane = document.getElementById('codePane');
  if (!codePane) return;
  const raw = codePane.style.getPropertyValue('--inspector-height');
  if (raw) {{
    const cur = parseFloat(raw);
    if (!Number.isNaN(cur)) {{
      applyInspectorHeight(cur, false);
      return;
    }}
  }}
  syncInspectorSplitterAria();
}}

function setArenaCollapsed(collapsed, persist, reallocate) {{
  const arenaPanel = document.getElementById('arenaPanel');
  const btn = document.getElementById('arenaToggleBtn');
  const inspector = document.getElementById('inspector');
  const codePane = document.getElementById('codePane');
  const next = Boolean(collapsed);
  const wasCollapsed = arenaCollapsed;
  const canMeasure = Boolean(arenaPanel && inspector && !isCompactViewport());
  const prevArenaH = (canMeasure && !wasCollapsed && next)
    ? arenaPanel.getBoundingClientRect().height
    : 0;
  const prevInspectorH = canMeasure ? inspector.getBoundingClientRect().height : 0;

  arenaCollapsed = next;
  if (arenaPanel) arenaPanel.hidden = next;
  if (btn) {{
    btn.setAttribute('aria-expanded', next ? 'false' : 'true');
    btn.title = next
      ? 'Expand Arena Memory & Liveness Summary'
      : 'Collapse Arena Memory & Liveness Summary';
  }}
  if (persist) writeStoredArenaCollapsed(next);

  if (canMeasure && reallocate && wasCollapsed !== next) {{
    if (next && prevArenaH > 0) {{
      applyInspectorHeight(prevInspectorH + prevArenaH, Boolean(persist));
    }} else if (!next && arenaPanel) {{
      const restoredArenaH = arenaPanel.getBoundingClientRect().height;
      const hasCustom = Boolean(codePane && codePane.style.getPropertyValue('--inspector-height'));
      if (hasCustom && restoredArenaH > 0) {{
        applyInspectorHeight(Math.max(MIN_INSPECTOR_HEIGHT, prevInspectorH - restoredArenaH),
          Boolean(persist));
      }} else {{
        clampInspectorHeightIfSet();
      }}
    }}
  }} else {{
    clampInspectorHeightIfSet();
  }}
}}

function toggleInspectorExpanded() {{
  if (isCompactViewport()) return;
  const codePane = document.getElementById('codePane');
  const inspector = document.getElementById('inspector');
  if (!codePane || !inspector) return;
  if (!inspectorExpanded) {{
    const raw = codePane.style.getPropertyValue('--inspector-height');
    const cur = raw ? parseFloat(raw) : NaN;
    inspectorHeightBeforeExpand = !Number.isNaN(cur) ? cur : null;
    arenaAutoCollapsedByExpand = false;
    let bounds = getInspectorBounds();
    if (!arenaCollapsed && inspector.scrollHeight > bounds.max) {{
      arenaAutoCollapsedByExpand = true;
      setArenaCollapsed(true, false, false);
      bounds = getInspectorBounds();
    }}
    inspectorExpanded = true;
    applyInspectorHeight(bounds.max, true);
    announceStatus('Selected operation inspector expanded.');
  }} else {{
    inspectorExpanded = false;
    if (arenaAutoCollapsedByExpand) {{
      arenaAutoCollapsedByExpand = false;
      setArenaCollapsed(false, false, false);
    }}
    if (inspectorHeightBeforeExpand !== null) {{
      applyInspectorHeight(inspectorHeightBeforeExpand, true);
      inspectorHeightBeforeExpand = null;
    }} else {{
      resetInspectorHeight(true);
    }}
    announceStatus('Selected operation inspector restored.');
  }}
}}

function setupInspectorSplitter() {{
  const splitter = document.getElementById('inspectorSplitter');
  const inspector = document.getElementById('inspector');
  const expandBtn = document.getElementById('inspectorExpandBtn');
  const arenaBtn = document.getElementById('arenaToggleBtn');
  if (!splitter || !inspector) return;
  let dragging = false;
  let startY = 0;
  let startHeight = 0;

  const stopDrag = (e) => {{
    if (!dragging) return;
    dragging = false;
    splitter.classList.remove('dragging');
    document.body.classList.remove('resizing-inspector');
    if (e && typeof splitter.releasePointerCapture === 'function') {{
      try {{ splitter.releasePointerCapture(e.pointerId); }} catch (_err) {{}}
    }}
    const cur = inspector.getBoundingClientRect().height;
    writeStoredInspectorHeight(cur);
  }};

  splitter.addEventListener('pointerdown', e => {{
    if (e.button !== 0 || isCompactViewport()) return;
    e.preventDefault();
    dragging = true;
    inspectorExpanded = false;
    arenaAutoCollapsedByExpand = false;
    startY = e.clientY;
    startHeight = inspector.getBoundingClientRect().height;
    splitter.classList.add('dragging');
    document.body.classList.add('resizing-inspector');
    if (typeof splitter.setPointerCapture === 'function') {{
      try {{ splitter.setPointerCapture(e.pointerId); }} catch (_err) {{}}
    }}
  }});
  splitter.addEventListener('pointermove', e => {{
    if (!dragging) return;
    applyInspectorHeight(startHeight + (startY - e.clientY), false);
  }});
  splitter.addEventListener('pointerup', stopDrag);
  splitter.addEventListener('pointercancel', stopDrag);
  splitter.addEventListener('lostpointercapture', stopDrag);
  splitter.addEventListener('dblclick', () => {{
    resetInspectorHeight(true);
    announceStatus('Selected operation inspector height reset.');
  }});
  splitter.addEventListener('keydown', e => {{
    if (isCompactViewport()) return;
    const bounds = getInspectorBounds();
    const cur = inspector.getBoundingClientRect().height;
    const step = e.shiftKey ? INSPECTOR_SPLITTER_STEP * 2 : INSPECTOR_SPLITTER_STEP;
    if (e.key === 'ArrowUp') {{
      e.preventDefault();
      e.stopPropagation();
      inspectorExpanded = false;
      arenaAutoCollapsedByExpand = false;
      applyInspectorHeight(cur + step, true);
    }} else if (e.key === 'ArrowDown') {{
      e.preventDefault();
      e.stopPropagation();
      inspectorExpanded = false;
      arenaAutoCollapsedByExpand = false;
      applyInspectorHeight(cur - step, true);
    }} else if (e.key === 'Home') {{
      e.preventDefault();
      e.stopPropagation();
      inspectorExpanded = false;
      arenaAutoCollapsedByExpand = false;
      applyInspectorHeight(bounds.min, true);
    }} else if (e.key === 'End') {{
      e.preventDefault();
      e.stopPropagation();
      inspectorExpanded = false;
      arenaAutoCollapsedByExpand = false;
      applyInspectorHeight(bounds.max, true);
    }}
  }});
  const shrinkBtn = document.getElementById('shrinkInspectorBtn');
  const growBtn = document.getElementById('growInspectorBtn');
  const resetBtn = document.getElementById('resetInspectorBtn');
  if (shrinkBtn) {{
    shrinkBtn.addEventListener('click', () => {{
      if (isCompactViewport()) return;
      inspectorExpanded = false;
      arenaAutoCollapsedByExpand = false;
      const cur = inspector.getBoundingClientRect().height;
      applyInspectorHeight(cur - INSPECTOR_SPLITTER_STEP, true);
    }});
  }}
  if (growBtn) {{
    growBtn.addEventListener('click', () => {{
      if (isCompactViewport()) return;
      inspectorExpanded = false;
      arenaAutoCollapsedByExpand = false;
      const cur = inspector.getBoundingClientRect().height;
      applyInspectorHeight(cur + INSPECTOR_SPLITTER_STEP, true);
    }});
  }}
  if (resetBtn) {{
    resetBtn.addEventListener('click', () => {{
      resetInspectorHeight(true);
      announceStatus('Selected operation inspector height reset.');
    }});
  }}
  if (expandBtn) {{
    expandBtn.addEventListener('click', () => toggleInspectorExpanded());
  }}
  if (arenaBtn) {{
    arenaBtn.addEventListener('click', () => {{
      arenaAutoCollapsedByExpand = false;
      const next = !arenaCollapsed;
      setArenaCollapsed(next, true, true);
      announceStatus(next ? 'Arena summary collapsed.' : 'Arena summary expanded.');
    }});
  }}
  const savedArena = readStoredArenaCollapsed();
  setArenaCollapsed(savedArena, false, false);
  const savedHeight = readStoredInspectorHeight();
  if (savedHeight !== null && !isCompactViewport()) {{
    applyInspectorHeight(savedHeight, false);
  }} else {{
    syncInspectorSplitterAria();
  }}
}}

document.getElementById('prevBtn').onclick = () => stepVisible(-1);
document.getElementById('nextBtn').onclick = () => stepVisible(1);
document.getElementById('changedOnlyBtn').onclick = () => {{
  changedOnly = !changedOnly;
  if (changedOnly) {{
    const visible = getVisibleFrameIndices();
    const snapped = findNearestVisibleIndex(visible, currentIdx);
    if (snapped !== null) {{
      currentIdx = snapped;
    }}
  }}
  renderSidebar();
  renderMain();
}};
document.getElementById('timelineToggleBtn').onclick = () => {{
  setCompactTimelineOpen(!compactTimelineOpen);
}};
const compactTabsEl = document.getElementById('compactTabs');
if (compactTabsEl) {{
  compactTabsEl.querySelectorAll('[role="tab"]').forEach(tab => {{
    tab.onclick = () => setActiveCompactPane(tab.dataset.pane, false);
  }});
  compactTabsEl.addEventListener('keydown', e => {{
    const tabs = Array.from(compactTabsEl.querySelectorAll('[role="tab"]'));
    const idx = tabs.indexOf(document.activeElement);
    if (idx < 0) return;
    if (e.key === 'ArrowRight') {{
      e.preventDefault();
      e.stopPropagation();
      const next = tabs[(idx + 1) % tabs.length];
      setActiveCompactPane(next.dataset.pane, true);
    }} else if (e.key === 'ArrowLeft') {{
      e.preventDefault();
      e.stopPropagation();
      const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
      setActiveCompactPane(prev.dataset.pane, true);
    }} else if (e.key === 'Home') {{
      e.preventDefault();
      e.stopPropagation();
      setActiveCompactPane(tabs[0].dataset.pane, true);
    }} else if (e.key === 'End') {{
      e.preventDefault();
      e.stopPropagation();
      setActiveCompactPane(tabs[tabs.length - 1].dataset.pane, true);
    }} else if (e.key === 'Enter' || e.key === ' ') {{
      e.preventDefault();
      e.stopPropagation();
      setActiveCompactPane(tabs[idx].dataset.pane, true);
    }}
  }});
}}
const graphSearchInputEl = document.getElementById('graphSearchInput');
if (graphSearchInputEl) {{
  graphSearchInputEl.addEventListener('input', e => {{
    searchQuery = e.target.value || '';
    activeMatchIdx = -1;
    renderGraph(true);
    if (searchQuery.trim().length > 0 && activeMatchIdx >= 0) {{
      syncActiveSearchMatch(true);
    }}
  }});
  graphSearchInputEl.addEventListener('keydown', e => {{
    if (e.key === 'Enter') {{
      e.preventDefault();
      stepSearchMatch(e.shiftKey ? -1 : 1);
      return;
    }}
    if (e.key === 'Escape') {{
      e.preventDefault();
      e.stopPropagation();
      if (e.target.value || searchQuery.trim().length > 0) {{
        clearGraphSearch('#graphSearchInput');
      }} else {{
        const vp = document.getElementById('graphViewport');
        if (vp) vp.focus({{ preventScroll: true }});
        else e.target.blur();
      }}
    }}
  }});
}}
const clearSearchBannerBtn = document.getElementById('clearSearchBannerBtn');
if (clearSearchBannerBtn) {{
  clearSearchBannerBtn.onclick = () => clearGraphSearch('#graphSearchInput');
}}
const searchPrevBtn = document.getElementById('searchPrevBtn');
if (searchPrevBtn) searchPrevBtn.onclick = () => stepSearchMatch(-1);
const searchNextBtn = document.getElementById('searchNextBtn');
if (searchNextBtn) searchNextBtn.onclick = () => stepSearchMatch(1);
const searchFilterOnlyBtn = document.getElementById('searchFilterOnlyBtn');
if (searchFilterOnlyBtn) {{
  searchFilterOnlyBtn.onclick = () => {{
    searchFilterOnly = !searchFilterOnly;
    syncSearchControls();
    renderGraph(false);
    if (searchQuery.trim().length > 0 && activeMatchIdx >= 0) {{
      syncActiveSearchMatch(true);
    }}
  }};
}}
document.getElementById('prevChangeBtn').onclick = () => {{
  jumpToDiffChange(currentChangeIdx - 1);
}};
document.getElementById('nextChangeBtn').onclick = () => {{
  jumpToDiffChange(currentChangeIdx + 1);
}};
document.getElementById('wrapToggleBtn').onclick = () => {{
  setMlirWrap(!wrapMlir);
}};
document.getElementById('copyMlirBtn').onclick = () => copyActiveMlir();
document.getElementById('diffToggleBtn').onclick = () => {{
  if (FRAMES.length <= 1 || currentIdx === 0) return;
  showDiff = !showDiff;
  const f = FRAMES[currentIdx];
  renderMlirPane(f, showDiff);
  if (selectedNodeId && f && f.graph) {{
    const node = f.graph.nodes.find(n => n.id === selectedNodeId);
    if (node) highlightMlirForNode(node, f.graph.edges || [], !showDiff);
  }} else if (selectedEdgePresent && selectedEdgeInfo && f && f.graph) {{
    const prodNode = f.graph.nodes.find(n => n.id === selectedEdgeInfo.from) || null;
    highlightMlirForNode(prodNode, f.graph.edges || [], !showDiff);
  }}
}};
const mlirCodeEl = document.getElementById('mlirCode');
const mlirPanelEl = document.getElementById('mlirPanel');
const mlirJumpBtn = document.getElementById('mlirJumpBtn');
const activateMlirNode = (targetId) => {{
  if (!targetId) return;
  if (window.matchMedia && window.matchMedia('(max-width: 1024px)').matches) {{
    setActiveCompactPane('graph', false);
  }}
  jumpToNodeById(targetId);
}};
if (mlirJumpBtn) {{
  mlirJumpBtn.onclick = () => activateMlirNode(mlirJumpBtn.dataset.nodeId || '');
}}
if (mlirPanelEl) {{
  mlirPanelEl.addEventListener('mouseleave', () => {{
    if (hoveredMlirNodeId !== null) {{
      hoveredMlirNodeId = null;
      updateMlirActionBar();
    }}
  }});
}}
if (mlirCodeEl) {{
  const activateMlirLine = (lineEl) => {{
    const targetId = lineEl && lineEl.dataset ? lineEl.dataset.nodeId : '';
    activateMlirNode(targetId);
  }};
  mlirCodeEl.addEventListener('mouseover', e => {{
    if (!e.target || typeof e.target.closest !== 'function') return;
    const lineEl = e.target.closest('[data-node-id]');
    if (!lineEl || !mlirCodeEl.contains(lineEl)) return;
    const nextId = lineEl.dataset.nodeId || null;
    if (nextId !== hoveredMlirNodeId) {{
      hoveredMlirNodeId = nextId;
      updateMlirActionBar();
    }}
  }});
  mlirCodeEl.addEventListener('focusin', e => {{
    if (!e.target || typeof e.target.closest !== 'function') return;
    const lineEl = e.target.closest('[data-node-id]');
    const nextId = (lineEl && mlirCodeEl.contains(lineEl))
      ? (lineEl.dataset.nodeId || null)
      : null;
    if (nextId !== focusedMlirNodeId) {{
      focusedMlirNodeId = nextId;
      updateMlirActionBar();
    }}
  }});
  mlirCodeEl.addEventListener('focusout', e => {{
    const rel = e.relatedTarget;
    if (rel && (rel === mlirJumpBtn || mlirCodeEl.contains(rel))) return;
    if (focusedMlirNodeId !== null) {{
      focusedMlirNodeId = null;
      updateMlirActionBar();
    }}
  }});
  mlirCodeEl.addEventListener('click', e => {{
    const sel = window.getSelection ? String(window.getSelection()) : '';
    if (sel.length > 0) return;
    const lineEl = e.target.closest('[data-node-id]');
    if (!lineEl || !mlirCodeEl.contains(lineEl)) return;
    activateMlirLine(lineEl);
  }});
  mlirCodeEl.addEventListener('keydown', e => {{
    if (e.key !== 'Enter' && e.key !== ' ') return;
    const lineEl = e.target.closest('[data-node-id]');
    if (!lineEl || !mlirCodeEl.contains(lineEl)) return;
    e.preventDefault();
    e.stopPropagation();
    activateMlirLine(lineEl);
  }});
}}
document.getElementById('copyNodeJsonBtn').onclick = () => copySelectedNodeJson();
document.getElementById('clearSelectionBtn').onclick = () => clearSelection();
const layoutVerticalBtn = document.getElementById('layoutVerticalBtn');
if (layoutVerticalBtn) {{
  layoutVerticalBtn.onclick = () => setLayoutDirection('td', {{
    persist: true,
    relayout: true,
    announce: true
  }});
}}
const layoutHorizontalBtn = document.getElementById('layoutHorizontalBtn');
if (layoutHorizontalBtn) {{
  layoutHorizontalBtn.onclick = () => setLayoutDirection('lr', {{
    persist: true,
    relayout: true,
    announce: true
  }});
}}
const edgeLabelsToggleBtn = document.getElementById('edgeLabelsToggleBtn');
if (edgeLabelsToggleBtn) {{
  edgeLabelsToggleBtn.onclick = () => {{
    showEdgeLabels = !showEdgeLabels;
    edgeLabelsToggleBtn.setAttribute('aria-pressed', showEdgeLabels ? 'true' : 'false');
    updateEdgeLabelVisibility();
  }};
}}
window.addEventListener('keydown', e => {{
  const active = document.activeElement;
  const inTextInput = Boolean(
    active && (active.closest('input, textarea, select') || active.isContentEditable)
  );
  if ((e.ctrlKey || e.metaKey) && e.shiftKey && String(e.key || '').toLowerCase() === 'e') {{
    e.preventDefault();
    exportGraphSvg();
    return;
  }}
  if (
    (e.ctrlKey || e.metaKey)
    && e.shiftKey
    && !e.altKey
    && String(e.key || '').toLowerCase() === 'l'
  ) {{
    e.preventDefault();
    toggleLayoutDirection();
    return;
  }}
  if (
    (e.ctrlKey || e.metaKey)
    && !e.shiftKey
    && !e.altKey
    && String(e.key || '').toLowerCase() === 'f'
  ) {{
    e.preventDefault();
    focusGraphSearch();
    return;
  }}
  const exportToastEl = document.getElementById('exportToast');
  const hasExportToast = Boolean(exportToastEl && !exportToastEl.hidden);
  if (e.key === 'Escape' && !inTextInput && hasExportToast) {{
    e.preventDefault();
    hideExportToast();
    return;
  }}
  const hasActiveSearch = searchQuery.trim().length > 0;
  if (
    e.key === 'Escape'
    && !inTextInput
    && (
      hasActiveSearch
      || selectedNodeId
      || selectedNodeKey
      || selectedEdgeKey
      || hoveredMlirNodeId
      || focusedMlirNodeId
    )
  ) {{
    e.preventDefault();
    if (hasActiveSearch) {{
      withFocusHandoff(
        active,
        () => clearGraphSearch(null),
        ['#graphViewport', '#graphSearchInput']
      );
    }} else if (selectedNodeId || selectedNodeKey || selectedEdgeKey) {{
      clearSelection();
    }} else {{
      hoveredMlirNodeId = null;
      focusedMlirNodeId = null;
      updateMlirActionBar();
    }}
    return;
  }}
  if (handleGraphZoomKey(e)) return;
  if (FRAMES.length <= 1) return;
  if (
    active
    && (
      active.id === 'mlirCode'
      || active.id === 'paneSplitter'
      || active.id === 'inspectorSplitter'
      || active.id === 'graphViewport'
      || active.closest('#mlirCode')
      || active.closest('#graphViewport')
      || active.closest('#graphViewportShell')
      || inTextInput
      || active.closest('[role="tablist"]')
    )
  ) {{
    return;
  }}
  if (e.key === 'ArrowLeft') stepVisible(-1);
  if (e.key === 'ArrowRight') stepVisible(1);
}});

if (compactViewportQuery) {{
  const onCompactChange = () => {{
    syncCompactTabpanelSemantics();
    clampInspectorHeightIfSet();
  }};
  if (typeof compactViewportQuery.addEventListener === 'function') {{
    compactViewportQuery.addEventListener('change', onCompactChange);
  }} else if (typeof compactViewportQuery.addListener === 'function') {{
    compactViewportQuery.addListener(onCompactChange);
  }}
}}
if (narrowViewportQuery) {{
  const onNarrowChange = () => {{
    syncLayoutToggleState();
    renderEdgeOverlays();
    if (layoutDirection === 'lr') {{
      frameInitialViewport();
    }}
    scheduleEdgeOverlayUpdate();
  }};
  if (typeof narrowViewportQuery.addEventListener === 'function') {{
    narrowViewportQuery.addEventListener('change', onNarrowChange);
  }} else if (typeof narrowViewportQuery.addListener === 'function') {{
    narrowViewportQuery.addListener(onNarrowChange);
  }}
}}
syncCompactTabpanelSemantics();
setupThemeSwitcher();
setupPaneSplitter();
setupInspectorSplitter();
setupViewportPanZoom();
setupMinimap();
setupGraphExportControls();
if (typeof ResizeObserver === 'function') {{
  const canvasHost = document.getElementById('canvasContent');
  if (canvasHost) {{
    const ro = new ResizeObserver(() => scheduleEdgeOverlayUpdate());
    ro.observe(canvasHost);
  }}
}}
setMlirWrap(false);
setCompactTimelineOpen(false);
setActiveCompactPane('graph', false);
setLayoutDirection(resolveInitialLayoutDirection(), {{
  persist: false,
  relayout: false,
  announce: false,
  allowWhenNarrow: true
}});
selectStep(FRAMES.length - 1);
frameInitialViewport();
themeInitialized = true;
</script>
</body>
</html>"##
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

    #[test]
    fn timeline_html_emits_polite_aria_status_live_regions() {
        let html = render_timeline_html(&[]);

        let match_count_tag = html
            .split("<span")
            .find(|chunk| chunk.contains(r#"id="graphMatchCount""#))
            .and_then(|chunk| chunk.split('>').next())
            .expect("static #graphMatchCount span must exist");
        assert!(
            match_count_tag.contains(r#"role="status""#)
                && match_count_tag.contains(r#"aria-live="polite""#)
                && match_count_tag.contains(r#"aria-atomic="true""#),
            "#graphMatchCount must expose polite ARIA status live-region attributes: \
             {match_count_tag}"
        );

        let diff_nav_tag = html
            .split("<span")
            .find(|chunk| chunk.contains(r#"id="diffNavPos""#))
            .and_then(|chunk| chunk.split('>').next())
            .expect("static #diffNavPos span must exist");
        assert!(
            diff_nav_tag.contains(r#"role="status""#)
                && diff_nav_tag.contains(r#"aria-live="polite""#)
                && diff_nav_tag.contains(r#"aria-atomic="true""#),
            "#diffNavPos must expose polite ARIA status live-region attributes: {diff_nav_tag}"
        );

        assert!(
            !html.contains("summaryBar.innerHTML"),
            "#diffSummaryBar must stay persistently mounted instead of rebuilding via innerHTML"
        );
        assert!(html.contains("MATCH_COUNT_DEBOUNCE_MS = 200"));
        assert!(html.contains("0 matching nodes"));
        assert!(html.contains("Change ${currentChangeIdx + 1} of ${total}"));
        assert!(html.contains("'No changes'"));
    }

    const MERMAID_HEADER: &str = concat!(
        "flowchart TD\n",
        "  classDef arg fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e\n",
        "  classDef constant fill:#fef3c7,stroke:#d97706,color:#78350f\n",
        "  classDef shape fill:#f3e8ff,stroke:#9333ea,color:#581c87\n",
        "  classDef quant fill:#fce7f3,stroke:#db2777,color:#831843\n",
        "  classDef composite fill:#dcfce7,stroke:#16a34a,color:#14532d\n",
        "  classDef return fill:#e2e8f0,stroke:#475569,color:#0f172a\n",
        "  classDef compute fill:#f8fafc,stroke:#334155,color:#0f172a\n",
    );

    fn dot_header(mod_name: &str) -> String {
        format!(
            concat!(
                "digraph \"{}\" {{\n",
                "  rankdir=TB;\n",
                "  node [shape=box, style=\"rounded,filled\", ",
                "fillcolor=\"#f8fafc\", fontname=\"monospace\"];\n",
                "  edge [fontname=\"monospace\", fontsize=10];\n",
            ),
            mod_name
        )
    }

    #[test]
    fn render_mermaid_and_dot_empty_module() {
        let mut module = Module::new(None);
        assert_eq!(render_mermaid(&module), MERMAID_HEADER);
        assert_eq!(
            render_dot(&module),
            format!("{}}}\n", dot_header("castforge_module"))
        );

        module.name = Some("empty_mod".to_string());
        assert_eq!(render_mermaid(&module), MERMAID_HEADER);
        assert_eq!(
            render_dot(&module),
            format!("{}}}\n", dot_header("empty_mod"))
        );
    }

    #[test]
    fn render_mermaid_and_dot_single_block_exact() {
        let mlir = concat!(
            "module @single {\n",
            "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %c = stablehlo.constant dense<1.0> : tensor<4xf32>\n",
            "    %y = stablehlo.add %x, %c : tensor<4xf32>\n",
            "    func.return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = crate::ir::parse_mlir(mlir).expect("parse single-block module");

        let expected_mmd = format!(
            concat!(
                "{}",
                "  subgraph fn_main[\"func.func @main\"]\n",
                "    N1([\"%x : tensor&lt;4xf32&gt;\"])\n",
                "    class N1 arg\n",
                "    N2[\"%c = stablehlo.constant\"]\n",
                "    class N2 constant\n",
                "    N3[\"%y = stablehlo.add\"]\n",
                "    class N3 compute\n",
                "    N1 -->|\"tensor&lt;4xf32&gt;\"| N3\n",
                "    N2 -->|\"tensor&lt;4xf32&gt;\"| N3\n",
                "    N4[\"func.return\"]\n",
                "    class N4 return\n",
                "    N3 -->|\"tensor&lt;4xf32&gt;\"| N4\n",
                "  end\n",
            ),
            MERMAID_HEADER
        );
        assert_eq!(render_mermaid(&module), expected_mmd);

        let expected_dot = format!(
            concat!(
                "{}",
                "  subgraph cluster_main {{\n",
                "    label=\"func.func @main\";\n",
                "    n1 [label=\"%x\\ntensor<4xf32>\", shape=oval, fillcolor=\"#e0f2fe\"];\n",
                "    n2 [label=\"%c = stablehlo.constant\", fillcolor=\"#fef3c7\"];\n",
                "    n3 [label=\"%y = stablehlo.add\", fillcolor=\"#f8fafc\"];\n",
                "    n1 -> n3 [label=\"tensor<4xf32>\"];\n",
                "    n2 -> n3 [label=\"tensor<4xf32>\"];\n",
                "    n4 [label=\"func.return\", fillcolor=\"#e2e8f0\"];\n",
                "    n3 -> n4 [label=\"tensor<4xf32>\"];\n",
                "  }}\n",
                "}}\n",
            ),
            dot_header("single")
        );
        assert_eq!(render_dot(&module), expected_dot);
    }

    #[test]
    fn render_mermaid_and_dot_multi_block_exact() {
        let mlir = concat!(
            "module @multi {\n",
            "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    \"cf.br\"(%x) : (tensor<4xf32>) -> ()\n",
            "  ^bb1(%a: tensor<4xf32>):\n",
            "    %b = stablehlo.multiply %a, %a : tensor<4xf32>\n",
            "    func.return %b : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = crate::ir::parse_mlir(mlir).expect("parse multi-block module");

        let expected_mmd = format!(
            concat!(
                "{}",
                "  subgraph fn_main[\"func.func @main\"]\n",
                "    subgraph fn_main__bb0[\"^bb0\"]\n",
                "      N1([\"%x : tensor&lt;4xf32&gt;\"])\n",
                "      class N1 arg\n",
                "      N2[\"cf.br\"]\n",
                "      class N2 compute\n",
                "      N1 -->|\"tensor&lt;4xf32&gt;\"| N2\n",
                "    end\n",
                "    subgraph fn_main__bb1[\"^bb1\"]\n",
                "      N3([\"%a : tensor&lt;4xf32&gt;\"])\n",
                "      class N3 arg\n",
                "      N4[\"%b = stablehlo.multiply\"]\n",
                "      class N4 compute\n",
                "      N3 -->|\"tensor&lt;4xf32&gt;\"| N4\n",
                "      N3 -->|\"tensor&lt;4xf32&gt;\"| N4\n",
                "      N5[\"func.return\"]\n",
                "      class N5 return\n",
                "      N4 -->|\"tensor&lt;4xf32&gt;\"| N5\n",
                "    end\n",
                "  end\n",
            ),
            MERMAID_HEADER
        );
        assert_eq!(render_mermaid(&module), expected_mmd);

        let expected_dot = format!(
            concat!(
                "{}",
                "  subgraph cluster_main {{\n",
                "    label=\"func.func @main\";\n",
                "    subgraph cluster_main__bb0 {{\n",
                "      label=\"^bb0\";\n",
                "      n1 [label=\"%x\\ntensor<4xf32>\", shape=oval, fillcolor=\"#e0f2fe\"];\n",
                "      n2 [label=\"cf.br\", fillcolor=\"#f8fafc\"];\n",
                "      n1 -> n2 [label=\"tensor<4xf32>\"];\n",
                "    }}\n",
                "    subgraph cluster_main__bb1 {{\n",
                "      label=\"^bb1\";\n",
                "      n3 [label=\"%a\\ntensor<4xf32>\", shape=oval, fillcolor=\"#e0f2fe\"];\n",
                "      n4 [label=\"%b = stablehlo.multiply\", fillcolor=\"#f8fafc\"];\n",
                "      n3 -> n4 [label=\"tensor<4xf32>\"];\n",
                "      n3 -> n4 [label=\"tensor<4xf32>\"];\n",
                "      n5 [label=\"func.return\", fillcolor=\"#e2e8f0\"];\n",
                "      n4 -> n5 [label=\"tensor<4xf32>\"];\n",
                "    }}\n",
                "  }}\n",
                "}}\n",
            ),
            dot_header("multi")
        );
        assert_eq!(render_dot(&module), expected_dot);
    }

    #[test]
    fn render_mermaid_and_dot_nested_regions_exact() {
        let mlir = concat!(
            "module @nested {\n",
            "  func.func @main(%init: tensor<2xf32>) -> tensor<2xf32> {\n",
            "    %res = \"stablehlo.while\"(%init) ({\n",
            "    ^bb0(%arg0: tensor<2xf32>):\n",
            "      %cond = stablehlo.compare LT, %arg0, %arg0 : ",
            "(tensor<2xf32>, tensor<2xf32>) -> tensor<2xi1>\n",
            "      \"stablehlo.return\"(%cond) : (tensor<2xi1>) -> ()\n",
            "    }, {\n",
            "    ^bb0(%arg1: tensor<2xf32>):\n",
            "      %next = stablehlo.add %arg1, %arg1 : tensor<2xf32>\n",
            "      \"stablehlo.return\"(%next) : (tensor<2xf32>) -> ()\n",
            "    }) : (tensor<2xf32>) -> tensor<2xf32>\n",
            "    func.return %res : tensor<2xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = crate::ir::parse_mlir(mlir).expect("parse nested-region module");

        let expected_mmd = format!(
            concat!(
                "{}",
                "  subgraph fn_main[\"func.func @main\"]\n",
                "    N1([\"%init : tensor&lt;2xf32&gt;\"])\n",
                "    class N1 arg\n",
                "    N2[\"%res = stablehlo.while\"]\n",
                "    class N2 compute\n",
                "    N1 -->|\"tensor&lt;2xf32&gt;\"| N2\n",
                "    N3([\"%arg0 : tensor&lt;2xf32&gt;\"])\n",
                "    class N3 arg\n",
                "    N4[\"%cond = stablehlo.compare\"]\n",
                "    class N4 compute\n",
                "    N3 -->|\"tensor&lt;2xf32&gt;\"| N4\n",
                "    N3 -->|\"tensor&lt;2xf32&gt;\"| N4\n",
                "    N5[\"stablehlo.return\"]\n",
                "    class N5 return\n",
                "    N4 -->|\"tensor&lt;2xi1&gt;\"| N5\n",
                "    N6([\"%arg1 : tensor&lt;2xf32&gt;\"])\n",
                "    class N6 arg\n",
                "    N7[\"%next = stablehlo.add\"]\n",
                "    class N7 compute\n",
                "    N6 -->|\"tensor&lt;2xf32&gt;\"| N7\n",
                "    N6 -->|\"tensor&lt;2xf32&gt;\"| N7\n",
                "    N8[\"stablehlo.return\"]\n",
                "    class N8 return\n",
                "    N7 -->|\"tensor&lt;2xf32&gt;\"| N8\n",
                "    N9[\"func.return\"]\n",
                "    class N9 return\n",
                "    N2 -->|\"tensor&lt;2xf32&gt;\"| N9\n",
                "  end\n",
            ),
            MERMAID_HEADER
        );
        assert_eq!(render_mermaid(&module), expected_mmd);

        let expected_dot = format!(
            concat!(
                "{}",
                "  subgraph cluster_main {{\n",
                "    label=\"func.func @main\";\n",
                "    n1 [label=\"%init\\ntensor<2xf32>\", shape=oval, fillcolor=\"#e0f2fe\"];\n",
                "    n2 [label=\"%res = stablehlo.while\", fillcolor=\"#f8fafc\"];\n",
                "    n1 -> n2 [label=\"tensor<2xf32>\"];\n",
                "    n3 [label=\"%arg0\\ntensor<2xf32>\", shape=oval, fillcolor=\"#e0f2fe\"];\n",
                "    n4 [label=\"%cond = stablehlo.compare\", fillcolor=\"#f8fafc\"];\n",
                "    n3 -> n4 [label=\"tensor<2xf32>\"];\n",
                "    n3 -> n4 [label=\"tensor<2xf32>\"];\n",
                "    n5 [label=\"stablehlo.return\", fillcolor=\"#e2e8f0\"];\n",
                "    n4 -> n5 [label=\"tensor<2xi1>\"];\n",
                "    n6 [label=\"%arg1\\ntensor<2xf32>\", shape=oval, fillcolor=\"#e0f2fe\"];\n",
                "    n7 [label=\"%next = stablehlo.add\", fillcolor=\"#f8fafc\"];\n",
                "    n6 -> n7 [label=\"tensor<2xf32>\"];\n",
                "    n6 -> n7 [label=\"tensor<2xf32>\"];\n",
                "    n8 [label=\"stablehlo.return\", fillcolor=\"#e2e8f0\"];\n",
                "    n7 -> n8 [label=\"tensor<2xf32>\"];\n",
                "    n9 [label=\"func.return\", fillcolor=\"#e2e8f0\"];\n",
                "    n2 -> n9 [label=\"tensor<2xf32>\"];\n",
                "  }}\n",
                "}}\n",
            ),
            dot_header("nested")
        );
        assert_eq!(render_dot(&module), expected_dot);
    }

    #[test]
    fn render_mermaid_and_dot_symbol_collisions_and_escaping_exact() {
        let mlir = concat!(
            "module @esc {\n",
            "  func.func @a(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
            "    func.return %x : tensor<2xf32>\n",
            "  }\n",
            "  func.func @b(%x: tensor<2xf32>) -> tensor<2xf32> {\n",
            "    func.return %x : tensor<2xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut module = crate::ir::parse_mlir(mlir).expect("parse collision/escape module");
        module.name = Some("m\"a\\b\nc".to_string());
        let fns = module.functions();
        module.ops[fns[0]].attributes.insert(
            "sym_name".to_string(),
            Attribute::String("foo-bar".to_string()),
        );
        module.ops[fns[1]].attributes.insert(
            "sym_name".to_string(),
            Attribute::String("foo_bar".to_string()),
        );

        let expected_mmd_col = format!(
            concat!(
                "{}",
                "  subgraph fn_foo_bar[\"func.func @foo-bar\"]\n",
                "    N1([\"%x : tensor&lt;2xf32&gt;\"])\n",
                "    class N1 arg\n",
                "    N2[\"func.return\"]\n",
                "    class N2 return\n",
                "    N1 -->|\"tensor&lt;2xf32&gt;\"| N2\n",
                "  end\n",
                "  subgraph fn_foo_bar_2[\"func.func @foo_bar\"]\n",
                "    N3([\"%x : tensor&lt;2xf32&gt;\"])\n",
                "    class N3 arg\n",
                "    N4[\"func.return\"]\n",
                "    class N4 return\n",
                "    N3 -->|\"tensor&lt;2xf32&gt;\"| N4\n",
                "  end\n",
            ),
            MERMAID_HEADER
        );
        assert_eq!(render_mermaid(&module), expected_mmd_col);

        let expected_dot_col = format!(
            concat!(
                "{}",
                "  subgraph cluster_foo_bar {{\n",
                "    label=\"func.func @foo-bar\";\n",
                "    n1 [label=\"%x\\ntensor<2xf32>\", shape=oval, fillcolor=\"#e0f2fe\"];\n",
                "    n2 [label=\"func.return\", fillcolor=\"#e2e8f0\"];\n",
                "    n1 -> n2 [label=\"tensor<2xf32>\"];\n",
                "  }}\n",
                "  subgraph cluster_foo_bar_2 {{\n",
                "    label=\"func.func @foo_bar\";\n",
                "    n3 [label=\"%x\\ntensor<2xf32>\", shape=oval, fillcolor=\"#e0f2fe\"];\n",
                "    n4 [label=\"func.return\", fillcolor=\"#e2e8f0\"];\n",
                "    n3 -> n4 [label=\"tensor<2xf32>\"];\n",
                "  }}\n",
                "}}\n",
            ),
            dot_header(r#"m\"a\\b c"#)
        );
        assert_eq!(render_dot(&module), expected_dot_col);

        module.ops[fns[0]].attributes.insert(
            "sym_name".to_string(),
            Attribute::String("a\"<b>#c|d\\e\nf".to_string()),
        );
        let mmd_esc = render_mermaid(&module);
        assert!(mmd_esc.contains(
            "subgraph fn_a__b__c_d_e_f[\"func.func @a&quot;&lt;b&gt;#35;c#124;d\\e f\"]\n"
        ));
        let dot_esc = render_dot(&module);
        assert!(dot_esc.contains("    label=\"func.func @a\\\"<b>#c|d\\\\e f\";\n"));
    }

    #[test]
    fn timeline_html_unifies_visible_frame_navigation_and_changed_counts() {
        let html = render_timeline_html(&[]);

        for needle in [
            r#"id="changedOnlyLabel""#,
            "function getVisibleFrameIndices()",
            "if (!changedOnly || i === 0 || FRAMES[i].changed === true)",
            "function findNearestVisibleIndex(visible, targetIdx)",
            "function stepVisible(delta)",
            "function updateChangedOnlyButton()",
            "Changed only (${changedCount}/${totalPasses})",
            "Baseline (${changedCount} changed)",
            "Baseline + ${visiblePos} / ${changedCount} changed",
            "${prefix} · Step #${f.step_index}: ${f.pass_name}",
            "document.getElementById('prevBtn').onclick = () => stepVisible(-1);",
            "document.getElementById('nextBtn').onclick = () => stepVisible(1);",
            "if (e.key === 'ArrowLeft') stepVisible(-1);",
            "if (e.key === 'ArrowRight') stepVisible(1);",
            "No passes modified the IR.",
            "Show all passes",
            "showAllPassesBtn",
            "badge preset",
            "badge pinned",
        ] {
            assert!(html.contains(needle), "rendered HTML missing `{needle}`");
        }
        assert!(
            !html.contains("selectStep(currentIdx - 1)")
                && !html.contains("selectStep(currentIdx + 1)"),
            "navigation controls must step via stepVisible rather than raw index arithmetic"
        );
    }

    #[test]
    fn timeline_html_emits_inspector_jump_pills_and_deselection_controls() {
        let html = render_timeline_html(&[]);

        for needle in [
            r#"id="clearSelectionBtn""#,
            r#"class="mini-btn inspector-clear-btn""#,
            "function clearSelection()",
            "function jumpToNodeById(targetId)",
            "function formatJumpPillLabel(target, edges)",
            "class=\"jump-pill ${relClass}\"",
            "Producers (${producerNodes.length})",
            "Consumers (${consumerNodes.length})",
            "None (dead op)",
            "if (resNames.length > 0 && resNames[0])",
            "return raw.includes(defTok + ' =') || raw.includes(defTok + ',');",
            "if (selectedNodeId === n.id)",
            "e.key === 'Escape'",
            ".jump-pill.producer {",
            ".jump-pill.consumer {",
        ] {
            assert!(
                html.contains(needle),
                "rendered timeline HTML missing `{needle}`"
            );
        }
        assert!(
            !html.contains("<b>SSA:</b>"),
            "inspector must deduplicate SSA into the Results row"
        );
    }

    #[test]
    fn timeline_html_emits_proportional_grid_and_compact_pane_switcher() {
        let html = render_timeline_html(&[]);

        // Proportional desktop grid tracks with reserved center canvas width.
        assert!(
            html.contains("clamp(180px, 18vw, 250px)")
                && html.contains("minmax(420px, 1fr)")
                && html.contains("clamp(280px, 27vw, 420px)"),
            "multi-frame .workspace must use proportional clamp() tracks and >=420px center min"
        );
        assert!(
            html.contains("clamp(280px, 30vw, 440px)"),
            ".workspace.single-frame must use proportional clamp() track for right code pane"
        );

        // Compact viewport unlocks vertical document scroll while keeping inner
        // horizontal/vertical scroll on .canvas-pane.
        let compact_block = html
            .split("@media (max-width: 1024px)")
            .nth(1)
            .expect("@media (max-width: 1024px) block must exist")
            .split("@media (max-height: 500px)")
            .next()
            .expect("@media (max-width: 1024px) must precede @media (max-height: 500px)");
        assert!(
            compact_block.contains("height: auto;")
                && compact_block.contains("min-height: 100vh;")
                && compact_block.contains("min-height: 100dvh;")
                && compact_block.contains("overflow-y: auto;")
                && compact_block.contains("overflow-x: hidden;")
                && compact_block.contains("flex: 1 0 auto;")
                && compact_block.contains("overflow: visible;"),
            "compact layout must unlock vertical body scroll and allow workspace expansion"
        );
        let compact_workspace_main_rule = compact_block
            .split(".workspace-main {")
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect("compact .workspace-main rule must exist");
        assert!(
            compact_workspace_main_rule.contains("flex: 1 0 auto;")
                && compact_workspace_main_rule.contains("overflow: visible;")
                && !compact_workspace_main_rule.contains("overflow: hidden;"),
            "compact .workspace-main must preserve vertical scroll expansion"
        );
        let compact_canvas_rule = compact_block
            .split(".canvas-pane {")
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect("compact .canvas-pane rule must exist");
        assert!(
            compact_canvas_rule.contains("overflow: auto;")
                && !compact_canvas_rule.contains("overflow: visible;")
                && compact_canvas_rule.contains("min-height: 220px;"),
            "compact .canvas-pane must keep overflow: auto and a usable min-height"
        );

        let short_block = html
            .split("@media (max-height: 500px)")
            .nth(1)
            .expect("@media (max-height: 500px) block must exist")
            .split("</style>")
            .next()
            .expect("@media (max-height: 500px) must appear inside <style>");
        assert!(
            short_block.contains("height: auto;")
                && short_block.contains("min-height: 100dvh;")
                && short_block.contains("overflow-y: auto;")
                && short_block.contains("overflow-x: hidden;")
                && short_block.contains("flex: 1 0 auto;")
                && short_block.contains("overflow: visible;"),
            "short-viewport media block must unlock vertical body scroll and workspace expansion"
        );

        // Accessible compact tablist and collapsible timeline controls.
        for needle in [
            r#"<main class="workspace-main""#,
            r#"<section class="canvas-pane""#,
            r#"<section class="code-pane""#,
            r#"id="compactTabs""#,
            r#"role="tablist""#,
            r#"role="tab""#,
            r#"aria-selected="true""#,
            r#"aria-selected="false""#,
            r#"aria-controls="canvasPane""#,
            r#"aria-controls="mlirPanel""#,
            r#"aria-controls="inspectorPanel""#,
            r#"id="inspectorTabBadge""#,
            r#"id="timelineToggleBtn""#,
            r#"aria-controls="sidebarList""#,
            r#"data-active-pane="graph""#,
            "syncCompactTabpanelSemantics",
            "matchMedia('(max-width: 1024px)')",
            "role', 'tabpanel'",
            "setActiveCompactPane",
            "updateInspectorTabBadge",
            "setCompactTimelineOpen",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing compact pane switcher invariant `{needle}`"
            );
        }
    }

    #[test]
    fn timeline_html_preserves_focus_outlines_on_producer_and_consumer_cards() {
        let html = render_timeline_html(&[]);

        let producer_pos = html
            .find(".node-card.is-producer {")
            .expect(".node-card.is-producer rule must exist");
        let consumer_pos = html
            .find(".node-card.is-consumer {")
            .expect(".node-card.is-consumer rule must exist");
        let producer_focus_pos = html
            .find(".node-card.is-producer:focus-visible {")
            .expect(".node-card.is-producer:focus-visible rule must exist");
        let consumer_focus_pos = html
            .find(".node-card.is-consumer:focus-visible {")
            .expect(".node-card.is-consumer:focus-visible rule must exist");

        assert!(
            producer_focus_pos > producer_pos && producer_focus_pos > consumer_pos,
            "producer :focus-visible rule must appear after unfocused relation outline rules"
        );
        assert!(
            consumer_focus_pos > producer_pos && consumer_focus_pos > consumer_pos,
            "consumer :focus-visible rule must appear after unfocused relation outline rules"
        );

        let producer_focus_block = html[producer_focus_pos..]
            .split('}')
            .next()
            .expect("producer :focus-visible block must be terminated");
        assert!(
            producer_focus_block.contains("outline: 2px solid var(--accent);"),
            "producer :focus-visible rule must restore the shared accent focus outline"
        );
        assert!(
            producer_focus_block.contains("outline-offset: 4px;"),
            "producer :focus-visible rule must offset the focus outline outside the ring"
        );
        assert!(
            producer_focus_block.contains(
                "box-shadow: 0 0 0 2px var(--producer-outline), 0 4px 12px rgba(0,0,0,0.25);"
            ),
            "producer :focus-visible rule must preserve the amber producer highlight"
        );

        let consumer_focus_block = html[consumer_focus_pos..]
            .split('}')
            .next()
            .expect("consumer :focus-visible block must be terminated");
        assert!(
            consumer_focus_block.contains("outline: 2px solid var(--accent);"),
            "consumer :focus-visible rule must restore the shared accent focus outline"
        );
        assert!(
            consumer_focus_block.contains("outline-offset: 4px;"),
            "consumer :focus-visible rule must offset the focus outline outside the ring"
        );
        assert!(
            consumer_focus_block.contains(
                "box-shadow: 0 0 0 2px var(--consumer-outline), 0 4px 12px rgba(0,0,0,0.25);"
            ),
            "consumer :focus-visible rule must preserve the emerald consumer highlight"
        );
    }

    #[test]
    fn build_graph_json_truncates_large_dense_elements_and_preserves_type() {
        let large_vals = (0..256)
            .map(|i| format!("{i}.0"))
            .collect::<Vec<_>>()
            .join(", ");
        let mlir = format!(
            concat!(
                "module @dense_trunc {{\n",
                "  func.func @main() -> (tensor<2xf32>, tensor<256xf32>) {{\n",
                "    %s = stablehlo.constant dense<[1.0, 2.0]> : tensor<2xf32>\n",
                "    %big = stablehlo.constant dense<[{vals}]> : tensor<256xf32>\n",
                "    func.return %s, %big : tensor<2xf32>, tensor<256xf32>\n",
                "  }}\n",
                "}}\n",
            ),
            vals = large_vals
        );
        let module = crate::ir::parse_mlir(&mlir).expect("parse dense module");
        let graph = build_graph_json(&module);

        let small_node = graph
            .nodes
            .iter()
            .find(|n| n.result_names.iter().any(|r| r == "%s"))
            .expect("small constant node");
        assert_eq!(
            small_node.attributes.get("value").map(String::as_str),
            Some("dense<[1.0, 2.0]> : tensor<2xf32>")
        );

        let big_node = graph
            .nodes
            .iter()
            .find(|n| n.result_names.iter().any(|r| r == "%big"))
            .expect("large constant node");
        let big_val = big_node
            .attributes
            .get("value")
            .expect("large constant value attribute");
        assert!(big_val.starts_with("dense<[0.0, 1.0, "));
        assert!(big_val.contains("bytes total)> : tensor<256xf32>"));
        assert!(
            big_val.len() < 200,
            "truncated DenseElements attribute should stay compact, got {} bytes",
            big_val.len()
        );
    }

    #[test]
    fn timeline_html_groups_args_and_renders_topological_rank_rows() {
        let html = render_timeline_html(&[]);

        for needle in [
            "width: min(980px, 100%);",
            "width: min(1080px, 100%);",
            ".inputs-strip {",
            ".arg-chip {",
            ".rank-row {",
            ".node-input-pill {",
            "@media (max-width: 640px)",
            "function computeTopologicalRanks(opNodes, edges)",
            "function formatCompactType(ty)",
            "function formatEdgeInputLabel(edge, nodeById)",
            "Inputs (${argNodes.length})",
            "document.querySelectorAll('.node-card, .arg-chip')",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing arg-strip/rank-row invariant `{needle}`"
            );
        }
        assert!(
            !html.contains(".edge-arrow"),
            "linear .edge-arrow divs should be replaced by per-card input pills"
        );
        let arg_consumer_pos = html
            .find(".arg-chip.is-consumer {")
            .expect(".arg-chip.is-consumer rule must exist");
        let arg_prod_focus_pos = html
            .find(".arg-chip.is-producer:focus-visible {")
            .expect(".arg-chip.is-producer:focus-visible rule must exist");
        let arg_cons_focus_pos = html
            .find(".arg-chip.is-consumer:focus-visible {")
            .expect(".arg-chip.is-consumer:focus-visible rule must exist");
        assert!(arg_prod_focus_pos > arg_consumer_pos && arg_cons_focus_pos > arg_consumer_pos);
        assert!(
            html[arg_prod_focus_pos..].contains("outline: 2px solid var(--accent);")
                && html[arg_prod_focus_pos..]
                    .contains("box-shadow: 0 0 0 2px var(--producer-outline)")
                && html[arg_cons_focus_pos..]
                    .contains("box-shadow: 0 0 0 2px var(--consumer-outline)")
        );
    }

    #[test]
    fn diff_mlir_hunks_omits_distant_unchanged_lines_and_emits_hunk_headers() {
        let mut before_lines: Vec<String> = (0..30).map(|i| format!("line_{i}")).collect();
        let mut after_lines = before_lines.clone();
        after_lines[5] = "changed_5".to_string();
        after_lines[24] = "changed_24".to_string();
        before_lines.push(String::new());
        after_lines.push(String::new());

        let diff = diff_mlir_hunks(&before_lines.join("\n"), &after_lines.join("\n"), 3);
        assert!(diff.starts_with("--- a/module.mlir\n+++ b/module.mlir\n"));
        assert!(diff.contains("@@ -3,7 +3,7 @@\n"));
        assert!(diff.contains("@@ -22,7 +22,7 @@\n"));
        assert!(diff.contains("- line_5\n+ changed_5\n"));
        assert!(diff.contains("- line_24\n+ changed_24\n"));
        assert!(diff.ends_with("// Summary: -2 removed / +2 added lines\n"));
        // Distant unchanged lines outside the 3-line context window must not appear.
        assert!(!diff.contains("line_0\n"));
        assert!(!diff.contains("line_14\n"));
        assert!(!diff.contains("line_29\n"));

        // Identical inputs emit zero hunks and a zero summary.
        let same = diff_mlir_hunks("a\nb\nc\n", "a\nb\nc\n", 3);
        assert_eq!(
            same,
            "--- a/module.mlir\n+++ b/module.mlir\n// Summary: -0 removed / +0 added lines\n"
        );
    }

    #[test]
    fn timeline_html_emits_resizable_splitter_toolbar_and_two_way_sync() {
        let html = render_timeline_html(&[]);

        for needle in [
            r#"id="paneSplitter""#,
            r#"role="separator""#,
            r#"aria-orientation="vertical""#,
            r#"aria-controls="codePane""#,
            "var(--code-pane-width, clamp(280px, 27vw, 420px))",
            "var(--code-pane-width, clamp(280px, 30vw, 440px))",
            "function setupPaneSplitter()",
            "function syncPaneResizeButtons(clamped, bounds)",
            "function applyCodePaneWidth(px)",
            "function resetCodePaneWidth()",
            r#"class="pane-resize-controls""#,
            r#"id="narrowPaneBtn""#,
            r#"id="widenPaneBtn""#,
            r#"id="resetPaneBtn""#,
            r#"aria-label="Narrow MLIR pane""#,
            r#"aria-label="Widen MLIR pane""#,
            r#"aria-label="Reset MLIR pane width""#,
            ".pane-resize-btn {\n    min-width: 24px;\n    min-height: 24px;",
            "applyCodePaneWidth(cur - SPLITTER_STEP);",
            "applyCodePaneWidth(cur + SPLITTER_STEP);",
            "resetBtn.addEventListener('click', () => resetCodePaneWidth());",
            r#"id="wrapToggleBtn""#,
            r#"id="copyMlirBtn""#,
            r#"id="vizStatusAnnouncer""#,
            "announceStatus(ok ? 'Copied MLIR to clipboard' : 'Failed to copy MLIR');",
            "function setMlirWrap(enabled)",
            "function copyActiveMlir()",
            "diffBtn.textContent = 'Show Diff';",
            "splitter.addEventListener('lostpointercapture', stopDrag);",
            "n.op_name === 'func.return' && /^\\s*return\\b/.test(raw)",
            "if (!fnDeclRe.test(raw) && !/^\\s*\\^/.test(raw)) return false;",
            "return Boolean(tok && (raw.includes(tok + ':') || raw.includes(tok + ' :')));",
            "if (node.op_name === 'func.return' && /^\\s*return\\b/.test(raw)) return true;",
            "function extractFunctionName(rawLine)",
            "function resolveNodeForMlirLine(rawLine, fnName, nodes, edges)",
            "function annotateMlirLine(span, rawLine, fnName, diffType, nodes, edges)",
            "span.dataset.fn = fnName || '';",
            "foldBtn.dataset.fns = foldFns.join(',');",
            "span.classList.add('mlir-linkable');",
            "pre.wrap-lines {",
            ".mlir-linkable {",
            "Jump to node",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing split-pane/toolbar/sync invariant `{needle}`"
            );
        }

        // WCAG 2.2 SC 2.5.8 / Technique C42 target-size invariants for MLIR code lines.
        let combined_selector = concat!(
            ".code-line,\n  .diff-add,\n  .diff-del,\n",
            "  .diff-meta,\n  .diff-hunk,\n  .diff-ctx {",
        );
        let line_row_rule = html
            .split(combined_selector)
            .nth(1)
            .and_then(|rest| rest.split('}').next())
            .expect("combined MLIR code-line CSS rule must exist");
        assert!(
            line_row_rule.contains("min-height: 24px;"),
            "combined MLIR code-line rule must enforce min-height: 24px"
        );
        for selector in ["  .mlir-line-text {", "  .diff-hunk .mlir-line-text {"] {
            let rule = html
                .split(selector)
                .nth(1)
                .and_then(|rest| rest.split('}').next())
                .unwrap_or_else(|| panic!("CSS rule `{selector}` must exist"));
            assert!(
                rule.contains("padding: 3px 14px 3px 4px;"),
                "CSS rule `{selector}` must enforce padding: 3px 14px 3px 4px"
            );
        }
        let mlir_linkable_rule = html
            .split(".mlir-linkable {")
            .nth(1)
            .and_then(|rest| rest.split('}').next())
            .expect(".mlir-linkable CSS rule must exist");
        assert!(
            mlir_linkable_rule.contains("min-height: 24px;"),
            ".mlir-linkable must enforce min-height: 24px"
        );
        assert!(
            mlir_linkable_rule.contains("min-width: 24px;"),
            ".mlir-linkable must enforce min-width: 24px"
        );

        let compact_block = html
            .split("@media (max-width: 1024px)")
            .nth(1)
            .expect("@media (max-width: 1024px) block must exist");
        assert!(
            compact_block.contains(".pane-splitter {\n      display: none;\n    }"),
            "compact layout must hide desktop .pane-splitter"
        );
        assert!(
            compact_block.contains(".pane-resize-controls {\n      display: none;\n    }"),
            "compact layout must hide desktop .pane-resize-controls"
        );

        let splitter_rule = html
            .split("  .pane-splitter {")
            .nth(1)
            .and_then(|rest| rest.split('}').next())
            .expect("desktop .pane-splitter CSS rule must exist");
        assert!(
            splitter_rule.contains("border-left: 1px solid var(--border-interactive);"),
            "desktop .pane-splitter border must use var(--border-interactive) for >= 3:1 contrast"
        );

        let grip_rule = html
            .split("  .pane-splitter-grip {")
            .nth(1)
            .and_then(|rest| rest.split('}').next())
            .expect(".pane-splitter-grip CSS rule must exist");
        assert!(
            grip_rule.contains("background: var(--muted);"),
            ".pane-splitter-grip fill must use var(--muted) for >= 3:1 contrast"
        );
        assert!(
            !grip_rule.contains("#475569"),
            ".pane-splitter-grip must not use low-contrast #475569 fill"
        );
    }

    #[test]
    fn timeline_html_emits_graph_find_shortcuts_highlights_and_match_navigation() {
        let html = render_timeline_html(&[]);

        for needle in [
            r#"id="graphSearchInput""#,
            r#"aria-keyshortcuts="Control+F Meta+F""#,
            r#"placeholder="Find ops, SSA, types, attrs, or weights (Ctrl+F)""#,
            r#"id="searchPrevBtn""#,
            r#"id="searchNextBtn""#,
            r#"id="searchFilterOnlyBtn""#,
            r#"aria-pressed="false""#,
            "Filter only",
            ".node-card.search-match,",
            ".node-card.search-active-match,",
            ".node-card.search-dimmed,",
            ".edge-path.is-search-match {",
            "let searchFilterOnly = false;",
            "let searchMatchIds = [];",
            "let activeMatchIdx = -1;",
            "function focusGraphSearch()",
            "function syncActiveSearchMatch(shouldPan)",
            "function stepSearchMatch(delta)",
            "if (card) ensureCardInViewport(card);",
            "String(e.key || '').toLowerCase() === 'f'",
            "stepSearchMatch(e.shiftKey ? -1 : 1);",
            "if (e.key === 'Escape')",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing graph find/navigation invariant `{needle}`"
            );
        }

        assert!(
            !html.contains("e.key === '/'"),
            "rendered HTML must not bind single-key '/' search shortcut (WCAG 2.1.4)"
        );
    }

    #[test]
    fn timeline_html_syncs_inspector_on_search_step_global_esc_and_zero_match_banner() {
        let html = render_timeline_html(&[]);

        for needle in [
            r#"id="searchEscHint""#,
            "Esc to clear",
            r#"id="searchZeroMatchBanner""#,
            r#"id="searchZeroMatchText""#,
            r#"id="clearSearchBannerBtn""#,
            "Clear search",
            ".search-zero-match-banner {",
            ".graph-viewport.has-search-banner .graph-stage {",
            "function syncZeroMatchBanner(\
             hasQuery, rawQuery, matchCount, renderedCount, debounce = false)",
            "role=\"status\"",
            "aria-atomic=\"true\"",
            "function clearGraphSearch(focusSelector)",
            "selectNode(target, card, false);",
            "prevFocus.id === 'searchFilterOnlyBtn'",
            "renderGraph(true);\n    if (searchQuery.trim().length > 0 && activeMatchIdx >= 0) \
             {\n      syncActiveSearchMatch(true);\n    }",
            "renderGraph(false);\n    if (searchQuery.trim().length > 0 && activeMatchIdx >= 0) \
             {\n      syncActiveSearchMatch(true);\n    }",
            "if (e.target.closest('#searchZeroMatchBanner, #exportToast')) return;",
            "clearSearchBannerBtn.onclick = () => clearGraphSearch('#graphSearchInput');",
            "const hasActiveSearch = searchQuery.trim().length > 0;",
            "() => clearGraphSearch(null),",
            "['#graphViewport', '#graphSearchInput']",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing search sync / zero-match invariant `{needle}`"
            );
        }
        let banner_open = html
            .split(r#"id="searchZeroMatchBanner""#)
            .nth(1)
            .and_then(|rest| rest.split('>').next())
            .expect("#searchZeroMatchBanner element must exist");
        assert!(
            !banner_open.contains("role=\"status\"") && !banner_open.contains("aria-live="),
            "#searchZeroMatchBanner must not wrap interactive button in a live region"
        );
        let text_open = html
            .split(r#"id="searchZeroMatchText""#)
            .nth(1)
            .and_then(|rest| rest.split('>').next())
            .expect("#searchZeroMatchText element must exist");
        assert!(
            !text_open.contains("role=\"status\"")
                && !text_open.contains("aria-live=")
                && !text_open.contains("aria-atomic="),
            "#searchZeroMatchText inside [hidden] banner must not own a live region"
        );
        let body_prefix = html
            .split("<body>")
            .nth(1)
            .and_then(|rest| rest.split("<header>").next())
            .expect("document root between <body> and <header> must exist");
        assert!(
            !body_prefix.contains("hidden"),
            "root live region announcers must not be inside any [hidden] container"
        );
        let status_open = body_prefix
            .split(r#"id="vizStatusAnnouncer""#)
            .nth(1)
            .and_then(|rest| rest.split('>').next())
            .expect("#vizStatusAnnouncer must be mounted at document root");
        assert!(
            status_open.contains(r#"class="sr-only""#)
                && status_open.contains(r#"role="status""#)
                && status_open.contains(r#"aria-live="polite""#)
                && status_open.contains(r#"aria-atomic="true""#),
            "#vizStatusAnnouncer must be a persistent .sr-only polite atomic status region"
        );
        let alert_open = body_prefix
            .split(r#"id="vizAlertAnnouncer""#)
            .nth(1)
            .and_then(|rest| rest.split('>').next())
            .expect("#vizAlertAnnouncer must be mounted at document root");
        assert!(
            alert_open.contains(r#"class="sr-only""#)
                && alert_open.contains(r#"role="alert""#)
                && alert_open.contains(r#"aria-live="assertive""#)
                && alert_open.contains(r#"aria-atomic="true""#),
            "#vizAlertAnnouncer must be a persistent .sr-only assertive atomic alert region"
        );
        assert!(
            html.contains("function announceStatus(message)")
                && html.contains("function announceAlert(message)"),
            "rendered HTML must define announceStatus and announceAlert helpers"
        );
    }

    #[test]
    fn timeline_html_emits_full_width_scroll_track_sticky_gutter_and_diff_hunk_wrap() {
        let html = render_timeline_html(&[]);

        for needle in [
            ".mlir-code-track {",
            "min-width: 100%;",
            "width: max-content;",
            "pre.wrap-lines .mlir-code-track {",
            "pre.wrap-lines .diff-hunk {",
            ".mlir-line-gutter {",
            "position: sticky;",
            "left: 0;",
            "width: 24px;",
            r#"id="mlirActionBar""#,
            r#"id="mlirActionTarget""#,
            r#"id="mlirJumpBtn""#,
            "function buildMlirLineContent(span, text, isLinkable)",
            "function updateMlirActionBar()",
            "bar.classList.add('is-idle');",
            "jumpBtn.disabled = true;",
            "jumpBtn.removeAttribute('aria-label');",
            "document.createElement('span')",
            "track.className = 'mlir-code-track';",
            "hoveredMlirNodeId || focusedMlirNodeId",
            "rel === mlirJumpBtn || mlirCodeEl.contains(rel)",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing scroll-track/gutter/action-bar invariant `{needle}`"
            );
        }

        assert!(
            !html.contains("padding-right: 84px;"),
            "overlapping padding-right: 84px rule must be removed from .mlir-linkable"
        );
        assert!(
            !html.contains(".mlir-linkable:hover::after"),
            "overlapping ::after jump badge must be removed from .mlir-linkable"
        );
        assert!(
            html.contains(
                ".mlir-action-bar.is-idle .mlir-action-target {\n    color: var(--muted);\n  }"
            ),
            "idle .mlir-action-target must use var(--muted) at full opacity for WCAG contrast"
        );
        assert!(
            html.contains(
                ".mlir-action-target {\n    \
                 font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;\n\
                 \x20\x20\x20\x20font-size: 11px;\n    color: var(--text-secondary);"
            ),
            "active .mlir-action-target must use var(--text-secondary) for hierarchy"
        );
        assert!(
            !html.contains("opacity: 0.78;"),
            "idle .mlir-action-target must not apply opacity: 0.78"
        );
        assert!(
            !html.contains("Jump to linked graph node"),
            "idle #mlirJumpBtn must not override visible label with mismatched aria-label"
        );
    }

    #[test]
    fn render_shared_timeline_html_deduplicates_arc_and_hash_and_renders_hunks() {
        let before_mlir = (0..20)
            .map(|i| format!("  %v{i} = stablehlo.constant dense<{i}.0> : tensor<f32>"))
            .collect::<Vec<_>>()
            .join("\n");
        let after_mlir = before_mlir.replace("dense<10.0>", "dense<99.0>");

        let snap0 = Arc::new(TimelineSnapshot {
            mlir_text: before_mlir.clone(),
            graph: GraphJson {
                module_name: Some("m".to_string()),
                nodes: Vec::new(),
                edges: Vec::new(),
            },
            memory_plan: MemoryPlan::default(),
        });
        // Distinct Arc with identical content tests the hash-bucket dedup path.
        let snap0_dup = Arc::new(TimelineSnapshot {
            mlir_text: before_mlir,
            graph: GraphJson {
                module_name: Some("m".to_string()),
                nodes: Vec::new(),
                edges: Vec::new(),
            },
            memory_plan: MemoryPlan::default(),
        });
        let snap1 = Arc::new(TimelineSnapshot {
            mlir_text: after_mlir,
            graph: GraphJson {
                module_name: Some("m".to_string()),
                nodes: Vec::new(),
                edges: Vec::new(),
            },
            memory_plan: MemoryPlan::default(),
        });

        let frames = vec![
            SharedTimelineFrame {
                step_index: 0,
                pass_name: "Initial IR".to_string(),
                preset: None,
                changed: false,
                ops_removed: 0,
                ops_modified: 0,
                ops_created: 0,
                snapshot: Arc::clone(&snap0),
            },
            SharedTimelineFrame {
                step_index: 1,
                pass_name: "noop-arc".to_string(),
                preset: None,
                changed: false,
                ops_removed: 0,
                ops_modified: 0,
                ops_created: 0,
                snapshot: Arc::clone(&snap0),
            },
            SharedTimelineFrame {
                step_index: 2,
                pass_name: "noop-hash".to_string(),
                preset: None,
                changed: false,
                ops_removed: 0,
                ops_modified: 0,
                ops_created: 0,
                snapshot: snap0_dup,
            },
            SharedTimelineFrame {
                step_index: 3,
                pass_name: "rewrite".to_string(),
                preset: None,
                changed: true,
                ops_removed: 1,
                ops_modified: 0,
                ops_created: 1,
                snapshot: snap1,
            },
        ];

        let html = render_shared_timeline_html(&frames);
        let marker = "const TIMELINE_DATA = ";
        let start = html.find(marker).expect("TIMELINE_DATA marker") + marker.len();
        let tail = &html[start..];
        let end = tail.find(";\n").expect("TIMELINE_DATA terminator");
        let parsed: serde_json::Value =
            serde_json::from_str(&tail[..end]).expect("valid TIMELINE_DATA JSON");

        let snaps = parsed["snapshots"].as_array().expect("snapshots array");
        assert_eq!(snaps.len(), 2, "expected 2 unique snapshots after dedup");
        let out_frames = parsed["frames"].as_array().expect("frames array");
        assert_eq!(out_frames[0]["snapshot_index"], 0);
        assert_eq!(out_frames[1]["snapshot_index"], 0);
        assert_eq!(out_frames[2]["snapshot_index"], 0);
        assert_eq!(out_frames[3]["snapshot_index"], 1);

        let diff_str = out_frames[3]["mlir_diff"]
            .as_str()
            .expect("changed frame must include mlir_diff");
        assert!(diff_str.contains("@@ -8,7 +8,7 @@\n"));
        assert!(!diff_str.contains("%v0 ="));
        assert!(!diff_str.contains("%v19 ="));
        assert!(html.contains(".diff-hunk {"));
        assert!(html.contains("line.startsWith('@@ ')"));

        // Verify enclosing func.func @name is emitted in hunk header for two-way sync.
        let fn_before = (0..12)
            .map(|i| {
                if i == 0 {
                    "  func.func @target_fn(%x: tensor<f32>) -> tensor<f32> {".to_string()
                } else {
                    format!("    %v{i} = stablehlo.constant dense<{i}.0> : tensor<f32>")
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        let fn_after = fn_before.replace("dense<9.0>", "dense<42.0>");
        let fn_diff = diff_mlir_hunks(&fn_before, &fn_after, 3);
        assert!(
            fn_diff.contains("@@ -7,6 +7,6 @@ func.func @target_fn("),
            "expected enclosing func.func header in hunk: {fn_diff}"
        );
    }

    #[test]
    fn diff_mlir_hunks_preserves_visibility_qualified_func_headers() {
        for (decl, expected_prefix) in [
            (
                "  func.func private @priv_fn(%x: tensor<f32>) -> tensor<f32> {",
                "@@ -7,6 +7,6 @@ func.func private @priv_fn(",
            ),
            (
                "  func.func public @pub_fn(%x: tensor<f32>) -> tensor<f32> {",
                "@@ -7,6 +7,6 @@ func.func public @pub_fn(",
            ),
            (
                "  func.func nested @nest_fn(%x: tensor<f32>) -> tensor<f32> {",
                "@@ -7,6 +7,6 @@ func.func nested @nest_fn(",
            ),
            (
                "  func.func   private   @spaced_fn(%x: tensor<f32>) -> tensor<f32> {",
                "@@ -7,6 +7,6 @@ func.func   private   @spaced_fn(",
            ),
        ] {
            let before = (0..12)
                .map(|i| {
                    if i == 0 {
                        decl.to_string()
                    } else {
                        format!("    %v{i} = stablehlo.constant dense<{i}.0> : tensor<f32>")
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
            let after = before.replace("dense<9.0>", "dense<42.0>");
            let diff = diff_mlir_hunks(&before, &after, 3);
            assert!(
                diff.contains(expected_prefix),
                "expected visibility-qualified header `{expected_prefix}` in diff:\n{diff}"
            );
        }

        // Unrecognized visibility keywords or comments must not be emitted as function headers.
        let non_decl_before = (0..12)
            .map(|i| {
                if i == 0 {
                    "  // func.func private @commented(%x: tensor<f32>) {".to_string()
                } else if i == 1 {
                    "  func.func internal @invalid_vis(%x: tensor<f32>) {".to_string()
                } else {
                    format!("    %v{i} = stablehlo.constant dense<{i}.0> : tensor<f32>")
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        let non_decl_after = non_decl_before.replace("dense<9.0>", "dense<42.0>");
        let non_decl_diff = diff_mlir_hunks(&non_decl_before, &non_decl_after, 3);
        assert!(
            non_decl_diff.contains("@@ -7,6 +7,6 @@\n"),
            "unexpected function context in diff:\n{non_decl_diff}"
        );
    }

    #[test]
    fn timeline_html_line_matches_node_restricts_args_and_matches_custom_return() {
        let html = render_timeline_html(&[]);
        let fn_start = html
            .find("function lineMatchesNode(raw, node, ssa)")
            .expect("lineMatchesNode must be present");
        let fn_end = html[fn_start..]
            .find("function highlightMlirForNode(")
            .expect("highlightMlirForNode must follow lineMatchesNode");
        let body = &html[fn_start..fn_start + fn_end];

        assert!(
            body.contains("if (!fnDeclRe.test(raw) && !/^\\s*\\^/.test(raw)) return false;"),
            "lineMatchesNode must gate arg matching to function/block headers"
        );
        assert!(
            body.contains("raw.includes(tok + ':') || raw.includes(tok + ' :')"),
            "lineMatchesNode must match arg tokens with ':' or ' :'"
        );
        assert!(
            !body.contains("raw.includes(tok + ' ')"),
            "lineMatchesNode must not loosely match arg tokens with trailing space"
        );
        assert!(
            body.contains("node.op_name === 'func.return' && /^\\s*return\\b/.test(raw)"),
            "lineMatchesNode must match custom-printed return lines for func.return"
        );
    }

    #[test]
    fn timeline_html_renders_structured_arena_telemetry_card() {
        let html = render_timeline_html(&[]);

        for needle in [
            ".arena-grid {",
            ".arena-metric {",
            ".arena-metric.span-2 {",
            ".arena-delta {",
            ".arena-reuse-row {",
            "font-variant-numeric: tabular-nums;",
            "function formatBytes(bytes)",
            "function formatByteDelta(cur, prev)",
            "function renderArenaPanel(frame, prevFrame)",
            "const weights = mp.total_constant_bytes ?? 0;",
            "const workspace = mp.arena_workspace_bytes ?? 0;",
            "const totalAct = mp.total_activation_bytes ?? 0;",
            "const saved = Math.max(0, naive - totalAct);",
            "const inplace = mp.inplace_reuse_count ?? 0;",
            "renderArenaMetric('Weights', weights, prevWeights, false)",
            "renderArenaMetric('Arena Workspace', workspace, prevWorkspace, false)",
            "renderArenaMetric('Total Activations', totalAct, prevTotalAct, true)",
            "In-place:",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing arena telemetry invariant `{needle}`"
            );
        }
        assert!(
            !html.contains("<b>Arena Workspace:</b> ${mp.total_activation_bytes"),
            "Arena Workspace must bind to arena_workspace_bytes rather than total_activation_bytes"
        );
    }

    #[test]
    fn timeline_html_emits_hidden_selection_notice_and_diff_toggle_label_sync() {
        let html = render_timeline_html(&[]);

        for needle in [
            ".inspector-notice.hidden-selection-notice {",
            ".inspector-notice-btn {",
            "diffBtn.textContent = 'Show Diff';",
            "diffBtn.title = 'Return to MLIR IR snapshot';",
            "diffBtn.title = 'Show unified MLIR diff against previous pass step';",
            "id=\"showHiddenNodeBtn\"",
            ">Show in graph</button>",
            "is hidden by the current graph filter.",
            "function reconcileSelectionAfterGraphRender(f, nodes, edges, cardById)",
            "reconcileSelectionAfterGraphRender(f, nodes, edges, new Map());",
            "reconcileSelectionAfterGraphRender(f, nodes, edges, cardById);",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing hidden-selection/diff-toggle invariant `{needle}`"
            );
        }
        assert!(
            !html.contains("diffBtn.textContent = 'Hide Diff'"),
            "diff toggle button must keep constant 'Show Diff' label with aria-pressed"
        );
    }

    #[test]
    fn timeline_html_emits_pan_zoom_svg_edge_overlay_and_export_controls() {
        let html = render_timeline_html(&[]);

        for needle in [
            r#"id="graphViewport""#,
            r#"tabindex="0""#,
            r#"role="region""#,
            r#"aria-label="IR graph viewport""#,
            r#"aria-label="Graph pan controls""#,
            r#"id="panLeftBtn""#,
            r#"id="panUpBtn""#,
            r#"id="panDownBtn""#,
            r#"id="panRightBtn""#,
            "#graphViewport:focus-visible {",
            "outline-offset: -2px;",
            "function panBy(dx, dy)",
            "vp.addEventListener('focusin',",
            "active.id === 'graphViewport'",
            "active.closest('#graphViewport')",
            r#"id="graphStage""#,
            r#"id="zoomOutBtn""#,
            r#"id="zoomLevelLabel""#,
            r#"id="zoomInBtn""#,
            r#"id="zoomFitBtn""#,
            r#"id="zoomResetBtn""#,
            r#"id="exportSvgBtn""#,
            r#"id="exportPngBtn""#,
            r#"aria-keyshortcuts="Control+Shift+E""#,
            "function setupViewportPanZoom()",
            "function fitGraphToViewport()",
            "function resetViewport()",
            "function renderEdgeOverlays()",
            "function resolveDefaultEdgeColor()",
            "function updateEdgeSelectionStyles()",
            "function buildEdgeBezierPath(",
            "function serializeGraphToSvg()",
            "function exportGraphSvg()",
            "function exportGraphPng()",
            "svg.edge-overlay",
            ".edge-path.is-active {",
            ".edge-path.is-dimmed {",
            "const DEFAULT_EDGE_COLOR = '#64748b';",
            "const defaultEdgeStroke = resolveDefaultEdgeColor();",
            "stroke-width=\"1.75\" stroke-linecap=\"round\" opacity=\"1\"",
            r##"fill="${xmlEsc(defaultEdgeStroke)}"/></marker>"##,
            ".arg-chip > .rel-tag {",
            "padding-top: 6px;",
            "gap: 14px 12px;",
            "isArg: el.classList.contains('arg-chip')",
            "if (srcBox.isArg || crossesSrc)",
            "String(e.key || '').toLowerCase() === 'e'",
            "const scale = 2;",
            "image/svg+xml;charset=utf-8",
            "image/png",
            "flex: 0 1 auto;",
            "max-width: min(420px, 100%);",
            "touch-action: pan-x pan-y;",
            r#"tabindex="0""#,
            r#"role="region""#,
            r#"aria-label="IR graph viewport""#,
            "vp.scrollLeft = 0;",
            "vp.scrollTop = 0;",
            "e.pointerType === 'touch'",
            "active.id === 'graphViewport'",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing pan/zoom/SVG-overlay/export invariant `{needle}`"
            );
        }

        let edge_path_rule = html
            .split("  .edge-path {")
            .nth(1)
            .and_then(|rest| rest.split('}').next())
            .expect(".edge-path CSS rule must exist");
        assert!(
            edge_path_rule.contains("stroke: var(--border-interactive);"),
            ".edge-path stroke must use var(--border-interactive) for >= 3:1 contrast"
        );
        assert!(
            !edge_path_rule.contains("#475569"),
            ".edge-path must not use low-contrast #475569 stroke"
        );
        assert!(
            !html.contains("#475569"),
            "timeline HTML must not contain low-contrast #475569 in edge overlay or export markers"
        );

        // Verify responsive reflow rules for 320px viewports (WCAG 2.2 SC 1.4.10).
        let graph_actions_block = html
            .split(".graph-actions {")
            .nth(1)
            .and_then(|rest| rest.split('}').next())
            .expect(".graph-actions CSS rule must exist");
        assert!(
            !graph_actions_block.contains("flex-shrink: 0"),
            ".graph-actions must not set flex-shrink: 0 so export controls can wrap at 320px"
        );
        assert!(
            graph_actions_block.contains("min-width: 0;")
                && graph_actions_block.contains("max-width: 100%;"),
            ".graph-actions must allow shrinking and constrain width to 100%"
        );

        let compact_640_block = html
            .split("@media (max-width: 640px) {")
            .nth(1)
            .and_then(|rest| rest.split("@media (max-width: 1024px) {").next())
            .expect("@media (max-width: 640px) block must exist");
        assert!(
            compact_640_block.contains(".graph-stage {")
                && compact_640_block.contains("width: 100%;")
                && compact_640_block.contains("min-width: 0;"),
            "@media (max-width: 640px) must reflow .graph-stage to width: 100%; min-width: 0"
        );

        let compact_1024_block = html
            .split("@media (max-width: 1024px) {")
            .nth(1)
            .expect("@media (max-width: 1024px) block must exist");
        let compact_vp_block = compact_1024_block
            .split(".graph-viewport {")
            .nth(1)
            .and_then(|rest| rest.split('}').next())
            .expect("@media (max-width: 1024px) .graph-viewport rule must exist");
        assert!(
            compact_vp_block.contains("overflow: auto;")
                && compact_vp_block.contains("max-width: 100%;")
                && compact_vp_block.contains("touch-action: pan-x pan-y;"),
            "@media (max-width: 1024px) .graph-viewport must enable bounded scrolling"
        );

        // Must stay 100% self-contained and offline with zero external script/CSS links.
        assert!(
            !html.contains("<script src="),
            "generated HTML must not reference external scripts"
        );
        assert!(
            !html.contains("<link "),
            "generated HTML must not reference external stylesheets or fonts"
        );
    }

    #[test]
    fn timeline_html_pins_empty_states_to_graph_overlay_and_auto_frames_viewport() {
        let html = render_timeline_html(&[]);

        for needle in [
            r#"<div class="graph-overlay" id="graphOverlay" hidden></div>"#,
            ".graph-viewport.has-overlay {",
            ".graph-stage[hidden] {",
            ".graph-overlay {",
            ".graph-overlay[hidden] {",
            "function isGraphOverlayActive()",
            "function showGraphOverlay(content)",
            "function clearGraphOverlay()",
            "function ensureGraphVisibleInViewport()",
            "showGraphOverlay(empty);",
            "clearGraphOverlay();",
            "ensureGraphVisibleInViewport();",
            "if (e.button !== 0 || isGraphOverlayActive()) return;",
            "if (isGraphOverlayActive()) return;",
            "fitGraphToViewport();",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing graph overlay/auto-framing invariant `{needle}`"
            );
        }

        // Empty states must route through #graphOverlay rather than #canvasContent.
        assert!(
            !html.contains("canvas.appendChild(empty)"),
            "graph empty states must not be appended inside #canvasContent"
        );
    }

    #[test]
    fn timeline_html_gates_wheel_zoom_and_enables_threshold_card_drag() {
        let html = render_timeline_html(&[]);

        for needle in [
            "const PAN_DRAG_THRESHOLD_PX = 5;",
            ".graph-viewport-hint {",
            "pointer-events: none;",
            "touch-action: pan-x pan-y;",
            r#"id="graphViewportHint""#,
            r#"title="Zoom out (Ctrl/Cmd + - or Ctrl/Cmd + scroll)""#,
            r#"title="Zoom in (Ctrl/Cmd + + or Ctrl/Cmd + scroll)""#,
            "Ctrl/Cmd + scroll to zoom",
            "Scroll to pan",
            "if (e.ctrlKey || e.metaKey) {",
            "if (compactViewportQuery && compactViewportQuery.matches) {",
            "panX -= e.deltaX * deltaScale;",
            "panY -= e.deltaY * deltaScale;",
            "if (!btn.matches('.node-card, .arg-chip')) return;",
            "if (Math.hypot(dx, dy) <= PAN_DRAG_THRESHOLD_PX) return;",
            "suppressClick = true;",
            "e.stopPropagation();",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing wheel/drag-threshold invariant `{needle}`"
            );
        }
    }

    #[test]
    fn timeline_html_emits_zoom_aware_edge_labels_inspector_and_export() {
        let html = render_timeline_html(&[]);

        for needle in [
            r#"id="edgeLabelsToggleBtn""#,
            r#"aria-pressed="true""#,
            ">Edge Labels</button>",
            ".edge-labels-btn {",
            ".edge-hit {",
            "pointer-events: stroke;",
            ".edge-label {",
            "pointer-events: all;",
            ".edge-label.is-hidden {",
            ".edge-label-bg {",
            ".edge-label-text {",
            ".inspector-edge-badge {",
            "const EDGE_LABEL_MIN_ZOOM = 0.65;",
            "const EDGE_LABEL_MAX_CHARS = 24;",
            ".edge-label-overlay {",
            "function formatEdgePillType(ty)",
            "function formatEdgeLabelAria(pillText, tipText, prodName, consName)",
            "formatEdgeLabelAria(pillText, tipText, prodName, consName)",
            r#"rest.match(/^(\d+|\?|\*)x/)"#,
            "function selectEdge(edge, shouldScroll)",
            "function buildEdgeBezierGeometry(",
            "function updateEdgeLabelVisibility()",
            "function collectExportEdgeLabels(labelOverlay)",
            "function rectsOverlap(a, b, pad)",
            "collectExportEdgeLabels(labelOverlay)",
            ".svg-edge-label-txt{",
            "Tensor Edge",
            "Full Type",
            "selectedEdgeKey",
            "hoveredEdgeKey",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing edge-label/inspector invariant `{needle}`"
            );
        }
        assert!(
            !html.contains("`Edge ${tipText} from ${prodName} to ${consName}`"),
            "g.edge-label aria-label must prefix visible pillText instead of omitting it"
        );
        assert!(
            !html.contains("#475569"),
            "timeline HTML must not introduce low-contrast #475569"
        );
    }

    #[test]
    fn timeline_html_gates_edge_label_visibility_on_zoom_threshold_transitions() {
        let html = render_timeline_html(&[]);

        assert!(
            html.contains("let lastEdgeLabelBelowMinZoom = null;"),
            "rendered HTML must track lastEdgeLabelBelowMinZoom"
        );

        let Some(apply_start) = html.find("function applyViewportTransform()") else {
            panic!("rendered HTML missing applyViewportTransform");
        };
        let Some(zoom_start) = html[apply_start..].find("function zoomAroundPoint(") else {
            panic!("rendered HTML missing zoomAroundPoint after applyViewportTransform");
        };
        let apply_body = &html[apply_start..apply_start + zoom_start];
        for needle in [
            "const belowMinZoom = zoomScale < EDGE_LABEL_MIN_ZOOM;",
            "if (showEdgeLabels && belowMinZoom !== lastEdgeLabelBelowMinZoom) {",
            "updateEdgeLabelVisibility();",
        ] {
            assert!(
                apply_body.contains(needle),
                "applyViewportTransform missing zoom-threshold gate `{needle}`"
            );
        }

        let Some(render_start) = html.find("function renderEdgeOverlays()") else {
            panic!("rendered HTML missing renderEdgeOverlays");
        };
        let Some(render_end) = html[render_start..].find("function isEdgeLabelPriority(") else {
            panic!("rendered HTML missing isEdgeLabelPriority after renderEdgeOverlays");
        };
        let render_body = &html[render_start..render_start + render_end];
        for needle in [
            "lastEdgeLabelBelowMinZoom = null;",
            "grp.addEventListener('focus', () => {",
            "grp.addEventListener('blur', () => {",
            "updateEdgeLabelVisibility();",
            "if (showEdgeLabels && match) {",
            "try { match.focus({ preventScroll: true }); } catch (_) {}",
            "const focusRestored = Boolean(",
            "if (!focusRestored) {",
        ] {
            assert!(
                render_body.contains(needle),
                "renderEdgeOverlays missing focus/visibility invariant `{needle}`"
            );
        }
        let Some(restore_pos) = render_body.find("if (showEdgeLabels && match) {") else {
            panic!("renderEdgeOverlays missing pre-visibility focus restore guard");
        };
        let Some(styles_pos) = render_body.rfind("updateEdgeSelectionStyles();") else {
            panic!("renderEdgeOverlays missing trailing updateEdgeSelectionStyles call");
        };
        let Some(fallback_pos) = render_body.find("if (!focusRestored) {") else {
            panic!("renderEdgeOverlays missing post-visibility focus fallback");
        };
        assert!(
            restore_pos < styles_pos && styles_pos < fallback_pos,
            "renderEdgeOverlays must restore focus to match before updateEdgeSelectionStyles \
             and fall back only after"
        );

        let Some(priority_start) = html.find("function isEdgeLabelPriority(el)") else {
            panic!("rendered HTML missing isEdgeLabelPriority");
        };
        let Some(priority_end) = html[priority_start..].find("function rectsOverlap(") else {
            panic!("rendered HTML missing rectsOverlap after isEdgeLabelPriority");
        };
        let priority_body = &html[priority_start..priority_start + priority_end];
        for needle in [
            "document.activeElement === el",
            "el.contains(document.activeElement)",
        ] {
            assert!(
                priority_body.contains(needle),
                "isEdgeLabelPriority missing keyboard focus check `{needle}`"
            );
        }

        let Some(vis_start) = html.find("function updateEdgeLabelVisibility()") else {
            panic!("rendered HTML missing updateEdgeLabelVisibility");
        };
        let Some(vis_end) = html[vis_start..].find("function updateEdgeSelectionStyles()") else {
            panic!("rendered HTML missing updateEdgeSelectionStyles after visibility helper");
        };
        let vis_body = &html[vis_start..vis_start + vis_end];
        for needle in [
            "const belowMinZoom = zoomScale < EDGE_LABEL_MIN_ZOOM;",
            "lastEdgeLabelBelowMinZoom = showEdgeLabels ? belowMinZoom : null;",
            "withFocusHandoff(active, hideLabels, ['#graphViewport']);",
        ] {
            assert!(
                vis_body.contains(needle),
                "updateEdgeLabelVisibility missing invariant `{needle}`"
            );
        }
    }

    #[test]
    fn timeline_html_uses_compliant_semantic_dimming_tokens_without_low_opacity() {
        let html = render_timeline_html(&[]);

        for needle in [
            "--dimmed-surface: #131c2e;",
            "--dimmed-surface-head: #0c1322;",
            "--dimmed-chip-bg: #0d1829;",
            "--dimmed-edge-bg: #0b1326;",
            "--dimmed-border: #64748b;",
            "--dimmed-text: #b6c4d6;",
            "--dimmed-text-muted: #94a3b8;",
            ".edge-label.is-dimmed .edge-label-bg {",
            "fill: var(--dimmed-edge-bg);",
            "stroke: var(--dimmed-border);",
            "stroke-dasharray: 3 2;",
            ".edge-label.is-dimmed .edge-label-text {",
            "fill: var(--dimmed-text-muted);",
            "background: var(--dimmed-surface);",
            "background: var(--dimmed-surface-head);",
            "background: var(--dimmed-chip-bg);",
            "border-color: var(--dimmed-border);",
            "border-style: dashed;",
            "color: var(--dimmed-text);",
            "color: var(--dimmed-text-muted);",
            ":hover, :focus-visible, .selected, .is-producer, .is-consumer",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing semantic dimming token invariant `{needle}`"
            );
        }

        for forbidden in [
            "opacity: 0.34;",
            "opacity: 0.28;",
            "const opVal = isDim ? '0.28' : '1';",
            "const opVal = isDim ? '0.18' : '1';",
        ] {
            assert!(
                !html.contains(forbidden),
                "rendered HTML must not dim active controls with `{forbidden}`"
            );
        }
    }

    #[test]
    fn timeline_html_emits_inspector_edge_buttons_for_keyboard_access() {
        let html = render_timeline_html(&[]);

        for needle in [
            ".inspector-rel-item {",
            ".inspector-edge-btn {",
            ".inspector-edge-btn:focus-visible {",
            "function renderNodeRelItemsHtml(",
            "const producerEdgesById = new Map();",
            "const consumerEdgesById = new Map();",
            r#"class="inspector-edge-btn""#,
            r#"data-edge-key="${esc(edgeKey)}""#,
            "formatEdgeLabelAria(edgeText, edgeDesc, fromName, toName)",
            "inspector.querySelectorAll('.inspector-edge-btn[data-edge-key]')",
            "() => selectEdge(edge, true)",
            "['#inspector .jump-pill', '#clearSelectionBtn', '#tabInspector']",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing inspector edge button invariant `{needle}`"
            );
        }
        assert!(
            !html.contains("Inspect edge ${edgeDesc} from ${fromName} to ${toName}"),
            ".inspector-edge-btn aria-label must prefix visible edgeText via formatEdgeLabelAria"
        );
    }

    #[test]
    fn timeline_html_unifies_edge_selection_parity_for_mlir_bar_notices_and_viewport() {
        let html = render_timeline_html(&[]);

        for needle in [
            "let selectedEdgePresent = false;",
            "const edgeProducerId = (selectedEdgePresent && selectedEdgeInfo)",
            "selectedEdgeInfo.from",
            "function findMatchingEdge(edgeKey, edgeInfo, edges)",
            "function showEdgeInGraph(edge)",
            "function findRenderedEdgeLabelByKey(edgeKey)",
            "function ensureEdgeInViewport(edge)",
            r#"id="showHiddenEdgeBtn""#,
            "Edge <code>${esc(edgeLabel)}</code> is hidden by the current graph filter.",
            "showEdgeBtn.onclick = () => showEdgeInGraph(edge);",
            "Selected edge <code>${esc(label)}</code> is not present in",
            "ensureEdgeInViewport(edge);",
            "ensureEdgeInViewport(matched);",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing edge selection parity invariant `{needle}`"
            );
        }
    }

    #[test]
    fn timeline_html_normalizes_clean_full_detail_graph_exports() {
        let html = render_timeline_html(&[]);

        for needle in [
            ".export-btn.is-exported {",
            ".export-toast {",
            r#"id="exportToast""#,
            r#"id="exportToastMsg""#,
            r#"id="exportToastClose""#,
            "function collectExportEdgeLabels(labelOverlay)",
            "const targetEl = card.querySelector('.node-target');",
            "const inputsEl = card.querySelector('.node-inputs');",
            "const inputPillEl = card.querySelector('.node-input-pill');",
            ".svg-node-target{",
            ".svg-node-input-pill{",
            "function showExportToast(formatLabel, nodeCount, labelCount, triggerBtnId)",
            "function hideExportToast()",
            "showExportToast('SVG', payload.nodeCount, payload.labelCount, 'exportSvgBtn');",
            "showExportToast('PNG', payload.nodeCount, payload.labelCount, 'exportPngBtn');",
            "return { svg, width: totalW, height: totalH, nodeCount, labelCount };",
            "['#exportSvgBtn', '#exportPngBtn', '#graphViewport']",
            "const hasExportToast = Boolean(exportToastEl && !exportToastEl.hidden);",
            "if (e.key === 'Escape' && !inTextInput && hasExportToast)",
            "hideExportToast();",
            "const opMaxCh = Math.max(6, Math.floor((opW - 4) / 6.4));",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing clean export invariant `{needle}`"
            );
        }
        let toast_open = html
            .split(r#"id="exportToast""#)
            .nth(1)
            .and_then(|rest| rest.split('>').next())
            .expect("#exportToast element must exist");
        assert!(
            !toast_open.contains("role=\"status\"") && !toast_open.contains("aria-live="),
            "#exportToast must not wrap close button in a live region"
        );
        let msg_open = html
            .split(r#"id="exportToastMsg""#)
            .nth(1)
            .and_then(|rest| rest.split('>').next())
            .expect("#exportToastMsg element must exist");
        assert!(
            !msg_open.contains("role=\"status\"")
                && !msg_open.contains("aria-live=")
                && !msg_open.contains("aria-atomic="),
            "#exportToastMsg inside [hidden] toast must not own a live region"
        );
        assert!(
            html.contains("toast.hidden = false;\n  announceStatus(message);"),
            "showExportToast must announce via shared announceStatus helper"
        );
        let close_rule = html
            .split("  .export-toast-close {")
            .nth(1)
            .and_then(|rest| rest.split('}').next())
            .expect(".export-toast-close CSS rule must exist");
        assert!(
            close_rule.contains("width: 24px;") && close_rule.contains("height: 24px;"),
            ".export-toast-close must be at least 24x24px"
        );

        for forbidden in [
            "const isSel = card.classList.contains('selected');",
            "const isSel = chip.classList.contains('selected');",
            "const isDim = p.classList.contains('is-dimmed');",
            "stroke-dasharray=\"3 2\"",
            "g.edge-label:not(.is-hidden)",
            "exp-arrow-active-",
            "exp-arrow-dim-",
            "setTimeout(hideExportToast, 4000)",
            "exportToastTimer",
        ] {
            assert!(
                !html.contains(forbidden),
                "clean graph export must not contain transient state pattern `{forbidden}`"
            );
        }
    }

    #[test]
    fn test_timeline_html_minimap_and_keyboard_zoom_shortcuts() {
        let src = r#"
module @minimap_zoom_test {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %y = stablehlo.add %x, %x : tensor<4xf32>
    func.return %y : tensor<4xf32>
  }
}
"#;
        let m = crate::ir::parser::parse_mlir(src).expect("parse minimap_zoom_test");
        let html = render_timeline_html(&[TimelineFrame {
            step_index: 0,
            pass_name: "Initial IR".to_string(),
            preset: None,
            changed: false,
            ops_removed: 0,
            ops_modified: 0,
            ops_created: 0,
            mlir_text: print_mlir(&m),
            graph: build_graph_json(&m),
            memory_plan: build_memory_plan(&m),
        }]);

        for needle in [
            r#"aria-keyshortcuts="Control+- Meta+-""#,
            r#"aria-keyshortcuts="Control+Plus Control+= Meta+Plus Meta+=""#,
            r#"aria-keyshortcuts="Control+Shift+1 Meta+Shift+1""#,
            r#"aria-keyshortcuts="Control+0 Meta+0 Backspace""#,
            r#"title="Zoom out (Ctrl/Cmd + - or Ctrl/Cmd + scroll)""#,
            r#"title="Zoom in (Ctrl/Cmd + + or Ctrl/Cmd + scroll)""#,
            r#"title="Fit graph to view (Ctrl/Cmd + Shift + 1)""#,
            r#"title="Reset zoom and pan to 100% (Ctrl/Cmd + 0 or Backspace)""#,
            r#"id="graphMinimap""#,
            r#"id="minimapToggleBtn""#,
            r#"aria-expanded="true""#,
            r#"aria-controls="graphMinimapBody""#,
            r#"id="graphMinimapBody""#,
            r#"id="graphMinimapSvg""#,
            r#"role="application""#,
            r#"tabindex="0""#,
            r#"aria-roledescription="interactive minimap""#,
            concat!(
                r#"aria-label="Graph overview: click, drag, arrow keys, "#,
                r#"Page Up/Down, or Home to pan.""#,
            ),
            "#graphMinimapSvg:focus-visible {",
            r#"id="minimapNodes""#,
            r#"id="minimapViewportRect""#,
            "function handleGraphZoomKey(e)",
            "if (e.defaultPrevented) return false;",
            "if (hasMod && (key === '+' || key === '=')) {",
            "if (hasMod && key === '-' && !e.shiftKey) {",
            "(hasMod && key === '0' && !e.shiftKey)",
            "function setMinimapCollapsed(collapsed, fromUser)",
            "function renderMinimap()",
            "function updateMinimapViewport()",
            "function updateMinimapHighlights()",
            "function setupMinimap()",
            "svg.addEventListener('keydown', e => {",
            "if (isGraphOverlayActive() || !minimapState.hasNodes) return;",
            "} else if (e.key === 'PageUp') {",
            "} else if (e.key === 'PageDown') {",
            "} else if (e.key === 'Home') {",
            "if (e.target.closest('#graphMinimap')) return;",
            "if (handleGraphZoomKey(e)) return;",
            "const x1 = Math.max(1, Math.min(MINIMAP_W - 7, rawX));",
            "const y1 = Math.max(1, Math.min(MINIMAP_H - 7, rawY));",
            "vp.addEventListener('scroll', () => {",
            ".graph-viewport.minimap-collapsed .export-toast {",
            ".graph-viewport.minimap-collapsed .graph-viewport-hint {",
            "function getVisibleMinimapObstacle(pad)",
            "function ensureRectInViewportSafeArea(vp, targetRect)",
            "const mm = document.getElementById('graphMinimap');",
            "const minimapObs = getVisibleMinimapObstacle(12);",
            "ensureRectInViewportSafeArea(vp, card.getBoundingClientRect());",
            "ensureRectInViewportSafeArea(vp, targetRect);",
            "updateMinimapViewport();",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing minimap/keyboard-zoom invariant `{needle}`"
            );
        }
        for forbidden in [
            r#"aria-keyshortcuts="+ = Control++ Control+=""#,
            r#"aria-keyshortcuts="- Control+- Meta+-""#,
            r#"aria-keyshortcuts="Plus = Control+Plus Control+= Meta+Plus Meta+=""#,
            r#"aria-keyshortcuts="Shift+1""#,
            r#"aria-keyshortcuts="0 Control+0 Meta+0 Backspace""#,
            r#"title="Fit graph to view (Shift+1)""#,
            "handleGraphZoomKey(e, false)",
            r#"aria-label="Graph layout overview. Click or drag to pan.""#,
        ] {
            assert!(
                !html.contains(forbidden),
                "rendered HTML must not contain `{forbidden}`"
            );
        }
        let window_keydown_start = html
            .find("window.addEventListener('keydown', e => {")
            .expect("rendered HTML should attach a global window keydown listener");
        let timeline_guard_offset = html[window_keydown_start..]
            .find("if (FRAMES.length <= 1) return;")
            .expect("window keydown listener should guard timeline stepping");
        let window_keydown_prefix =
            &html[window_keydown_start..window_keydown_start + timeline_guard_offset];
        assert!(
            window_keydown_prefix.contains("if (handleGraphZoomKey(e)) return;"),
            "window keydown listener must delegate graph zoom keys before timeline stepping"
        );
    }

    #[test]
    fn render_mermaid_dot_and_html_direction_variants() {
        let mlir = concat!(
            "module @dir_test {\n",
            "  func.func @forward(%x: tensor<1x768xf32>, %w: tensor<768x768xf32>) ",
            "-> tensor<1x768xf32> {\n",
            "    %0 = stablehlo.dot %x, %w : (tensor<1x768xf32>, tensor<768x768xf32>) ",
            "-> tensor<1x768xf32>\n",
            "    func.return %0 : tensor<1x768xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = crate::ir::parse_mlir(mlir).expect("valid MLIR");

        let mmd_td = render_mermaid(&module);
        assert!(mmd_td.starts_with("flowchart TD\n"));
        let mmd_lr = render_mermaid_with_direction(&module, VizDirection::Lr);
        assert!(mmd_lr.starts_with("flowchart LR\n"));
        assert_eq!(
            mmd_lr.strip_prefix("flowchart LR\n"),
            mmd_td.strip_prefix("flowchart TD\n")
        );

        let dot_td = render_dot(&module);
        assert!(dot_td.contains("  rankdir=TB;\n"));
        let dot_lr = render_dot_with_direction(&module, VizDirection::Lr);
        assert!(dot_lr.contains("  rankdir=LR;\n"));
        assert_eq!(dot_lr.replace("  rankdir=LR;\n", "  rankdir=TB;\n"), dot_td);

        let html_default = render_module(&module, VizFormat::Html);
        assert!(
            !html_default.contains(r#""initial_direction""#),
            "default HTML omits initial_direction so localStorage preference applies"
        );
        let html_lr = render_module_with_direction(&module, VizFormat::Html, VizDirection::Lr);
        assert!(html_lr.contains(r#""initial_direction":"lr""#));
        let html_td = render_module_with_direction(&module, VizFormat::Html, VizDirection::Td);
        assert!(html_td.contains(r#""initial_direction":"td""#));

        for needle in [
            r#"id="layoutToggleGroup""#,
            r#"id="layoutVerticalBtn""#,
            r#"id="layoutHorizontalBtn""#,
            r#"data-direction="td""#,
            r#"data-direction="lr""#,
            r#"aria-keyshortcuts="Control+Shift+L Meta+Shift+L""#,
            r#"#canvasContent[data-layout="lr"] .fn-body {"#,
            r#"#canvasContent[data-layout="lr"] .inputs-strip {"#,
            r#"#canvasContent[data-layout="lr"] .rank-rows {"#,
            r#"#canvasContent[data-layout="lr"] .rank-row {"#,
            "background: var(--control-bg, #0b1120);",
            "background: var(--accent-soft-bg, rgba(56, 189, 248, 0.14));",
            "color: var(--accent-on-solid, #082f49);",
            "background: var(--accent-hover, #7dd3fc);",
            "const LAYOUT_STORAGE_KEY = 'castforge.viz.layoutDirection';",
            "const HORIZONTAL_INITIAL_MIN_ZOOM = 0.7;",
            "function isNarrowViewport()",
            "function isHorizontalLayoutActive()",
            "function syncLayoutToggleState()",
            "function resolveInitialLayoutDirection()",
            "function setLayoutDirection(dir, options = {})",
            "function toggleLayoutDirection()",
            "function frameHorizontalViewport()",
            "function syncEdgeLabelsToggleTitle()",
            "gap: 124px;",
            "min-width: 268px;",
            "max-width: 320px;",
            "Horizontal layout requires a wider viewport (> 640px)",
            "Edge labels hidden below 65% zoom (zoom in or select an edge/node to show)",
            "Switched graph layout to horizontal",
            "Switched graph layout to vertical",
            "isHorizontal = false",
        ] {
            assert!(
                html_lr.contains(needle),
                "rendered HTML missing layout toggle invariant `{needle}`"
            );
        }
    }

    #[test]
    fn build_graph_json_attaches_tensor_store_initializers_and_omits_when_empty() {
        use crate::ir::{GgmlType, TensorType, encode_ggml_blocks};
        use std::path::PathBuf;

        let mlir = r#"
module @weight_inspector_test {
  func.func @main(%x: tensor<16xf32>) -> tensor<16xf32> {
    %w_f32 = stablehlo.constant dense_resource<w_f32> : tensor<16xf32>
    %w_splat = stablehlo.constant dense_resource<w_splat> : tensor<16xf32>
    %w_q8 = stablehlo.constant dense_resource<w_q8> : tensor<16xf32>
    %w_q4k = stablehlo.constant dense_resource<w_q4k> : tensor<256xf32>
    %w_ext_q = stablehlo.constant dense_resource<w_ext_q> : tensor<256xf32>
    %w_raw = stablehlo.constant dense_resource<w_raw> : tensor<16xf32>
    %w_ext = stablehlo.constant dense_resource<w_ext> : tensor<16xf32>
    %w_sym = stablehlo.constant dense_resource<w_sym> : tensor<16xf32>
    %sum = stablehlo.add %x, %w_f32 : tensor<16xf32>
    func.return %sum : tensor<16xf32>
  }
}
"#;
        let mut module = crate::ir::parse_mlir(mlir).expect("parse weight module");
        let ty16 = TensorType::static_shape(&[16], DType::F32);
        let ty256 = TensorType::static_shape(&[256], DType::F32);

        let f32_vals: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
        module
            .tensor_store
            .insert(TensorEntry::from_f32("w_f32", ty16.clone(), f32_vals));
        module
            .tensor_store
            .insert(TensorEntry::from_splat_f32("w_splat", ty16.clone(), 0.25));
        module.tensor_store.insert(TensorEntry {
            name: "w_q8".to_string(),
            ty: ty16.clone(),
            backing: TensorBacking::QuantizedI8 {
                data: (0..16).map(|i| i - 4).collect(),
                scale: 0.125,
                zero_point: 2,
            },
        });
        let q4k_vals: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.01).collect();
        let q4k_bytes =
            encode_ggml_blocks(&q4k_vals, GgmlType::Q4_K).expect("encode Q4_K test block");
        module.tensor_store.insert(TensorEntry {
            name: "w_q4k".to_string(),
            ty: ty256.clone(),
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q4_K,
                storage: GgmlBlockStorage::InMemory(q4k_bytes),
            },
        });
        module.tensor_store.insert(TensorEntry {
            name: "w_ext_q".to_string(),
            ty: ty256,
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: GgmlType::Q4_K,
                storage: GgmlBlockStorage::ExternalFile {
                    path: PathBuf::from("/nonexistent/weights.gguf"),
                    offset: 0x104000,
                    length: 144,
                },
            },
        });
        let raw_bytes: Vec<u8> = (0..16u32)
            .flat_map(|i| (i as f32 + 1.0).to_le_bytes())
            .collect();
        module.tensor_store.insert(TensorEntry {
            name: "w_raw".to_string(),
            ty: ty16.clone(),
            backing: TensorBacking::InMemory(raw_bytes),
        });
        module.tensor_store.insert(TensorEntry {
            name: "w_ext".to_string(),
            ty: ty16.clone(),
            backing: TensorBacking::ExternalFile {
                path: PathBuf::from("/nonexistent/model.safetensors"),
                offset: 64,
                length: 64,
            },
        });
        module.tensor_store.insert(TensorEntry {
            name: "w_sym".to_string(),
            ty: ty16,
            backing: TensorBacking::Symbolic,
        });

        let graph = build_graph_json(&module);
        let find_node = |ssa: &str| {
            graph
                .nodes
                .iter()
                .find(|n| n.result_names.iter().any(|r| r == ssa))
                .expect("expected graph node")
        };

        // Node without TensorStore entries omits `initializers` in JSON
        let add_node = find_node("%sum");
        assert!(add_node.initializers.is_empty());
        let add_json = serde_json::to_string(add_node).expect("serialize add node");
        assert!(!add_json.contains("\"initializers\""));

        // F32Data caps sample values at 8
        let f32_init = &find_node("%w_f32").initializers[0];
        assert_eq!(f32_init.key, "w_f32");
        assert_eq!(f32_init.backing, "F32Data");
        assert_eq!(f32_init.storage_dtype, "f32");
        assert_eq!(f32_init.storage_bytes, 64);
        assert_eq!(f32_init.num_elements, Some(16));
        assert_eq!(f32_init.sample_values.len(), 8);
        assert_eq!(f32_init.sample_values[0], "0");
        assert_eq!(f32_init.sample_values[1], "0.5");

        // SplatF32
        let splat_init = &find_node("%w_splat").initializers[0];
        assert_eq!(splat_init.backing, "SplatF32");
        assert_eq!(splat_init.sample_values.len(), 8);
        assert!(splat_init.sample_values.iter().all(|v| v == "0.25"));

        // QuantizedI8
        let q8_init = &find_node("%w_q8").initializers[0];
        assert_eq!(q8_init.backing, "QuantizedI8");
        assert_eq!(q8_init.storage_dtype, "i8");
        assert_eq!(q8_init.storage_bytes, 16);
        assert_eq!(q8_init.scale.as_deref(), Some("0.125"));
        assert_eq!(q8_init.zero_point, Some(2));
        assert_eq!(q8_init.sample_values.len(), 8);
        assert_eq!(q8_init.sample_values[0], "-0.75");

        // QuantizedBlocks (InMemory)
        let q4k_init = &find_node("%w_q4k").initializers[0];
        assert_eq!(q4k_init.backing, "QuantizedBlocks");
        assert_eq!(q4k_init.storage_dtype, "Q4_K");
        assert_eq!(q4k_init.ggml_type.as_deref(), Some("Q4_K"));
        assert_eq!(q4k_init.storage_bytes, 144);
        assert_eq!(q4k_init.sample_values.len(), 8);
        assert!(q4k_init.external_path.is_none());

        // QuantizedBlocks (ExternalFile) skips decoding external file
        let ext_q_init = &find_node("%w_ext_q").initializers[0];
        assert_eq!(ext_q_init.backing, "QuantizedBlocks");
        assert_eq!(ext_q_init.ggml_type.as_deref(), Some("Q4_K"));
        assert_eq!(
            ext_q_init.external_path.as_deref(),
            Some("/nonexistent/weights.gguf")
        );
        assert_eq!(ext_q_init.external_offset, Some(0x104000));
        assert_eq!(ext_q_init.external_length, Some(144));
        assert!(ext_q_init.sample_values.is_empty());

        // InMemory raw bytes
        let raw_init = &find_node("%w_raw").initializers[0];
        assert_eq!(raw_init.backing, "InMemory");
        assert_eq!(raw_init.sample_values.len(), 8);
        assert_eq!(raw_init.sample_values[0], "1");

        // ExternalFile skips decoding external file
        let ext_init = &find_node("%w_ext").initializers[0];
        assert_eq!(ext_init.backing, "ExternalFile");
        assert_eq!(
            ext_init.external_path.as_deref(),
            Some("/nonexistent/model.safetensors")
        );
        assert_eq!(ext_init.external_offset, Some(64));
        assert_eq!(ext_init.external_length, Some(64));
        assert!(ext_init.sample_values.is_empty());

        // Symbolic
        let sym_init = &find_node("%w_sym").initializers[0];
        assert_eq!(sym_init.backing, "Symbolic");
        assert!(sym_init.sample_values.is_empty());
    }

    #[test]
    fn format_graph_attribute_includes_structured_dense_element_count() {
        let vals = (0..128)
            .map(|i| format!("{i}.0"))
            .collect::<Vec<_>>()
            .join(", ");
        let attr = Attribute::DenseElements {
            ty: crate::ir::TensorType::static_shape(&[8, 16], DType::F32),
            raw_literal: Arc::from(format!("[{vals}]")),
        };
        let formatted = format_graph_attribute(&attr);
        assert!(
            formatted.contains("128 elems,"),
            "expected structured element count in `{formatted}`"
        );
        assert!(
            formatted.ends_with("bytes total)> : tensor<8x16xf32>"),
            "expected tensor type summary in `{formatted}`"
        );
    }

    #[test]
    fn timeline_html_includes_weight_inspector_copy_json_and_attribute_search() {
        let html = render_timeline_html(&[]);
        for needle in [
            r#"id="copyNodeJsonBtn""#,
            "function renderInitializersHtml(initializers)",
            "function buildSelectedNodeJsonPayload(node)",
            "function copySelectedNodeJson()",
            "function setInspectorCopyBtnVisible(visible)",
            "document.getElementById('copyNodeJsonBtn').onclick = () => copySelectedNodeJson();",
            "Object.entries(n.attributes).forEach(([k, v]) => {",
            "if (Array.isArray(n.initializers)) {",
            "if (e.tensor_type) hay.push(e.tensor_type);",
            "background: var(--surface-subtle, var(--bg));",
            "color: var(--accent-text-strong, var(--text));",
            "border-color: var(--accent-border, rgba(56, 189, 248, 0.5));",
            "background: var(--accent-soft-bg, rgba(56, 189, 248, 0.14));",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing weight inspector / search / copy hook `{needle}`"
            );
        }
    }

    #[test]
    fn timeline_html_decouples_hud_overlays_into_viewport_shell() {
        let html = render_timeline_html(&[]);

        let shell_css = html
            .split(".graph-viewport-shell {")
            .nth(1)
            .and_then(|rest| rest.split('}').next())
            .expect(".graph-viewport-shell CSS rule must exist");
        assert!(
            shell_css.contains("position: relative;") && shell_css.contains("overflow: clip;"),
            ".graph-viewport-shell must be a non-scrolling relative clip container"
        );

        let desktop_vp_css = html
            .split(".graph-viewport {")
            .nth(1)
            .and_then(|rest| rest.split('}').next())
            .expect("desktop .graph-viewport CSS rule must exist");
        assert!(
            desktop_vp_css.contains("overflow: clip;")
                && !desktop_vp_css.contains("overflow: hidden;"),
            "desktop .graph-viewport must use overflow: clip instead of overflow: hidden"
        );

        let shell_html = html
            .split(r#"<div class="graph-viewport-shell" id="graphViewportShell">"#)
            .nth(1)
            .and_then(|rest| rest.split("</section>").next())
            .expect("#graphViewportShell markup must exist");
        let vp_open = shell_html
            .find(r#"id="graphViewport""#)
            .expect("#graphViewport must live inside #graphViewportShell");
        let vp_overlay = shell_html
            .find(r#"id="graphOverlay""#)
            .expect("#graphOverlay must live inside #graphViewport");
        let vp_close = shell_html[vp_overlay..]
            .find("</div>")
            .and_then(|o| {
                shell_html[vp_overlay + o + 6..]
                    .find("</div>")
                    .map(|c| vp_overlay + o + 6 + c)
            })
            .expect("#graphViewport closing tag must exist");
        let vp_inner = &shell_html[vp_open..vp_close];
        for overlay_id in [
            r#"id="searchZeroMatchBanner""#,
            r#"id="exportToast""#,
            r#"id="graphViewportHint""#,
            r#"id="graphMinimap""#,
        ] {
            assert!(
                shell_html.contains(overlay_id),
                "#graphViewportShell must contain `{overlay_id}`"
            );
            assert!(
                !vp_inner.contains(overlay_id),
                "`{overlay_id}` must be a sibling outside #graphViewport"
            );
        }

        let safe_area_fn = html
            .split("function ensureRectInViewportSafeArea(vp, targetRect) {")
            .nth(1)
            .and_then(|rest| rest.split("function ensureCardInViewport(").next())
            .expect("ensureRectInViewportSafeArea must exist");
        assert!(
            safe_area_fn.contains("vp.scrollLeft = 0;")
                && safe_area_fn.contains("vp.scrollTop = 0;"),
            "ensureRectInViewportSafeArea must reset desktop native scroll offsets"
        );

        for needle in [
            ".graph-viewport-shell.minimap-collapsed .graph-viewport-hint,",
            ".graph-viewport-shell.has-overlay .graph-viewport-hint,",
            ".graph-viewport-shell.has-overlay .graph-minimap,",
            ".graph-viewport-shell.has-search-banner .graph-stage,",
            ".graph-viewport-shell.minimap-collapsed .export-toast,",
            ".graph-viewport-shell.has-overlay .export-toast,",
            "if (shell) shell.classList.toggle('has-search-banner', show);",
            "if (shell) shell.classList.add('has-overlay');",
            "if (shell) shell.classList.remove('has-overlay');",
            "if (shell) shell.classList.toggle('minimap-collapsed', minimapCollapsed);",
            "if (!isCompactViewport() && (vp.scrollLeft !== 0 || vp.scrollTop !== 0)) {",
            "|| active.closest('#graphViewportShell')",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing viewport shell invariant `{needle}`"
            );
        }

        let compact_1024_block = html
            .split("@media (max-width: 1024px) {")
            .nth(1)
            .and_then(|rest| rest.split("@media (max-height: 500px) {").next())
            .expect("@media (max-width: 1024px) block must exist");
        let compact_shell_css = compact_1024_block
            .split(".graph-viewport-shell {")
            .nth(1)
            .and_then(|rest| rest.split('}').next())
            .expect("compact .graph-viewport-shell rule must exist");
        assert!(
            compact_shell_css.contains("height: clamp(320px, 60vh, 620px);")
                && compact_shell_css.contains("height: clamp(320px, 60dvh, 620px);")
                && compact_shell_css.contains("border: 1px solid var(--border-interactive);")
                && compact_shell_css.contains("overflow: clip;")
                && !compact_shell_css.contains("rgba(7, 11, 20"),
            "compact .graph-viewport-shell must use theme-safe clamp() height and overflow: clip"
        );
        let compact_vp_css = compact_1024_block
            .split(".graph-viewport {")
            .nth(1)
            .and_then(|rest| rest.split('}').next())
            .expect("compact .graph-viewport rule must exist");
        assert!(
            compact_vp_css.contains("height: 100%;")
                && compact_vp_css.contains("overflow: auto;")
                && compact_vp_css.contains("touch-action: pan-x pan-y;"),
            "compact .graph-viewport must fill .graph-viewport-shell with bounded scrolling"
        );
        let phone_shell_css = compact_1024_block
            .split("@media (max-width: 640px) {")
            .nth(1)
            .and_then(|rest| rest.split(".graph-viewport-shell {").nth(1))
            .and_then(|rest| rest.split('}').next())
            .expect("phone @media (max-width: 640px) .graph-viewport-shell rule must exist");
        assert!(
            phone_shell_css.contains("height: clamp(280px, 44vh, 420px);")
                && phone_shell_css.contains("height: clamp(280px, 44dvh, 420px);"),
            "phone .graph-viewport-shell must use compact clamp() height"
        );
    }

    #[test]
    fn timeline_html_constrains_stage_width_and_frames_by_content_bounds() {
        let html = render_timeline_html(&[]);

        let stage_rule = html
            .split("  .graph-stage {")
            .nth(1)
            .and_then(|rest| rest.split('}').next())
            .expect(".graph-stage CSS rule must exist");
        assert!(
            stage_rule.contains("width: 100%;") && stage_rule.contains("min-width: 0;"),
            ".graph-stage must constrain width to 100% with min-width: 0"
        );
        assert!(
            !stage_rule.contains("width: max-content;"),
            ".graph-stage must not inflate via width: max-content"
        );

        for needle in [
            "function measureGraphContentBounds()",
            "canvas.querySelectorAll('.fn-section, .node-card, .arg-chip')",
            "function frameInitialViewport()",
            "const bounds = measureGraphContentBounds();",
            "minimapState.worldX = worldX;",
            "minimapState.worldY = worldY;",
            "selectStep(FRAMES.length - 1);\nframeInitialViewport();",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing content-bounds framing invariant `{needle}`"
            );
        }
    }

    #[test]
    fn timeline_html_supports_light_dark_and_system_themes() {
        let html = render_timeline_html(&[]);

        for needle in [
            r#":root[data-theme="light"] {"#,
            "@media (prefers-color-scheme: light) {",
            r#":root:not([data-theme="dark"]) {"#,
            "color-scheme: dark;",
            "color-scheme: light;",
            "--header-bg: #ffffff;",
            "--code-bg: #ffffff;",
            "--accent-hover: #075985;",
            "--diff-add-text: #166534;",
            ".arg-chip:hover .arg-chip-ssa {",
            "--cat-arg-bg: #e0f2fe;",
            "--cat-constant-bg: #fef3c7;",
            "--cat-shape-bg: #f3e8ff;",
            "--cat-quant-bg: #fce7f3;",
            "--cat-composite-bg: #d1fae5;",
            "--cat-return-bg: #f1f5f9;",
            "--cat-compute-bg: #dbeafe;",
            r#"id="themeSwitcher""#,
            r#"role="group""#,
            r#"aria-label="Color theme""#,
            r#"id="themeSystemBtn""#,
            r#"id="themeLightBtn""#,
            r#"id="themeDarkBtn""#,
            r#"data-theme-mode="system""#,
            r#"data-theme-mode="light""#,
            r#"data-theme-mode="dark""#,
            "const THEME_STORAGE_KEY = 'castforge-viz-theme';",
            "window.matchMedia('(prefers-color-scheme: light)')",
            "window.localStorage.getItem(THEME_STORAGE_KEY)",
            "window.localStorage.setItem(THEME_STORAGE_KEY, mode)",
            "function readStoredTheme()",
            "function writeStoredTheme(mode)",
            "function resolveEffectiveTheme(mode)",
            "function applyTheme(mode, persist)",
            "function setupThemeSwitcher()",
            "applyTheme(readStoredTheme(), false);",
            "const EXPORT_CAT_COLORS = {",
            "const EXPORT_THEMES = {",
            "function getActiveExportTheme()",
            "const activeCats = getActiveExportTheme().cats;",
            "const expTheme = getActiveExportTheme();",
            "ctx.fillStyle = getActiveExportTheme().canvasBg;",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing theme support invariant `{needle}`"
            );
        }

        // Verify no forbidden low-contrast #475569 was introduced in light theme tokens.
        assert!(
            !html.contains("#475569"),
            "timeline HTML must not contain low-contrast #475569"
        );
    }

    #[test]
    fn timeline_html_emits_inspector_splitter_expand_and_collapsible_arena() {
        let html = render_timeline_html(&[]);

        for needle in [
            r#"id="inspectorSplitter""#,
            r#"class="inspector-splitter""#,
            r#"role="separator""#,
            r#"aria-orientation="horizontal""#,
            r#"aria-controls="inspector""#,
            r#"id="inspectorExpandBtn""#,
            r#"class="mini-btn inspector-expand-btn""#,
            r#"aria-pressed="false""#,
            r#"title="Expand inspector height""#,
            ">Expand</button>",
            r#"aria-label="Inspector height""#,
            r#"id="shrinkInspectorBtn""#,
            r#"id="growInspectorBtn""#,
            r#"id="resetInspectorBtn""#,
            r#"aria-label="Shrink inspector""#,
            r#"aria-label="Grow inspector""#,
            r#"aria-label="Reset inspector height""#,
            r#"id="arenaToggleBtn""#,
            r#"aria-controls="arenaPanel""#,
            r#"aria-expanded="true""#,
            r#"aria-label="Arena Memory & Liveness Summary""#,
            r#"title="Collapse Arena Memory & Liveness Summary""#,
            "height: var(--inspector-height, clamp(180px, 28vh, 260px));",
            "const INSPECTOR_HEIGHT_STORAGE_KEY = 'castforge-viz-inspector-height';",
            "const ARENA_COLLAPSED_STORAGE_KEY = 'castforge-viz-arena-collapsed';",
            "function getInspectorBounds()",
            "function syncInspectorResizeButtons(clamped, bounds)",
            "function applyInspectorHeight(px, persist)",
            "function resetInspectorHeight(persist)",
            "function setArenaCollapsed(collapsed, persist, reallocate)",
            "function toggleInspectorExpanded()",
            "function setupInspectorSplitter()",
            "applyInspectorHeight(cur - INSPECTOR_SPLITTER_STEP, true);",
            "applyInspectorHeight(cur + INSPECTOR_SPLITTER_STEP, true);",
            "splitter.addEventListener('lostpointercapture', stopDrag);",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing inspector splitter / arena invariant `{needle}`"
            );
        }

        assert!(
            !html.contains(r#"aria-label="Collapse Arena Memory & Liveness Summary""#),
            "#arenaToggleBtn must use a constant accessible name without state verb"
        );
        assert!(
            !html.contains("btn.textContent = inspectorExpanded ? 'Restore' : 'Expand'"),
            "#inspectorExpandBtn must keep constant 'Expand' label with aria-pressed"
        );

        let sync_expand_fn = html
            .split("function syncInspectorExpandButton() {")
            .nth(1)
            .and_then(|s| s.split("\n}\n").next())
            .expect("syncInspectorExpandButton() function must exist");
        assert!(
            !sync_expand_fn.contains("btn.textContent"),
            "syncInspectorExpandButton() must not mutate #inspectorExpandBtn textContent"
        );
        assert!(
            sync_expand_fn.contains("btn.setAttribute('aria-pressed'"),
            "syncInspectorExpandButton() must update aria-pressed"
        );
        assert!(
            sync_expand_fn.contains("btn.title = inspectorExpanded"),
            "syncInspectorExpandButton() must update hover tooltip title"
        );

        let set_arena_fn = html
            .split("function setArenaCollapsed(collapsed, persist, reallocate) {")
            .nth(1)
            .and_then(|s| s.split("\n}\n").next())
            .expect("setArenaCollapsed() function must exist");
        assert!(
            !set_arena_fn.contains("btn.setAttribute('aria-label'"),
            "setArenaCollapsed() must not mutate #arenaToggleBtn aria-label"
        );
        assert!(
            set_arena_fn.contains("btn.setAttribute('aria-expanded'"),
            "setArenaCollapsed() must update aria-expanded"
        );
        assert!(
            set_arena_fn.contains("btn.title = next"),
            "setArenaCollapsed() must update hover tooltip title"
        );

        let inspector_rule = html
            .split("  .inspector {")
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect("desktop .inspector CSS rule must exist");
        assert!(
            !inspector_rule.contains("max-height: 240px"),
            "desktop .inspector must not hard-cap max-height at 240px"
        );

        let splitter_rule = html
            .split("  .inspector-splitter {")
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect("desktop .inspector-splitter CSS rule must exist");
        assert!(
            splitter_rule.contains("border-top: 1px solid var(--border-interactive);"),
            "desktop .inspector-splitter must use var(--border-interactive) for >= 3:1 contrast"
        );

        let grip_rule = html
            .split("  .inspector-splitter-grip {")
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect(".inspector-splitter-grip CSS rule must exist");
        assert!(
            grip_rule.contains("background: var(--muted);"),
            ".inspector-splitter-grip fill must use var(--muted) for >= 3:1 contrast"
        );

        let compact_block = html
            .split("@media (max-width: 1024px) {")
            .nth(1)
            .and_then(|s| s.split("@media (max-width: 640px)").next())
            .expect("compact @media (max-width: 1024px) block must exist");
        assert!(
            compact_block.contains(".inspector-splitter {\n      display: none;\n    }"),
            "compact layout must hide desktop .inspector-splitter"
        );
        assert!(
            compact_block.contains(".inspector-expand-btn {\n      display: none;\n    }"),
            "compact layout must hide desktop .inspector-expand-btn"
        );
        assert!(
            compact_block.contains(".pane-resize-controls {\n      display: none;\n    }"),
            "compact layout must hide desktop .pane-resize-controls"
        );
    }

    #[test]
    fn timeline_html_non_text_indicator_tokens_meet_wcag_contrast() {
        fn parse_hex_rgb(hex: &str) -> (f64, f64, f64) {
            let trimmed = hex
                .trim()
                .strip_prefix('#')
                .expect("hex color must start with #");
            assert_eq!(trimmed.len(), 6, "expected 6-digit hex color, got `{hex}`");
            let r = u8::from_str_radix(&trimmed[0..2], 16).expect("valid red hex byte");
            let g = u8::from_str_radix(&trimmed[2..4], 16).expect("valid green hex byte");
            let b = u8::from_str_radix(&trimmed[4..6], 16).expect("valid blue hex byte");
            (
                f64::from(r) / 255.0,
                f64::from(g) / 255.0,
                f64::from(b) / 255.0,
            )
        }

        fn relative_luminance(hex: &str) -> f64 {
            fn linearize(c: f64) -> f64 {
                if c <= 0.04045 {
                    c / 12.92
                } else {
                    ((c + 0.055) / 1.055).powf(2.4)
                }
            }
            let (r, g, b) = parse_hex_rgb(hex);
            0.2126 * linearize(r) + 0.7152 * linearize(g) + 0.0722 * linearize(b)
        }

        fn contrast_ratio(a: &str, b: &str) -> f64 {
            let l1 = relative_luminance(a);
            let l2 = relative_luminance(b);
            let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
            (hi + 0.05) / (lo + 0.05)
        }

        fn extract_css_var<'a>(block: &'a str, name: &str) -> &'a str {
            let needle = format!("{name}: ");
            let start = block
                .find(&needle)
                .unwrap_or_else(|| panic!("CSS token `{name}` missing from block"));
            block[start + needle.len()..]
                .split(';')
                .next()
                .expect("CSS declaration must end with semicolon")
                .trim()
        }

        let html = render_timeline_html(&[]);

        let dark_block = html
            .split("  :root {")
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect(":root dark theme block must exist");
        let light_block = html
            .split(r#"  :root[data-theme="light"] {"#)
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect(":root[data-theme=\"light\"] block must exist");
        let media_light_block = html
            .split(r#":root:not([data-theme="dark"]) {"#)
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect("prefers-color-scheme: light block must exist");

        // Verify explicit light and system light theme blocks stay in sync.
        for token in [
            "--accent",
            "--accent-hover",
            "--accent-on-solid",
            "--control-bg",
            "--bg",
            "--panel",
            "--strip-bg",
            "--banner-dot-bg",
            "--producer-outline",
            "--consumer-outline",
            "--delta-down-border",
            "--delta-up-border",
            "--delta-down-bg",
            "--delta-up-bg",
        ] {
            assert_eq!(
                extract_css_var(light_block, token),
                extract_css_var(media_light_block, token),
                "explicit light and prefers-color-scheme: light must define identical `{token}`"
            );
        }

        // Verify active theme pill and semantic indicator CSS rules.
        let theme_active_rule = html
            .split(r#"  .theme-btn[aria-pressed="true"] {"#)
            .nth(1)
            .and_then(|s| s.split('}').next())
            .expect(".theme-btn[aria-pressed=\"true\"] rule must exist");
        for decl in [
            "background: var(--accent);",
            "color: var(--accent-on-solid);",
            "border-color: var(--accent);",
        ] {
            assert!(
                theme_active_rule.contains(decl),
                "active .theme-btn rule missing `{decl}`"
            );
        }
        assert!(
            html.contains(
                ".theme-btn[aria-pressed=\"true\"]:hover:not(:disabled) {\n\
                 \x20\x20\x20\x20background: var(--accent-hover);"
            ),
            "active .theme-btn hover rule must use var(--accent-hover)"
        );
        for needle in [
            "linear-gradient(90deg, var(--accent), var(--producer-outline)) border-box;",
            "background: var(--banner-dot-bg);",
            "outline: 2px dashed var(--producer-outline);",
            "outline: 2px dashed var(--consumer-outline);",
        ] {
            assert!(
                html.contains(needle),
                "rendered HTML missing semantic indicator CSS `{needle}`"
            );
        }

        // Verify WCAG 2.2 SC 1.4.11 (>= 3.0:1) for non-text indicators and >= 4.5:1 for pill text.
        for (theme_name, block) in [
            ("dark", dark_block),
            ("light", light_block),
            ("system-light", media_light_block),
        ] {
            let accent = extract_css_var(block, "--accent");
            let accent_on_solid = extract_css_var(block, "--accent-on-solid");
            let control_bg = extract_css_var(block, "--control-bg");
            let bg = extract_css_var(block, "--bg");
            let panel = extract_css_var(block, "--panel");
            let producer = extract_css_var(block, "--producer-outline");
            let consumer = extract_css_var(block, "--consumer-outline");
            let banner_dot = extract_css_var(block, "--banner-dot-bg");
            let delta_down_border = extract_css_var(block, "--delta-down-border");
            let delta_up_border = extract_css_var(block, "--delta-up-border");

            let pill_fill_ratio = contrast_ratio(accent, control_bg);
            assert!(
                pill_fill_ratio >= 3.0,
                "{theme_name} active theme pill fill contrast {pill_fill_ratio:.2}:1 < 3.0:1"
            );
            let pill_text_ratio = contrast_ratio(accent_on_solid, accent);
            assert!(
                pill_text_ratio >= 4.5,
                "{theme_name} active theme pill text contrast {pill_text_ratio:.2}:1 < 4.5:1"
            );

            for (label, fg, surface) in [
                ("producer-outline on bg", producer, bg),
                ("consumer-outline on bg", consumer, bg),
                ("banner-dot on panel", banner_dot, panel),
                ("banner-dot on bg", banner_dot, bg),
                ("delta-down-border on panel", delta_down_border, panel),
                ("delta-up-border on panel", delta_up_border, panel),
            ] {
                let ratio = contrast_ratio(fg, surface);
                assert!(
                    ratio >= 3.0,
                    "{theme_name} {label} ({fg} on {surface}) contrast {ratio:.2}:1 < 3.0:1"
                );
            }

            if theme_name != "dark" {
                let strip_bg = extract_css_var(block, "--strip-bg");
                let delta_down_bg = extract_css_var(block, "--delta-down-bg");
                let delta_up_bg = extract_css_var(block, "--delta-up-bg");
                for (label, fg, surface) in [
                    ("producer-outline on strip-bg", producer, strip_bg),
                    ("consumer-outline on strip-bg", consumer, strip_bg),
                    (
                        "delta-down-border on delta-down-bg",
                        delta_down_border,
                        delta_down_bg,
                    ),
                    (
                        "delta-up-border on delta-up-bg",
                        delta_up_border,
                        delta_up_bg,
                    ),
                ] {
                    let ratio = contrast_ratio(fg, surface);
                    assert!(
                        ratio >= 3.0,
                        "{theme_name} {label} ({fg} on {surface}) contrast {ratio:.2}:1 < 3.0:1"
                    );
                }
            }
        }
    }
}
