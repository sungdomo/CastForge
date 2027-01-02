//! ONNX graph importer and exporter (standard binary protobuf `.onnx` and legacy ONNX-JSON).

use super::onnx_proto::{
    OnnxAttributeProto, OnnxDim, OnnxGraphProto, OnnxModelProto, OnnxNodeProto, OnnxOpsetIdProto,
    OnnxRawData, OnnxTensorProto, OnnxValueInfoProto, encode_model_proto_to_writer,
    encoded_model_proto_len, ir_dtype_to_onnx, pack_4bit_nibbles, validate_static_dims,
};
use super::{fmt_shape, sanitize_name};
use crate::tensor_store::ExternalSliceReader;
use crate::{
    Attribute, DType, Dim, Module, TensorBacking, TensorEntry, TensorStore, TensorType,
    f32_to_bf16_bits, f32_to_f16_bits, format_dense_f32_literal, parse_dense_f32_literal,
    parse_mlir,
};
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Declarative ONNX-JSON tensor descriptor (`inputs`, `outputs`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxJsonValueInfo {
    pub name: String,
    pub shape: Vec<i64>,
    #[serde(default = "default_f32_str")]
    pub dtype: String,
}

/// Declarative ONNX-JSON constant weight initializer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxJsonInitializer {
    pub name: String,
    pub shape: Vec<i64>,
    pub values: Vec<f32>,
}

/// Declarative ONNX-JSON operator node (`MatMul`, `Gemm`, `Add`, `Relu`, `Conv`, `Softmax`, etc.).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxJsonNode {
    pub op_type: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub output_shape: Vec<i64>,
    #[serde(default)]
    pub attrs: HashMap<String, serde_json::Value>,
}

/// Declarative ONNX-JSON model specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxJsonModel {
    #[serde(default = "default_onnx_name")]
    pub name: String,
    pub inputs: Vec<OnnxJsonValueInfo>,
    #[serde(default)]
    pub initializers: Vec<OnnxJsonInitializer>,
    pub nodes: Vec<OnnxJsonNode>,
    pub outputs: Vec<OnnxJsonValueInfo>,
}

fn default_f32_str() -> String {
    "f32".to_string()
}

fn default_onnx_name() -> String {
    "onnx_model".to_string()
}

/// Imports an ONNX model file (standard binary protobuf `.onnx` or legacy CastForge ONNX-JSON)
/// from disk into a CastForge [`Module`] + [`TensorStore`].
pub fn import_onnx_file(path: impl AsRef<Path>) -> Result<Module> {
    let path_ref = path.as_ref();
    let bytes = fs::read(path_ref)
        .with_context(|| format!("Failed to read ONNX file {}", path_ref.display()))?;
    if is_json_payload(&bytes) {
        let text = std::str::from_utf8(&bytes)
            .with_context(|| format!("ONNX JSON file {} is not valid UTF-8", path_ref.display()))?;
        import_onnx_json(text)
    } else {
        let raw_base = path_ref
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let canonical_base = fs::canonicalize(raw_base).with_context(|| {
            format!(
                "Failed to resolve ONNX model directory `{}`",
                raw_base.display()
            )
        })?;
        super::onnx_binary::import_onnx_proto_bytes_with_base_dir(&bytes, Some(&canonical_base))
    }
}

/// Imports a standard binary ONNX protobuf byte buffer into a CastForge [`Module`] +
/// [`TensorStore`].
pub fn import_onnx_bytes(bytes: &[u8]) -> Result<Module> {
    super::onnx_binary::import_onnx_proto_bytes(bytes)
}

fn is_json_payload(bytes: &[u8]) -> bool {
    let slice = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    slice
        .iter()
        .find(|b| !b.is_ascii_whitespace())
        .is_some_and(|&b| b == b'{')
}

fn validate_onnx_shape(shape: &[i64], context: &str) -> Result<()> {
    if shape.len() > TensorType::MAX_TENSOR_RANK {
        bail!(
            "ONNX {context} rank ({}) exceeds MAX_TENSOR_RANK ({})",
            shape.len(),
            TensorType::MAX_TENSOR_RANK
        );
    }
    let mut prod: i64 = 1;
    for &d in shape {
        if d < 0 {
            bail!("ONNX {context} has negative static dimension {d}");
        }
        prod = prod
            .checked_mul(d.max(1))
            .ok_or_else(|| anyhow!("ONNX {context} element count overflow"))?;
        let max_elems = TensorType::max_tensor_elements();
        if prod > max_elems {
            bail!(
                "ONNX {context} element count ({prod}) exceeds MAX_TENSOR_ELEMENTS ({max_elems})"
            );
        }
    }
    Ok(())
}

/// Parses an ONNX-JSON graph string into a CastForge [`Module`] + [`TensorStore`].
pub fn import_onnx_json(json_str: &str) -> Result<Module> {
    let spec: OnnxJsonModel =
        serde_json::from_str(json_str).context("Failed to parse ONNX JSON specification")?;
    let mod_name = sanitize_name(&spec.name);
    let mut shapes: HashMap<String, Vec<i64>> = HashMap::new();

    for inp in &spec.inputs {
        validate_onnx_shape(&inp.shape, &format!("input `{}`", inp.name))?;
        shapes.insert(inp.name.clone(), inp.shape.clone());
    }
    for init in &spec.initializers {
        validate_onnx_shape(&init.shape, &format!("initializer `{}`", init.name))?;
        shapes.insert(init.name.clone(), init.shape.clone());
    }
    for out in &spec.outputs {
        validate_onnx_shape(&out.shape, &format!("output `{}`", out.name))?;
    }

    let mut mlir = String::new();
    writeln!(mlir, "module @{mod_name} {{")?;

    let args_str = spec
        .inputs
        .iter()
        .map(|i| {
            format!(
                "%{}: tensor<{}xf32>",
                sanitize_name(&i.name),
                fmt_shape(&i.shape)
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let ret_ty_str = spec
        .outputs
        .first()
        .map(|o| format!("tensor<{}xf32>", fmt_shape(&o.shape)))
        .ok_or_else(|| anyhow!("ONNX graph must have at least one output"))?;

    writeln!(mlir, "  func.func @main({args_str}) -> {ret_ty_str} {{")?;

    for init in &spec.initializers {
        let ssa = sanitize_name(&init.name);
        let sh = fmt_shape(&init.shape);
        let dims: Vec<Dim> = init.shape.iter().map(|&d| Dim::Static(d)).collect();
        let lit = format_dense_f32_literal(&init.values, &dims);
        writeln!(
            mlir,
            "    %{ssa} = stablehlo.constant dense<{lit}> : tensor<{sh}xf32>"
        )?;
    }

    for (idx, node) in spec.nodes.iter().enumerate() {
        validate_onnx_shape(&node.output_shape, &format!("node {idx} output_shape"))?;
        let out_name = sanitize_name(
            node.outputs
                .first()
                .ok_or_else(|| anyhow!("ONNX node {idx} missing output"))?,
        );
        let out_sh = fmt_shape(&node.output_shape);
        let out_ty = format!("tensor<{out_sh}xf32>");
        let in0 = node
            .inputs
            .first()
            .map(|s| sanitize_name(s))
            .unwrap_or_default();
        let in0_sh = node
            .inputs
            .first()
            .and_then(|s| shapes.get(s))
            .cloned()
            .unwrap_or_else(|| node.output_shape.clone());
        let in0_ty = format!("tensor<{}xf32>", fmt_shape(&in0_sh));

        match node.op_type.as_str() {
            "MatMul" | "Gemm" => {
                let in1 = sanitize_name(node.inputs.get(1).ok_or_else(|| anyhow!("MatMul rhs"))?);
                let in1_sh = shapes
                    .get(&node.inputs[1])
                    .cloned()
                    .unwrap_or_else(|| vec![1, 1]);
                let in1_ty = format!("tensor<{}xf32>", fmt_shape(&in1_sh));
                let trans_a = node
                    .attrs
                    .get("transA")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                let trans_b = node
                    .attrs
                    .get("transB")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                let lhs_c = if trans_a != 0 { 0 } else { 1 };
                let rhs_c = if trans_b != 0 { 1 } else { 0 };
                if node.op_type == "Gemm" && node.inputs.len() >= 3 {
                    let mm_tmp = format!("{out_name}_mm");
                    let bias = sanitize_name(&node.inputs[2]);
                    writeln!(
                        mlir,
                        "    %{mm_tmp} = stablehlo.dot_general %{in0}, %{in1}, \
                         contracting_dims = [{lhs_c}] x [{rhs_c}] \
                         : ({in0_ty}, {in1_ty}) -> {out_ty}"
                    )?;
                    writeln!(
                        mlir,
                        "    %{out_name} = stablehlo.add %{mm_tmp}, %{bias} : {out_ty}"
                    )?;
                } else {
                    writeln!(
                        mlir,
                        "    %{out_name} = stablehlo.dot_general %{in0}, %{in1}, \
                         contracting_dims = [{lhs_c}] x [{rhs_c}] \
                         : ({in0_ty}, {in1_ty}) -> {out_ty}"
                    )?;
                }
            }
            "Add" | "Sub" | "Mul" | "Div" | "Max" | "Min" | "Pow" => {
                let in1 = sanitize_name(node.inputs.get(1).ok_or_else(|| anyhow!("Binary rhs"))?);
                let hlo = match node.op_type.as_str() {
                    "Add" => "add",
                    "Sub" => "subtract",
                    "Mul" => "multiply",
                    "Div" => "divide",
                    "Max" => "maximum",
                    "Pow" => "power",
                    _ => "minimum",
                };
                writeln!(
                    mlir,
                    "    %{out_name} = stablehlo.{hlo} %{in0}, %{in1} : {out_ty}"
                )?;
            }
            "Relu" => {
                let z = format!("zero_relu_{idx}");
                writeln!(mlir, "    %{z} = stablehlo.constant dense<0.0> : {out_ty}")?;
                writeln!(
                    mlir,
                    "    %{out_name} = stablehlo.maximum %{in0}, %{z} : {out_ty}"
                )?;
            }
            "Tanh" | "Exp" | "Log" | "Sqrt" | "Rsqrt" | "Sigmoid" | "Sin" | "Cos" | "Abs"
            | "Neg" | "Round" => {
                let hlo = match node.op_type.as_str() {
                    "Tanh" => "tanh",
                    "Exp" => "exponential",
                    "Log" => "log",
                    "Sqrt" => "sqrt",
                    "Rsqrt" => "rsqrt",
                    "Sin" => "sine",
                    "Cos" => "cosine",
                    "Abs" => "abs",
                    "Neg" => "negate",
                    "Round" => "round_nearest_even",
                    _ => "logistic",
                };
                writeln!(mlir, "    %{out_name} = stablehlo.{hlo} %{in0} : {out_ty}")?;
            }
            "Clip" => {
                let lo = node
                    .inputs
                    .get(1)
                    .map(|s| sanitize_name(s))
                    .unwrap_or_else(|| in0.clone());
                let hi = node
                    .inputs
                    .get(2)
                    .map(|s| sanitize_name(s))
                    .unwrap_or_else(|| in0.clone());
                writeln!(
                    mlir,
                    "    %{out_name} = \"stablehlo.clamp\"(%{lo}, %{in0}, %{hi}) \
                     : ({out_ty}, {out_ty}, {out_ty}) -> {out_ty}"
                )?;
            }
            "Gather" => {
                let indices = sanitize_name(
                    node.inputs
                        .get(1)
                        .ok_or_else(|| anyhow!("Gather indices"))?,
                );
                let idx_sh = shapes
                    .get(&node.inputs[1])
                    .cloned()
                    .unwrap_or_else(|| vec![1]);
                let idx_ty = format!("tensor<{}xf32>", fmt_shape(&idx_sh));
                let row_w = node.output_shape.get(1).copied().unwrap_or(1);
                writeln!(
                    mlir,
                    "    %{out_name} = \"stablehlo.gather\"(%{in0}, %{indices}) \
                     {{slice_sizes = [1, {row_w}]}} : ({in0_ty}, {idx_ty}) -> {out_ty}"
                )?;
            }
            "Concat" => {
                let raw_axis = node.attrs.get("axis").and_then(|v| v.as_i64()).unwrap_or(0);
                let rank = (node.output_shape.len() as i64).max(1);
                let axis = if raw_axis < 0 {
                    (rank + raw_axis).max(0)
                } else {
                    raw_axis
                };
                let ins: Vec<String> = node
                    .inputs
                    .iter()
                    .map(|s| format!("%{}", sanitize_name(s)))
                    .collect();
                let in_tys: Vec<String> = node
                    .inputs
                    .iter()
                    .map(|s| {
                        let sh = shapes
                            .get(s)
                            .cloned()
                            .unwrap_or_else(|| node.output_shape.clone());
                        format!("tensor<{}xf32>", fmt_shape(&sh))
                    })
                    .collect();
                writeln!(
                    mlir,
                    "    %{out_name} = \"stablehlo.concatenate\"({}) \
                     {{dimension = {axis}}} : ({}) -> {out_ty}",
                    ins.join(", "),
                    in_tys.join(", ")
                )?;
            }
            "Where" => {
                let cond = in0.clone();
                let x = sanitize_name(node.inputs.get(1).ok_or_else(|| anyhow!("Where x"))?);
                let y = sanitize_name(node.inputs.get(2).ok_or_else(|| anyhow!("Where y"))?);
                writeln!(
                    mlir,
                    "    %{out_name} = stablehlo.select %{cond}, %{x}, %{y} \
                     : ({in0_ty}, {out_ty}, {out_ty}) -> {out_ty}"
                )?;
            }
            "ReduceSum" | "ReduceMax" | "ReduceMin" | "ReduceProd" => {
                let z = format!("red_init_{idx}");
                let (reducer, init_lit) = match node.op_type.as_str() {
                    "ReduceMax" => ("stablehlo.maximum", "-3.402823e38"),
                    "ReduceMin" => ("stablehlo.minimum", "3.402823e38"),
                    "ReduceProd" => ("stablehlo.multiply", "1.0"),
                    _ => ("stablehlo.add", "0.0"),
                };
                let raw_axis = node
                    .attrs
                    .get("axis")
                    .and_then(|v| v.as_i64())
                    .or_else(|| {
                        node.attrs
                            .get("dimensions")
                            .and_then(|v| v.as_array())
                            .and_then(|arr| arr.first())
                            .and_then(|x| x.as_i64())
                    })
                    .unwrap_or(1);
                let rank = (in0_sh.len() as i64).max(1);
                let axis = if raw_axis < 0 {
                    (rank + raw_axis).max(0)
                } else {
                    raw_axis
                };
                writeln!(
                    mlir,
                    "    %{z} = stablehlo.constant dense<{init_lit}> : tensor<f32>"
                )?;
                writeln!(
                    mlir,
                    "    %{out_name} = stablehlo.reduce %{in0}, %{z} \
                     {{dimensions = [{axis}], reducer = \"{reducer}\"}} \
                     : ({in0_ty}, tensor<f32>) -> {out_ty}"
                )?;
            }
            s if s.starts_with("castforge.") => {
                if s.ends_with('.')
                    || !s
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
                {
                    bail!("Invalid castforge op_type `{s}` in ONNX JSON");
                }
                let ins: Vec<String> = node
                    .inputs
                    .iter()
                    .map(|inp| format!("%{}", sanitize_name(inp)))
                    .collect();
                let in_tys: Vec<String> = node
                    .inputs
                    .iter()
                    .map(|inp| {
                        let sh = shapes
                            .get(inp)
                            .cloned()
                            .unwrap_or_else(|| node.output_shape.clone());
                        format!("tensor<{}xf32>", fmt_shape(&sh))
                    })
                    .collect();
                writeln!(
                    mlir,
                    "    %{out_name} = \"{s}\"({}) : ({}) -> {out_ty}",
                    ins.join(", "),
                    in_tys.join(", ")
                )?;
            }
            "Reshape" | "Unsqueeze" | "Squeeze" | "Flatten" => {
                writeln!(
                    mlir,
                    "    %{out_name} = stablehlo.reshape %{in0} : ({in0_ty}) -> {out_ty}"
                )?;
            }
            "Einsum" => {
                let eq = node
                    .attrs
                    .get("equation")
                    .and_then(|v| v.as_str())
                    .unwrap_or("ij,jk->ik")
                    .replace(' ', "");
                if node.inputs.len() >= 2 {
                    let in1 =
                        sanitize_name(node.inputs.get(1).ok_or_else(|| anyhow!("Einsum rhs"))?);
                    let in1_sh = shapes
                        .get(&node.inputs[1])
                        .cloned()
                        .unwrap_or_else(|| vec![1, 1]);
                    let in1_ty = format!("tensor<{}xf32>", fmt_shape(&in1_sh));
                    let (lhs_c, rhs_c) = if eq.ends_with("->ij") && eq.starts_with("ik,jk") {
                        (1, 1)
                    } else {
                        (
                            (in0_sh.len().saturating_sub(1)) as i64,
                            (in1_sh.len().saturating_sub(2)) as i64,
                        )
                    };
                    writeln!(
                        mlir,
                        "    %{out_name} = stablehlo.dot_general %{in0}, %{in1}, \
                         contracting_dims = [{lhs_c}] x [{rhs_c}] \
                         : ({in0_ty}, {in1_ty}) -> {out_ty}"
                    )?;
                } else {
                    writeln!(
                        mlir,
                        "    %{out_name} = stablehlo.transpose %{in0}, dims = [1, 0] \
                         : ({in0_ty}) -> {out_ty}"
                    )?;
                }
            }
            "Tile" => {
                let axis = node.output_shape.len().saturating_sub(1);
                let in_dim = in0_sh.get(axis).copied().unwrap_or(1).max(1);
                let out_dim = node.output_shape.get(axis).copied().unwrap_or(in_dim);
                if out_dim < 0 {
                    bail!("ONNX Tile output dimension must be non-negative, got {out_dim}");
                }
                let repeats = (out_dim / in_dim).max(1) as usize;
                if repeats > 1024 {
                    bail!("ONNX Tile repeats ({repeats}) exceeds maximum limit 1024");
                }
                let ins = vec![format!("%{in0}"); repeats].join(", ");
                let in_tys = vec![in0_ty.clone(); repeats].join(", ");
                writeln!(
                    mlir,
                    "    %{out_name} = \"stablehlo.concatenate\"({ins}) \
                     {{dimension = {axis}}} : ({in_tys}) -> {out_ty}"
                )?;
            }
            "TopK" => {
                let k = node
                    .attrs
                    .get("k")
                    .and_then(|v| v.as_i64())
                    .or_else(|| node.output_shape.last().copied())
                    .unwrap_or(1);
                writeln!(
                    mlir,
                    "    %{out_name} = \"castforge.topk\"(%{in0}) {{k = {k}}} \
                     : ({in0_ty}) -> {out_ty}"
                )?;
            }
            "Transpose" => {
                let perm: Vec<i64> = node
                    .attrs
                    .get("perm")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|x| x.as_i64()).collect())
                    .unwrap_or_else(|| vec![1, 0]);
                let perm_str = perm
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(
                    mlir,
                    "    %{out_name} = stablehlo.transpose %{in0}, dims = [{perm_str}] \
                     : ({in0_ty}) -> {out_ty}"
                )?;
            }
            "Conv" => {
                let in1 = sanitize_name(node.inputs.get(1).ok_or_else(|| anyhow!("Conv weight"))?);
                let in1_sh = shapes
                    .get(&node.inputs[1])
                    .cloned()
                    .unwrap_or_else(|| vec![1, 1, 1, 1]);
                let in1_ty = format!("tensor<{}xf32>", fmt_shape(&in1_sh));
                let strides: Vec<String> = node
                    .attrs
                    .get("strides")
                    .or_else(|| node.attrs.get("window_strides"))
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_i64())
                            .map(|d| d.to_string())
                            .collect()
                    })
                    .unwrap_or_else(|| vec!["1".to_string(), "1".to_string()]);
                let pads: Vec<String> = node
                    .attrs
                    .get("pads")
                    .or_else(|| node.attrs.get("padding"))
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_i64())
                            .map(|d| d.to_string())
                            .collect()
                    })
                    .unwrap_or_else(|| vec!["0".to_string(), "0".to_string()]);
                writeln!(
                    mlir,
                    "    %{out_name} = stablehlo.convolution %{in0}, %{in1} \
                     {{window_strides = [{}], padding = [{}]}} \
                     : ({in0_ty}, {in1_ty}) -> {out_ty}",
                    strides.join(", "),
                    pads.join(", ")
                )?;
            }
            "Softmax" => {
                let z = format!("sm_z_{idx}");
                let ex = format!("sm_ex_{idx}");
                let sum = format!("sm_sum_{idx}");
                let bcast = format!("sm_bc_{idx}");
                let row_dim = node.output_shape.first().copied().unwrap_or(1);
                writeln!(
                    mlir,
                    "    %{z} = stablehlo.constant dense<0.0> : tensor<f32>"
                )?;
                writeln!(mlir, "    %{ex} = stablehlo.exponential %{in0} : {out_ty}")?;
                writeln!(
                    mlir,
                    "    %{sum} = stablehlo.reduce %{ex}, %{z} \
                     {{dimensions = [1], reducer = \"stablehlo.add\"}} \
                     : ({out_ty}, tensor<f32>) -> tensor<{row_dim}xf32>"
                )?;
                writeln!(
                    mlir,
                    "    %{bcast} = stablehlo.broadcast_in_dim %{sum}, dims = [0] \
                     : (tensor<{row_dim}xf32>) -> {out_ty}"
                )?;
                writeln!(
                    mlir,
                    "    %{out_name} = stablehlo.divide %{ex}, %{bcast} : {out_ty}"
                )?;
            }
            "BroadcastInDim" | "broadcast_in_dim" => {
                let dims_str = node
                    .attrs
                    .get("broadcast_dimensions")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_i64())
                            .map(|d| d.to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    })
                    .unwrap_or_default();
                writeln!(
                    mlir,
                    "    %{out_name} = stablehlo.broadcast_in_dim %{in0}, dims = [{dims_str}] \
                     : ({in0_ty}) -> {out_ty}"
                )?;
            }
            "Slice" | "slice" => {
                let starts: Vec<i64> = node
                    .attrs
                    .get("start_indices")
                    .or_else(|| node.attrs.get("starts"))
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
                    .unwrap_or_else(|| vec![0; node.output_shape.len().max(1)]);
                let limits: Vec<i64> = node
                    .attrs
                    .get("limit_indices")
                    .or_else(|| node.attrs.get("ends"))
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
                    .unwrap_or_else(|| {
                        starts
                            .iter()
                            .zip(node.output_shape.iter())
                            .map(|(&s, &d)| s + d)
                            .collect()
                    });
                let strides: Vec<i64> = node
                    .attrs
                    .get("strides")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
                    .unwrap_or_else(|| vec![1; starts.len()]);
                let fmt_i64 = |v: &[i64]| {
                    v.iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                writeln!(
                    mlir,
                    "    %{out_name} = stablehlo.slice %{in0} \
                     {{start_indices = [{}], limit_indices = [{}], strides = [{}]}} \
                     : ({in0_ty}) -> {out_ty}",
                    fmt_i64(&starts),
                    fmt_i64(&limits),
                    fmt_i64(&strides)
                )?;
            }
            "Pad" | "pad" => {
                let pv_name = if let Some(p_in) = node.inputs.get(1) {
                    sanitize_name(p_in)
                } else {
                    let pv = format!("pad_val_{idx}");
                    writeln!(
                        mlir,
                        "    %{pv} = stablehlo.constant dense<0.0> : tensor<f32>"
                    )?;
                    pv
                };
                let fmt_arr = |key: &str, rank: usize| -> String {
                    node.attrs
                        .get(key)
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_i64())
                                .map(|d| d.to_string())
                                .collect::<Vec<_>>()
                                .join(", ")
                        })
                        .unwrap_or_else(|| vec!["0"; rank].join(", "))
                };
                let rank = node.output_shape.len().max(1);
                let low = fmt_arr("edge_padding_low", rank);
                let high = fmt_arr("edge_padding_high", rank);
                let inter = fmt_arr("interior_padding", rank);
                writeln!(
                    mlir,
                    "    %{out_name} = stablehlo.pad %{in0}, %{pv_name} \
                     {{edge_padding_low = [{low}], edge_padding_high = [{high}], \
                     interior_padding = [{inter}]}} : ({in0_ty}, tensor<f32>) -> {out_ty}"
                )?;
            }
            "ScatterElements" | "ScatterND" | "scatter" => {
                let idx_name = sanitize_name(
                    node.inputs
                        .get(1)
                        .ok_or_else(|| anyhow!("ScatterElements indices"))?,
                );
                let upd_name = sanitize_name(
                    node.inputs
                        .get(2)
                        .ok_or_else(|| anyhow!("ScatterElements updates"))?,
                );
                let idx_sh = shapes
                    .get(&node.inputs[1])
                    .cloned()
                    .unwrap_or_else(|| vec![1]);
                let upd_sh = shapes
                    .get(&node.inputs[2])
                    .cloned()
                    .unwrap_or_else(|| node.output_shape.clone());
                let idx_ty = format!("tensor<{}xf32>", fmt_shape(&idx_sh));
                let upd_ty = format!("tensor<{}xf32>", fmt_shape(&upd_sh));
                writeln!(
                    mlir,
                    "    %{out_name} = stablehlo.scatter %{in0}, %{idx_name}, %{upd_name} \
                     : ({in0_ty}, {idx_ty}, {upd_ty}) -> {out_ty}"
                )?;
            }
            other => bail!("Unsupported ONNX op_type `{other}`"),
        }
        shapes.insert(node.outputs[0].clone(), node.output_shape.clone());
    }

    let ret_ssa = sanitize_name(&spec.outputs[0].name);
    writeln!(mlir, "    func.return %{ret_ssa} : {ret_ty_str}")?;
    writeln!(mlir, "  }}")?;
    writeln!(mlir, "}}")?;

    let mut module = parse_mlir(&mlir).context("Failed to parse imported ONNX MLIR")?;
    module.tensor_store = TensorStore::new();
    for init in spec.initializers {
        let dims: Vec<Dim> = init.shape.iter().map(|&d| Dim::Static(d)).collect();
        module.tensor_store.insert(TensorEntry::from_f32(
            sanitize_name(&init.name),
            TensorType::new(dims, DType::F32),
            init.values,
        ));
    }
    Ok(module)
}

/// Default minimum tensor byte size (1 KiB) eligible to spill into an ONNX external-data sidecar.
pub const DEFAULT_ONNX_EXTERNAL_DATA_THRESHOLD: u64 = 1024;

/// Default estimated initializer byte limit (1.8 GiB) at which [`OnnxExternalDataMode::Auto`]
/// automatically spills qualifying initializers to a sibling external-data sidecar file.
pub const DEFAULT_ONNX_AUTO_EXTERNAL_DATA_LIMIT: u64 = 1_932_735_283;

/// Hard protobuf binary message size limit (2 GiB - 1 byte, i.e. `i32::MAX`).
pub const MAX_ONNX_PROTOBUF_BYTES: usize = i32::MAX as usize;

/// Policy controlling when binary ONNX export writes initializer weights to an external sidecar
/// file instead of embedding them inline in `TensorProto.raw_data`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnnxExternalDataMode {
    /// Automatically spill tensors meeting `size_threshold_bytes` to a sibling external-data
    /// file when total initializer bytes exceed `auto_spill_limit_bytes` (default 1.8 GiB).
    #[default]
    Auto,
    /// Always spill tensors meeting `size_threshold_bytes` to a sibling external-data file.
    Always,
    /// Never write an external-data sidecar file; keep all tensors inline (fails if > 2 GiB).
    Never,
}

/// Configuration options for [`export_onnx_binary_file_with_options`] and
/// [`export_onnx_bytes_with_options`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnnxExportOptions {
    /// Policy for external-data sidecar emission (`Auto`, `Always`, or `Never`).
    pub external_data_mode: OnnxExternalDataMode,
    /// Minimum tensor byte size (inclusive) eligible to spill into the external-data sidecar.
    /// Defaults to [`DEFAULT_ONNX_EXTERNAL_DATA_THRESHOLD`] (1024 bytes).
    pub size_threshold_bytes: u64,
    /// Optional relative path (inside the output `.onnx` directory) for the sidecar data file.
    /// When `None`, defaults to `<onnx_filename>.data` (e.g. `model.onnx.data`).
    pub external_data_location: Option<String>,
    /// Initializer byte limit at which [`OnnxExternalDataMode::Auto`] enables external-data
    /// spilling. Defaults to [`DEFAULT_ONNX_AUTO_EXTERNAL_DATA_LIMIT`] (1.8 GiB).
    pub auto_spill_limit_bytes: u64,
    /// Optional explicit ONNX default-domain opset version override. When `None`, the exporter
    /// selects the minimum valid opset automatically (18 by default; 19 for FP8 tensors or
    /// `F16`/`BF16` QDQ; 21 for 4-bit tensors, `I16`/`U16` QDQ, or blocked QDQ). Overrides below
    /// the required minimum opset are rejected.
    pub target_opset: Option<i64>,
}

impl Default for OnnxExportOptions {
    fn default() -> Self {
        Self {
            external_data_mode: OnnxExternalDataMode::Auto,
            size_threshold_bytes: DEFAULT_ONNX_EXTERNAL_DATA_THRESHOLD,
            external_data_location: None,
            auto_spill_limit_bytes: DEFAULT_ONNX_AUTO_EXTERNAL_DATA_LIMIT,
            target_opset: None,
        }
    }
}

static ONNX_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Removes a temporary sibling file on drop unless disarmed after a successful atomic rename.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn create_sibling_temp_file(target: &Path) -> Result<(TempFileGuard, fs::File)> {
    const MAX_ATTEMPTS: usize = 64;
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    for _ in 0..MAX_ATTEMPTS {
        let seq = ONNX_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{fname}.castforge_tmp.{pid}.{nanos:x}.{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((TempFileGuard::new(candidate), file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "Failed to create temporary sibling file for {}",
                        target.display()
                    )
                });
            }
        }
    }
    bail!(
        "Failed to allocate unique temporary sibling file for {}",
        target.display()
    )
}

struct ResolvedSidecarPath {
    location: String,
    target_path: PathBuf,
    canonical_base: PathBuf,
    dir_parts: Vec<String>,
}

/// Validates and resolves an ONNX external-data sidecar path relative to the `.onnx` output
/// directory, rejecting absolute paths, `..` traversal, symlink escapes, trailing slashes, and
/// collisions with the target `.onnx` file. Subdirectories are created lazily on first spill.
fn resolve_sidecar_output_path(
    onnx_path: &Path,
    custom_location: Option<&str>,
) -> Result<ResolvedSidecarPath> {
    let onnx_fname = onnx_path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow!(
                "Invalid ONNX output path `{}`: missing file name",
                onnx_path.display()
            )
        })?;
    let out_dir = onnx_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let canonical_base = fs::canonicalize(out_dir).with_context(|| {
        format!(
            "Failed to resolve ONNX output directory `{}`",
            out_dir.display()
        )
    })?;

    let raw_loc = match custom_location {
        Some(loc) => loc.to_string(),
        None => format!("{onnx_fname}.data"),
    };
    if raw_loc.is_empty() || raw_loc.contains('\\') || raw_loc.ends_with('/') {
        bail!("Invalid ONNX external data path `{raw_loc}`");
    }
    let rel = Path::new(&raw_loc);
    if rel.is_absolute() {
        bail!("ONNX external data path `{raw_loc}` must be relative to the output directory");
    }

    let mut norm_parts: Vec<&str> = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(part) => {
                let s = part.to_str().ok_or_else(|| {
                    anyhow!("ONNX external data path `{raw_loc}` is not valid UTF-8")
                })?;
                norm_parts.push(s);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("ONNX external data path `{raw_loc}` escapes output directory via traversal");
            }
        }
    }
    if norm_parts.is_empty() {
        bail!("Invalid ONNX external data path `{raw_loc}`");
    }

    let normalized_loc = norm_parts.join("/");
    let (dir_parts, file_part) = norm_parts.split_at(norm_parts.len() - 1);
    let sidecar_fname = file_part[0];

    // Walk directory prefixes to reject symlink escapes before any directory creation.
    let mut cur_dir = canonical_base.clone();
    let mut existing_prefix = true;
    for &part in dir_parts {
        cur_dir.push(part);
        if existing_prefix && fs::symlink_metadata(&cur_dir).is_ok() {
            let canon = fs::canonicalize(&cur_dir).with_context(|| {
                format!(
                    "Failed to resolve ONNX external data directory `{}`",
                    cur_dir.display()
                )
            })?;
            if !canon.starts_with(&canonical_base) {
                bail!("ONNX external data path `{raw_loc}` resolves outside output directory");
            }
            if !canon.is_dir() {
                bail!(
                    "ONNX external data parent `{}` is not a directory",
                    cur_dir.display()
                );
            }
            cur_dir = canon;
        } else {
            existing_prefix = false;
        }
    }

    let final_parent = cur_dir;

    if final_parent == canonical_base && sidecar_fname == onnx_fname {
        bail!(
            "ONNX external data path `{raw_loc}` collides with target ONNX file `{}`",
            onnx_path.display()
        );
    }

    let final_path = final_parent.join(sidecar_fname);
    if let Ok(meta) = fs::symlink_metadata(&final_path)
        && meta.is_dir()
    {
        bail!("ONNX external data path `{raw_loc}` points to an existing directory");
    }

    Ok(ResolvedSidecarPath {
        location: normalized_loc,
        target_path: final_path,
        canonical_base,
        dir_parts: dir_parts.iter().map(|s| (*s).to_string()).collect(),
    })
}

struct SidecarWriter {
    location: String,
    threshold_bytes: u64,
    target_path: PathBuf,
    canonical_base: PathBuf,
    dir_parts: Vec<String>,
    temp_guard: Option<TempFileGuard>,
    writer: Option<BufWriter<fs::File>>,
    offset: u64,
}

impl SidecarWriter {
    fn new(resolved: ResolvedSidecarPath, threshold_bytes: u64) -> Self {
        Self {
            location: resolved.location,
            threshold_bytes,
            target_path: resolved.target_path,
            canonical_base: resolved.canonical_base,
            dir_parts: resolved.dir_parts,
            temp_guard: None,
            writer: None,
            offset: 0,
        }
    }

    fn should_spill(&self, byte_len: u64) -> bool {
        byte_len > 0 && byte_len >= self.threshold_bytes
    }

    fn ensure_writer(&mut self) -> Result<&mut BufWriter<fs::File>> {
        if self.writer.is_none() {
            let mut cur_dir = self.canonical_base.clone();
            for part in &self.dir_parts {
                cur_dir.push(part);
                if fs::symlink_metadata(&cur_dir).is_err() {
                    fs::create_dir(&cur_dir).with_context(|| {
                        format!(
                            "Failed to create ONNX external data directory `{}`",
                            cur_dir.display()
                        )
                    })?;
                }
                let canon = fs::canonicalize(&cur_dir).with_context(|| {
                    format!(
                        "Failed to resolve ONNX external data directory `{}`",
                        cur_dir.display()
                    )
                })?;
                if !canon.starts_with(&self.canonical_base) {
                    bail!(
                        "ONNX external data path `{}` resolves outside output directory",
                        self.location
                    );
                }
                if !canon.is_dir() {
                    bail!(
                        "ONNX external data parent `{}` is not a directory",
                        cur_dir.display()
                    );
                }
                cur_dir = canon;
            }
            let (guard, file) = create_sibling_temp_file(&self.target_path)?;
            self.temp_guard = Some(guard);
            self.writer = Some(BufWriter::with_capacity(64 * 1024, file));
        }
        self.writer
            .as_mut()
            .ok_or_else(|| anyhow!("ONNX external-data writer failed to initialize"))
    }

    fn finish_and_sync(&mut self) -> Result<Option<TempFileGuard>> {
        if let Some(mut writer) = self.writer.take() {
            writer.flush().with_context(|| {
                format!(
                    "Failed to flush ONNX external data sidecar {}",
                    self.target_path.display()
                )
            })?;
            let file = writer.into_inner().map_err(|e| {
                anyhow!(
                    "Failed to finalize ONNX external data sidecar {}: {}",
                    self.target_path.display(),
                    e.error()
                )
            })?;
            file.sync_all().with_context(|| {
                format!(
                    "Failed to sync ONNX external data sidecar {}",
                    self.target_path.display()
                )
            })?;
        }
        Ok(self.temp_guard.take())
    }
}

fn onnx_storage_dtype(dtype: &DType) -> &DType {
    match dtype {
        DType::QuantUniform { storage_type, .. } => onnx_storage_dtype(storage_type),
        other => other,
    }
}

fn required_opset_for_onnx_elem_type(elem_type: i32) -> i64 {
    match elem_type {
        21 | 22 => 21, // UINT4, INT4
        17 | 19 => 19, // FLOAT8E4M3FN, FLOAT8E5M2
        _ => 18,
    }
}

fn required_qdq_opset(float_dtype: &DType, quant_dtype: &DType, is_blocked: bool) -> i64 {
    let mut opset = 18;
    if is_blocked {
        opset = opset.max(21);
    }
    if matches!(
        float_dtype,
        DType::F16 | DType::BF16 | DType::F8E4M3FN | DType::F8E5M2
    ) {
        opset = opset.max(19);
    }
    match onnx_storage_dtype(quant_dtype) {
        DType::I16 | DType::U16 | DType::I4 | DType::U4 => {
            opset = opset.max(21);
        }
        DType::F8E4M3FN | DType::F8E5M2 => {
            opset = opset.max(19);
        }
        _ => {}
    }
    opset
}

/// Estimates total raw initializer byte size across the primary function's `stablehlo.constant`
/// operations without materializing any tensor buffers in memory.
fn estimate_onnx_initializer_bytes(module: &Module) -> u64 {
    let Some(&fn_op_id) = module.functions().first() else {
        return 0;
    };
    let fn_op = &module.ops[fn_op_id];
    let Some(&reg_id) = fn_op.regions.first() else {
        return 0;
    };
    let Some(&blk_id) = module.regions[reg_id].blocks.first() else {
        return 0;
    };
    let block = &module.blocks[blk_id];
    let mut total = 0u64;
    for &op_id in &block.ops {
        let op = &module.ops[op_id];
        if !op.is_op("stablehlo", "constant") || op.results.len() != 1 {
            continue;
        }
        let Some(ty) = module.values[op.results[0]].ty.as_tensor() else {
            continue;
        };
        let mut elems = 1u64;
        let mut static_ok = true;
        for d in &ty.shape {
            match d {
                Dim::Static(n) if *n >= 0 => {
                    elems = elems.saturating_mul(*n as u64);
                }
                _ => {
                    static_ok = false;
                    break;
                }
            }
        }
        if !static_ok {
            continue;
        }
        let storage_dtype = onnx_storage_dtype(&ty.dtype);
        let bytes = if matches!(storage_dtype, DType::I4 | DType::U4) {
            elems.div_ceil(2)
        } else {
            elems.saturating_mul(storage_dtype.storage_byte_width() as u64)
        };
        total = total.saturating_add(bytes);
    }
    total
}

/// Exports a CastForge [`Module`] + [`TensorStore`] to standard binary ONNX protobuf bytes.
///
/// Returns an error if the serialized protobuf would exceed Protobuf's 2 GiB message limit; use
/// [`export_onnx_binary_file_with_options`] with external data for models over 2 GiB.
pub fn export_onnx_bytes(module: &Module) -> Result<Vec<u8>> {
    export_onnx_bytes_with_options(module, &OnnxExportOptions::default())
}

/// Exports a CastForge [`Module`] + [`TensorStore`] to standard binary ONNX protobuf bytes with
/// configurable [`OnnxExportOptions`] (such as `target_opset`).
///
/// Returns an error if `options.external_data_mode` is [`OnnxExternalDataMode::Always`] or
/// `options.external_data_location` is set, since in-memory byte export cannot write external-data
/// sidecar files; use [`export_onnx_binary_file_with_options`] instead.
pub fn export_onnx_bytes_with_options(
    module: &Module,
    options: &OnnxExportOptions,
) -> Result<Vec<u8>> {
    if options.external_data_mode == OnnxExternalDataMode::Always {
        bail!(
            "`OnnxExternalDataMode::Always` is not supported by \
             `export_onnx_bytes_with_options`; use `export_onnx_binary_file_with_options` for \
             external-data sidecar export"
        );
    }
    if options.external_data_location.is_some() {
        bail!(
            "`external_data_location` is not supported by `export_onnx_bytes_with_options`; use \
             `export_onnx_binary_file_with_options` for external-data sidecar export"
        );
    }
    let est_init_bytes = estimate_onnx_initializer_bytes(module);
    if est_init_bytes > MAX_ONNX_PROTOBUF_BYTES as u64 {
        bail!(
            "ONNX model initializer data ({est_init_bytes} bytes) exceeds the 2 GiB protobuf \
             message limit ({MAX_ONNX_PROTOBUF_BYTES} bytes); use \
             `export_onnx_binary_file_with_options` with external data"
        );
    }
    let model = build_onnx_proto_model(module, None, options.target_opset)?;
    let total_len = encoded_model_proto_len(&model);
    if total_len > MAX_ONNX_PROTOBUF_BYTES {
        bail!(
            "Serialized ONNX protobuf ({total_len} bytes) exceeds the 2 GiB protobuf message \
             limit ({MAX_ONNX_PROTOBUF_BYTES} bytes); use `export_onnx_binary_file_with_options` \
             with external data"
        );
    }
    let mut bytes = Vec::with_capacity(total_len);
    encode_model_proto_to_writer(&model, &mut bytes)
        .context("Failed to encode binary ONNX protobuf")?;
    debug_assert_eq!(bytes.len(), total_len);
    Ok(bytes)
}

/// Exports a CastForge [`Module`] + [`TensorStore`] to a standard binary `.onnx` protobuf file
/// on disk using default [`OnnxExportOptions`] (`Auto` external-data mode).
pub fn export_onnx_binary_file(module: &Module, path: impl AsRef<Path>) -> Result<()> {
    export_onnx_binary_file_with_options(module, path, &OnnxExportOptions::default())
}

/// Exports a CastForge [`Module`] + [`TensorStore`] to a standard binary `.onnx` protobuf file
/// on disk with configurable external-data sidecar options.
pub fn export_onnx_binary_file_with_options(
    module: &Module,
    path: impl AsRef<Path>,
    options: &OnnxExportOptions,
) -> Result<()> {
    let onnx_path = path.as_ref();
    let est_init_bytes = estimate_onnx_initializer_bytes(module);
    let use_external = match options.external_data_mode {
        OnnxExternalDataMode::Always => true,
        OnnxExternalDataMode::Never => false,
        OnnxExternalDataMode::Auto => est_init_bytes > options.auto_spill_limit_bytes,
    };

    // Always validate a caller-supplied sidecar location (reject traversal/collisions early).
    let mut sidecar = if use_external {
        let resolved =
            resolve_sidecar_output_path(onnx_path, options.external_data_location.as_deref())?;
        Some(SidecarWriter::new(resolved, options.size_threshold_bytes))
    } else {
        if let Some(custom_loc) = options.external_data_location.as_deref() {
            let _ = resolve_sidecar_output_path(onnx_path, Some(custom_loc))?;
        }
        if est_init_bytes > MAX_ONNX_PROTOBUF_BYTES as u64 {
            bail!(
                "ONNX model initializer data ({est_init_bytes} bytes) exceeds the 2 GiB protobuf \
                 message limit ({MAX_ONNX_PROTOBUF_BYTES} bytes); enable external-data export"
            );
        }
        None
    };

    let model = build_onnx_proto_model(module, sidecar.as_mut(), options.target_opset)?;
    let total_len = encoded_model_proto_len(&model);
    if total_len > MAX_ONNX_PROTOBUF_BYTES {
        bail!(
            "Serialized ONNX protobuf ({total_len} bytes) exceeds the 2 GiB protobuf message \
             limit ({MAX_ONNX_PROTOBUF_BYTES} bytes); lower `--external-data-threshold` or enable \
             external-data export"
        );
    }

    let sidecar_tmp = match sidecar.as_mut() {
        Some(sc) => sc
            .finish_and_sync()?
            .map(|guard| (guard, sc.target_path.clone())),
        None => None,
    };

    let (mut onnx_tmp, onnx_file) = create_sibling_temp_file(onnx_path)?;
    let mut writer = BufWriter::with_capacity(256 * 1024, onnx_file);
    encode_model_proto_to_writer(&model, &mut writer)
        .with_context(|| format!("Failed to write binary ONNX {}", onnx_path.display()))?;
    writer
        .flush()
        .with_context(|| format!("Failed to flush binary ONNX {}", onnx_path.display()))?;
    let onnx_file = writer
        .into_inner()
        .map_err(|e| e.into_error())
        .with_context(|| format!("Failed to finalize binary ONNX {}", onnx_path.display()))?;
    onnx_file
        .sync_all()
        .with_context(|| format!("Failed to sync binary ONNX {}", onnx_path.display()))?;
    drop(onnx_file);

    if let Some((mut sc_guard, sc_target)) = sidecar_tmp {
        fs::rename(sc_guard.path(), &sc_target).with_context(|| {
            format!(
                "Failed to commit ONNX external data sidecar {}",
                sc_target.display()
            )
        })?;
        sc_guard.disarm();
    }

    fs::rename(onnx_tmp.path(), onnx_path)
        .with_context(|| format!("Failed to commit binary ONNX {}", onnx_path.display()))?;
    onnx_tmp.disarm();
    Ok(())
}

fn onnx_attr_i64(name: &str, val: i64) -> OnnxAttributeProto<'static> {
    OnnxAttributeProto {
        name: name.to_string(),
        attr_type: 2, // INT
        i: Some(val),
        ..Default::default()
    }
}

fn onnx_attr_ints(name: &str, vals: Vec<i64>) -> OnnxAttributeProto<'static> {
    OnnxAttributeProto {
        name: name.to_string(),
        attr_type: 7, // INTS
        ints: vals,
        ..Default::default()
    }
}

fn tensor_type_to_value_info(name: String, ty: &TensorType) -> Result<OnnxValueInfoProto> {
    if matches!(ty.dtype, DType::QuantUniform { .. }) {
        bail!(
            "Unsupported dtype `{}` for ONNX value `{name}` (quantized tensors must be \
             dequantized via `stablehlo.uniform_dequantize`)",
            ty.dtype
        );
    }
    let elem_type = ir_dtype_to_onnx(&ty.dtype)?;
    let mut dims = Vec::with_capacity(ty.shape.len());
    for d in &ty.shape {
        match d {
            Dim::Static(n) => {
                if *n < 0 {
                    bail!("ONNX value `{name}` has negative static dimension {n}");
                }
                dims.push(OnnxDim::Value(*n));
            }
            Dim::Dynamic => dims.push(OnnxDim::Unknown),
            Dim::Symbolic(s) => dims.push(OnnxDim::Param(s.clone())),
        }
    }
    Ok(OnnxValueInfoProto {
        name,
        elem_type,
        dims: Some(dims),
    })
}

fn make_i64_initializer(name: String, vals: &[i64]) -> OnnxTensorProto<'static> {
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    OnnxTensorProto {
        name,
        dims: vec![vals.len() as i64],
        data_type: 7, // INT64
        raw_data: OnnxRawData::Owned(raw),
        ..Default::default()
    }
}

fn make_float_fill_initializer(
    name: String,
    dims: Vec<i64>,
    val: f64,
    dtype: &DType,
) -> Result<OnnxTensorProto<'static>> {
    let data_type = ir_dtype_to_onnx(dtype)?;
    let num_elems = validate_static_dims(&dims, &format!("initializer `{name}`"))?;
    let raw = match dtype {
        DType::F32 => {
            let b = (val as f32).to_le_bytes();
            let mut out = Vec::with_capacity(num_elems.saturating_mul(4));
            for _ in 0..num_elems {
                out.extend_from_slice(&b);
            }
            out
        }
        DType::F16 => {
            let b = f32_to_f16_bits(val as f32).to_le_bytes();
            let mut out = Vec::with_capacity(num_elems.saturating_mul(2));
            for _ in 0..num_elems {
                out.extend_from_slice(&b);
            }
            out
        }
        DType::BF16 => {
            let b = f32_to_bf16_bits(val as f32).to_le_bytes();
            let mut out = Vec::with_capacity(num_elems.saturating_mul(2));
            for _ in 0..num_elems {
                out.extend_from_slice(&b);
            }
            out
        }
        other => bail!("Unsupported QDQ scale dtype `{other}` for ONNX initializer `{name}`"),
    };
    Ok(OnnxTensorProto {
        name,
        dims,
        data_type,
        raw_data: OnnxRawData::Owned(raw),
        ..Default::default()
    })
}

fn make_quant_zp_initializer(
    name: String,
    dims: Vec<i64>,
    zp: i64,
    dtype: &DType,
) -> Result<OnnxTensorProto<'static>> {
    let storage_dtype = onnx_storage_dtype(dtype);
    let data_type = ir_dtype_to_onnx(storage_dtype)?;
    let num_elems = validate_static_dims(&dims, &format!("initializer `{name}`"))?;
    let raw = match storage_dtype {
        DType::I8 => {
            if !(-128..=127).contains(&zp) {
                bail!("QDQ zero-point {zp} out of range for I8 initializer `{name}`");
            }
            vec![(zp as i8) as u8; num_elems]
        }
        DType::U8 => {
            if !(0..=255).contains(&zp) {
                bail!("QDQ zero-point {zp} out of range for U8 initializer `{name}`");
            }
            vec![zp as u8; num_elems]
        }
        DType::I4 => {
            if !(-8..=7).contains(&zp) {
                bail!("QDQ zero-point {zp} out of range for I4 initializer `{name}`");
            }
            let unpacked = vec![(zp as i8) as u8; num_elems];
            pack_4bit_nibbles(&unpacked, true)?
        }
        DType::U4 => {
            if !(0..=15).contains(&zp) {
                bail!("QDQ zero-point {zp} out of range for U4 initializer `{name}`");
            }
            let unpacked = vec![zp as u8; num_elems];
            pack_4bit_nibbles(&unpacked, false)?
        }
        DType::I16 => {
            if !(-32768..=32767).contains(&zp) {
                bail!("QDQ zero-point {zp} out of range for I16 initializer `{name}`");
            }
            let b = (zp as i16).to_le_bytes();
            let mut out = Vec::with_capacity(num_elems.saturating_mul(2));
            for _ in 0..num_elems {
                out.extend_from_slice(&b);
            }
            out
        }
        DType::U16 => {
            if !(0..=65535).contains(&zp) {
                bail!("QDQ zero-point {zp} out of range for U16 initializer `{name}`");
            }
            let b = (zp as u16).to_le_bytes();
            let mut out = Vec::with_capacity(num_elems.saturating_mul(2));
            for _ in 0..num_elems {
                out.extend_from_slice(&b);
            }
            out
        }
        DType::I32 => {
            if zp != 0 {
                bail!("QDQ zero-point must be 0 for I32 initializer `{name}`, got {zp}");
            }
            let b = 0i32.to_le_bytes();
            let mut out = Vec::with_capacity(num_elems.saturating_mul(4));
            for _ in 0..num_elems {
                out.extend_from_slice(&b);
            }
            out
        }
        other => {
            bail!("Unsupported QDQ zero-point dtype `{other}` for ONNX initializer `{name}`")
        }
    };
    Ok(OnnxTensorProto {
        name,
        dims,
        data_type,
        raw_data: OnnxRawData::Owned(raw),
        ..Default::default()
    })
}

fn parse_qdq_block_params(
    op: &crate::Operation,
    shape: &[Dim],
    op_label: &str,
) -> Result<(Vec<i64>, Vec<OnnxAttributeProto<'static>>, bool)> {
    let block_size = match op.attributes.get("block_size") {
        Some(Attribute::Int(bs)) => *bs,
        Some(other) => {
            bail!("{op_label} has non-integer `block_size` attribute `{other:?}`")
        }
        None => 0,
    };
    if block_size < 0 {
        bail!("{op_label} has negative `block_size` ({block_size})");
    }
    if block_size == 0 {
        if op.attributes.contains_key("axis") {
            bail!(
                "{op_label} specifies `axis` without a positive `block_size` \
                 (per-axis scalar QDQ is unsupported; set `block_size > 0` for blocked QDQ)"
            );
        }
        return Ok((Vec::new(), Vec::new(), false));
    }

    let rank = shape.len();
    if rank == 0 {
        bail!("{op_label} blocked quantization (block_size={block_size}) requires rank >= 1");
    }
    let raw_axis = match op.attributes.get("axis") {
        Some(Attribute::Int(ax)) => *ax,
        Some(other) => bail!("{op_label} has non-integer `axis` attribute `{other:?}`"),
        None => 1.min((rank - 1) as i64),
    };
    let norm_axis = if raw_axis < 0 {
        rank as i64 + raw_axis
    } else {
        raw_axis
    };
    if norm_axis < 0 || norm_axis >= rank as i64 {
        bail!("{op_label} blocked quantization `axis` ({raw_axis}) out of bounds for rank {rank}");
    }
    let axis_usize = norm_axis as usize;
    let mut param_dims = Vec::with_capacity(rank);
    for (i, d) in shape.iter().enumerate() {
        let Dim::Static(sz) = *d else {
            bail!(
                "{op_label} blocked quantization (block_size={block_size}) requires static \
                 tensor dimensions"
            );
        };
        if i == axis_usize {
            if sz <= 0 {
                bail!(
                    "{op_label} blocked quantization requires positive static dimension on axis \
                     {axis_usize}, got {sz}"
                );
            }
            let n_blocks = (sz as u64).div_ceil(block_size as u64) as i64;
            param_dims.push(n_blocks);
        } else {
            param_dims.push(sz);
        }
    }
    let attrs = vec![
        onnx_attr_i64("axis", norm_axis),
        onnx_attr_i64("block_size", block_size),
    ];
    Ok((param_dims, attrs, true))
}

fn validate_f32_backing_dtype(dtype: &DType, name: &str) -> Result<()> {
    match dtype {
        DType::F32 | DType::F64 | DType::F16 | DType::BF16 => Ok(()),
        other => {
            bail!("Cannot encode F32 backing as dtype `{other}` for ONNX initializer `{name}`")
        }
    }
}

fn encode_f32_slice_as_dtype(vals: &[f32], dtype: &DType, name: &str) -> Result<Vec<u8>> {
    let mut raw = Vec::with_capacity(vals.len().saturating_mul(dtype.storage_byte_width()));
    write_f32_slice_as_dtype(vals, dtype, name, &mut raw)?;
    Ok(raw)
}

fn write_f32_slice_as_dtype<W: std::io::Write>(
    vals: &[f32],
    dtype: &DType,
    name: &str,
    writer: &mut W,
) -> Result<()> {
    const CHUNK_ELEMS: usize = 16 * 1024;
    let mut buf = Vec::with_capacity(CHUNK_ELEMS * dtype.storage_byte_width());
    match dtype {
        DType::F32 => {
            for chunk in vals.chunks(CHUNK_ELEMS) {
                buf.clear();
                for &v in chunk {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                writer.write_all(&buf)?;
            }
            Ok(())
        }
        DType::F64 => {
            for chunk in vals.chunks(CHUNK_ELEMS) {
                buf.clear();
                for &v in chunk {
                    buf.extend_from_slice(&f64::from(v).to_le_bytes());
                }
                writer.write_all(&buf)?;
            }
            Ok(())
        }
        DType::F16 => {
            for chunk in vals.chunks(CHUNK_ELEMS) {
                buf.clear();
                for &v in chunk {
                    buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
                writer.write_all(&buf)?;
            }
            Ok(())
        }
        DType::BF16 => {
            for chunk in vals.chunks(CHUNK_ELEMS) {
                buf.clear();
                for &v in chunk {
                    buf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
                writer.write_all(&buf)?;
            }
            Ok(())
        }
        other => {
            bail!("Cannot encode F32 backing as dtype `{other}` for ONNX initializer `{name}`")
        }
    }
}

fn write_splat_f32_as_dtype<W: std::io::Write>(
    val: f32,
    num_elems: usize,
    dtype: &DType,
    name: &str,
    writer: &mut W,
) -> Result<()> {
    let elem = encode_f32_slice_as_dtype(&[val], dtype, name)?;
    if num_elems == 0 || elem.is_empty() {
        return Ok(());
    }
    const CHUNK_BYTES: usize = 64 * 1024;
    let elems_per_chunk = (CHUNK_BYTES / elem.len()).max(1);
    let mut chunk = Vec::with_capacity(elems_per_chunk * elem.len());
    for _ in 0..elems_per_chunk {
        chunk.extend_from_slice(&elem);
    }
    let mut remaining = num_elems;
    while remaining > 0 {
        let count = remaining.min(elems_per_chunk);
        writer.write_all(&chunk[..count * elem.len()])?;
        remaining -= count;
    }
    Ok(())
}

fn parse_dense_literal_tokens(
    raw_literal: &str,
    expected_len: usize,
    name: &str,
) -> Result<Vec<String>> {
    let trimmed = raw_literal.trim();
    if trimmed.is_empty() {
        if expected_len == 0 {
            return Ok(Vec::new());
        }
        bail!("Empty dense literal for ONNX initializer `{name}`");
    }
    if !trimmed.starts_with('[') {
        return Ok(vec![trimmed.to_string(); expected_len]);
    }
    let cleaned = trimmed.replace(['[', ']'], " ");
    let tokens: Vec<String> = cleaned
        .split([',', ' ', '\t', '\n', '\r'])
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    if tokens.len() == 1 && expected_len > 1 {
        return Ok(vec![tokens[0].clone(); expected_len]);
    }
    if tokens.len() != expected_len {
        bail!(
            "Dense literal for ONNX initializer `{name}` has {} elements, expected {expected_len}",
            tokens.len()
        );
    }
    Ok(tokens)
}

fn encode_dense_literal_bytes(
    raw_literal: &str,
    dtype: &DType,
    num_elems: usize,
    name: &str,
) -> Result<Vec<u8>> {
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 => {
            let vals = parse_dense_f32_literal(raw_literal, num_elems).ok_or_else(|| {
                anyhow!("Failed to parse dense float literal for ONNX initializer `{name}`")
            })?;
            encode_f32_slice_as_dtype(&vals, dtype, name)
        }
        DType::F64 => {
            let tokens = parse_dense_literal_tokens(raw_literal, num_elems, name)?;
            let mut raw = Vec::with_capacity(num_elems * 8);
            for tok in tokens {
                let v: f64 = tok.parse().with_context(|| {
                    format!("Invalid f64 literal `{tok}` in ONNX initializer `{name}`")
                })?;
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Ok(raw)
        }
        DType::I64 => {
            let tokens = parse_dense_literal_tokens(raw_literal, num_elems, name)?;
            let mut raw = Vec::with_capacity(num_elems * 8);
            for tok in tokens {
                let v: i64 = tok.parse().with_context(|| {
                    format!("Invalid i64 literal `{tok}` in ONNX initializer `{name}`")
                })?;
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Ok(raw)
        }
        DType::I32 => {
            let tokens = parse_dense_literal_tokens(raw_literal, num_elems, name)?;
            let mut raw = Vec::with_capacity(num_elems * 4);
            for tok in tokens {
                let v: i32 = tok.parse().with_context(|| {
                    format!("Invalid i32 literal `{tok}` in ONNX initializer `{name}`")
                })?;
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Ok(raw)
        }
        DType::I16 => {
            let tokens = parse_dense_literal_tokens(raw_literal, num_elems, name)?;
            let mut raw = Vec::with_capacity(num_elems * 2);
            for tok in tokens {
                let v: i16 = tok.parse().with_context(|| {
                    format!("Invalid i16 literal `{tok}` in ONNX initializer `{name}`")
                })?;
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Ok(raw)
        }
        DType::I8 | DType::I4 => {
            let tokens = parse_dense_literal_tokens(raw_literal, num_elems, name)?;
            let mut raw = Vec::with_capacity(num_elems);
            for tok in tokens {
                let v: i8 = tok.parse().with_context(|| {
                    format!("Invalid i8 literal `{tok}` in ONNX initializer `{name}`")
                })?;
                raw.push(v as u8);
            }
            Ok(raw)
        }
        DType::U64 => {
            let tokens = parse_dense_literal_tokens(raw_literal, num_elems, name)?;
            let mut raw = Vec::with_capacity(num_elems * 8);
            for tok in tokens {
                let v: u64 = tok.parse().with_context(|| {
                    format!("Invalid u64 literal `{tok}` in ONNX initializer `{name}`")
                })?;
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Ok(raw)
        }
        DType::U32 => {
            let tokens = parse_dense_literal_tokens(raw_literal, num_elems, name)?;
            let mut raw = Vec::with_capacity(num_elems * 4);
            for tok in tokens {
                let v: u32 = tok.parse().with_context(|| {
                    format!("Invalid u32 literal `{tok}` in ONNX initializer `{name}`")
                })?;
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Ok(raw)
        }
        DType::U16 => {
            let tokens = parse_dense_literal_tokens(raw_literal, num_elems, name)?;
            let mut raw = Vec::with_capacity(num_elems * 2);
            for tok in tokens {
                let v: u16 = tok.parse().with_context(|| {
                    format!("Invalid u16 literal `{tok}` in ONNX initializer `{name}`")
                })?;
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Ok(raw)
        }
        DType::U8 | DType::U4 => {
            let tokens = parse_dense_literal_tokens(raw_literal, num_elems, name)?;
            let mut raw = Vec::with_capacity(num_elems);
            for tok in tokens {
                let v: u8 = tok.parse().with_context(|| {
                    format!("Invalid u8 literal `{tok}` in ONNX initializer `{name}`")
                })?;
                raw.push(v);
            }
            Ok(raw)
        }
        DType::I1 => {
            let tokens = parse_dense_literal_tokens(raw_literal, num_elems, name)?;
            let mut raw = Vec::with_capacity(num_elems);
            for tok in tokens {
                let b = match tok.as_str() {
                    "true" | "1" => 1u8,
                    "false" | "0" => 0u8,
                    _ => bail!("Invalid bool literal `{tok}` in ONNX initializer `{name}`"),
                };
                raw.push(b);
            }
            Ok(raw)
        }
        other => bail!("Unsupported dense literal dtype `{other}` for ONNX initializer `{name}`"),
    }
}

enum InitializerPayload<'a> {
    BorrowedBytes(&'a [u8]),
    OwnedBytes(Vec<u8>),
    BorrowedF32(&'a [f32]),
    OwnedF32(Vec<f32>),
    SplatF32(f32),
    ExternalFile {
        key: &'a str,
        path: &'a Path,
        offset: u64,
        length: u64,
    },
}

fn resolve_initializer_payload<'a>(
    module: &'a Module,
    name: &str,
    ty: &TensorType,
    attr: &'a Attribute,
    num_elems: usize,
    expected_bytes: usize,
    ext_reader: &mut ExternalSliceReader,
) -> Result<InitializerPayload<'a>> {
    let storage_dtype = onnx_storage_dtype(&ty.dtype);
    let is_4bit = matches!(storage_dtype, DType::I4 | DType::U4);
    let expected_bytes_u64 = u64::try_from(expected_bytes)
        .map_err(|_| anyhow!("ONNX initializer `{name}` byte length overflows u64"))?;

    match attr {
        Attribute::TensorRef { key, .. } => {
            let entry = module.tensor_store.get(key).ok_or_else(|| {
                anyhow!(
                    "Missing tensor `{key}` in TensorStore while exporting binary ONNX \
                     initializer `{name}`"
                )
            })?;
            match &entry.backing {
                TensorBacking::InMemory(bytes) => {
                    if bytes.len() != expected_bytes {
                        bail!(
                            "Tensor `{key}` byte length ({}) does not match expected \
                             {expected_bytes} bytes for {ty}",
                            bytes.len()
                        );
                    }
                    if is_4bit {
                        let signed_4bit = matches!(storage_dtype, DType::I4);
                        Ok(InitializerPayload::OwnedBytes(pack_4bit_nibbles(
                            bytes,
                            signed_4bit,
                        )?))
                    } else {
                        Ok(InitializerPayload::BorrowedBytes(bytes.as_slice()))
                    }
                }
                TensorBacking::F32Data(vals) => {
                    if vals.len() != num_elems {
                        bail!(
                            "Tensor `{key}` F32 element count ({}) does not match expected \
                             {num_elems} for {ty}",
                            vals.len()
                        );
                    }
                    validate_f32_backing_dtype(&ty.dtype, name)?;
                    Ok(InitializerPayload::BorrowedF32(vals.as_slice()))
                }
                TensorBacking::SplatF32(v) => {
                    validate_f32_backing_dtype(&ty.dtype, name)?;
                    Ok(InitializerPayload::SplatF32(*v))
                }
                TensorBacking::ExternalFile {
                    path,
                    offset,
                    length,
                } => {
                    if *length != expected_bytes_u64 {
                        bail!(
                            "External tensor `{key}` byte length ({length}) does not match \
                             expected {expected_bytes} bytes for {ty}"
                        );
                    }
                    if is_4bit {
                        let slice =
                            ext_reader
                                .read_slice(path, *offset, *length)
                                .with_context(|| {
                                    format!(
                                        "Failed to read external tensor `{key}` for binary ONNX"
                                    )
                                })?;
                        let signed_4bit = matches!(storage_dtype, DType::I4);
                        Ok(InitializerPayload::OwnedBytes(pack_4bit_nibbles(
                            &slice,
                            signed_4bit,
                        )?))
                    } else {
                        Ok(InitializerPayload::ExternalFile {
                            key: key.as_str(),
                            path: path.as_path(),
                            offset: *offset,
                            length: *length,
                        })
                    }
                }
                TensorBacking::QuantizedI8 {
                    data,
                    scale,
                    zero_point,
                } => match storage_dtype {
                    DType::I8 | DType::U8 => {
                        if data.len() != num_elems {
                            bail!(
                                "Tensor `{key}` quantized element count ({}) does not match \
                                 {num_elems}",
                                data.len()
                            );
                        }
                        Ok(InitializerPayload::OwnedBytes(
                            data.iter().map(|&q| q as u8).collect(),
                        ))
                    }
                    DType::I4 | DType::U4 => {
                        if data.len() != num_elems {
                            bail!(
                                "Tensor `{key}` quantized element count ({}) does not match \
                                 {num_elems}",
                                data.len()
                            );
                        }
                        let raw: Vec<u8> = data.iter().map(|&q| q as u8).collect();
                        let signed_4bit = matches!(storage_dtype, DType::I4);
                        Ok(InitializerPayload::OwnedBytes(pack_4bit_nibbles(
                            &raw,
                            signed_4bit,
                        )?))
                    }
                    DType::F32 => {
                        if data.len() != num_elems {
                            bail!(
                                "Tensor `{key}` I8 element count ({}) does not match expected \
                                 {num_elems} for {ty}",
                                data.len()
                            );
                        }
                        let vals: Vec<f32> = data
                            .iter()
                            .map(|&q| (i64::from(q) - *zero_point) as f32 * *scale)
                            .collect();
                        Ok(InitializerPayload::OwnedF32(vals))
                    }
                    _ => bail!(
                        "Cannot export QuantizedI8 tensor `{key}` as dtype `{}`",
                        ty.dtype
                    ),
                },
                TensorBacking::QuantizedBlocks { .. } => {
                    let vals = entry.to_f32_vec().with_context(|| {
                        format!("Failed to decode quantized blocks for tensor `{key}`")
                    })?;
                    if vals.len() != num_elems {
                        bail!(
                            "Tensor `{key}` decoded element count ({}) does not match expected \
                             {num_elems} for {ty}",
                            vals.len()
                        );
                    }
                    validate_f32_backing_dtype(&ty.dtype, name)?;
                    Ok(InitializerPayload::OwnedF32(vals))
                }
                TensorBacking::Symbolic => {
                    bail!("Cannot export symbolic tensor `{key}` to binary ONNX")
                }
            }
        }
        Attribute::DenseElements { raw_literal, .. } => {
            let raw = encode_dense_literal_bytes(raw_literal, storage_dtype, num_elems, name)?;
            if is_4bit {
                let signed_4bit = matches!(storage_dtype, DType::I4);
                Ok(InitializerPayload::OwnedBytes(pack_4bit_nibbles(
                    &raw,
                    signed_4bit,
                )?))
            } else {
                Ok(InitializerPayload::OwnedBytes(raw))
            }
        }
        other => {
            bail!("Unsupported constant attribute `{other:?}` for binary ONNX initializer `{name}`")
        }
    }
}

fn encode_constant_initializer<'a>(
    module: &'a Module,
    name: String,
    ty: &TensorType,
    value_attr: Option<&'a Attribute>,
    sidecar: Option<&mut SidecarWriter>,
    ext_reader: &mut ExternalSliceReader,
) -> Result<OnnxTensorProto<'a>> {
    let data_type = ir_dtype_to_onnx(&ty.dtype)?;
    let mut dims = Vec::with_capacity(ty.shape.len());
    for d in &ty.shape {
        match d {
            Dim::Static(n) => dims.push(*n),
            _ => bail!("ONNX initializer `{name}` must have static dimensions, got {ty}"),
        }
    }
    let num_elems = validate_static_dims(&dims, &format!("initializer `{name}`"))?;
    let storage_dtype = onnx_storage_dtype(&ty.dtype);
    let is_4bit = matches!(storage_dtype, DType::I4 | DType::U4);
    let expected_bytes = num_elems
        .checked_mul(storage_dtype.storage_byte_width())
        .ok_or_else(|| anyhow!("ONNX initializer `{name}` byte length overflow"))?;
    let expected_onnx_bytes = if is_4bit {
        num_elems.div_ceil(2)
    } else {
        expected_bytes
    };
    let expected_onnx_bytes_u64 = u64::try_from(expected_onnx_bytes)
        .map_err(|_| anyhow!("ONNX initializer `{name}` packed byte length overflows u64"))?;

    let attr = value_attr.ok_or_else(|| {
        anyhow!("ONNX initializer `{name}` (`stablehlo.constant`) is missing `value` attribute")
    })?;
    let payload = resolve_initializer_payload(
        module,
        &name,
        ty,
        attr,
        num_elems,
        expected_bytes,
        ext_reader,
    )?;

    if let Some(sc) = sidecar
        && sc.should_spill(expected_onnx_bytes_u64)
    {
        let start_offset = sc.offset;
        let location = sc.location.clone();
        let writer = sc.ensure_writer()?;
        match payload {
            InitializerPayload::BorrowedBytes(bytes) => writer.write_all(bytes)?,
            InitializerPayload::OwnedBytes(bytes) => writer.write_all(&bytes)?,
            InitializerPayload::BorrowedF32(vals) => {
                write_f32_slice_as_dtype(vals, &ty.dtype, &name, writer)?;
            }
            InitializerPayload::OwnedF32(vals) => {
                write_f32_slice_as_dtype(&vals, &ty.dtype, &name, writer)?;
            }
            InitializerPayload::SplatF32(v) => {
                write_splat_f32_as_dtype(v, num_elems, &ty.dtype, &name, writer)?;
            }
            InitializerPayload::ExternalFile {
                key,
                path,
                offset,
                length,
            } => {
                ext_reader
                    .stream_slice(path, offset, length, writer)
                    .with_context(|| {
                        format!("Failed to stream external tensor `{key}` for binary ONNX")
                    })?;
            }
        }
        sc.offset = start_offset
            .checked_add(expected_onnx_bytes_u64)
            .ok_or_else(|| anyhow!("ONNX external-data sidecar offset overflow"))?;

        return Ok(OnnxTensorProto {
            name,
            dims,
            data_type,
            data_location: 1,
            external_data: vec![
                ("location".to_string(), location),
                ("offset".to_string(), start_offset.to_string()),
                ("length".to_string(), expected_onnx_bytes_u64.to_string()),
            ],
            ..Default::default()
        });
    }

    let raw_data = match payload {
        InitializerPayload::BorrowedBytes(bytes) => OnnxRawData::BorrowedBytes(bytes),
        InitializerPayload::OwnedBytes(bytes) => OnnxRawData::Owned(bytes),
        InitializerPayload::BorrowedF32(vals) => OnnxRawData::BorrowedF32 {
            vals,
            dtype: ty.dtype.clone(),
        },
        InitializerPayload::OwnedF32(vals) => {
            OnnxRawData::Owned(encode_f32_slice_as_dtype(&vals, &ty.dtype, &name)?)
        }
        InitializerPayload::SplatF32(val) => OnnxRawData::SplatF32 {
            val,
            num_elems,
            dtype: ty.dtype.clone(),
        },
        InitializerPayload::ExternalFile {
            key,
            path,
            offset,
            length,
        } => {
            let slice = ext_reader
                .read_slice(path, offset, length)
                .with_context(|| {
                    format!("Failed to read external tensor `{key}` for binary ONNX")
                })?;
            OnnxRawData::Owned(slice)
        }
    };

    Ok(OnnxTensorProto {
        name,
        dims,
        data_type,
        raw_data,
        ..Default::default()
    })
}

fn lower_conv_attrs_for_onnx(
    op: &crate::Operation,
    out_name: &str,
) -> Result<Vec<OnnxAttributeProto<'static>>> {
    if let Some(lhs_dil) = op
        .attributes
        .get("lhs_dilation")
        .and_then(|a| a.as_int_slice())
        && lhs_dil.iter().any(|&d| d != 1)
    {
        bail!(
            "stablehlo.convolution `{out_name}` with lhs_dilation {lhs_dil:?} is not \
             supported for binary ONNX Conv export"
        );
    }
    if let Some(Attribute::Int(bg)) = op.attributes.get("batch_group_count")
        && *bg != 1
    {
        bail!(
            "stablehlo.convolution `{out_name}` with batch_group_count={bg} is not \
             supported for binary ONNX Conv export"
        );
    }
    let has_reversal = match op.attributes.get("window_reversal") {
        Some(Attribute::Bool(b)) => *b,
        Some(Attribute::Array(items)) => items.iter().any(|a| match a {
            Attribute::Bool(b) => *b,
            Attribute::Int(v) => *v != 0,
            _ => true,
        }),
        Some(Attribute::DenseIntArray(vals)) => vals.iter().any(|&v| v != 0),
        Some(_) => true,
        None => false,
    };
    if has_reversal {
        bail!(
            "stablehlo.convolution `{out_name}` with window_reversal is not supported \
             for binary ONNX Conv export"
        );
    }

    let mut attrs = Vec::new();
    if let Some(strides) = op
        .attributes
        .get("window_strides")
        .and_then(|a| a.as_int_slice())
    {
        attrs.push(onnx_attr_ints("strides", strides.to_vec()));
    }
    if let Some(pads) = op.attributes.get("padding").and_then(|a| a.as_int_slice()) {
        if !pads.len().is_multiple_of(2) {
            bail!(
                "stablehlo.convolution `{out_name}` has odd padding length {}",
                pads.len()
            );
        }
        if pads.iter().any(|&p| p < 0) {
            bail!(
                "stablehlo.convolution `{out_name}` has negative padding {pads:?} \
                 which is not supported for binary ONNX Conv export"
            );
        }
        let spatial_rank = pads.len() / 2;
        let mut onnx_pads = Vec::with_capacity(pads.len());
        for s in 0..spatial_rank {
            onnx_pads.push(pads[2 * s]);
        }
        for s in 0..spatial_rank {
            onnx_pads.push(pads[2 * s + 1]);
        }
        attrs.push(onnx_attr_ints("pads", onnx_pads));
    }
    if let Some(Attribute::Int(group)) = op.attributes.get("feature_group_count") {
        if *group <= 0 {
            bail!(
                "stablehlo.convolution `{out_name}` has non-positive \
                 feature_group_count={group}"
            );
        }
        attrs.push(onnx_attr_i64("group", *group));
    }
    if let Some(dilations) = op
        .attributes
        .get("rhs_dilation")
        .and_then(|a| a.as_int_slice())
    {
        if dilations.iter().any(|&d| d <= 0) {
            bail!(
                "stablehlo.convolution `{out_name}` has non-positive \
                 rhs_dilation {dilations:?}"
            );
        }
        attrs.push(onnx_attr_ints("dilations", dilations.to_vec()));
    }
    Ok(attrs)
}

fn is_nhwc_conv4d(module: &Module, op: &crate::Operation, out_ty: &TensorType) -> bool {
    if op.operands.len() < 2 {
        return false;
    }
    let (Some(lhs_ty), Some(rhs_ty)) = (
        module.values[op.operands[0]].ty.as_tensor(),
        module.values[op.operands[1]].ty.as_tensor(),
    ) else {
        return false;
    };
    if lhs_ty.shape.len() != 4 || rhs_ty.shape.len() != 4 || out_ty.shape.len() != 4 {
        return false;
    }
    if lhs_ty.shape[0] != out_ty.shape[0] {
        return false;
    }
    let g = match op.attributes.get("feature_group_count") {
        Some(Attribute::Int(v)) if *v >= 1 => *v,
        _ => 1,
    };
    let sdim = |sh: &[Dim], i: usize| match sh.get(i) {
        Some(Dim::Static(v)) if *v >= 1 => Some(*v),
        _ => None,
    };
    let (Some(r0), Some(r1), Some(r2), Some(r3)) = (
        sdim(&rhs_ty.shape, 0),
        sdim(&rhs_ty.shape, 1),
        sdim(&rhs_ty.shape, 2),
        sdim(&rhs_ty.shape, 3),
    ) else {
        return false;
    };
    let nchw_ch = match (sdim(&lhs_ty.shape, 1), sdim(&out_ty.shape, 1)) {
        (Some(l1), Some(o1)) => o1 == r0 && r1.checked_mul(g) == Some(l1) && r0 % g == 0,
        _ => false,
    };
    let nhwc_ch = match (sdim(&lhs_ty.shape, 3), sdim(&out_ty.shape, 3)) {
        (Some(l3), Some(o3)) => o3 == r3 && r2.checked_mul(g) == Some(l3) && r3 % g == 0,
        _ => false,
    };
    if !nhwc_ch {
        return false;
    }
    if !nchw_ch {
        return true;
    }
    // Both channel checks pass; disambiguate using spatial output dimensions when static.
    let strides = op
        .attributes
        .get("window_strides")
        .and_then(|a| a.as_int_slice());
    let sh = strides.and_then(|a| a.first()).copied().unwrap_or(1).max(1);
    let sw = strides.and_then(|a| a.get(1)).copied().unwrap_or(sh).max(1);
    let dils = op
        .attributes
        .get("rhs_dilation")
        .and_then(|a| a.as_int_slice());
    let dh = dils.and_then(|a| a.first()).copied().unwrap_or(1).max(1);
    let dw = dils.and_then(|a| a.get(1)).copied().unwrap_or(dh).max(1);
    let pads = op.attributes.get("padding").and_then(|a| a.as_int_slice());
    let (ph_lo, ph_hi, pw_lo, pw_hi) = match pads {
        Some(p) if p.len() >= 4 => (p[0], p[1], p[2], p[3]),
        Some(p) if p.len() >= 2 => (p[0], p[0], p[1], p[1]),
        _ => (0, 0, 0, 0),
    };
    let conv_out = |in_d: i64, k_d: i64, p_lo: i64, p_hi: i64, dil: i64, st: i64| -> Option<i64> {
        let eff_k = (k_d - 1).checked_mul(dil)?.checked_add(1)?;
        let padded = in_d.checked_add(p_lo)?.checked_add(p_hi)?;
        if padded < eff_k {
            return None;
        }
        ((padded - eff_k) / st).checked_add(1)
    };
    let nchw_ok = match (
        sdim(&lhs_ty.shape, 2),
        sdim(&lhs_ty.shape, 3),
        sdim(&out_ty.shape, 2),
        sdim(&out_ty.shape, 3),
    ) {
        (Some(l2), Some(l3), Some(o2), Some(o3)) => {
            conv_out(l2, r2, ph_lo, ph_hi, dh, sh) == Some(o2)
                && conv_out(l3, r3, pw_lo, pw_hi, dw, sw) == Some(o3)
        }
        _ => false,
    };
    let nhwc_ok = match (
        sdim(&lhs_ty.shape, 1),
        sdim(&lhs_ty.shape, 2),
        sdim(&out_ty.shape, 1),
        sdim(&out_ty.shape, 2),
    ) {
        (Some(l1), Some(l2), Some(o1), Some(o2)) => {
            conv_out(l1, r0, ph_lo, ph_hi, dh, sh) == Some(o1)
                && conv_out(l2, r1, pw_lo, pw_hi, dw, sw) == Some(o2)
        }
        _ => false,
    };
    nhwc_ok && !nchw_ok
}

fn validate_reduce_window_init_for_onnx(
    module: &Module,
    op: &crate::Operation,
    out_name: &str,
    out_ty: &TensorType,
    is_max: bool,
) -> Result<()> {
    let Some(&init_val) = op.operands.get(1) else {
        bail!("stablehlo.reduce_window `{out_name}` missing init_value operand");
    };
    let crate::ValueDef::OpResult { op: def_op_id, .. } = module.values[init_val].def else {
        bail!(
            "stablehlo.reduce_window `{out_name}` init_value must be a constant identity \
             for ONNX pooling export"
        );
    };
    let def_op = &module.ops[def_op_id];
    if !def_op.is_op("stablehlo", "constant") {
        bail!(
            "stablehlo.reduce_window `{out_name}` init_value must be a stablehlo.constant \
             identity for ONNX pooling export"
        );
    }
    let raw_lit = match def_op.attributes.get("value") {
        Some(Attribute::DenseElements { raw_literal, .. }) => Some(raw_literal.trim()),
        _ => None,
    };
    let is_identity = match raw_lit {
        Some(lit) if is_max => {
            if out_ty.dtype.is_float() {
                lit == "-inf"
                    || lit
                        .parse::<f64>()
                        .is_ok_and(|v| v == f64::NEG_INFINITY || v <= -3.4e38)
            } else {
                match out_ty.dtype {
                    DType::I8 => lit.parse::<i128>().ok() == Some(i128::from(i8::MIN)),
                    DType::I16 => lit.parse::<i128>().ok() == Some(i128::from(i16::MIN)),
                    DType::I32 => lit.parse::<i128>().ok() == Some(i128::from(i32::MIN)),
                    DType::I64 => lit.parse::<i128>().ok() == Some(i128::from(i64::MIN)),
                    DType::I4 => lit.parse::<i128>().ok() == Some(-8),
                    DType::U8 | DType::U16 | DType::U32 | DType::U64 | DType::U4 => {
                        lit.parse::<i128>().ok() == Some(0)
                    }
                    DType::I1 => lit == "false" || lit == "0",
                    _ => false,
                }
            }
        }
        Some(lit) => lit.parse::<f64>().is_ok_and(|v| v == 0.0),
        None => false,
    };
    if !is_identity {
        let expected = if is_max { "dtype minimum/-inf" } else { "0.0" };
        bail!(
            "stablehlo.reduce_window `{out_name}` has non-identity init_value for ONNX \
             pooling export (expected {expected})"
        );
    }
    Ok(())
}

struct OnnxEmitContext<'a> {
    module: &'a Module,
    used_names: HashSet<String>,
    aux_counter: usize,
    initializers: Vec<OnnxTensorProto<'a>>,
    nodes: Vec<OnnxNodeProto<'a>>,
    value_infos: Vec<OnnxValueInfoProto>,
}

impl<'a> OnnxEmitContext<'a> {
    fn new(module: &'a Module) -> Self {
        Self {
            module,
            used_names: HashSet::new(),
            aux_counter: 0,
            initializers: Vec::new(),
            nodes: Vec::new(),
            value_infos: Vec::new(),
        }
    }

    fn fresh_name(&mut self, base: &str) -> String {
        if !base.is_empty() && self.used_names.insert(base.to_string()) {
            return base.to_string();
        }
        let prefix = if base.is_empty() { "v" } else { base };
        loop {
            let cand = format!("{prefix}_{}", self.aux_counter);
            self.aux_counter += 1;
            if self.used_names.insert(cand.clone()) {
                return cand;
            }
        }
    }
}

fn emit_reduce_window_to_onnx(
    ctx: &mut OnnxEmitContext<'_>,
    op: &crate::Operation,
    op_idx: usize,
    in_name: String,
    out_name: String,
    out_ty: &TensorType,
) -> Result<()> {
    let win_dims = op
        .attributes
        .get("window_dimensions")
        .and_then(|a| a.as_int_slice())
        .ok_or_else(|| {
            anyhow!("stablehlo.reduce_window `{out_name}` missing window_dimensions attribute")
        })?;
    let rank = win_dims.len();
    if rank != 3 && rank != 4 {
        bail!(
            "stablehlo.reduce_window `{out_name}` with rank {rank} is not supported for \
             binary ONNX pooling export (only 3D/4D NCHW spatial pooling is supported)"
        );
    }
    let strides: Vec<i64> = op
        .attributes
        .get("window_strides")
        .and_then(|a| a.as_int_slice())
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![1; rank]);
    let base_dils: Vec<i64> = op
        .attributes
        .get("base_dilations")
        .and_then(|a| a.as_int_slice())
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![1; rank]);
    let win_dils: Vec<i64> = op
        .attributes
        .get("window_dilations")
        .and_then(|a| a.as_int_slice())
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![1; rank]);
    let pads: Vec<i64> = op
        .attributes
        .get("padding")
        .and_then(|a| a.as_int_slice())
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![0; rank * 2]);
    if strides.len() != rank
        || base_dils.len() != rank
        || win_dils.len() != rank
        || pads.len() != rank * 2
    {
        bail!(
            "stablehlo.reduce_window `{out_name}` has mismatched window attribute lengths \
             for rank {rank}"
        );
    }

    if win_dims[0] != 1
        || win_dims[1] != 1
        || strides[0] != 1
        || strides[1] != 1
        || pads[0..4].iter().any(|&p| p != 0)
        || base_dils.iter().any(|&b| b != 1)
    {
        bail!(
            "stablehlo.reduce_window `{out_name}` requires unit batch/channel window and \
             strides, zero batch/channel padding, and unit base_dilations for ONNX export"
        );
    }

    let spatial_rank = rank - 2;
    let kernel_shape = win_dims[2..].to_vec();
    let spatial_strides = strides[2..].to_vec();
    let spatial_dils = win_dils[2..].to_vec();
    let mut onnx_pads = Vec::with_capacity(spatial_rank * 2);
    for s in 0..spatial_rank {
        onnx_pads.push(pads[2 * (2 + s)]);
    }
    for s in 0..spatial_rank {
        onnx_pads.push(pads[2 * (2 + s) + 1]);
    }
    if let Some(&k) = kernel_shape.iter().find(|&&k| k <= 0) {
        bail!("stablehlo.reduce_window `{out_name}` has non-positive window dimension {k}");
    }
    if let Some(&s) = spatial_strides.iter().find(|&&s| s <= 0) {
        bail!("stablehlo.reduce_window `{out_name}` has non-positive window stride {s}");
    }
    if let Some(&d) = spatial_dils.iter().find(|&&d| d <= 0) {
        bail!("stablehlo.reduce_window `{out_name}` has non-positive window dilation {d}");
    }
    if let Some(&p) = onnx_pads.iter().find(|&&p| p < 0) {
        bail!(
            "stablehlo.reduce_window `{out_name}` has negative padding {p}, which is not \
             supported by ONNX pooling export"
        );
    }

    let reducer = op
        .attributes
        .get("reducer")
        .and_then(|a| a.as_str())
        .unwrap_or("");
    let is_max = reducer.contains("max");
    let is_add = reducer.contains("add");
    if !is_max && !is_add {
        bail!(
            "stablehlo.reduce_window `{out_name}` reducer `{reducer}` is not supported \
             for binary ONNX export (only maximum and add are supported)"
        );
    }
    validate_reduce_window_init_for_onnx(ctx.module, op, &out_name, out_ty, is_max)?;

    let has_dilations = spatial_dils.iter().any(|&d| d != 1);
    if !is_max && has_dilations {
        bail!(
            "stablehlo.reduce_window `{out_name}` add-reducer with non-unit window_dilations \
             is not supported on ONNX opset-18 AveragePool"
        );
    }

    let mut attrs = vec![
        onnx_attr_ints("kernel_shape", kernel_shape.clone()),
        onnx_attr_ints("strides", spatial_strides),
        onnx_attr_ints("pads", onnx_pads),
    ];
    if has_dilations {
        attrs.push(onnx_attr_ints("dilations", spatial_dils));
    }

    ctx.value_infos
        .push(tensor_type_to_value_info(out_name.clone(), out_ty)?);
    if is_max {
        ctx.nodes.push(OnnxNodeProto {
            input: vec![in_name],
            output: vec![out_name],
            name: format!("node_{op_idx}"),
            op_type: "MaxPool".to_string(),
            attribute: attrs,
            ..Default::default()
        });
    } else {
        if !out_ty.dtype.is_float() {
            bail!(
                "stablehlo.reduce_window `{out_name}` add-reducer ONNX AveragePool export \
                 requires floating-point dtype, got {}",
                out_ty.dtype
            );
        }
        attrs.push(onnx_attr_i64("count_include_pad", 1));
        let area: i64 = kernel_shape
            .iter()
            .try_fold(1i64, |acc, &k| acc.checked_mul(k))
            .ok_or_else(|| anyhow!("stablehlo.reduce_window `{out_name}` kernel area overflow"))?;
        if area <= 1 {
            ctx.nodes.push(OnnxNodeProto {
                input: vec![in_name],
                output: vec![out_name],
                name: format!("node_{op_idx}"),
                op_type: "AveragePool".to_string(),
                attribute: attrs,
                ..Default::default()
            });
        } else {
            let avg_name = ctx.fresh_name(&format!("{out_name}_avg"));
            ctx.value_infos
                .push(tensor_type_to_value_info(avg_name.clone(), out_ty)?);
            ctx.nodes.push(OnnxNodeProto {
                input: vec![in_name],
                output: vec![avg_name.clone()],
                name: format!("node_{op_idx}_avg"),
                op_type: "AveragePool".to_string(),
                attribute: attrs,
                ..Default::default()
            });
            let dtype = out_ty.dtype.clone();
            let scale_name = ctx.fresh_name(&format!("{out_name}_area"));
            let raw = if dtype == DType::F64 {
                (area as f64).to_le_bytes().to_vec()
            } else {
                encode_f32_slice_as_dtype(&[area as f32], &dtype, &scale_name)?
            };
            ctx.initializers.push(OnnxTensorProto {
                name: scale_name.clone(),
                dims: Vec::new(),
                data_type: ir_dtype_to_onnx(&dtype)?,
                raw_data: OnnxRawData::Owned(raw),
                ..Default::default()
            });
            ctx.nodes.push(OnnxNodeProto {
                input: vec![avg_name, scale_name],
                output: vec![out_name],
                name: format!("node_{op_idx}_scale"),
                op_type: "Mul".to_string(),
                ..Default::default()
            });
        }
    }
    Ok(())
}

fn validate_gather_axis_for_onnx(
    module: &Module,
    op: &crate::Operation,
    out_name: &str,
) -> Result<i64> {
    if op.operands.len() != 2 {
        bail!(
            "stablehlo.gather `{out_name}` expects 2 operands, got {}",
            op.operands.len()
        );
    }
    let data_ty = module.values[op.operands[0]]
        .ty
        .as_tensor()
        .ok_or_else(|| anyhow!("stablehlo.gather `{out_name}` data operand is not a tensor"))?;
    let idx_ty = module.values[op.operands[1]]
        .ty
        .as_tensor()
        .ok_or_else(|| anyhow!("stablehlo.gather `{out_name}` indices operand is not a tensor"))?;
    let data_rank = data_ty.shape.len();
    if data_rank == 0 {
        bail!("stablehlo.gather `{out_name}` cannot gather from 0-D scalar data tensor");
    }

    let axis = if let Some(sim) = op
        .attributes
        .get("start_index_map")
        .and_then(|a| a.as_int_slice())
    {
        if sim.len() != 1 {
            bail!(
                "stablehlo.gather `{out_name}` with start_index_map {sim:?} cannot be \
                 lowered to single-axis ONNX Gather"
            );
        }
        sim[0]
    } else {
        0
    };

    if axis < 0 || axis as usize >= data_rank {
        bail!(
            "stablehlo.gather `{out_name}` start_index_map axis {axis} is out of bounds \
             for data rank {data_rank}"
        );
    }
    let axis_usize = axis as usize;

    if let Some(batch) = op
        .attributes
        .get("operand_batching_dims")
        .and_then(|a| a.as_int_slice())
        && !batch.is_empty()
    {
        bail!(
            "stablehlo.gather `{out_name}` with operand_batching_dims {batch:?} cannot \
             be lowered to single-axis ONNX Gather"
        );
    }
    if let Some(batch) = op
        .attributes
        .get("start_indices_batching_dims")
        .and_then(|a| a.as_int_slice())
        && !batch.is_empty()
    {
        bail!(
            "stablehlo.gather `{out_name}` with start_indices_batching_dims {batch:?} \
             cannot be lowered to single-axis ONNX Gather"
        );
    }
    if let Some(collapsed) = op
        .attributes
        .get("collapsed_slice_dims")
        .and_then(|a| a.as_int_slice())
        && collapsed != [axis]
    {
        bail!(
            "stablehlo.gather `{out_name}` with collapsed_slice_dims {collapsed:?} \
             (expected [{axis}]) cannot be lowered to single-axis ONNX Gather"
        );
    }
    let idx_rank = idx_ty.shape.len();
    if let Some(Attribute::Int(ivd)) = op.attributes.get("index_vector_dim")
        && *ivd != idx_rank as i64
    {
        bail!(
            "stablehlo.gather `{out_name}` with index_vector_dim={ivd} (expected \
             {idx_rank}) cannot be lowered to single-axis ONNX Gather"
        );
    }
    if let Some(offset_dims) = op
        .attributes
        .get("offset_dims")
        .and_then(|a| a.as_int_slice())
    {
        let mut expected_offsets = Vec::with_capacity(data_rank.saturating_sub(1));
        for d in 0..axis_usize {
            expected_offsets.push(d as i64);
        }
        for d in (axis_usize + 1)..data_rank {
            expected_offsets.push((d - 1 + idx_rank) as i64);
        }
        if offset_dims != expected_offsets.as_slice() {
            bail!(
                "stablehlo.gather `{out_name}` with offset_dims {offset_dims:?} \
                 (expected {expected_offsets:?}) cannot be lowered to single-axis \
                 ONNX Gather"
            );
        }
    }
    if let Some(slice_sizes) = op
        .attributes
        .get("slice_sizes")
        .and_then(|a| a.as_int_slice())
    {
        if slice_sizes.len() != data_rank {
            bail!(
                "stablehlo.gather `{out_name}` slice_sizes length {} does not match \
                 data rank {data_rank}",
                slice_sizes.len()
            );
        }
        if slice_sizes[axis_usize] != 1 {
            bail!(
                "stablehlo.gather `{out_name}` slice_sizes[{axis_usize}]={} must be 1 \
                 for single-axis ONNX Gather",
                slice_sizes[axis_usize]
            );
        }
        for (d, &sz) in slice_sizes.iter().enumerate() {
            if d == axis_usize {
                continue;
            }
            if let Dim::Static(dim_sz) = data_ty.shape[d]
                && sz != dim_sz
            {
                bail!(
                    "stablehlo.gather `{out_name}` slice_sizes[{d}]={sz} does not match \
                     full data extent {dim_sz} for single-axis ONNX Gather"
                );
            }
        }
    }
    Ok(axis)
}

fn emit_broadcast_in_dim_to_onnx(
    ctx: &mut OnnxEmitContext<'_>,
    op: &crate::Operation,
    op_idx: usize,
    in_name: String,
    out_name: String,
    out_ty: &TensorType,
) -> Result<()> {
    let module = ctx.module;
    if op.operands.len() != 1 {
        bail!(
            "stablehlo.broadcast_in_dim `{out_name}` expects 1 operand, got {}",
            op.operands.len()
        );
    }
    let in_ty = module.values[op.operands[0]]
        .ty
        .as_tensor()
        .ok_or_else(|| {
            anyhow!("stablehlo.broadcast_in_dim `{out_name}` operand is not a tensor")
        })?;

    let mut out_dims = Vec::with_capacity(out_ty.shape.len());
    for d in &out_ty.shape {
        match d {
            Dim::Static(n) => out_dims.push(*n),
            _ => bail!(
                "stablehlo.broadcast_in_dim `{out_name}` with dynamic output shape is not \
                 supported for binary ONNX export"
            ),
        }
    }

    let in_rank = in_ty.shape.len();
    let out_rank = out_dims.len();
    let dims: Vec<i64> = match op
        .attributes
        .get("broadcast_dimensions")
        .and_then(|a| a.as_int_slice())
    {
        Some(slice) => slice.to_vec(),
        None if in_rank == 0 => Vec::new(),
        None => bail!("stablehlo.broadcast_in_dim `{out_name}` missing `broadcast_dimensions`"),
    };
    if dims.len() != in_rank {
        bail!(
            "stablehlo.broadcast_in_dim `{out_name}` broadcast_dimensions length {} \
             does not match input rank {in_rank}",
            dims.len()
        );
    }
    let mut seen_axes = HashSet::with_capacity(in_rank);
    for &d in &dims {
        if d < 0 || d as usize >= out_rank {
            bail!(
                "stablehlo.broadcast_in_dim `{out_name}` dimension {d} out of bounds \
                 for output rank {out_rank}"
            );
        }
        if !seen_axes.insert(d) {
            bail!("stablehlo.broadcast_in_dim `{out_name}` has duplicate broadcast dimension {d}");
        }
    }

    let needs_transpose = !dims.windows(2).all(|w| w[0] < w[1]);
    let mut cur_name = in_name;
    let mut cur_shape = in_ty.shape.clone();
    let mut sorted_dims = dims.clone();

    let mut order: Vec<usize> = (0..in_rank).collect();
    if needs_transpose {
        order.sort_by_key(|&i| dims[i]);
        cur_shape = order.iter().map(|&i| in_ty.shape[i].clone()).collect();
        sorted_dims = order.iter().map(|&i| dims[i]).collect();
    }

    let mut reshaped_shape = vec![Dim::Static(1); out_rank];
    for (i, &out_ax) in sorted_dims.iter().enumerate() {
        reshaped_shape[out_ax as usize] = cur_shape[i].clone();
    }
    let needs_expand = (0..out_rank).any(|ax| reshaped_shape[ax] != Dim::Static(out_dims[ax]));
    let is_right_aligned = sorted_dims
        .iter()
        .enumerate()
        .all(|(i, &d)| d as usize == out_rank - in_rank + i);
    let needs_reshape = in_rank < out_rank && (!is_right_aligned || !needs_expand);

    if needs_transpose {
        let perm: Vec<i64> = order.iter().map(|&i| i as i64).collect();
        let next_name = if needs_reshape || needs_expand {
            let tmp = ctx.fresh_name(&format!("{out_name}_transpose"));
            let tmp_ty = TensorType::new(cur_shape, out_ty.dtype.clone());
            ctx.value_infos
                .push(tensor_type_to_value_info(tmp.clone(), &tmp_ty)?);
            tmp
        } else {
            out_name.clone()
        };
        ctx.nodes.push(OnnxNodeProto {
            input: vec![cur_name],
            output: vec![next_name.clone()],
            name: format!("transpose_{op_idx}"),
            op_type: "Transpose".to_string(),
            domain: String::new(),
            attribute: vec![onnx_attr_ints("perm", perm)],
        });
        cur_name = next_name;
    }

    if needs_reshape {
        let mut reshape_dims = Vec::with_capacity(out_rank);
        for d in &reshaped_shape {
            match d {
                Dim::Static(n) => reshape_dims.push(*n),
                _ => bail!(
                    "stablehlo.broadcast_in_dim `{out_name}` with dynamic input shape is \
                     not supported for binary ONNX Reshape lowering"
                ),
            }
        }
        let shape_init = ctx.fresh_name(&format!("{out_name}_reshape_shape"));
        ctx.initializers
            .push(make_i64_initializer(shape_init.clone(), &reshape_dims));
        let next_name = if needs_expand {
            let tmp = ctx.fresh_name(&format!("{out_name}_reshape"));
            let tmp_ty = TensorType::new(reshaped_shape, out_ty.dtype.clone());
            ctx.value_infos
                .push(tensor_type_to_value_info(tmp.clone(), &tmp_ty)?);
            tmp
        } else {
            out_name.clone()
        };
        ctx.nodes.push(OnnxNodeProto {
            input: vec![cur_name, shape_init],
            output: vec![next_name.clone()],
            name: format!("reshape_{op_idx}"),
            op_type: "Reshape".to_string(),
            domain: String::new(),
            attribute: Vec::new(),
        });
        cur_name = next_name;
    }

    if needs_expand {
        let shape_init = ctx.fresh_name(&format!("{out_name}_expand_shape"));
        ctx.initializers
            .push(make_i64_initializer(shape_init.clone(), &out_dims));
        ctx.nodes.push(OnnxNodeProto {
            input: vec![cur_name, shape_init],
            output: vec![out_name.clone()],
            name: format!("expand_{op_idx}"),
            op_type: "Expand".to_string(),
            domain: String::new(),
            attribute: Vec::new(),
        });
    } else if !needs_transpose && !needs_reshape {
        ctx.nodes.push(OnnxNodeProto {
            input: vec![cur_name],
            output: vec![out_name.clone()],
            name: format!("identity_{op_idx}"),
            op_type: "Identity".to_string(),
            domain: String::new(),
            attribute: Vec::new(),
        });
    }

    ctx.value_infos
        .push(tensor_type_to_value_info(out_name, out_ty)?);
    Ok(())
}

fn emit_pad_to_onnx(
    ctx: &mut OnnxEmitContext<'_>,
    op: &crate::Operation,
    op_idx: usize,
    data_in: String,
    pad_value_in: Option<String>,
    out_name: String,
    out_ty: &TensorType,
) -> Result<()> {
    let module = ctx.module;
    let data_id = *op
        .operands
        .first()
        .ok_or_else(|| anyhow!("stablehlo.pad `{out_name}` missing data operand"))?;
    let in_ty = module.values[data_id]
        .ty
        .as_tensor()
        .ok_or_else(|| anyhow!("stablehlo.pad `{out_name}` operand is not a tensor"))?;
    let rank = in_ty.shape.len();

    let low = op
        .attributes
        .get("edge_padding_low")
        .and_then(|a| a.as_int_slice())
        .ok_or_else(|| anyhow!("stablehlo.pad `{out_name}` missing `edge_padding_low`"))?;
    let high = op
        .attributes
        .get("edge_padding_high")
        .and_then(|a| a.as_int_slice())
        .ok_or_else(|| anyhow!("stablehlo.pad `{out_name}` missing `edge_padding_high`"))?;
    let interior: Vec<i64> = op
        .attributes
        .get("interior_padding")
        .and_then(|a| a.as_int_slice())
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![0; rank]);

    if low.len() != rank || high.len() != rank || interior.len() != rank {
        bail!(
            "stablehlo.pad `{out_name}` padding attribute lengths (low={}, high={}, \
             interior={}) do not match input rank {rank}",
            low.len(),
            high.len(),
            interior.len(),
        );
    }

    let mut active_dilations: Vec<(usize, i64, i64)> = Vec::new();
    for (ax, &intr) in interior.iter().enumerate() {
        if intr < 0 {
            bail!("stablehlo.pad `{out_name}` has negative interior_padding {intr} on axis {ax}");
        }
        if intr > 0 {
            let Dim::Static(n) = in_ty.shape[ax] else {
                bail!(
                    "stablehlo.pad `{out_name}` with positive interior_padding on dynamic \
                     axis {ax} is not supported for binary ONNX export"
                );
            };
            if n > 1 {
                active_dilations.push((ax, n, intr));
            }
        }
    }

    let has_neg_edge = low.iter().any(|&v| v < 0) || high.iter().any(|&v| v < 0);
    let has_pos_edge = low.iter().any(|&v| v > 0) || high.iter().any(|&v| v > 0);

    // Fast path: no active interior dilation and no negative edge padding.
    if active_dilations.is_empty() && !has_neg_edge {
        let mut pads = Vec::with_capacity(rank * 2);
        pads.extend_from_slice(low);
        pads.extend_from_slice(high);
        let pads_name = ctx.fresh_name(&format!("{out_name}_pads"));
        ctx.initializers
            .push(make_i64_initializer(pads_name.clone(), &pads));
        let mut pad_inputs = vec![data_in, pads_name];
        if let Some(pv) = pad_value_in {
            pad_inputs.push(pv);
        }
        ctx.nodes.push(OnnxNodeProto {
            input: pad_inputs,
            output: vec![out_name.clone()],
            name: format!("node_{op_idx}"),
            op_type: "Pad".to_string(),
            domain: String::new(),
            attribute: Vec::new(),
        });
        ctx.value_infos
            .push(tensor_type_to_value_info(out_name, out_ty)?);
        return Ok(());
    }

    let mut cur_name = data_in;
    let mut cur_shape = in_ty.shape.clone();

    // Decompose each dilated axis (static extent > 1, interior > 0) into:
    // Reshape([..., n, 1, ...]) -> Pad(high=intr on new axis) ->
    // Reshape([..., n*(1+intr), ...]) -> Slice(0..n+(n-1)*intr on axis).
    for (step_idx, &(ax, n, intr)) in active_dilations.iter().enumerate() {
        let mut static_dims = Vec::with_capacity(rank);
        for (d_idx, d) in cur_shape.iter().enumerate() {
            let Dim::Static(sz) = d else {
                bail!(
                    "stablehlo.pad `{out_name}` with positive interior_padding requires \
                     static shape for ONNX Reshape lowering (axis {d_idx} is dynamic)"
                );
            };
            static_dims.push(*sz);
        }

        let step_stride = intr
            .checked_add(1)
            .ok_or_else(|| anyhow!("stablehlo.pad `{out_name}` interior_padding overflow"))?;
        let expanded = n.checked_mul(step_stride).ok_or_else(|| {
            anyhow!("stablehlo.pad `{out_name}` dilated extent overflow on axis {ax}")
        })?;
        let dilated = expanded.checked_sub(intr).ok_or_else(|| {
            anyhow!("stablehlo.pad `{out_name}` dilated extent underflow on axis {ax}")
        })?;

        // 1. Reshape to insert a trailing size-1 dimension immediately after `ax`.
        let mut unsq_dims = Vec::with_capacity(rank + 1);
        unsq_dims.extend_from_slice(&static_dims[..=ax]);
        unsq_dims.push(1);
        unsq_dims.extend_from_slice(&static_dims[ax + 1..]);
        let unsq_shape_init = ctx.fresh_name(&format!("{out_name}_d{ax}_unsq_shape"));
        ctx.initializers
            .push(make_i64_initializer(unsq_shape_init.clone(), &unsq_dims));
        let unsq_name = ctx.fresh_name(&format!("{out_name}_d{ax}_unsq"));
        let unsq_ty = TensorType::new(
            unsq_dims.iter().map(|&d| Dim::Static(d)).collect(),
            out_ty.dtype.clone(),
        );
        ctx.value_infos
            .push(tensor_type_to_value_info(unsq_name.clone(), &unsq_ty)?);
        ctx.nodes.push(OnnxNodeProto {
            input: vec![cur_name, unsq_shape_init],
            output: vec![unsq_name.clone()],
            name: format!("pad_{op_idx}_d{ax}_unsq"),
            op_type: "Reshape".to_string(),
            domain: String::new(),
            attribute: vec![onnx_attr_i64("allowzero", 1)],
        });

        // 2. Pad the new axis `ax + 1` on the high side by `intr`.
        let pad_rank = rank + 1;
        let mut dil_pads = vec![0i64; pad_rank * 2];
        dil_pads[pad_rank + ax + 1] = intr;
        let dil_pads_init = ctx.fresh_name(&format!("{out_name}_d{ax}_pads"));
        ctx.initializers
            .push(make_i64_initializer(dil_pads_init.clone(), &dil_pads));
        let mut dil_pad_dims = unsq_dims;
        dil_pad_dims[ax + 1] = step_stride;
        let dil_pad_name = ctx.fresh_name(&format!("{out_name}_d{ax}_pad"));
        let dil_pad_ty = TensorType::new(
            dil_pad_dims.iter().map(|&d| Dim::Static(d)).collect(),
            out_ty.dtype.clone(),
        );
        ctx.value_infos.push(tensor_type_to_value_info(
            dil_pad_name.clone(),
            &dil_pad_ty,
        )?);
        let mut dil_pad_inputs = vec![unsq_name, dil_pads_init];
        if let Some(ref pv) = pad_value_in {
            dil_pad_inputs.push(pv.clone());
        }
        ctx.nodes.push(OnnxNodeProto {
            input: dil_pad_inputs,
            output: vec![dil_pad_name.clone()],
            name: format!("pad_{op_idx}_d{ax}_pad"),
            op_type: "Pad".to_string(),
            domain: String::new(),
            attribute: Vec::new(),
        });

        // 3. Reshape to flatten axes `ax` and `ax + 1` back into axis `ax`.
        let mut flat_dims = static_dims;
        flat_dims[ax] = expanded;
        let flat_shape_init = ctx.fresh_name(&format!("{out_name}_d{ax}_flat_shape"));
        ctx.initializers
            .push(make_i64_initializer(flat_shape_init.clone(), &flat_dims));
        let flat_name = ctx.fresh_name(&format!("{out_name}_d{ax}_flat"));
        let flat_ty = TensorType::new(
            flat_dims.iter().map(|&d| Dim::Static(d)).collect(),
            out_ty.dtype.clone(),
        );
        ctx.value_infos
            .push(tensor_type_to_value_info(flat_name.clone(), &flat_ty)?);
        ctx.nodes.push(OnnxNodeProto {
            input: vec![dil_pad_name, flat_shape_init],
            output: vec![flat_name.clone()],
            name: format!("pad_{op_idx}_d{ax}_flat"),
            op_type: "Reshape".to_string(),
            domain: String::new(),
            attribute: vec![onnx_attr_i64("allowzero", 1)],
        });

        // 4. Slice off the trailing `intr` elements on axis `ax`.
        cur_shape[ax] = Dim::Static(dilated);
        let is_final = step_idx + 1 == active_dilations.len() && !has_pos_edge && !has_neg_edge;
        let slice_out = if is_final {
            out_name.clone()
        } else {
            let tmp = ctx.fresh_name(&format!("{out_name}_d{ax}_slice"));
            let tmp_ty = TensorType::new(cur_shape.clone(), out_ty.dtype.clone());
            ctx.value_infos
                .push(tensor_type_to_value_info(tmp.clone(), &tmp_ty)?);
            tmp
        };
        let s_name = ctx.fresh_name(&format!("{out_name}_d{ax}_starts"));
        let e_name = ctx.fresh_name(&format!("{out_name}_d{ax}_ends"));
        let a_name = ctx.fresh_name(&format!("{out_name}_d{ax}_axes"));
        let st_name = ctx.fresh_name(&format!("{out_name}_d{ax}_steps"));
        ctx.initializers
            .push(make_i64_initializer(s_name.clone(), &[0]));
        ctx.initializers
            .push(make_i64_initializer(e_name.clone(), &[dilated]));
        ctx.initializers
            .push(make_i64_initializer(a_name.clone(), &[ax as i64]));
        ctx.initializers
            .push(make_i64_initializer(st_name.clone(), &[1]));
        ctx.nodes.push(OnnxNodeProto {
            input: vec![flat_name, s_name, e_name, a_name, st_name],
            output: vec![slice_out.clone()],
            name: format!("pad_{op_idx}_d{ax}_slice"),
            op_type: "Slice".to_string(),
            domain: String::new(),
            attribute: Vec::new(),
        });
        cur_name = slice_out;
    }

    // Apply non-negative edge padding via ONNX Pad.
    if has_pos_edge {
        let mut edge_pads = Vec::with_capacity(rank * 2);
        for &v in low {
            edge_pads.push(v.max(0));
        }
        for &v in high {
            edge_pads.push(v.max(0));
        }
        for ax in 0..rank {
            if let Dim::Static(d) = cur_shape[ax] {
                let next_d = d
                    .checked_add(edge_pads[ax])
                    .and_then(|v| v.checked_add(edge_pads[rank + ax]))
                    .ok_or_else(|| {
                        anyhow!("stablehlo.pad `{out_name}` edge padding overflow on axis {ax}")
                    })?;
                cur_shape[ax] = Dim::Static(next_d);
            }
        }
        let pads_name = ctx.fresh_name(&format!("{out_name}_edge_pads"));
        ctx.initializers
            .push(make_i64_initializer(pads_name.clone(), &edge_pads));
        let pad_out = if has_neg_edge {
            let tmp = ctx.fresh_name(&format!("{out_name}_edge_pad"));
            let tmp_ty = TensorType::new(cur_shape.clone(), out_ty.dtype.clone());
            ctx.value_infos
                .push(tensor_type_to_value_info(tmp.clone(), &tmp_ty)?);
            tmp
        } else {
            out_name.clone()
        };
        let mut pad_inputs = vec![cur_name, pads_name];
        if let Some(ref pv) = pad_value_in {
            pad_inputs.push(pv.clone());
        }
        ctx.nodes.push(OnnxNodeProto {
            input: pad_inputs,
            output: vec![pad_out.clone()],
            name: format!("pad_{op_idx}_edge_pad"),
            op_type: "Pad".to_string(),
            domain: String::new(),
            attribute: Vec::new(),
        });
        cur_name = pad_out;
    }

    // Apply negative edge padding (cropping) via ONNX Slice.
    if has_neg_edge {
        let mut starts = Vec::new();
        let mut ends = Vec::new();
        let mut axes = Vec::new();
        let mut steps = Vec::new();
        for ax in 0..rank {
            if low[ax] < 0 || high[ax] < 0 {
                let Dim::Static(cur_d) = cur_shape[ax] else {
                    bail!(
                        "stablehlo.pad `{out_name}` with negative edge padding on dynamic \
                         axis {ax} is not supported for binary ONNX export"
                    );
                };
                let crop_lo = if low[ax] < 0 {
                    low[ax].checked_neg().ok_or_else(|| {
                        anyhow!(
                            "stablehlo.pad `{out_name}` negative edge_padding_low overflow \
                             on axis {ax}"
                        )
                    })?
                } else {
                    0
                };
                let crop_hi = if high[ax] < 0 {
                    high[ax].checked_neg().ok_or_else(|| {
                        anyhow!(
                            "stablehlo.pad `{out_name}` negative edge_padding_high overflow \
                             on axis {ax}"
                        )
                    })?
                } else {
                    0
                };
                let end = cur_d.checked_sub(crop_hi).ok_or_else(|| {
                    anyhow!("stablehlo.pad `{out_name}` negative edge crop underflow on axis {ax}")
                })?;
                if end < crop_lo {
                    bail!(
                        "stablehlo.pad `{out_name}` invalid negative edge crop [{crop_lo}, {end}) \
                         on axis {ax}"
                    );
                }
                starts.push(crop_lo);
                ends.push(end);
                axes.push(ax as i64);
                steps.push(1);
            }
        }
        let s_name = ctx.fresh_name(&format!("{out_name}_crop_starts"));
        let e_name = ctx.fresh_name(&format!("{out_name}_crop_ends"));
        let a_name = ctx.fresh_name(&format!("{out_name}_crop_axes"));
        let st_name = ctx.fresh_name(&format!("{out_name}_crop_steps"));
        ctx.initializers
            .push(make_i64_initializer(s_name.clone(), &starts));
        ctx.initializers
            .push(make_i64_initializer(e_name.clone(), &ends));
        ctx.initializers
            .push(make_i64_initializer(a_name.clone(), &axes));
        ctx.initializers
            .push(make_i64_initializer(st_name.clone(), &steps));
        ctx.nodes.push(OnnxNodeProto {
            input: vec![cur_name, s_name, e_name, a_name, st_name],
            output: vec![out_name.clone()],
            name: format!("pad_{op_idx}_edge_slice"),
            op_type: "Slice".to_string(),
            domain: String::new(),
            attribute: Vec::new(),
        });
    }

    ctx.value_infos
        .push(tensor_type_to_value_info(out_name, out_ty)?);
    Ok(())
}

fn emit_reverse_to_onnx(
    ctx: &mut OnnxEmitContext<'_>,
    op: &crate::Operation,
    op_idx: usize,
    in_name: String,
    out_name: String,
    out_ty: &TensorType,
) -> Result<()> {
    let module = ctx.module;
    let data_id = *op
        .operands
        .first()
        .ok_or_else(|| anyhow!("stablehlo.reverse `{out_name}` missing input operand"))?;
    let in_ty = module.values[data_id]
        .ty
        .as_tensor()
        .ok_or_else(|| anyhow!("stablehlo.reverse `{out_name}` operand is not a tensor"))?;
    let rank = in_ty.shape.len();
    let dims = op
        .attributes
        .get("dimensions")
        .and_then(|a| a.as_int_slice())
        .ok_or_else(|| anyhow!("stablehlo.reverse `{out_name}` missing `dimensions`"))?;

    let mut seen = HashSet::with_capacity(dims.len());
    let mut active_axes: Vec<(usize, usize)> = Vec::new();
    for &d in dims {
        if d < 0 || d as usize >= rank {
            bail!("stablehlo.reverse `{out_name}` dimension {d} out of bounds for rank {rank}");
        }
        let ax = d as usize;
        if !seen.insert(ax) {
            bail!("stablehlo.reverse `{out_name}` has duplicate dimension {ax}");
        }
        let Dim::Static(n) = in_ty.shape[ax] else {
            bail!(
                "stablehlo.reverse `{out_name}` on dynamic axis {ax} is not supported for \
                 binary ONNX export"
            );
        };
        if n > 1 {
            const MAX_ONNX_REVERSE_SPLIT_EXTENT: usize = 1024;
            let n_usize = usize::try_from(n).map_err(|_| {
                anyhow!("stablehlo.reverse `{out_name}` axis {ax} extent {n} overflows usize")
            })?;
            if n_usize > MAX_ONNX_REVERSE_SPLIT_EXTENT {
                bail!(
                    "stablehlo.reverse `{out_name}` axis {ax} extent {n_usize} exceeds \
                     ONNX Split+Concat export limit of {MAX_ONNX_REVERSE_SPLIT_EXTENT}"
                );
            }
            active_axes.push((ax, n_usize));
        }
    }

    if active_axes.is_empty() {
        ctx.nodes.push(OnnxNodeProto {
            input: vec![in_name],
            output: vec![out_name.clone()],
            name: format!("reverse_{op_idx}_id"),
            op_type: "Identity".to_string(),
            domain: String::new(),
            attribute: Vec::new(),
        });
        ctx.value_infos
            .push(tensor_type_to_value_info(out_name, out_ty)?);
        return Ok(());
    }

    let mut cur_name = in_name;
    for (step_idx, &(ax, n)) in active_axes.iter().enumerate() {
        let split_sizes = vec![1i64; n];
        let split_init = ctx.fresh_name(&format!("{out_name}_r{ax}_split_sizes"));
        ctx.initializers
            .push(make_i64_initializer(split_init.clone(), &split_sizes));

        let mut slice_shape = in_ty.shape.clone();
        slice_shape[ax] = Dim::Static(1);
        let slice_ty = TensorType::new(slice_shape, out_ty.dtype.clone());
        let mut split_outs = Vec::with_capacity(n);
        for k in 0..n {
            let s_name = ctx.fresh_name(&format!("{out_name}_r{ax}_s{k}"));
            ctx.value_infos
                .push(tensor_type_to_value_info(s_name.clone(), &slice_ty)?);
            split_outs.push(s_name);
        }
        ctx.nodes.push(OnnxNodeProto {
            input: vec![cur_name, split_init],
            output: split_outs.clone(),
            name: format!("reverse_{op_idx}_a{ax}_split"),
            op_type: "Split".to_string(),
            domain: String::new(),
            attribute: vec![onnx_attr_i64("axis", ax as i64)],
        });

        split_outs.reverse();
        let next_name = if step_idx + 1 == active_axes.len() {
            out_name.clone()
        } else {
            let tmp = ctx.fresh_name(&format!("{out_name}_r{ax}"));
            ctx.value_infos
                .push(tensor_type_to_value_info(tmp.clone(), out_ty)?);
            tmp
        };
        ctx.nodes.push(OnnxNodeProto {
            input: split_outs,
            output: vec![next_name.clone()],
            name: format!("reverse_{op_idx}_a{ax}_concat"),
            op_type: "Concat".to_string(),
            domain: String::new(),
            attribute: vec![onnx_attr_i64("axis", ax as i64)],
        });
        cur_name = next_name;
    }

    ctx.value_infos
        .push(tensor_type_to_value_info(out_name, out_ty)?);
    Ok(())
}

fn build_onnx_proto_model<'a>(
    module: &'a Module,
    mut sidecar: Option<&mut SidecarWriter>,
    target_opset: Option<i64>,
) -> Result<OnnxModelProto<'a>> {
    use crate::ValueId;

    let funcs = module.functions();
    let fn_op_id = funcs
        .first()
        .copied()
        .ok_or_else(|| anyhow!("Module contains no `func.func` operations to export to ONNX"))?;
    let fn_op = &module.ops[fn_op_id];
    let reg_id = *fn_op
        .regions
        .first()
        .ok_or_else(|| anyhow!("Function contains no body region to export to ONNX"))?;
    let blk_id = *module.regions[reg_id]
        .blocks
        .first()
        .ok_or_else(|| anyhow!("Function contains no entry block to export to ONNX"))?;
    let block = &module.blocks[blk_id];

    let graph_name = module
        .name
        .clone()
        .unwrap_or_else(|| "castforge_exported".to_string());

    let mut val_names: HashMap<ValueId, String> = HashMap::new();
    let mut val_counter = 0usize;
    let mut ctx = OnnxEmitContext::new(module);

    let mut name_of = |vid: ValueId, used: &mut HashSet<String>| -> String {
        if let Some(existing) = val_names.get(&vid) {
            return existing.clone();
        }
        let raw = module.values[vid]
            .ssa_name
            .as_deref()
            .map(|s| s.trim_start_matches('%').to_string())
            .unwrap_or_else(|| {
                val_counter += 1;
                format!("v{val_counter}")
            });
        let chosen = if used.insert(raw.clone()) {
            raw
        } else {
            let mut idx = 1usize;
            loop {
                let cand = format!("{raw}_{idx}");
                idx += 1;
                if used.insert(cand.clone()) {
                    break cand;
                }
            }
        };
        val_names.insert(vid, chosen.clone());
        chosen
    };

    let mut inputs = Vec::with_capacity(block.arguments.len());
    for &arg_id in &block.arguments {
        let v_name = name_of(arg_id, &mut ctx.used_names);
        let ty = module.values[arg_id]
            .ty
            .as_tensor()
            .ok_or_else(|| anyhow!("Graph input `{v_name}` is not a tensor type"))?;
        inputs.push(tensor_type_to_value_info(v_name, ty)?);
    }

    let mut outputs = Vec::new();
    let mut output_names: HashSet<String> = HashSet::new();
    let mut qdq_min_opset: i64 = 18;
    let mut ext_reader = ExternalSliceReader::new();

    for (op_idx, &op_id) in block.ops.iter().enumerate() {
        let op = &module.ops[op_id];
        if op.is_op("func", "return") {
            for &ret_val in &op.operands {
                let v_name = name_of(ret_val, &mut ctx.used_names);
                let ty = module.values[ret_val]
                    .ty
                    .as_tensor()
                    .ok_or_else(|| anyhow!("Graph output `{v_name}` is not a tensor type"))?;
                output_names.insert(v_name.clone());
                outputs.push(tensor_type_to_value_info(v_name, ty)?);
            }
            continue;
        }

        if op.results.len() != 1 {
            bail!(
                "Operation `{}` with {} results is not supported for binary ONNX export",
                op.name,
                op.results.len()
            );
        }
        let res_val = op.results[0];
        let out_name = name_of(res_val, &mut ctx.used_names);
        let out_ty = module.values[res_val].ty.as_tensor().ok_or_else(|| {
            anyhow!(
                "Operation `{}` result `{out_name}` is not a tensor",
                op.name
            )
        })?;

        if op.is_op("stablehlo", "constant") {
            let init = encode_constant_initializer(
                module,
                out_name,
                out_ty,
                op.attributes.get("value"),
                sidecar.as_deref_mut(),
                &mut ext_reader,
            )?;
            ctx.initializers.push(init);
            continue;
        }

        let mut op_inputs: Vec<String> = op
            .operands
            .iter()
            .map(|&v| name_of(v, &mut ctx.used_names))
            .collect();
        let mut attrs: Vec<OnnxAttributeProto> = Vec::new();
        let op_type: String;

        if op.name.dialect == "chlo" && op.name.name == "erf" {
            op_type = "Erf".to_string();
        } else if op.name.dialect == "stablehlo" {
            match op.name.name.as_str() {
                "dot_general" => {
                    let lhs_c = op
                        .attributes
                        .get("lhs_contracting_dimensions")
                        .and_then(|a| a.as_int_slice());
                    let rhs_c = op
                        .attributes
                        .get("rhs_contracting_dimensions")
                        .and_then(|a| a.as_int_slice());
                    let lhs_rank = op
                        .operands
                        .first()
                        .and_then(|&v| module.values[v].ty.as_tensor())
                        .map(|t| t.shape.len());
                    let rhs_rank = op
                        .operands
                        .get(1)
                        .and_then(|&v| module.values[v].ty.as_tensor())
                        .map(|t| t.shape.len());
                    if lhs_rank == Some(2)
                        && rhs_rank == Some(2)
                        && (lhs_c == Some(&[0][..]) || rhs_c == Some(&[1][..]))
                    {
                        op_type = "Gemm".to_string();
                        if lhs_c == Some(&[0][..]) {
                            attrs.push(onnx_attr_i64("transA", 1));
                        }
                        if rhs_c == Some(&[1][..]) {
                            attrs.push(onnx_attr_i64("transB", 1));
                        }
                    } else {
                        op_type = "MatMul".to_string();
                    }
                }
                "add" => op_type = "Add".to_string(),
                "subtract" => op_type = "Sub".to_string(),
                "multiply" => op_type = "Mul".to_string(),
                "divide" => op_type = "Div".to_string(),
                "maximum" => op_type = "Max".to_string(),
                "minimum" => op_type = "Min".to_string(),
                "power" => op_type = "Pow".to_string(),
                "exponential" => op_type = "Exp".to_string(),
                "log" => op_type = "Log".to_string(),
                "tanh" => op_type = "Tanh".to_string(),
                "sqrt" => op_type = "Sqrt".to_string(),
                "rsqrt" => {
                    if op_inputs.len() != 1 {
                        bail!("stablehlo.rsqrt expects 1 operand, got {}", op_inputs.len());
                    }
                    let sqrt_name = ctx.fresh_name(&format!("{out_name}_sqrt"));
                    ctx.value_infos
                        .push(tensor_type_to_value_info(sqrt_name.clone(), out_ty)?);
                    ctx.nodes.push(OnnxNodeProto {
                        input: op_inputs,
                        output: vec![sqrt_name.clone()],
                        name: format!("sqrt_{op_idx}"),
                        op_type: "Sqrt".to_string(),
                        domain: String::new(),
                        attribute: Vec::new(),
                    });
                    op_inputs = vec![sqrt_name];
                    op_type = "Reciprocal".to_string();
                }
                "sine" => op_type = "Sin".to_string(),
                "cosine" => op_type = "Cos".to_string(),
                "abs" => op_type = "Abs".to_string(),
                "negate" => op_type = "Neg".to_string(),
                "logistic" => op_type = "Sigmoid".to_string(),
                "round_nearest_even" => op_type = "Round".to_string(),
                "convert" => {
                    let to_code = i64::from(ir_dtype_to_onnx(&out_ty.dtype)?);
                    attrs.push(onnx_attr_i64("to", to_code));
                    op_type = "Cast".to_string();
                }
                "clamp" => {
                    if op_inputs.len() != 3 {
                        bail!(
                            "stablehlo.clamp expects 3 operands, got {}",
                            op_inputs.len()
                        );
                    }
                    // StableHLO clamp(min, operand, max) -> ONNX Clip(input, min, max)
                    op_inputs = vec![
                        op_inputs[1].clone(),
                        op_inputs[0].clone(),
                        op_inputs[2].clone(),
                    ];
                    op_type = "Clip".to_string();
                }
                "select" => op_type = "Where".to_string(),
                "transpose" => {
                    if let Some(perm) = op
                        .attributes
                        .get("permutation")
                        .or_else(|| op.attributes.get("dims"))
                        .and_then(|a| a.as_int_slice())
                    {
                        attrs.push(onnx_attr_ints("perm", perm.to_vec()));
                    }
                    op_type = "Transpose".to_string();
                }
                "reshape" => {
                    let mut target_dims = Vec::with_capacity(out_ty.shape.len());
                    for d in &out_ty.shape {
                        match d {
                            Dim::Static(n) => target_dims.push(*n),
                            _ => bail!(
                                "stablehlo.reshape `{out_name}` with dynamic shape is not \
                                 supported for binary ONNX export"
                            ),
                        }
                    }
                    let shape_name = ctx.fresh_name(&format!("{out_name}_shape"));
                    ctx.initializers
                        .push(make_i64_initializer(shape_name.clone(), &target_dims));
                    op_inputs.push(shape_name);
                    op_type = "Reshape".to_string();
                }
                "concatenate" => {
                    let axis = match op.attributes.get("dimension") {
                        Some(Attribute::Int(n)) => *n,
                        _ => 0,
                    };
                    attrs.push(onnx_attr_i64("axis", axis));
                    op_type = "Concat".to_string();
                }
                "slice" => {
                    let starts = op
                        .attributes
                        .get("start_indices")
                        .and_then(|a| a.as_int_slice())
                        .ok_or_else(|| anyhow!("stablehlo.slice missing `start_indices`"))?;
                    let ends = op
                        .attributes
                        .get("limit_indices")
                        .and_then(|a| a.as_int_slice())
                        .ok_or_else(|| anyhow!("stablehlo.slice missing `limit_indices`"))?;
                    let strides: Vec<i64> = op
                        .attributes
                        .get("strides")
                        .and_then(|a| a.as_int_slice())
                        .map(<[i64]>::to_vec)
                        .unwrap_or_else(|| vec![1; starts.len()]);
                    let axes: Vec<i64> = (0..starts.len() as i64).collect();
                    let s_name = ctx.fresh_name(&format!("{out_name}_starts"));
                    let e_name = ctx.fresh_name(&format!("{out_name}_ends"));
                    let a_name = ctx.fresh_name(&format!("{out_name}_axes"));
                    let st_name = ctx.fresh_name(&format!("{out_name}_steps"));
                    ctx.initializers
                        .push(make_i64_initializer(s_name.clone(), starts));
                    ctx.initializers
                        .push(make_i64_initializer(e_name.clone(), ends));
                    ctx.initializers
                        .push(make_i64_initializer(a_name.clone(), &axes));
                    ctx.initializers
                        .push(make_i64_initializer(st_name.clone(), &strides));
                    op_inputs.push(s_name);
                    op_inputs.push(e_name);
                    op_inputs.push(a_name);
                    op_inputs.push(st_name);
                    op_type = "Slice".to_string();
                }
                "pad" => {
                    let mut in_iter = op_inputs.into_iter();
                    let data_in = in_iter.next().ok_or_else(|| {
                        anyhow!("stablehlo.pad `{out_name}` missing data operand")
                    })?;
                    let pad_value_in = in_iter.next();
                    emit_pad_to_onnx(
                        &mut ctx,
                        op,
                        op_idx,
                        data_in,
                        pad_value_in,
                        out_name,
                        out_ty,
                    )?;
                    continue;
                }
                "reverse" => {
                    let in_name = op_inputs.into_iter().next().ok_or_else(|| {
                        anyhow!("stablehlo.reverse `{out_name}` missing input operand")
                    })?;
                    emit_reverse_to_onnx(&mut ctx, op, op_idx, in_name, out_name, out_ty)?;
                    continue;
                }
                "gather" => {
                    let axis = validate_gather_axis_for_onnx(module, op, &out_name)?;
                    attrs.push(onnx_attr_i64("axis", axis));
                    op_type = "Gather".to_string();
                }
                "scatter" => op_type = "ScatterElements".to_string(),
                "reduce" => {
                    op_type = match op.attributes.get("reducer").and_then(|a| a.as_str()) {
                        Some(r) if r.contains("max") => "ReduceMax".to_string(),
                        Some(r) if r.contains("min") => "ReduceMin".to_string(),
                        Some(r) if r.contains("mul") => "ReduceProd".to_string(),
                        _ => "ReduceSum".to_string(),
                    };
                    if let Some(data_in) = op_inputs.first().cloned() {
                        op_inputs = vec![data_in];
                    }
                    if let Some(dims) = op
                        .attributes
                        .get("dimensions")
                        .and_then(|a| a.as_int_slice())
                    {
                        let axes_name = ctx.fresh_name(&format!("{out_name}_axes"));
                        ctx.initializers
                            .push(make_i64_initializer(axes_name.clone(), dims));
                        op_inputs.push(axes_name);
                    }
                    attrs.push(onnx_attr_i64("keepdims", 0));
                }
                "reduce_window" => {
                    let in_name = op_inputs.into_iter().next().ok_or_else(|| {
                        anyhow!("stablehlo.reduce_window `{out_name}` missing input operand")
                    })?;
                    emit_reduce_window_to_onnx(&mut ctx, op, op_idx, in_name, out_name, out_ty)?;
                    continue;
                }
                "convolution" => {
                    attrs = lower_conv_attrs_for_onnx(op, &out_name)?;
                    if is_nhwc_conv4d(module, op, out_ty) && op_inputs.len() >= 2 {
                        let lhs_ty = module.values[op.operands[0]]
                            .ty
                            .as_tensor()
                            .ok_or_else(|| anyhow!("convolution missing lhs tensor type"))?;
                        let rhs_ty = module.values[op.operands[1]]
                            .ty
                            .as_tensor()
                            .ok_or_else(|| anyhow!("convolution missing rhs tensor type"))?;
                        let out_t = out_ty;
                        let x_nchw_ty = TensorType::new(
                            vec![
                                lhs_ty.shape[0].clone(),
                                lhs_ty.shape[3].clone(),
                                lhs_ty.shape[1].clone(),
                                lhs_ty.shape[2].clone(),
                            ],
                            lhs_ty.dtype.clone(),
                        );
                        let w_oihw_ty = TensorType::new(
                            vec![
                                rhs_ty.shape[3].clone(),
                                rhs_ty.shape[2].clone(),
                                rhs_ty.shape[0].clone(),
                                rhs_ty.shape[1].clone(),
                            ],
                            rhs_ty.dtype.clone(),
                        );
                        let y_nchw_ty = TensorType::new(
                            vec![
                                out_t.shape[0].clone(),
                                out_t.shape[3].clone(),
                                out_t.shape[1].clone(),
                                out_t.shape[2].clone(),
                            ],
                            out_t.dtype.clone(),
                        );
                        let x_nchw = ctx.fresh_name(&format!("{out_name}_x_nchw"));
                        let w_oihw = ctx.fresh_name(&format!("{out_name}_w_oihw"));
                        let y_nchw = ctx.fresh_name(&format!("{out_name}_y_nchw"));
                        ctx.value_infos
                            .push(tensor_type_to_value_info(x_nchw.clone(), &x_nchw_ty)?);
                        ctx.value_infos
                            .push(tensor_type_to_value_info(w_oihw.clone(), &w_oihw_ty)?);
                        ctx.value_infos
                            .push(tensor_type_to_value_info(y_nchw.clone(), &y_nchw_ty)?);
                        ctx.nodes.push(OnnxNodeProto {
                            input: vec![op_inputs[0].clone()],
                            output: vec![x_nchw.clone()],
                            name: format!("node_{op_idx}_x_nchw"),
                            op_type: "Transpose".to_string(),
                            attribute: vec![onnx_attr_ints("perm", vec![0, 3, 1, 2])],
                            ..Default::default()
                        });
                        ctx.nodes.push(OnnxNodeProto {
                            input: vec![op_inputs[1].clone()],
                            output: vec![w_oihw.clone()],
                            name: format!("node_{op_idx}_w_oihw"),
                            op_type: "Transpose".to_string(),
                            attribute: vec![onnx_attr_ints("perm", vec![3, 2, 0, 1])],
                            ..Default::default()
                        });
                        ctx.nodes.push(OnnxNodeProto {
                            input: vec![x_nchw, w_oihw],
                            output: vec![y_nchw.clone()],
                            name: format!("node_{op_idx}"),
                            op_type: "Conv".to_string(),
                            attribute: attrs,
                            ..Default::default()
                        });
                        ctx.value_infos
                            .push(tensor_type_to_value_info(out_name.clone(), out_ty)?);
                        ctx.nodes.push(OnnxNodeProto {
                            input: vec![y_nchw],
                            output: vec![out_name],
                            name: format!("node_{op_idx}_y_nhwc"),
                            op_type: "Transpose".to_string(),
                            attribute: vec![onnx_attr_ints("perm", vec![0, 2, 3, 1])],
                            ..Default::default()
                        });
                        continue;
                    }
                    op_type = "Conv".to_string();
                }
                "broadcast_in_dim" => {
                    let in_name = op_inputs.into_iter().next().ok_or_else(|| {
                        anyhow!("stablehlo.broadcast_in_dim `{out_name}` missing operand")
                    })?;
                    emit_broadcast_in_dim_to_onnx(&mut ctx, op, op_idx, in_name, out_name, out_ty)?;
                    continue;
                }
                "composite" => {
                    let comp_name = op
                        .attributes
                        .get("name")
                        .and_then(|a| a.as_str())
                        .ok_or_else(|| {
                            anyhow!(
                                "Unsupported operation `stablehlo.composite` without `name` \
                                 attribute for binary ONNX protobuf export"
                            )
                        })?;
                    if comp_name != "castforge.static_quantize" {
                        bail!(
                            "Unsupported operation `stablehlo.composite` (name=`{comp_name}`) \
                             for binary ONNX protobuf export"
                        );
                    }
                    if op.operands.len() != 1 {
                        bail!(
                            "`castforge.static_quantize` `{out_name}` expected 1 operand, got {}",
                            op.operands.len()
                        );
                    }
                    let in_val = op.operands[0];
                    let in_ty = module.values[in_val].ty.as_tensor().ok_or_else(|| {
                        anyhow!("`castforge.static_quantize` `{out_name}` operand is not a tensor")
                    })?;
                    if !in_ty.dtype.is_float() || !out_ty.dtype.is_float() {
                        bail!(
                            "`castforge.static_quantize` `{out_name}` requires floating-point \
                             input/output, got {} -> {}",
                            in_ty.dtype,
                            out_ty.dtype
                        );
                    }
                    if in_ty.dtype != out_ty.dtype {
                        bail!(
                            "`castforge.static_quantize` `{out_name}` requires matching input \
                             and output dtypes, got {} -> {}",
                            in_ty.dtype,
                            out_ty.dtype
                        );
                    }
                    if in_ty.shape != out_ty.shape {
                        bail!(
                            "`castforge.static_quantize` `{out_name}` requires matching input \
                             and output shapes, got {in_ty} -> {out_ty}"
                        );
                    }
                    let scale = match op.attributes.get("scale") {
                        Some(Attribute::Float(f)) if f.is_finite() && *f > 0.0 => *f,
                        Some(other) => bail!(
                            "`castforge.static_quantize` `{out_name}` has invalid `scale` \
                             attribute `{other:?}` (expected positive finite float)"
                        ),
                        None => bail!(
                            "`castforge.static_quantize` `{out_name}` is missing `scale` attribute"
                        ),
                    };
                    let bits = match op.attributes.get("bits") {
                        Some(Attribute::Int(b)) => *b,
                        Some(other) => bail!(
                            "`castforge.static_quantize` `{out_name}` has non-integer `bits` \
                             attribute `{other:?}`"
                        ),
                        None => bail!(
                            "`castforge.static_quantize` `{out_name}` is missing `bits` attribute"
                        ),
                    };
                    let q_dtype = match bits {
                        8 => DType::I8,
                        4 => DType::I4,
                        other => bail!(
                            "Unsupported bit width `{other}` in `castforge.static_quantize` \
                             `{out_name}` for binary ONNX export (supported: 4, 8)"
                        ),
                    };
                    let op_label = format!("`castforge.static_quantize` `{out_name}`");
                    let (param_dims, qdq_attrs, is_blocked) =
                        parse_qdq_block_params(op, &out_ty.shape, &op_label)?;
                    qdq_min_opset =
                        qdq_min_opset.max(required_qdq_opset(&out_ty.dtype, &q_dtype, is_blocked));
                    let in_name = op_inputs.into_iter().next().ok_or_else(|| {
                        anyhow!("`castforge.static_quantize` `{out_name}` missing operand")
                    })?;
                    let scale_name = ctx.fresh_name(&format!("{out_name}_scale"));
                    let zp_name = ctx.fresh_name(&format!("{out_name}_zp"));
                    let q_name = ctx.fresh_name(&format!("{out_name}_q"));

                    ctx.initializers.push(make_float_fill_initializer(
                        scale_name.clone(),
                        param_dims.clone(),
                        scale,
                        &out_ty.dtype,
                    )?);
                    ctx.initializers.push(make_quant_zp_initializer(
                        zp_name.clone(),
                        param_dims,
                        0,
                        &q_dtype,
                    )?);
                    let q_ty = TensorType::new(out_ty.shape.clone(), q_dtype);
                    ctx.value_infos
                        .push(tensor_type_to_value_info(q_name.clone(), &q_ty)?);
                    ctx.nodes.push(OnnxNodeProto {
                        input: vec![in_name, scale_name.clone(), zp_name.clone()],
                        output: vec![q_name.clone()],
                        name: format!("quantizelinear_{op_idx}"),
                        op_type: "QuantizeLinear".to_string(),
                        domain: String::new(),
                        attribute: qdq_attrs.clone(),
                    });
                    ctx.value_infos
                        .push(tensor_type_to_value_info(out_name.clone(), out_ty)?);
                    ctx.nodes.push(OnnxNodeProto {
                        input: vec![q_name, scale_name, zp_name],
                        output: vec![out_name],
                        name: format!("dequantizelinear_{op_idx}"),
                        op_type: "DequantizeLinear".to_string(),
                        domain: String::new(),
                        attribute: qdq_attrs,
                    });
                    continue;
                }
                "uniform_dequantize" => {
                    if op.operands.len() != 1 {
                        bail!(
                            "`stablehlo.uniform_dequantize` `{out_name}` expected 1 operand, \
                             got {}",
                            op.operands.len()
                        );
                    }
                    let in_val = op.operands[0];
                    let in_ty = module.values[in_val].ty.as_tensor().ok_or_else(|| {
                        anyhow!(
                            "`stablehlo.uniform_dequantize` `{out_name}` operand is not a tensor"
                        )
                    })?;
                    let DType::QuantUniform {
                        storage_type,
                        scale: scale_str,
                        zero_point,
                        ..
                    } = &in_ty.dtype
                    else {
                        bail!(
                            "`stablehlo.uniform_dequantize` `{out_name}` requires a quantized \
                             input type, got {}",
                            in_ty.dtype
                        );
                    };
                    if !out_ty.dtype.is_float() {
                        bail!(
                            "`stablehlo.uniform_dequantize` `{out_name}` requires a \
                             floating-point output type, got {}",
                            out_ty.dtype
                        );
                    }
                    if in_ty.shape != out_ty.shape {
                        bail!(
                            "`stablehlo.uniform_dequantize` `{out_name}` requires matching input \
                             and output shapes, got {in_ty} -> {out_ty}"
                        );
                    }
                    let scale: f64 = scale_str.parse().with_context(|| {
                        format!(
                            "`stablehlo.uniform_dequantize` `{out_name}` has invalid scale \
                             `{scale_str}`"
                        )
                    })?;
                    if !scale.is_finite() || scale <= 0.0 {
                        bail!(
                            "`stablehlo.uniform_dequantize` `{out_name}` requires positive \
                             finite scale, got `{scale_str}`"
                        );
                    }
                    let op_label = format!("`stablehlo.uniform_dequantize` `{out_name}`");
                    let (param_dims, dql_attrs, is_blocked) =
                        parse_qdq_block_params(op, &in_ty.shape, &op_label)?;
                    qdq_min_opset = qdq_min_opset.max(required_qdq_opset(
                        &out_ty.dtype,
                        storage_type,
                        is_blocked,
                    ));
                    let in_name = op_inputs.into_iter().next().ok_or_else(|| {
                        anyhow!("`stablehlo.uniform_dequantize` `{out_name}` missing operand")
                    })?;
                    let scale_name = ctx.fresh_name(&format!("{out_name}_scale"));
                    let zp_name = ctx.fresh_name(&format!("{out_name}_zp"));

                    ctx.initializers.push(make_float_fill_initializer(
                        scale_name.clone(),
                        param_dims.clone(),
                        scale,
                        &out_ty.dtype,
                    )?);
                    ctx.initializers.push(make_quant_zp_initializer(
                        zp_name.clone(),
                        param_dims,
                        *zero_point,
                        storage_type,
                    )?);
                    ctx.value_infos
                        .push(tensor_type_to_value_info(out_name.clone(), out_ty)?);
                    ctx.nodes.push(OnnxNodeProto {
                        input: vec![in_name, scale_name, zp_name],
                        output: vec![out_name],
                        name: format!("dequantizelinear_{op_idx}"),
                        op_type: "DequantizeLinear".to_string(),
                        domain: String::new(),
                        attribute: dql_attrs,
                    });
                    continue;
                }
                other => {
                    bail!(
                        "Unsupported operation `stablehlo.{other}` for binary ONNX protobuf export"
                    );
                }
            }
        } else {
            bail!(
                "Unsupported operation `{}` for binary ONNX protobuf export",
                op.name
            );
        }

        let node_name = format!("{}_{op_idx}", op_type.to_ascii_lowercase());
        ctx.value_infos
            .push(tensor_type_to_value_info(out_name.clone(), out_ty)?);
        ctx.nodes.push(OnnxNodeProto {
            input: op_inputs,
            output: vec![out_name],
            name: node_name,
            op_type,
            domain: String::new(),
            attribute: attrs,
        });
    }

    if outputs.is_empty() {
        bail!("Function has no return values to export to binary ONNX");
    }
    ctx.value_infos
        .retain(|vi| !output_names.contains(&vi.name));

    let mut min_opset: i64 = 18;
    for vi in inputs
        .iter()
        .chain(outputs.iter())
        .chain(ctx.value_infos.iter())
    {
        min_opset = min_opset.max(required_opset_for_onnx_elem_type(vi.elem_type));
    }
    for init in &ctx.initializers {
        min_opset = min_opset.max(required_opset_for_onnx_elem_type(init.data_type));
    }
    min_opset = min_opset.max(qdq_min_opset);

    let opset_version = match target_opset {
        Some(requested) => {
            if requested < min_opset {
                bail!(
                    "Requested ONNX target opset {requested} is below minimum required opset \
                     {min_opset} for the exported graph"
                );
            }
            requested
        }
        None => min_opset,
    };

    let graph = OnnxGraphProto {
        node: ctx.nodes,
        name: graph_name,
        initializer: ctx.initializers,
        input: inputs,
        output: outputs,
        value_info: ctx.value_infos,
    };

    Ok(OnnxModelProto {
        ir_version: 9,
        producer_name: "castforge".to_string(),
        domain: String::new(),
        model_version: 1,
        graph: Some(graph),
        opset_import: vec![OnnxOpsetIdProto {
            domain: String::new(),
            version: opset_version,
        }],
    })
}

/// Exports a CastForge [`Module`] + [`TensorStore`] into an
/// ONNX-JSON model string.
pub fn export_onnx_json(module: &Module) -> Result<String> {
    let model = build_onnx_model(module);
    serde_json::to_string_pretty(&model).context("Failed to serialize ONNX JSON model")
}

/// Exports a CastForge [`Module`] to an ONNX-JSON file on disk.
pub fn export_onnx_file(module: &Module, path: impl AsRef<Path>) -> Result<()> {
    let json = export_onnx_json(module)?;
    fs::write(path.as_ref(), json)
        .with_context(|| format!("Failed to write ONNX JSON {}", path.as_ref().display()))
}

fn build_onnx_model(module: &Module) -> OnnxJsonModel {
    use crate::ValueId;
    let name = module
        .name
        .clone()
        .unwrap_or_else(|| "castforge_exported".to_string());
    let mut inputs = Vec::new();
    let mut initializers = Vec::new();
    let mut nodes = Vec::new();
    let mut outputs = Vec::new();
    let mut val_names: HashMap<ValueId, String> = HashMap::new();
    let mut counter = 0usize;

    let mut name_of = |vid: ValueId| -> String {
        if let Some(existing) = val_names.get(&vid) {
            return existing.clone();
        }
        let s = module.values[vid].ssa_name.clone().unwrap_or_else(|| {
            counter += 1;
            format!("v{counter}")
        });
        let clean = s.trim_start_matches('%').to_string();
        val_names.insert(vid, clean.clone());
        clean
    };

    for fn_op_id in module.functions() {
        let fn_op = &module.ops[fn_op_id];
        let Some(&reg_id) = fn_op.regions.first() else {
            continue;
        };
        let Some(&blk_id) = module.regions[reg_id].blocks.first() else {
            continue;
        };
        let block = &module.blocks[blk_id];
        for &arg_id in &block.arguments {
            let v_name = name_of(arg_id);
            let shape = value_shape(module, arg_id);
            let dtype = value_dtype(module, arg_id);
            inputs.push(OnnxJsonValueInfo {
                name: v_name,
                shape,
                dtype,
            });
        }

        for &op_id in &block.ops {
            let op = &module.ops[op_id];
            if op.is_op("func", "return") {
                for &ret_val in &op.operands {
                    let v_name = name_of(ret_val);
                    let shape = value_shape(module, ret_val);
                    let dtype = value_dtype(module, ret_val);
                    outputs.push(OnnxJsonValueInfo {
                        name: v_name,
                        shape,
                        dtype,
                    });
                }
                continue;
            }
            let Some(&res_val) = op.results.first() else {
                continue;
            };
            let out_name = name_of(res_val);
            let out_shape = value_shape(module, res_val);

            if op.is_op("stablehlo", "constant") {
                let n: usize = out_shape
                    .iter()
                    .map(|&d| d.max(1) as usize)
                    .product::<usize>()
                    .max(1);
                let values = op
                    .attributes
                    .get("value")
                    .and_then(|a| module.tensor_store.resolve_f32_attr(a, n))
                    .unwrap_or_else(|| vec![0.0; n]);
                initializers.push(OnnxJsonInitializer {
                    name: out_name,
                    shape: out_shape,
                    values,
                });
                continue;
            }

            let op_inputs: Vec<String> = op.operands.iter().map(|&v| name_of(v)).collect();
            let op_type = if op.is_op("stablehlo", "composite") {
                match op.attributes.get("name") {
                    Some(Attribute::String(s)) => s.clone(),
                    _ => "castforge.composite".to_string(),
                }
            } else if op.is_op("stablehlo", "reduce") {
                match op.attributes.get("reducer").and_then(|a| a.as_str()) {
                    Some(r) if r.contains("max") => "ReduceMax".to_string(),
                    Some(r) if r.contains("min") => "ReduceMin".to_string(),
                    Some(r) if r.contains("mul") => "ReduceProd".to_string(),
                    _ => "ReduceSum".to_string(),
                }
            } else if op.is_op("stablehlo", "reduce_window") {
                match op.attributes.get("reducer").and_then(|a| a.as_str()) {
                    Some(r) if r.contains("max") => "MaxPool".to_string(),
                    Some(r) if r.contains("add") => "AveragePool".to_string(),
                    _ => op.name.full_name(),
                }
            } else if op.name.dialect == "castforge" {
                op.name.full_name()
            } else {
                map_stablehlo_to_onnx_op(&op.name.name)
            };
            let mut attrs = HashMap::new();
            for (k, v) in &op.attributes {
                match v {
                    Attribute::Int(n) => {
                        attrs.insert(k.clone(), serde_json::json!(n));
                    }
                    Attribute::Float(f) => {
                        attrs.insert(k.clone(), serde_json::json!(f));
                    }
                    Attribute::String(s) => {
                        attrs.insert(k.clone(), serde_json::json!(s));
                    }
                    Attribute::DenseIntArray(arr) => {
                        attrs.insert(k.clone(), serde_json::json!(arr));
                    }
                    _ => {}
                }
            }
            nodes.push(OnnxJsonNode {
                op_type,
                inputs: op_inputs,
                outputs: vec![out_name],
                output_shape: out_shape,
                attrs,
            });
        }
    }

    OnnxJsonModel {
        name,
        inputs,
        initializers,
        nodes,
        outputs,
    }
}

fn value_shape(module: &Module, vid: crate::ValueId) -> Vec<i64> {
    module.values[vid]
        .ty
        .as_tensor()
        .map(|t| {
            let s: Vec<i64> = t
                .shape
                .iter()
                .map(|d| match d {
                    Dim::Static(n) if *n > 0 => *n,
                    _ => 1,
                })
                .collect();
            if s.is_empty() { vec![1] } else { s }
        })
        .unwrap_or_else(|| vec![1])
}

fn value_dtype(module: &Module, vid: crate::ValueId) -> String {
    module.values[vid]
        .ty
        .as_tensor()
        .map(|t| t.dtype.to_string())
        .unwrap_or_else(|| "f32".to_string())
}

fn map_stablehlo_to_onnx_op(hlo_name: &str) -> String {
    match hlo_name {
        "dot_general" => "MatMul".to_string(),
        "add" => "Add".to_string(),
        "subtract" => "Sub".to_string(),
        "multiply" => "Mul".to_string(),
        "divide" => "Div".to_string(),
        "maximum" => "Max".to_string(),
        "minimum" => "Min".to_string(),
        "power" => "Pow".to_string(),
        "exponential" => "Exp".to_string(),
        "log" => "Log".to_string(),
        "tanh" => "Tanh".to_string(),
        "sqrt" => "Sqrt".to_string(),
        "rsqrt" => "Rsqrt".to_string(),
        "sine" => "Sin".to_string(),
        "cosine" => "Cos".to_string(),
        "abs" => "Abs".to_string(),
        "negate" => "Neg".to_string(),
        "logistic" => "Sigmoid".to_string(),
        "round_nearest_even" => "Round".to_string(),
        "clamp" => "Clip".to_string(),
        "pad" => "Pad".to_string(),
        "gather" => "Gather".to_string(),
        "scatter" => "ScatterElements".to_string(),
        "concatenate" => "Concat".to_string(),
        "slice" | "dynamic_slice" => "Slice".to_string(),
        "select" => "Where".to_string(),
        "reduce" => "ReduceSum".to_string(),
        "reduce_window" => "MaxPool".to_string(),
        "transpose" => "Transpose".to_string(),
        "reshape" => "Reshape".to_string(),
        "convolution" => "Conv".to_string(),
        other => other.to_string(),
    }
}

/// A-to-B Model Import Translator (`Bytes(ONNX Protobuf) -> Ir(Module)`).
#[derive(Default)]
pub struct OnnxBinaryImportTranslator {
    /// Optional on-disk model path for lazy file-backed loading and external-data resolution.
    pub source_path: Option<PathBuf>,
}

impl crate::Translator for OnnxBinaryImportTranslator {
    fn name(&self) -> &str {
        "import-onnx-bytes"
    }

    fn input_kind(&self) -> &'static str {
        "bytes"
    }

    fn output_kind(&self) -> &'static str {
        "ir"
    }

    fn translate(&mut self, input: crate::Payload) -> Result<crate::Payload> {
        let bytes = input.into_bytes()?;
        let module = match &self.source_path {
            Some(path) => import_onnx_file(path)?,
            None => import_onnx_bytes(&bytes)?,
        };
        Ok(crate::Payload::from_ir(module))
    }
}

/// A-to-B Model Import Translator (`Text(ONNX-JSON) -> Ir(Module)`).
#[derive(Default)]
pub struct OnnxImportTranslator;

impl crate::Translator for OnnxImportTranslator {
    fn name(&self) -> &str {
        "import-onnx"
    }

    fn input_kind(&self) -> &'static str {
        "text"
    }

    fn output_kind(&self) -> &'static str {
        "ir"
    }

    fn translate(&mut self, input: crate::Payload) -> Result<crate::Payload> {
        let src = input.into_text()?;
        let module = import_onnx_json(&src)?;
        Ok(crate::Payload::from_ir(module))
    }
}

/// A-to-B Model Export Translator (`Ir(Module) -> Text(ONNX-JSON)`).
#[derive(Default)]
pub struct OnnxExportTranslator;

impl crate::Translator for OnnxExportTranslator {
    fn name(&self) -> &str {
        "export-onnx"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "text"
    }

    fn translate(&mut self, input: crate::Payload) -> Result<crate::Payload> {
        let module = input.into_ir()?;
        let json = export_onnx_json(&module)?;
        Ok(crate::Payload::Text(json))
    }
}

/// A-to-B Model Export Translator (`Ir(Module) -> Bytes(ONNX Protobuf)`).
#[derive(Default)]
pub struct OnnxBinaryExportTranslator;

impl crate::Translator for OnnxBinaryExportTranslator {
    fn name(&self) -> &str {
        "export-onnx-bytes"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "bytes"
    }

    fn translate(&mut self, input: crate::Payload) -> Result<crate::Payload> {
        let module = input.into_ir()?;
        let bytes = export_onnx_bytes(&module)?;
        Ok(crate::Payload::Bytes(bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Translator;

    fn pb_varint(buf: &mut Vec<u8>, mut val: u64) {
        loop {
            let mut b = (val & 0x7f) as u8;
            val >>= 7;
            if val != 0 {
                b |= 0x80;
            }
            buf.push(b);
            if val == 0 {
                break;
            }
        }
    }

    fn pb_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
        pb_varint(buf, u64::from((field << 3) | 2));
        pb_varint(buf, data.len() as u64);
        buf.extend_from_slice(data);
    }

    fn pb_i64(buf: &mut Vec<u8>, field: u32, v: i64) {
        pb_varint(buf, u64::from(field << 3));
        pb_varint(buf, v as u64);
    }

    fn build_external_matmul_model(sidecar_name: &str) -> Vec<u8> {
        let enc_vi = |name: &str| {
            let mut shape = Vec::new();
            for d in [2_i64, 2_i64] {
                let mut dim = Vec::new();
                pb_i64(&mut dim, 1, d);
                pb_bytes(&mut shape, 1, &dim);
            }
            let mut tty = Vec::new();
            pb_i64(&mut tty, 1, 1);
            pb_bytes(&mut tty, 2, &shape);
            let mut ty = Vec::new();
            pb_bytes(&mut ty, 1, &tty);
            let mut vi = Vec::new();
            pb_bytes(&mut vi, 1, name.as_bytes());
            pb_bytes(&mut vi, 2, &ty);
            vi
        };

        let mut init = Vec::new();
        pb_i64(&mut init, 1, 2);
        pb_i64(&mut init, 1, 2);
        pb_i64(&mut init, 2, 1); // F32
        pb_bytes(&mut init, 8, b"ext_weight");
        let mut kv_loc = Vec::new();
        pb_bytes(&mut kv_loc, 1, b"location");
        pb_bytes(&mut kv_loc, 2, sidecar_name.as_bytes());
        pb_bytes(&mut init, 13, &kv_loc);
        pb_i64(&mut init, 14, 1); // EXTERNAL

        let mut node = Vec::new();
        pb_bytes(&mut node, 1, b"x");
        pb_bytes(&mut node, 1, b"ext_weight");
        pb_bytes(&mut node, 2, b"y");
        pb_bytes(&mut node, 3, b"mm0");
        pb_bytes(&mut node, 4, b"MatMul");

        let mut graph = Vec::new();
        pb_bytes(&mut graph, 1, &node);
        pb_bytes(&mut graph, 2, b"ext_file_test");
        pb_bytes(&mut graph, 5, &init);
        pb_bytes(&mut graph, 11, &enc_vi("x"));
        pb_bytes(&mut graph, 12, &enc_vi("y"));

        let mut model = Vec::new();
        pb_i64(&mut model, 1, 9);
        pb_bytes(&mut model, 7, &graph);
        model
    }

    #[test]
    fn test_import_onnx_file_external_data_and_bytes_rejection() {
        let dir =
            std::env::temp_dir().join(format!("castforge_onnx_rs_ext_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        let mut raw = Vec::new();
        for v in [10.0_f32, 20.0, 30.0, 40.0] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(dir.join("model.onnx_data"), &raw).expect("write sidecar");

        let model_bytes = build_external_matmul_model("model.onnx_data");
        let model_path = dir.join("model.onnx");
        fs::write(&model_path, &model_bytes).expect("write model");

        // File import succeeds lazily with 0 materialized bytes
        let module = import_onnx_file(&model_path).expect("import_onnx_file should succeed");
        assert_eq!(module.tensor_store.materialized_bytes(), 0);
        let entry = module
            .tensor_store
            .get("ext_weight")
            .expect("ext_weight present");
        assert!(matches!(entry.backing, TensorBacking::ExternalFile { .. }));
        assert_eq!(
            entry.to_f32_vec().expect("read ext_weight"),
            vec![10.0, 20.0, 30.0, 40.0]
        );

        // Buffer-only import_onnx_bytes rejects external data with actionable guidance
        let err = import_onnx_bytes(&model_bytes).expect_err("bytes import must reject external");
        let msg = err.to_string();
        assert!(msg.contains("ext_weight"), "error must name tensor: {msg}");
        assert!(
            msg.contains("EXTERNAL"),
            "error must mention EXTERNAL: {msg}"
        );
        assert!(
            msg.contains("on-disk file path"),
            "error must guide caller to pass an on-disk file path: {msg}"
        );
        assert!(
            !msg.contains("import_onnx_file"),
            "error must not expose internal Rust identifier: {msg}"
        );

        // OnnxBinaryImportTranslator without source_path rejects external data cleanly
        let mut tr = OnnxBinaryImportTranslator::default();
        let tr_err = tr
            .translate(crate::Payload::Bytes(model_bytes))
            .expect_err("translator must reject external");
        let tr_msg = tr_err.to_string();
        assert!(
            tr_msg.contains("on-disk file path"),
            "translator error must guide caller to pass an on-disk file path: {tr_msg}"
        );
        assert!(
            !tr_msg.contains("import_onnx_file"),
            "translator error must not expose internal Rust identifier: {tr_msg}"
        );

        // OnnxBinaryImportTranslator with source_path loads lazily from disk
        let mut file_tr = OnnxBinaryImportTranslator {
            source_path: Some(model_path),
        };
        let file_mod = file_tr
            .translate(crate::Payload::Bytes(Vec::new()))
            .expect("file-backed translator should succeed")
            .into_ir()
            .expect("IR payload");
        assert_eq!(file_mod.tensor_store.materialized_bytes(), 0);
        let file_entry = file_mod
            .tensor_store
            .get("ext_weight")
            .expect("ext_weight present");
        assert!(matches!(
            file_entry.backing,
            TensorBacking::ExternalFile { .. }
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    fn decode_i64_initializer(graph: &OnnxGraphProto, name: &str) -> Vec<i64> {
        let init = graph
            .initializer
            .iter()
            .find(|t| t.name == name)
            .expect("expected initializer");
        assert_eq!(init.data_type, 7, "expected INT64 initializer");
        init.raw_data
            .as_bytes()
            .expect("expected owned raw_data")
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c))
            .collect()
    }

    #[test]
    fn test_export_broadcast_in_dim_lowers_to_standard_opset18() {
        let mlir = r#"
module @bc_full {
  func.func @main(%x: tensor<4x2xf32>) -> tensor<2x3x4xf32> {
    %y = stablehlo.broadcast_in_dim %x, dims = [2, 0] : (tensor<4x2xf32>) -> tensor<2x3x4xf32>
    func.return %y : tensor<2x3x4xf32>
  }
}
"#;
        let module = parse_mlir(mlir).expect("parse bc_full");
        let bytes = export_onnx_bytes(&module).expect("export bc_full");
        let model = super::super::onnx_proto::decode_model_proto(&bytes).expect("decode model");
        let graph = model.graph.expect("graph present");
        let op_types: Vec<&str> = graph.node.iter().map(|n| n.op_type.as_str()).collect();
        assert_eq!(op_types, vec!["Transpose", "Reshape", "Expand"]);
        assert!(graph.node.iter().all(|n| n.domain.is_empty()));

        let perm = graph.node[0]
            .attribute
            .iter()
            .find(|a| a.name == "perm")
            .expect("perm attr");
        assert_eq!(perm.ints, vec![1, 0]);
        assert_eq!(
            decode_i64_initializer(&graph, &graph.node[1].input[1]),
            vec![2, 1, 4]
        );
        assert_eq!(
            decode_i64_initializer(&graph, &graph.node[2].input[1]),
            vec![2, 3, 4]
        );
        // Intermediate value_infos recorded for transpose and reshape outputs
        let vi_names: Vec<&str> = graph.value_info.iter().map(|v| v.name.as_str()).collect();
        assert!(vi_names.contains(&graph.node[0].output[0].as_str()));
        assert!(vi_names.contains(&graph.node[1].output[0].as_str()));

        // Dynamic output shape rejected
        let dyn_mlir = r#"
module @bc_dyn {
  func.func @main(%x: tensor<4xf32>) -> tensor<?x4xf32> {
    %y = stablehlo.broadcast_in_dim %x, dims = [1] : (tensor<4xf32>) -> tensor<?x4xf32>
    func.return %y : tensor<?x4xf32>
  }
}
"#;
        let dyn_mod = parse_mlir(dyn_mlir).expect("parse bc_dyn");
        let err = export_onnx_bytes(&dyn_mod).expect_err("dynamic broadcast must fail");
        assert!(err.to_string().contains("dynamic output shape"));
    }

    #[test]
    fn test_export_rsqrt_lowers_to_sqrt_and_reciprocal() {
        let mlir = r#"
module @rsqrt_mod {
  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {
    %y = stablehlo.rsqrt %x : tensor<2x4xf32>
    func.return %y : tensor<2x4xf32>
  }
}
"#;
        let module = parse_mlir(mlir).expect("parse rsqrt");
        let bytes = export_onnx_bytes(&module).expect("export rsqrt");
        let model = super::super::onnx_proto::decode_model_proto(&bytes).expect("decode model");
        let graph = model.graph.expect("graph present");
        let op_types: Vec<&str> = graph.node.iter().map(|n| n.op_type.as_str()).collect();
        assert_eq!(op_types, vec!["Sqrt", "Reciprocal"]);
        let mid = &graph.node[0].output[0];
        assert_eq!(&graph.node[1].input[0], mid);
        assert!(graph.value_info.iter().any(|v| &v.name == mid));
    }

    #[test]
    fn test_export_conv_reorders_pads_emits_group_dilations_and_rejects_unsupported() {
        let mlir = r#"
module @conv_mod {
  func.func @main(%x: tensor<1x4x6x6xf32>, %w: tensor<4x2x3x3xf32>) -> tensor<1x4x5x9xf32> {
    %y = stablehlo.convolution(%x, %w)
      window = {stride = [1, 1], pad = [[1, 2], [3, 4]], rhs_dilate = [2, 3]}
      {feature_group_count = 2 : i64}
      : (tensor<1x4x6x6xf32>, tensor<4x2x3x3xf32>) -> tensor<1x4x5x9xf32>
    func.return %y : tensor<1x4x5x9xf32>
  }
}
"#;
        let module = parse_mlir(mlir).expect("parse conv");
        let bytes = export_onnx_bytes(&module).expect("export conv");
        let model = super::super::onnx_proto::decode_model_proto(&bytes).expect("decode conv");
        let graph = model.graph.expect("graph present");
        assert_eq!(graph.node.len(), 1);
        let conv = &graph.node[0];
        assert_eq!(conv.op_type, "Conv");
        let pads = conv
            .attribute
            .iter()
            .find(|a| a.name == "pads")
            .expect("pads attr");
        assert_eq!(pads.ints, vec![1, 3, 2, 4]);
        let group = conv
            .attribute
            .iter()
            .find(|a| a.name == "group")
            .expect("group attr");
        assert_eq!(group.i, Some(2));
        let dilations = conv
            .attribute
            .iter()
            .find(|a| a.name == "dilations")
            .expect("dilations attr");
        assert_eq!(dilations.ints, vec![2, 3]);

        // Reject lhs_dilation > 1
        let bad_lhs = r#"
module @conv_lhs {
  func.func @main(%x: tensor<1x2x4x4xf32>, %w: tensor<2x2x3x3xf32>) -> tensor<1x2x5x5xf32> {
    %y = stablehlo.convolution(%x, %w)
      window = {stride = [1, 1], pad = [[0, 0], [0, 0]], lhs_dilate = [2, 1]}
      : (tensor<1x2x4x4xf32>, tensor<2x2x3x3xf32>) -> tensor<1x2x5x5xf32>
    func.return %y : tensor<1x2x5x5xf32>
  }
}
"#;
        let err = export_onnx_bytes(&parse_mlir(bad_lhs).expect("parse"))
            .expect_err("lhs_dilation > 1 must fail");
        assert!(err.to_string().contains("lhs_dilation"));

        // Reject batch_group_count > 1
        let bad_bg = r#"
module @conv_bg {
  func.func @main(%x: tensor<2x2x4x4xf32>, %w: tensor<2x2x3x3xf32>) -> tensor<1x2x2x2xf32> {
    %y = stablehlo.convolution(%x, %w)
      {batch_group_count = 2 : i64}
      : (tensor<2x2x4x4xf32>, tensor<2x2x3x3xf32>) -> tensor<1x2x2x2xf32>
    func.return %y : tensor<1x2x2x2xf32>
  }
}
"#;
        let err = export_onnx_bytes(&parse_mlir(bad_bg).expect("parse"))
            .expect_err("batch_group_count > 1 must fail");
        assert!(err.to_string().contains("batch_group_count"));
    }

    #[test]
    fn test_export_gather_axis_and_validation() {
        let mlir = r#"
module @gather_axis1 {
  func.func @main(%d: tensor<3x8xf32>, %i: tensor<2xi64>) -> tensor<3x2xf32> {
    %y = stablehlo.gather %d, %i,
      offset_dims = [0],
      collapsed_slice_dims = [1],
      start_index_map = [1],
      index_vector_dim = 1,
      slice_sizes = array<i64: 3, 1>
      : (tensor<3x8xf32>, tensor<2xi64>) -> tensor<3x2xf32>
    func.return %y : tensor<3x2xf32>
  }
}
"#;
        let module = parse_mlir(mlir).expect("parse gather");
        let bytes = export_onnx_bytes(&module).expect("export gather");
        let model = super::super::onnx_proto::decode_model_proto(&bytes).expect("decode gather");
        let graph = model.graph.expect("graph present");
        assert_eq!(graph.node.len(), 1);
        assert_eq!(graph.node[0].op_type, "Gather");
        let axis = graph.node[0]
            .attribute
            .iter()
            .find(|a| a.name == "axis")
            .expect("axis attr");
        assert_eq!(axis.i, Some(1));

        // Reject multi-axis start_index_map
        let multi_axis = r#"
module @gather_multi {
  func.func @main(%d: tensor<3x8xf32>, %i: tensor<2x2xi64>) -> tensor<2xf32> {
    %y = stablehlo.gather %d, %i,
      start_index_map = [0, 1],
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 1,
      slice_sizes = array<i64: 1, 1>
      : (tensor<3x8xf32>, tensor<2x2xi64>) -> tensor<2xf32>
    func.return %y : tensor<2xf32>
  }
}
"#;
        let err = export_onnx_bytes(&parse_mlir(multi_axis).expect("parse"))
            .expect_err("multi-axis start_index_map must fail");
        assert!(err.to_string().contains("start_index_map"));
    }

    #[test]
    fn test_onnx_json_enforces_max_tensor_rank() {
        let mut high_rank_shape = vec![1i64; 50_000];
        high_rank_shape.push(2);
        let payload = serde_json::json!({
            "name": "high_rank_poc",
            "inputs": [{"name": "x", "shape": [2]}],
            "initializers": [{"name": "w", "shape": high_rank_shape, "values": [1.0, 2.0]}],
            "nodes": [],
            "outputs": [{"name": "x", "shape": [2]}],
        });
        let err = import_onnx_json(&payload.to_string())
            .expect_err("rank-50001 initializer must be rejected");
        assert!(
            err.to_string().contains("MAX_TENSOR_RANK"),
            "unexpected error: {err}"
        );

        let mut max_rank_shape = vec![1i64; TensorType::MAX_TENSOR_RANK - 1];
        max_rank_shape.push(2);
        let ok_payload = serde_json::json!({
            "name": "max_rank_ok",
            "inputs": [{"name": "x", "shape": [2]}],
            "initializers": [{"name": "w", "shape": max_rank_shape, "values": [1.0, 2.0]}],
            "nodes": [],
            "outputs": [{"name": "x", "shape": [2]}],
        });
        let module = import_onnx_json(&ok_payload.to_string())
            .expect("tensor at MAX_TENSOR_RANK must be accepted");
        assert_eq!(module.name.as_deref(), Some("max_rank_ok"));
    }

    #[test]
    fn test_export_onnx_bytes_and_file_streaming_match_for_borrowed_backings() {
        let mlir = r#"
module @borrowed_backings {
  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
    %w_f32 = stablehlo.constant dense_resource<w_f32> : tensor<4xf32>
    %w_mem = stablehlo.constant dense_resource<w_mem> : tensor<4xf32>
    %w_splat = stablehlo.constant dense_resource<w_splat> : tensor<4xf32>
    %a = stablehlo.add %x, %w_f32 : tensor<4xf32>
    %b = stablehlo.add %a, %w_mem : tensor<4xf32>
    %c = stablehlo.add %b, %w_splat : tensor<4xf32>
    func.return %c : tensor<4xf32>
  }
}
"#;
        let mut module = parse_mlir(mlir).expect("parse borrowed_backings");
        let ty = TensorType::new(vec![Dim::Static(4)], DType::F32);
        let f32_vals = vec![1.25_f32, -2.5, 3.0, 4.75];
        let mem_vals = vec![10.0_f32, 20.0, 30.0, 40.0];
        let mem_bytes: Vec<u8> = mem_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        module
            .tensor_store
            .insert(TensorEntry::from_f32("w_f32", ty.clone(), f32_vals.clone()));
        module.tensor_store.insert(TensorEntry {
            name: "w_mem".to_string(),
            ty: ty.clone(),
            backing: TensorBacking::InMemory(mem_bytes),
        });
        module
            .tensor_store
            .insert(TensorEntry::from_splat_f32("w_splat", ty, 0.5));

        let mem_export = export_onnx_bytes(&module).expect("export_onnx_bytes");

        let dir =
            std::env::temp_dir().join(format!("castforge_onnx_stream_test_{}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        let file_path = dir.join("borrowed.onnx");
        let opts = OnnxExportOptions {
            external_data_mode: OnnxExternalDataMode::Never,
            ..Default::default()
        };
        export_onnx_binary_file_with_options(&module, &file_path, &opts)
            .expect("export_onnx_binary_file_with_options");
        let file_export = fs::read(&file_path).expect("read exported onnx file");
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(
            file_export, mem_export,
            "streaming file export must be byte-identical to export_onnx_bytes"
        );

        let reimported = import_onnx_bytes(&mem_export).expect("round-trip import_onnx_bytes");
        assert_eq!(
            reimported
                .tensor_store
                .get("w_f32")
                .expect("w_f32 present")
                .to_f32_vec()
                .expect("w_f32 to_f32_vec"),
            f32_vals
        );
        assert_eq!(
            reimported
                .tensor_store
                .get("w_mem")
                .expect("w_mem present")
                .to_f32_vec()
                .expect("w_mem to_f32_vec"),
            mem_vals
        );
        assert_eq!(
            reimported
                .tensor_store
                .get("w_splat")
                .expect("w_splat present")
                .to_f32_vec()
                .expect("w_splat to_f32_vec"),
            vec![0.5, 0.5, 0.5, 0.5]
        );
    }

    #[test]
    fn test_export_pad_fast_path_interior_decomposition_negative_edges_and_errors() {
        // 1. Fast path: zero interior_padding and non-negative edges -> single ONNX Pad node.
        let mlir_fast = concat!(
            "module @pad_fast {\n",
            "  func.func @main(%x: tensor<2x3xf32>) -> tensor<4x6xf32> {\n",
            "    %pv = stablehlo.constant dense<1.5> : tensor<f32>\n",
            "    %y = stablehlo.pad %x, %pv {edge_padding_low = [1, 1], ",
            "edge_padding_high = [1, 2], interior_padding = [0, 0]} : ",
            "(tensor<2x3xf32>, tensor<f32>) -> tensor<4x6xf32>\n",
            "    func.return %y : tensor<4x6xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_fast = parse_mlir(mlir_fast).expect("parse pad_fast");
        let bytes_fast = export_onnx_bytes(&mod_fast).expect("export pad_fast");
        let proto_fast =
            super::super::onnx_proto::decode_model_proto(&bytes_fast).expect("decode pad_fast");
        let graph_fast = proto_fast.graph.expect("graph");
        let op_types_fast: Vec<&str> = graph_fast.node.iter().map(|n| n.op_type.as_str()).collect();
        assert_eq!(op_types_fast, vec!["Pad"]);
        let reimp_fast = import_onnx_bytes(&bytes_fast).expect("reimport pad_fast");
        assert!(reimp_fast.verify_strict().is_ok());

        // 2. Non-zero interior_padding on 2 axes + positive edge padding:
        //    input [1, 1, 2, 3], interior [0, 0, 1, 2], low [0, 0, 1, 0], high [0, 0, 0, 1]
        //    -> dilated H = 2 + 1*1 = 3, W = 3 + 2*2 = 7 -> edge padded [1, 1, 4, 8].
        let mlir_intr = concat!(
            "module @pad_intr {\n",
            "  func.func @main(%x: tensor<1x1x2x3xf32>) -> tensor<1x1x4x8xf32> {\n",
            "    %pv = stablehlo.constant dense<0.0> : tensor<f32>\n",
            "    %y = stablehlo.pad %x, %pv {edge_padding_low = [0, 0, 1, 0], ",
            "edge_padding_high = [0, 0, 0, 1], interior_padding = [0, 0, 1, 2]} : ",
            "(tensor<1x1x2x3xf32>, tensor<f32>) -> tensor<1x1x4x8xf32>\n",
            "    func.return %y : tensor<1x1x4x8xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_intr = parse_mlir(mlir_intr).expect("parse pad_intr");
        let bytes_intr = export_onnx_bytes(&mod_intr).expect("export pad_intr");
        let proto_intr =
            super::super::onnx_proto::decode_model_proto(&bytes_intr).expect("decode pad_intr");
        let graph_intr = proto_intr.graph.expect("graph");
        let op_types_intr: Vec<&str> = graph_intr.node.iter().map(|n| n.op_type.as_str()).collect();
        // 2 dilated axes * (Reshape, Pad, Reshape, Slice) + 1 edge Pad = 9 nodes.
        assert_eq!(
            op_types_intr,
            vec![
                "Reshape", "Pad", "Reshape", "Slice", "Reshape", "Pad", "Reshape", "Slice", "Pad",
            ]
        );
        // Every intermediate output must be in value_info and final output in graph.output.
        let typed_names: HashSet<&str> = graph_intr
            .value_info
            .iter()
            .chain(graph_intr.output.iter())
            .map(|v| v.name.as_str())
            .collect();
        for node in &graph_intr.node {
            for out in &node.output {
                assert!(
                    typed_names.contains(out.as_str()),
                    "missing value_info/output for `{out}`"
                );
            }
        }
        let reimp_intr = import_onnx_bytes(&bytes_intr).expect("reimport pad_intr");
        assert!(reimp_intr.verify_strict().is_ok());

        // 3. Positive interior_padding on size-1 axis requires no dilation nodes.
        let mlir_size1 = concat!(
            "module @pad_size1 {\n",
            "  func.func @main(%x: tensor<1x3xf32>) -> tensor<1x5xf32> {\n",
            "    %pv = stablehlo.constant dense<0.0> : tensor<f32>\n",
            "    %y = stablehlo.pad %x, %pv {edge_padding_low = [0, 1], ",
            "edge_padding_high = [0, 1], interior_padding = [2, 0]} : ",
            "(tensor<1x3xf32>, tensor<f32>) -> tensor<1x5xf32>\n",
            "    func.return %y : tensor<1x5xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_size1 = parse_mlir(mlir_size1).expect("parse pad_size1");
        let bytes_size1 = export_onnx_bytes(&mod_size1).expect("export pad_size1");
        let proto_size1 =
            super::super::onnx_proto::decode_model_proto(&bytes_size1).expect("decode pad_size1");
        let graph_size1 = proto_size1.graph.expect("graph");
        let op_types_size1: Vec<&str> = graph_size1
            .node
            .iter()
            .map(|n| n.op_type.as_str())
            .collect();
        assert_eq!(op_types_size1, vec!["Pad"]);

        // 4. Negative edge padding + interior padding emits trailing Slice.
        let mlir_neg = concat!(
            "module @pad_neg {\n",
            "  func.func @main(%x: tensor<3xf32>) -> tensor<3xf32> {\n",
            "    %pv = stablehlo.constant dense<0.0> : tensor<f32>\n",
            "    %y = stablehlo.pad %x, %pv {edge_padding_low = [-1], ",
            "edge_padding_high = [-1], interior_padding = [1]} : ",
            "(tensor<3xf32>, tensor<f32>) -> tensor<3xf32>\n",
            "    func.return %y : tensor<3xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_neg = parse_mlir(mlir_neg).expect("parse pad_neg");
        let bytes_neg = export_onnx_bytes(&mod_neg).expect("export pad_neg");
        let proto_neg =
            super::super::onnx_proto::decode_model_proto(&bytes_neg).expect("decode pad_neg");
        let graph_neg = proto_neg.graph.expect("graph");
        let op_types_neg: Vec<&str> = graph_neg.node.iter().map(|n| n.op_type.as_str()).collect();
        assert_eq!(
            op_types_neg,
            vec!["Reshape", "Pad", "Reshape", "Slice", "Slice"]
        );
        let reimp_neg = import_onnx_bytes(&bytes_neg).expect("reimport pad_neg");
        assert!(reimp_neg.verify_strict().is_ok());

        // 5. Reject dynamic dimension with positive interior_padding.
        let mlir_dyn = concat!(
            "module @pad_dyn {\n",
            "  func.func @main(%x: tensor<?x3xf32>) -> tensor<?x3xf32> {\n",
            "    %pv = stablehlo.constant dense<0.0> : tensor<f32>\n",
            "    %y = stablehlo.pad %x, %pv {edge_padding_low = [0, 0], ",
            "edge_padding_high = [0, 0], interior_padding = [1, 0]} : ",
            "(tensor<?x3xf32>, tensor<f32>) -> tensor<?x3xf32>\n",
            "    func.return %y : tensor<?x3xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_dyn = parse_mlir(mlir_dyn).expect("parse pad_dyn");
        let err_dyn = export_onnx_bytes(&mod_dyn).expect_err("must reject dynamic interior pad");
        assert!(
            err_dyn.to_string().contains("dynamic"),
            "unexpected error: {err_dyn}"
        );

        // 6. Reject negative interior_padding.
        let mlir_neg_intr = concat!(
            "module @pad_neg_intr {\n",
            "  func.func @main(%x: tensor<3xf32>) -> tensor<3xf32> {\n",
            "    %pv = stablehlo.constant dense<0.0> : tensor<f32>\n",
            "    %y = stablehlo.pad %x, %pv {edge_padding_low = [0], ",
            "edge_padding_high = [0], interior_padding = [-1]} : ",
            "(tensor<3xf32>, tensor<f32>) -> tensor<3xf32>\n",
            "    func.return %y : tensor<3xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_neg_intr = parse_mlir(mlir_neg_intr).expect("parse pad_neg_intr");
        let err_neg_intr =
            export_onnx_bytes(&mod_neg_intr).expect_err("must reject negative interior_padding");
        assert!(
            err_neg_intr.to_string().contains("negative"),
            "unexpected error: {err_neg_intr}"
        );
    }

    #[test]
    fn test_export_interior_pad_zero_dim_allowzero_and_reverse_extent_cap() {
        let pad_zero_mlir = concat!(
            "module @pad_zero {\n",
            "  func.func @main(%x: tensor<2x0xf32>) -> tensor<3x0xf32> {\n",
            "    %pv = stablehlo.constant dense<0.0> : tensor<f32>\n",
            "    %y = stablehlo.pad %x, %pv {edge_padding_low = [0, 0], ",
            "edge_padding_high = [0, 0], interior_padding = [1, 0]} : ",
            "(tensor<2x0xf32>, tensor<f32>) -> tensor<3x0xf32>\n",
            "    func.return %y : tensor<3x0xf32>\n",
            "  }\n",
            "}\n",
        );
        let pad_zero_mod = parse_mlir(pad_zero_mlir).expect("parse pad_zero");
        let onnx_bytes = export_onnx_bytes(&pad_zero_mod).expect("export pad_zero");
        let model =
            super::super::onnx_proto::decode_model_proto(&onnx_bytes).expect("decode pad_zero");
        let graph = model.graph.expect("graph");
        let reshapes: Vec<_> = graph
            .node
            .iter()
            .filter(|n| n.op_type == "Reshape")
            .collect();
        assert_eq!(reshapes.len(), 2, "expected unsq and flat Reshape nodes");
        for node in reshapes {
            let allowzero = node
                .attribute
                .iter()
                .find(|a| a.name == "allowzero")
                .and_then(|a| a.i);
            assert_eq!(
                allowzero,
                Some(1),
                "Reshape node `{}` must set allowzero=1",
                node.name
            );
        }

        let rev_huge_mlir = concat!(
            "module @rev_huge {\n",
            "  func.func @main(%x: tensor<1025xf32>) -> tensor<1025xf32> {\n",
            "    %y = \"stablehlo.reverse\"(%x) {dimensions = array<i64: 0>} : ",
            "(tensor<1025xf32>) -> tensor<1025xf32>\n",
            "    func.return %y : tensor<1025xf32>\n",
            "  }\n",
            "}\n",
        );
        let rev_huge_mod = parse_mlir(rev_huge_mlir).expect("parse rev_huge");
        let err = export_onnx_bytes(&rev_huge_mod).expect_err("must cap reverse split extent");
        assert!(
            err.to_string().contains("1024") && err.to_string().contains("1025"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_export_static_quantize_qdq_int8_and_int4_roundtrip() {
        let mlir_i8 = concat!(
            "module @static_q_i8 {\n",
            "  func.func @main(%x: tensor<2x4xf32>, %w: tensor<4x3xf32>) -> tensor<2x3xf32> {\n",
            "    %xq = \"stablehlo.composite\"(%x) {name = \"castforge.static_quantize\", ",
            "decomposition = @static_quantize_impl, scale = 0.05 : f64, bits = 8 : i64} : ",
            "(tensor<2x4xf32>) -> tensor<2x4xf32>\n",
            "    %y = stablehlo.dot_general %xq, %w, ",
            "contracting_dims = [1] x [0] : ",
            "(tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>\n",
            "    func.return %y : tensor<2x3xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_i8 = parse_mlir(mlir_i8).expect("parse static_q_i8");
        let bytes_i8 = export_onnx_bytes(&mod_i8).expect("export static_q_i8");
        let proto_i8 =
            super::super::onnx_proto::decode_model_proto(&bytes_i8).expect("decode static_q_i8");
        assert_eq!(proto_i8.opset_import.len(), 1);
        assert_eq!(proto_i8.opset_import[0].version, 18);
        let graph_i8 = proto_i8.graph.expect("graph_i8");
        let ops_i8: Vec<&str> = graph_i8.node.iter().map(|n| n.op_type.as_str()).collect();
        assert_eq!(ops_i8, vec!["QuantizeLinear", "DequantizeLinear", "MatMul"]);
        assert_eq!(graph_i8.initializer.len(), 2);
        assert_eq!(graph_i8.initializer[0].data_type, 1); // F32 scale
        assert!(graph_i8.initializer[0].dims.is_empty());
        assert_eq!(graph_i8.initializer[1].data_type, 3); // I8 zero-point
        assert!(graph_i8.initializer[1].dims.is_empty());
        let reimp_i8 = import_onnx_bytes(&bytes_i8).expect("reimport static_q_i8");
        assert!(reimp_i8.verify_strict().is_ok());

        // 4-bit static_quantize bumps opset to 21 and uses INT4 (data_type=22).
        let mlir_i4 = concat!(
            "module @static_q_i4 {\n",
            "  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {\n",
            "    %xq = \"stablehlo.composite\"(%x) {name = \"castforge.static_quantize\", ",
            "decomposition = @static_quantize_impl, scale = 0.125 : f64, bits = 4 : i64} : ",
            "(tensor<2x4xf32>) -> tensor<2x4xf32>\n",
            "    func.return %xq : tensor<2x4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_i4 = parse_mlir(mlir_i4).expect("parse static_q_i4");
        let bytes_i4 = export_onnx_bytes(&mod_i4).expect("export static_q_i4");
        let proto_i4 =
            super::super::onnx_proto::decode_model_proto(&bytes_i4).expect("decode static_q_i4");
        assert_eq!(proto_i4.opset_import[0].version, 21);
        let graph_i4 = proto_i4.graph.expect("graph_i4");
        let ops_i4: Vec<&str> = graph_i4.node.iter().map(|n| n.op_type.as_str()).collect();
        assert_eq!(ops_i4, vec!["QuantizeLinear", "DequantizeLinear"]);
        assert_eq!(graph_i4.initializer[1].data_type, 22); // INT4
        let reimp_i4 = import_onnx_bytes(&bytes_i4).expect("reimport static_q_i4");
        assert!(reimp_i4.verify_strict().is_ok());
    }

    #[test]
    fn test_export_uniform_dequantize_quant_uniform_inline_and_sidecar() {
        use crate::{TensorBacking, TensorEntry};

        // 1. INT8 QuantUniform constant + uniform_dequantize -> opset 18.
        let mlir_i8 = concat!(
            "module @udq_i8 {\n",
            "  func.func @main(%x: tensor<2x3xf32>) -> tensor<2x2xf32> {\n",
            "    %wq = stablehlo.constant dense_resource<w_q8> : ",
            "tensor<3x2x!quant.uniform<i8:f32, 0.25:0>>\n",
            "    %w = stablehlo.uniform_dequantize %wq : ",
            "(tensor<3x2x!quant.uniform<i8:f32, 0.25:0>>) -> tensor<3x2xf32>\n",
            "    %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : ",
            "(tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>\n",
            "    func.return %y : tensor<2x2xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut mod_i8 = parse_mlir(mlir_i8).expect("parse udq_i8");
        let q8_ty = TensorType::static_shape(
            &[3, 2],
            DType::QuantUniform {
                storage_type: Box::new(DType::I8),
                expressed_type: Box::new(DType::F32),
                scale: "0.25".to_string(),
                zero_point: 0,
            },
        );
        mod_i8.tensor_store.insert(TensorEntry {
            name: "w_q8".to_string(),
            ty: q8_ty,
            backing: TensorBacking::QuantizedI8 {
                data: vec![-4, -2, 0, 2, 4, 6],
                scale: 0.25,
                zero_point: 0,
            },
        });
        let bytes_i8 = export_onnx_bytes(&mod_i8).expect("export udq_i8");
        let proto_i8 =
            super::super::onnx_proto::decode_model_proto(&bytes_i8).expect("decode udq_i8");
        assert_eq!(proto_i8.opset_import[0].version, 18);
        let graph_i8 = proto_i8.graph.expect("graph_i8");
        let ops_i8: Vec<&str> = graph_i8.node.iter().map(|n| n.op_type.as_str()).collect();
        assert_eq!(ops_i8, vec!["DequantizeLinear", "MatMul"]);
        assert_eq!(graph_i8.initializer[0].data_type, 3); // INT8 weight kept quantized
        let reimp_i8 = import_onnx_bytes(&bytes_i8).expect("reimport udq_i8");
        assert!(reimp_i8.verify_strict().is_ok());

        // 2. INT4 QuantUniform constant (odd element count 5) inline + external-data sidecar.
        let mlir_i4 = concat!(
            "module @udq_i4 {\n",
            "  func.func @main(%x: tensor<1x5xf32>) -> tensor<1x5xf32> {\n",
            "    %wq = stablehlo.constant dense_resource<w_q4> : ",
            "tensor<1x5x!quant.uniform<i4:f32, 0.5:0>>\n",
            "    %w = stablehlo.uniform_dequantize %wq : ",
            "(tensor<1x5x!quant.uniform<i4:f32, 0.5:0>>) -> tensor<1x5xf32>\n",
            "    %y = stablehlo.add %x, %w : tensor<1x5xf32>\n",
            "    func.return %y : tensor<1x5xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut mod_i4 = parse_mlir(mlir_i4).expect("parse udq_i4");
        let q4_ty = TensorType::static_shape(
            &[1, 5],
            DType::QuantUniform {
                storage_type: Box::new(DType::I4),
                expressed_type: Box::new(DType::F32),
                scale: "0.5".to_string(),
                zero_point: 0,
            },
        );
        mod_i4.tensor_store.insert(TensorEntry {
            name: "w_q4".to_string(),
            ty: q4_ty,
            backing: TensorBacking::QuantizedI8 {
                data: vec![-8, -1, 0, 3, 7],
                scale: 0.5,
                zero_point: 0,
            },
        });
        let bytes_i4 = export_onnx_bytes(&mod_i4).expect("export udq_i4");
        let proto_i4 =
            super::super::onnx_proto::decode_model_proto(&bytes_i4).expect("decode udq_i4");
        assert_eq!(proto_i4.opset_import[0].version, 21);
        let graph_i4 = proto_i4.graph.expect("graph_i4");
        assert_eq!(graph_i4.initializer[0].data_type, 22); // INT4
        let reimp_i4 = import_onnx_bytes(&bytes_i4).expect("reimport udq_i4");
        assert!(reimp_i4.verify_strict().is_ok());

        // External-data sidecar export for INT4 QuantUniform.
        let dir =
            std::env::temp_dir().join(format!("castforge_onnx_q4_sidecar_{}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        let onnx_path = dir.join("udq_i4.onnx");
        let opts = OnnxExportOptions {
            external_data_mode: OnnxExternalDataMode::Always,
            size_threshold_bytes: 1,
            ..Default::default()
        };
        export_onnx_binary_file_with_options(&mod_i4, &onnx_path, &opts)
            .expect("export sidecar udq_i4");
        let sidecar_bytes = fs::read(dir.join("udq_i4.onnx.data")).expect("read sidecar");
        assert_eq!(sidecar_bytes.len(), 3, "5 INT4 elements pack into 3 bytes");
        let reimp_file = import_onnx_file(&onnx_path).expect("reimport sidecar udq_i4");
        assert!(reimp_file.verify_strict().is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_export_blocked_qdq_fp8_and_target_opset_validation() {
        // 1. Blocked QDQ sets axis & block_size and bumps opset to 21.
        let mlir_blk = concat!(
            "module @blocked_qdq {\n",
            "  func.func @main(%x: tensor<2x8xf32>) -> tensor<2x8xf32> {\n",
            "    %y = \"stablehlo.composite\"(%x) {name = \"castforge.static_quantize\", ",
            "decomposition = @static_quantize_impl, scale = 0.1 : f64, bits = 8 : i64, ",
            "axis = 1 : i64, block_size = 4 : i64} : (tensor<2x8xf32>) -> tensor<2x8xf32>\n",
            "    func.return %y : tensor<2x8xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_blk = parse_mlir(mlir_blk).expect("parse blocked_qdq");
        let bytes_blk = export_onnx_bytes(&mod_blk).expect("export blocked_qdq");
        let proto_blk =
            super::super::onnx_proto::decode_model_proto(&bytes_blk).expect("decode blocked_qdq");
        assert_eq!(proto_blk.opset_import[0].version, 21);
        let graph_blk = proto_blk.graph.expect("graph_blk");
        assert_eq!(graph_blk.initializer[0].dims, vec![2, 2]);
        assert_eq!(graph_blk.initializer[1].dims, vec![2, 2]);
        for node in &graph_blk.node {
            let ax = node
                .attribute
                .iter()
                .find(|a| a.name == "axis")
                .and_then(|a| a.i);
            let bs = node
                .attribute
                .iter()
                .find(|a| a.name == "block_size")
                .and_then(|a| a.i);
            assert_eq!(ax, Some(1));
            assert_eq!(bs, Some(4));
        }
        let reimp_blk = import_onnx_bytes(&bytes_blk).expect("reimport blocked_qdq");
        assert!(reimp_blk.verify_strict().is_ok());

        // Reject target_opset override below 21 for blocked QDQ.
        let low_opts = OnnxExportOptions {
            target_opset: Some(18),
            ..Default::default()
        };
        let err_low = export_onnx_bytes_with_options(&mod_blk, &low_opts)
            .expect_err("must reject target_opset=18 for blocked QDQ");
        assert!(
            err_low.to_string().contains("18") && err_low.to_string().contains("21"),
            "unexpected error: {err_low}"
        );

        // Allow explicit target_opset >= min_opset.
        let ok_opts = OnnxExportOptions {
            target_opset: Some(22),
            ..Default::default()
        };
        let bytes_22 = export_onnx_bytes_with_options(&mod_blk, &ok_opts)
            .expect("target_opset=22 must succeed");
        let proto_22 =
            super::super::onnx_proto::decode_model_proto(&bytes_22).expect("decode opset 22");
        assert_eq!(proto_22.opset_import[0].version, 22);

        // 2. FP8 tensor selects opset 19.
        let mlir_fp8 = concat!(
            "module @fp8_mod {\n",
            "  func.func @main(%x: tensor<2x2xf8E4M3FN>) -> tensor<2x2xf32> {\n",
            "    %y = stablehlo.convert %x : (tensor<2x2xf8E4M3FN>) -> tensor<2x2xf32>\n",
            "    func.return %y : tensor<2x2xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_fp8 = parse_mlir(mlir_fp8).expect("parse fp8_mod");
        let bytes_fp8 = export_onnx_bytes(&mod_fp8).expect("export fp8_mod");
        let proto_fp8 =
            super::super::onnx_proto::decode_model_proto(&bytes_fp8).expect("decode fp8_mod");
        assert_eq!(proto_fp8.opset_import[0].version, 19);

        // 3. Reject unsupported bit width and unknown stablehlo.composite ops.
        let mlir_bad_bits = concat!(
            "module @bad_bits {\n",
            "  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {\n",
            "    %y = \"stablehlo.composite\"(%x) {name = \"castforge.static_quantize\", ",
            "scale = 0.1 : f64, bits = 2 : i64} : (tensor<2x2xf32>) -> tensor<2x2xf32>\n",
            "    func.return %y : tensor<2x2xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_bad_bits = parse_mlir(mlir_bad_bits).expect("parse bad_bits");
        let err_bits =
            export_onnx_bytes(&mod_bad_bits).expect_err("must reject unsupported bits=2");
        assert!(
            err_bits.to_string().contains("Unsupported bit width"),
            "unexpected error: {err_bits}"
        );

        let mlir_bad_comp = concat!(
            "module @bad_comp {\n",
            "  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xf32> {\n",
            "    %y = \"stablehlo.composite\"(%x) {name = \"custom.unknown_op\"} : ",
            "(tensor<2x2xf32>) -> tensor<2x2xf32>\n",
            "    func.return %y : tensor<2x2xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_bad_comp = parse_mlir(mlir_bad_comp).expect("parse bad_comp");
        let err_comp = export_onnx_bytes(&mod_bad_comp).expect_err("must reject unknown composite");
        assert!(
            err_comp.to_string().contains("custom.unknown_op"),
            "unexpected error: {err_comp}"
        );
    }

    #[test]
    fn test_export_qdq_opset_and_validation_edge_cases() {
        use crate::{TensorBacking, TensorEntry};

        // 1. F16 / BF16 QDQ requires opset >= 19, while non-QDQ F16/BF16 stays at opset 18.
        let mlir_f16_qdq = concat!(
            "module @f16_qdq {\n",
            "  func.func @main(%x: tensor<2x2xf16>) -> tensor<2x2xf16> {\n",
            "    %y = \"stablehlo.composite\"(%x) {name = \"castforge.static_quantize\", ",
            "scale = 0.25 : f64, bits = 8 : i64} : (tensor<2x2xf16>) -> tensor<2x2xf16>\n",
            "    func.return %y : tensor<2x2xf16>\n",
            "  }\n",
            "}\n",
        );
        let mod_f16_qdq = parse_mlir(mlir_f16_qdq).expect("parse f16_qdq");
        let bytes_f16_qdq = export_onnx_bytes(&mod_f16_qdq).expect("export f16_qdq");
        let proto_f16_qdq =
            super::super::onnx_proto::decode_model_proto(&bytes_f16_qdq).expect("decode f16_qdq");
        assert_eq!(proto_f16_qdq.opset_import[0].version, 19);
        assert!(
            export_onnx_bytes_with_options(
                &mod_f16_qdq,
                &OnnxExportOptions {
                    target_opset: Some(18),
                    ..Default::default()
                },
            )
            .is_err()
        );

        let mlir_f16_add = concat!(
            "module @f16_add {\n",
            "  func.func @main(%x: tensor<2x2xf16>) -> tensor<2x2xf16> {\n",
            "    %y = stablehlo.add %x, %x : tensor<2x2xf16>\n",
            "    func.return %y : tensor<2x2xf16>\n",
            "  }\n",
            "}\n",
        );
        let mod_f16_add = parse_mlir(mlir_f16_add).expect("parse f16_add");
        let bytes_f16_add = export_onnx_bytes(&mod_f16_add).expect("export f16_add");
        let proto_f16_add =
            super::super::onnx_proto::decode_model_proto(&bytes_f16_add).expect("decode f16_add");
        assert_eq!(proto_f16_add.opset_import[0].version, 18);

        let mlir_bf16_qdq = concat!(
            "module @bf16_qdq {\n",
            "  func.func @main(%x: tensor<2x2xbf16>) -> tensor<2x2xbf16> {\n",
            "    %y = \"stablehlo.composite\"(%x) {name = \"castforge.static_quantize\", ",
            "scale = 0.25 : f64, bits = 8 : i64} : (tensor<2x2xbf16>) -> tensor<2x2xbf16>\n",
            "    func.return %y : tensor<2x2xbf16>\n",
            "  }\n",
            "}\n",
        );
        let mod_bf16_qdq = parse_mlir(mlir_bf16_qdq).expect("parse bf16_qdq");
        let bytes_bf16_qdq = export_onnx_bytes(&mod_bf16_qdq).expect("export bf16_qdq");
        let proto_bf16_qdq =
            super::super::onnx_proto::decode_model_proto(&bytes_bf16_qdq).expect("decode bf16_qdq");
        assert_eq!(proto_bf16_qdq.opset_import[0].version, 19);
        assert!(
            export_onnx_bytes_with_options(
                &mod_bf16_qdq,
                &OnnxExportOptions {
                    target_opset: Some(18),
                    ..Default::default()
                },
            )
            .is_err()
        );

        let mlir_bf16_add = concat!(
            "module @bf16_add {\n",
            "  func.func @main(%x: tensor<2x2xbf16>) -> tensor<2x2xbf16> {\n",
            "    %y = stablehlo.add %x, %x : tensor<2x2xbf16>\n",
            "    func.return %y : tensor<2x2xbf16>\n",
            "  }\n",
            "}\n",
        );
        let mod_bf16_add = parse_mlir(mlir_bf16_add).expect("parse bf16_add");
        let bytes_bf16_add = export_onnx_bytes(&mod_bf16_add).expect("export bf16_add");
        let proto_bf16_add =
            super::super::onnx_proto::decode_model_proto(&bytes_bf16_add).expect("decode bf16_add");
        assert_eq!(proto_bf16_add.opset_import[0].version, 18);

        // 2. I16 / U16 QDQ requires opset >= 21, while non-QDQ I16 stays at opset 18.
        for (q_str, storage_ty) in [("i16", DType::I16), ("ui16", DType::U16)] {
            let mlir = format!(
                "module @udq_{q_str} {{\n\
                 \x20 func.func @main() -> tensor<2xf32> {{\n\
                 \x20   %wq = stablehlo.constant dense_resource<w_{q_str}> : \
                 tensor<2x!quant.uniform<{q_str}:f32, 0.5:0>>\n\
                 \x20   %w = stablehlo.uniform_dequantize %wq : \
                 (tensor<2x!quant.uniform<{q_str}:f32, 0.5:0>>) -> tensor<2xf32>\n\
                 \x20   func.return %w : tensor<2xf32>\n\
                 \x20 }}\n\
                 }}\n"
            );
            let mut m = parse_mlir(&mlir).expect("parse udq 16-bit");
            let q_ty = TensorType::static_shape(
                &[2],
                DType::QuantUniform {
                    storage_type: Box::new(storage_ty),
                    expressed_type: Box::new(DType::F32),
                    scale: "0.5".to_string(),
                    zero_point: 0,
                },
            );
            m.tensor_store.insert(TensorEntry {
                name: format!("w_{q_str}"),
                ty: q_ty,
                backing: TensorBacking::InMemory(vec![1, 0, 2, 0]),
            });
            let bytes = export_onnx_bytes(&m).expect("export udq 16-bit");
            let proto =
                super::super::onnx_proto::decode_model_proto(&bytes).expect("decode udq 16-bit");
            assert_eq!(proto.opset_import[0].version, 21);
            assert!(
                export_onnx_bytes_with_options(
                    &m,
                    &OnnxExportOptions {
                        target_opset: Some(20),
                        ..Default::default()
                    },
                )
                .is_err()
            );
        }

        let mlir_i16_add = concat!(
            "module @i16_add {\n",
            "  func.func @main(%x: tensor<2xi16>) -> tensor<2xi16> {\n",
            "    %y = stablehlo.add %x, %x : tensor<2xi16>\n",
            "    func.return %y : tensor<2xi16>\n",
            "  }\n",
            "}\n",
        );
        let mod_i16_add = parse_mlir(mlir_i16_add).expect("parse i16_add");
        let bytes_i16_add = export_onnx_bytes(&mod_i16_add).expect("export i16_add");
        let proto_i16_add =
            super::super::onnx_proto::decode_model_proto(&bytes_i16_add).expect("decode i16_add");
        assert_eq!(proto_i16_add.opset_import[0].version, 18);

        // 3. Reject F64 QDQ scale dtypes and non-zero I32 zero-points (allow zero I32 zp).
        let mlir_f64_qdq = concat!(
            "module @f64_qdq {\n",
            "  func.func @main(%x: tensor<2xf64>) -> tensor<2xf64> {\n",
            "    %y = \"stablehlo.composite\"(%x) {name = \"castforge.static_quantize\", ",
            "scale = 0.5 : f64, bits = 8 : i64} : (tensor<2xf64>) -> tensor<2xf64>\n",
            "    func.return %y : tensor<2xf64>\n",
            "  }\n",
            "}\n",
        );
        let mod_f64_qdq = parse_mlir(mlir_f64_qdq).expect("parse f64_qdq");
        let err_f64 = export_onnx_bytes(&mod_f64_qdq).expect_err("must reject F64 QDQ scale");
        assert!(
            err_f64.to_string().contains("Unsupported QDQ scale dtype"),
            "unexpected error: {err_f64}"
        );

        let mlir_i32_nz = concat!(
            "module @i32_nz {\n",
            "  func.func @main() -> tensor<2xf32> {\n",
            "    %wq = stablehlo.constant dense_resource<w_i32> : ",
            "tensor<2x!quant.uniform<i32:f32, 0.25:3>>\n",
            "    %w = stablehlo.uniform_dequantize %wq : ",
            "(tensor<2x!quant.uniform<i32:f32, 0.25:3>>) -> tensor<2xf32>\n",
            "    func.return %w : tensor<2xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut mod_i32_nz = parse_mlir(mlir_i32_nz).expect("parse i32_nz");
        mod_i32_nz.tensor_store.insert(TensorEntry {
            name: "w_i32".to_string(),
            ty: TensorType::static_shape(
                &[2],
                DType::QuantUniform {
                    storage_type: Box::new(DType::I32),
                    expressed_type: Box::new(DType::F32),
                    scale: "0.25".to_string(),
                    zero_point: 3,
                },
            ),
            backing: TensorBacking::InMemory(vec![0; 8]),
        });
        let err_i32_nz =
            export_onnx_bytes(&mod_i32_nz).expect_err("must reject non-zero I32 zero-point");
        assert!(
            err_i32_nz.to_string().contains("zero-point must be 0"),
            "unexpected error: {err_i32_nz}"
        );

        let mlir_i32_zero = concat!(
            "module @i32_zero {\n",
            "  func.func @main() -> tensor<2xf32> {\n",
            "    %wq = stablehlo.constant dense_resource<w_i32> : ",
            "tensor<2x!quant.uniform<i32:f32, 0.25:0>>\n",
            "    %w = stablehlo.uniform_dequantize %wq : ",
            "(tensor<2x!quant.uniform<i32:f32, 0.25:0>>) -> tensor<2xf32>\n",
            "    func.return %w : tensor<2xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut mod_i32_zero = parse_mlir(mlir_i32_zero).expect("parse i32_zero");
        mod_i32_zero.tensor_store.insert(TensorEntry {
            name: "w_i32".to_string(),
            ty: TensorType::static_shape(
                &[2],
                DType::QuantUniform {
                    storage_type: Box::new(DType::I32),
                    expressed_type: Box::new(DType::F32),
                    scale: "0.25".to_string(),
                    zero_point: 0,
                },
            ),
            backing: TensorBacking::InMemory(vec![0; 8]),
        });
        assert!(export_onnx_bytes(&mod_i32_zero).is_ok());

        // 4. Validate dtype/shape parity in static_quantize and shape parity in uniform_dequantize.
        let mlir_dtype_mismatch = concat!(
            "module @sq_dtype_mismatch {\n",
            "  func.func @main(%x: tensor<2x2xf32>) -> tensor<2x2xf16> {\n",
            "    %y = \"stablehlo.composite\"(%x) {name = \"castforge.static_quantize\", ",
            "scale = 0.5 : f64, bits = 8 : i64} : (tensor<2x2xf32>) -> tensor<2x2xf16>\n",
            "    func.return %y : tensor<2x2xf16>\n",
            "  }\n",
            "}\n",
        );
        let mod_dm = parse_mlir(mlir_dtype_mismatch).expect("parse sq_dtype_mismatch");
        let err_dm =
            export_onnx_bytes(&mod_dm).expect_err("must reject static_quantize dtype mismatch");
        assert!(
            err_dm
                .to_string()
                .contains("matching input and output dtypes"),
            "unexpected error: {err_dm}"
        );

        let mlir_sq_shape_mismatch = concat!(
            "module @sq_shape_mismatch {\n",
            "  func.func @main(%x: tensor<2x4xf32>) -> tensor<4x2xf32> {\n",
            "    %y = \"stablehlo.composite\"(%x) {name = \"castforge.static_quantize\", ",
            "scale = 0.5 : f64, bits = 8 : i64} : (tensor<2x4xf32>) -> tensor<4x2xf32>\n",
            "    func.return %y : tensor<4x2xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_sm = parse_mlir(mlir_sq_shape_mismatch).expect("parse sq_shape_mismatch");
        let err_sm =
            export_onnx_bytes(&mod_sm).expect_err("must reject static_quantize shape mismatch");
        assert!(
            err_sm
                .to_string()
                .contains("matching input and output shapes"),
            "unexpected error: {err_sm}"
        );

        let mlir_udq_shape_mismatch = concat!(
            "module @udq_shape_mismatch {\n",
            "  func.func @main() -> tensor<4x2xf32> {\n",
            "    %wq = stablehlo.constant dense_resource<w_q8> : ",
            "tensor<2x4x!quant.uniform<i8:f32, 0.25:0>>\n",
            "    %w = stablehlo.uniform_dequantize %wq : ",
            "(tensor<2x4x!quant.uniform<i8:f32, 0.25:0>>) -> tensor<4x2xf32>\n",
            "    func.return %w : tensor<4x2xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut mod_udq_sm = parse_mlir(mlir_udq_shape_mismatch).expect("parse udq_shape_mismatch");
        mod_udq_sm.tensor_store.insert(TensorEntry {
            name: "w_q8".to_string(),
            ty: TensorType::static_shape(
                &[2, 4],
                DType::QuantUniform {
                    storage_type: Box::new(DType::I8),
                    expressed_type: Box::new(DType::F32),
                    scale: "0.25".to_string(),
                    zero_point: 0,
                },
            ),
            backing: TensorBacking::QuantizedI8 {
                data: vec![0; 8],
                scale: 0.25,
                zero_point: 0,
            },
        });
        let err_udq_sm = export_onnx_bytes(&mod_udq_sm)
            .expect_err("must reject uniform_dequantize shape mismatch");
        assert!(
            err_udq_sm
                .to_string()
                .contains("matching input and output shapes"),
            "unexpected error: {err_udq_sm}"
        );

        // 5. Reject out-of-range 4-bit weights, unexpected axis when block_size==0, and
        // external_data_mode=Always / external_data_location in export_onnx_bytes_with_options.
        let mlir_oob_i4 = concat!(
            "module @oob_i4 {\n",
            "  func.func @main() -> tensor<2xf32> {\n",
            "    %wq = stablehlo.constant dense_resource<w_q4> : ",
            "tensor<2x!quant.uniform<i4:f32, 0.5:0>>\n",
            "    %w = stablehlo.uniform_dequantize %wq : ",
            "(tensor<2x!quant.uniform<i4:f32, 0.5:0>>) -> tensor<2xf32>\n",
            "    func.return %w : tensor<2xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut mod_oob_i4 = parse_mlir(mlir_oob_i4).expect("parse oob_i4");
        mod_oob_i4.tensor_store.insert(TensorEntry {
            name: "w_q4".to_string(),
            ty: TensorType::static_shape(
                &[2],
                DType::QuantUniform {
                    storage_type: Box::new(DType::I4),
                    expressed_type: Box::new(DType::F32),
                    scale: "0.5".to_string(),
                    zero_point: 0,
                },
            ),
            backing: TensorBacking::QuantizedI8 {
                data: vec![0, 8], // 8 is out of range for signed I4 (-8..=7)
                scale: 0.5,
                zero_point: 0,
            },
        });
        let err_oob_i4 =
            export_onnx_bytes(&mod_oob_i4).expect_err("must reject out-of-range I4 value 8");
        assert!(
            err_oob_i4.to_string().contains("out of range"),
            "unexpected error: {err_oob_i4}"
        );

        let mlir_stray_axis = concat!(
            "module @stray_axis {\n",
            "  func.func @main(%x: tensor<2x4xf32>) -> tensor<2x4xf32> {\n",
            "    %y = \"stablehlo.composite\"(%x) {name = \"castforge.static_quantize\", ",
            "scale = 0.5 : f64, bits = 8 : i64, axis = 1 : i64} : ",
            "(tensor<2x4xf32>) -> tensor<2x4xf32>\n",
            "    func.return %y : tensor<2x4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mod_stray_axis = parse_mlir(mlir_stray_axis).expect("parse stray_axis");
        let err_axis =
            export_onnx_bytes(&mod_stray_axis).expect_err("must reject axis when block_size == 0");
        assert!(
            err_axis.to_string().contains("axis"),
            "unexpected error: {err_axis}"
        );

        let err_ext_always = export_onnx_bytes_with_options(
            &mod_bf16_add,
            &OnnxExportOptions {
                external_data_mode: OnnxExternalDataMode::Always,
                ..Default::default()
            },
        )
        .expect_err("must reject external_data_mode=Always in bytes export");
        assert!(
            err_ext_always.to_string().contains("Always"),
            "unexpected error: {err_ext_always}"
        );

        let err_ext_loc = export_onnx_bytes_with_options(
            &mod_bf16_add,
            &OnnxExportOptions {
                external_data_location: Some("weights.data".to_string()),
                ..Default::default()
            },
        )
        .expect_err("must reject external_data_location in bytes export");
        assert!(
            err_ext_loc.to_string().contains("external_data_location"),
            "unexpected error: {err_ext_loc}"
        );
    }

    #[test]
    fn test_export_external_file_length_mismatch_fails_before_read_inline_and_sidecar() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_onnx_ext_len_mismatch_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        let missing_path = dir.join("does_not_exist.bin");

        for (case_name, mlir_ty, dtype, shape, bad_len) in [
            (
                "f32_mismatch",
                "tensor<4xf32>",
                DType::F32,
                vec![Dim::Static(4)],
                12u64, // expected 16 bytes
            ),
            (
                "i4_mismatch",
                "tensor<5xi4>",
                DType::I4,
                vec![Dim::Static(5)],
                3u64, // expected 5 unpacked bytes
            ),
        ] {
            let mlir = format!(
                "module @{case_name} {{\n\
                 \x20 func.func @main(%x: {mlir_ty}) -> {mlir_ty} {{\n\
                 \x20   %w = stablehlo.constant dense_resource<w_ext> : {mlir_ty}\n\
                 \x20   %y = stablehlo.add %x, %w : {mlir_ty}\n\
                 \x20   func.return %y : {mlir_ty}\n\
                 \x20 }}\n\
                 }}\n"
            );
            let mut module = parse_mlir(&mlir).expect("parse external mismatch module");
            module.tensor_store.insert(TensorEntry {
                name: "w_ext".to_string(),
                ty: TensorType::new(shape, dtype),
                backing: TensorBacking::ExternalFile {
                    path: missing_path.clone(),
                    offset: 0,
                    length: bad_len,
                },
            });

            let inline_err = export_onnx_bytes(&module)
                .expect_err("inline export must reject mismatched ExternalFile length before read");
            let inline_msg = inline_err.to_string();
            assert!(
                inline_msg.contains("byte length") && !inline_msg.contains("Failed to read"),
                "{case_name} inline unexpected error: {inline_msg}"
            );

            let onnx_path = dir.join(format!("{case_name}.onnx"));
            let sidecar_name = format!("{case_name}.data");
            let opts = OnnxExportOptions {
                external_data_mode: OnnxExternalDataMode::Always,
                external_data_location: Some(sidecar_name.clone()),
                ..Default::default()
            };
            let sidecar_err = export_onnx_binary_file_with_options(&module, &onnx_path, &opts)
                .expect_err(
                    "sidecar export must reject mismatched ExternalFile length before read",
                );
            let sidecar_msg = sidecar_err.to_string();
            assert!(
                sidecar_msg.contains("byte length")
                    && !sidecar_msg.contains("Failed to read")
                    && !sidecar_msg.contains("Failed to stream"),
                "{case_name} sidecar unexpected error: {sidecar_msg}"
            );
            assert!(
                !dir.join(&sidecar_name).exists(),
                "{case_name} sidecar file must not be created on pre-read validation failure"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_export_initializer_parity_across_all_backings_and_4bit_packing() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_onnx_all_backings_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");

        // Build an external backing file with F32 (16 bytes), I4 (5 bytes), and U4 (5 bytes).
        let ext_f32_vals = [1.5_f32, -2.25, 3.75, 0.25];
        let ext_i4_unpacked: [u8; 5] = [(-8i8) as u8, 7, (-1i8) as u8, 0, (-5i8) as u8];
        let ext_u4_unpacked: [u8; 5] = [1, 15, 0, 9, 7];
        let mut ext_buf = Vec::new();
        let ext_f32_off = ext_buf.len() as u64;
        for v in ext_f32_vals {
            ext_buf.extend_from_slice(&v.to_le_bytes());
        }
        let ext_i4_off = ext_buf.len() as u64;
        ext_buf.extend_from_slice(&ext_i4_unpacked);
        let ext_u4_off = ext_buf.len() as u64;
        ext_buf.extend_from_slice(&ext_u4_unpacked);
        let ext_path = dir.join("weights.bin");
        fs::write(&ext_path, &ext_buf).expect("write external backing file");

        let mlir = concat!(
            "module @all_backings {\n",
            "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %w_mem = stablehlo.constant dense_resource<w_mem> : tensor<4xf32>\n",
            "    %w_f32 = stablehlo.constant dense_resource<w_f32> : tensor<4xf32>\n",
            "    %w_splat = stablehlo.constant dense_resource<w_splat> : tensor<4xf32>\n",
            "    %w_ext = stablehlo.constant dense_resource<w_ext> : tensor<4xf32>\n",
            "    %w_qi8_f32 = stablehlo.constant dense_resource<w_qi8_f32> : tensor<4xf32>\n",
            "    %w_qi8_i8 = stablehlo.constant dense_resource<w_qi8_i8> : tensor<4xi8>\n",
            "    %w_qblk = stablehlo.constant dense_resource<w_qblk> : tensor<32xf32>\n",
            "    %w_dense = stablehlo.constant dense<[0.5, -1.5, 2.5, -3.5]> : tensor<4xf32>\n",
            "    %w_mem_i4 = stablehlo.constant dense_resource<w_mem_i4> : tensor<5xi4>\n",
            "    %w_mem_u4 = stablehlo.constant dense_resource<w_mem_u4> : tensor<5xui4>\n",
            "    %w_ext_i4 = stablehlo.constant dense_resource<w_ext_i4> : tensor<5xi4>\n",
            "    %w_ext_u4 = stablehlo.constant dense_resource<w_ext_u4> : tensor<5xui4>\n",
            "    %w_dense_i4 = stablehlo.constant dense<[-8, 7, -1, 0, -5]> : tensor<5xi4>\n",
            "    %w_dense_u4 = stablehlo.constant dense<[1, 15, 0, 9, 7]> : tensor<5xui4>\n",
            "    %s0 = stablehlo.add %x, %w_mem : tensor<4xf32>\n",
            "    %s1 = stablehlo.add %s0, %w_f32 : tensor<4xf32>\n",
            "    %s2 = stablehlo.add %s1, %w_splat : tensor<4xf32>\n",
            "    %s3 = stablehlo.add %s2, %w_ext : tensor<4xf32>\n",
            "    %s4 = stablehlo.add %s3, %w_qi8_f32 : tensor<4xf32>\n",
            "    %s5 = stablehlo.add %s4, %w_dense : tensor<4xf32>\n",
            "    func.return %s5 : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut module = parse_mlir(mlir).expect("parse all_backings");

        let ty_f32_4 = TensorType::new(vec![Dim::Static(4)], DType::F32);
        let ty_i8_4 = TensorType::new(vec![Dim::Static(4)], DType::I8);
        let ty_f32_32 = TensorType::new(vec![Dim::Static(32)], DType::F32);
        let ty_i4_5 = TensorType::new(vec![Dim::Static(5)], DType::I4);
        let ty_u4_5 = TensorType::new(vec![Dim::Static(5)], DType::U4);

        let mem_vals = [10.0_f32, 20.0, 30.0, 40.0];
        let mem_bytes: Vec<u8> = mem_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        module.tensor_store.insert(TensorEntry {
            name: "w_mem".to_string(),
            ty: ty_f32_4.clone(),
            backing: TensorBacking::InMemory(mem_bytes),
        });
        module.tensor_store.insert(TensorEntry::from_f32(
            "w_f32",
            ty_f32_4.clone(),
            vec![1.25, -2.5, 3.0, 4.75],
        ));
        module.tensor_store.insert(TensorEntry::from_splat_f32(
            "w_splat",
            ty_f32_4.clone(),
            0.5,
        ));
        module.tensor_store.insert(TensorEntry {
            name: "w_ext".to_string(),
            ty: ty_f32_4.clone(),
            backing: TensorBacking::ExternalFile {
                path: ext_path.clone(),
                offset: ext_f32_off,
                length: 16,
            },
        });
        module.tensor_store.insert(TensorEntry {
            name: "w_qi8_f32".to_string(),
            ty: ty_f32_4.clone(),
            backing: TensorBacking::QuantizedI8 {
                data: vec![-4, 0, 2, 6],
                scale: 0.5,
                zero_point: 0,
            },
        });
        module.tensor_store.insert(TensorEntry {
            name: "w_qi8_i8".to_string(),
            ty: ty_i8_4,
            backing: TensorBacking::QuantizedI8 {
                data: vec![-12, 0, 7, 127],
                scale: 0.25,
                zero_point: 0,
            },
        });
        let q8_src: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.25).collect();
        let q8_bytes = crate::formats::gguf::encode_ggml_blocks(&q8_src, crate::GgmlType::Q8_0)
            .expect("encode Q8_0");
        module.tensor_store.insert(TensorEntry {
            name: "w_qblk".to_string(),
            ty: ty_f32_32,
            backing: TensorBacking::QuantizedBlocks {
                ggml_type: crate::GgmlType::Q8_0,
                storage: crate::GgmlBlockStorage::InMemory(q8_bytes),
            },
        });
        module.tensor_store.insert(TensorEntry {
            name: "w_mem_i4".to_string(),
            ty: ty_i4_5.clone(),
            backing: TensorBacking::InMemory(ext_i4_unpacked.to_vec()),
        });
        module.tensor_store.insert(TensorEntry {
            name: "w_mem_u4".to_string(),
            ty: ty_u4_5.clone(),
            backing: TensorBacking::InMemory(ext_u4_unpacked.to_vec()),
        });
        module.tensor_store.insert(TensorEntry {
            name: "w_ext_i4".to_string(),
            ty: ty_i4_5,
            backing: TensorBacking::ExternalFile {
                path: ext_path.clone(),
                offset: ext_i4_off,
                length: 5,
            },
        });
        module.tensor_store.insert(TensorEntry {
            name: "w_ext_u4".to_string(),
            ty: ty_u4_5,
            backing: TensorBacking::ExternalFile {
                path: ext_path,
                offset: ext_u4_off,
                length: 5,
            },
        });

        let inline_bytes = export_onnx_bytes(&module).expect("inline export all_backings");
        let sidecar_onnx_path = dir.join("all_backings.onnx");
        let sidecar_opts = OnnxExportOptions {
            external_data_mode: OnnxExternalDataMode::Always,
            external_data_location: Some("all_backings.data".to_string()),
            ..Default::default()
        };
        export_onnx_binary_file_with_options(&module, &sidecar_onnx_path, &sidecar_opts)
            .expect("sidecar export all_backings");

        let inline_mod = import_onnx_bytes(&inline_bytes).expect("reimport inline all_backings");
        let sidecar_mod =
            import_onnx_file(&sidecar_onnx_path).expect("reimport sidecar all_backings");

        for init_name in [
            "w_mem",
            "w_f32",
            "w_splat",
            "w_ext",
            "w_qi8_f32",
            "w_qi8_i8",
            "w_qblk",
            "w_dense",
            "w_mem_i4",
            "w_mem_u4",
            "w_ext_i4",
            "w_ext_u4",
            "w_dense_i4",
            "w_dense_u4",
        ] {
            let lhs = inline_mod
                .tensor_store
                .get(init_name)
                .unwrap_or_else(|| panic!("inline missing `{init_name}`"));
            let rhs = sidecar_mod
                .tensor_store
                .get(init_name)
                .unwrap_or_else(|| panic!("sidecar missing `{init_name}`"));
            assert_eq!(lhs.ty, rhs.ty, "dtype/shape mismatch for `{init_name}`");
            assert_eq!(
                lhs.to_f32_vec().expect("inline to_f32_vec"),
                rhs.to_f32_vec().expect("sidecar to_f32_vec"),
                "inline vs sidecar value mismatch for `{init_name}`"
            );
        }

        // Verify 4-bit nibble packing produced identical values across InMemory, ExternalFile,
        // and DenseElements backings.
        let expected_i4 = vec![-8.0_f32, 7.0, -1.0, 0.0, -5.0];
        let expected_u4 = vec![1.0_f32, 15.0, 0.0, 9.0, 7.0];
        for name in ["w_mem_i4", "w_ext_i4", "w_dense_i4"] {
            assert_eq!(
                inline_mod
                    .tensor_store
                    .get(name)
                    .expect("i4 entry")
                    .to_f32_vec()
                    .expect("i4 vals"),
                expected_i4,
                "unexpected I4 values for `{name}`"
            );
        }
        for name in ["w_mem_u4", "w_ext_u4", "w_dense_u4"] {
            assert_eq!(
                inline_mod
                    .tensor_store
                    .get(name)
                    .expect("u4 entry")
                    .to_f32_vec()
                    .expect("u4 vals"),
                expected_u4,
                "unexpected U4 values for `{name}`"
            );
        }

        // Verify Symbolic backing is rejected on both inline and sidecar paths.
        let sym_mlir = concat!(
            "module @sym_reject {\n",
            "  func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {\n",
            "    %w = stablehlo.constant dense_resource<w_sym> : tensor<4xf32>\n",
            "    %y = stablehlo.add %x, %w : tensor<4xf32>\n",
            "    func.return %y : tensor<4xf32>\n",
            "  }\n",
            "}\n",
        );
        let mut sym_mod = parse_mlir(sym_mlir).expect("parse sym_reject");
        sym_mod.tensor_store.insert(TensorEntry {
            name: "w_sym".to_string(),
            ty: ty_f32_4,
            backing: TensorBacking::Symbolic,
        });
        assert!(
            export_onnx_bytes(&sym_mod)
                .expect_err("inline must reject Symbolic")
                .to_string()
                .contains("symbolic")
        );
        let sym_path = dir.join("sym.onnx");
        assert!(
            export_onnx_binary_file_with_options(&sym_mod, &sym_path, &sidecar_opts)
                .expect_err("sidecar must reject Symbolic")
                .to_string()
                .contains("symbolic")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_onnx_binary_export_reuses_shard_handles_inline_4bit_and_sidecar() {
        let dir = std::env::temp_dir().join(format!(
            "castforge_onnx_cache_export_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).expect("create temp dir");

        const NUM_SHARDS: usize = 3;
        const TENSORS_PER_SHARD: usize = 30;
        const ELEMS_F32: usize = 32;
        const BYTES_F32: usize = ELEMS_F32 * 4;
        const ELEMS_I4: usize = 8;

        let mut mlir = String::from(concat!(
            "module @onnx_cache_test {\n",
            "  func.func @main(%x: tensor<32xf32>) -> tensor<32xf32> {\n",
        ));
        let mut entries = Vec::new();
        let mut acc = "%x".to_string();

        for shard_idx in 0..NUM_SHARDS {
            let shard_path = dir.join(format!("onnx_shard_{shard_idx}.bin"));
            let mut shard_bytes = Vec::new();

            for t_idx in 0..TENSORS_PER_SHARD {
                let name = format!("w_{shard_idx}_{t_idx:02}");
                let offset = shard_bytes.len() as u64;
                for elem in 0..ELEMS_F32 {
                    let val = (shard_idx * 100 + t_idx + elem) as f32 * 0.125;
                    shard_bytes.extend_from_slice(&val.to_le_bytes());
                }
                entries.push(TensorEntry {
                    name: name.clone(),
                    ty: TensorType::new(vec![Dim::Static(ELEMS_F32 as i64)], DType::F32),
                    backing: TensorBacking::ExternalFile {
                        path: shard_path.clone(),
                        offset,
                        length: BYTES_F32 as u64,
                    },
                });
                let c_ssa = format!("%c_{shard_idx}_{t_idx:02}");
                let next_ssa = format!("%a_{shard_idx}_{t_idx:02}");
                let _ = writeln!(
                    mlir,
                    "    {c_ssa} = stablehlo.constant dense_resource<{name}> : tensor<32xf32>"
                );
                let _ = writeln!(
                    mlir,
                    "    {next_ssa} = stablehlo.add {acc}, {c_ssa} : tensor<32xf32>"
                );
                acc = next_ssa;
            }

            // Also add an external 4-bit tensor in the same shard to exercise
            // resolve_initializer_payload's read_slice path.
            let i4_offset = shard_bytes.len() as u64;
            shard_bytes.extend_from_slice(&[(-8i8) as u8, (-3i8) as u8, 0, 1, 2, 3, 5, 7]);
            entries.push(TensorEntry {
                name: format!("q4_{shard_idx}"),
                ty: TensorType::new(vec![Dim::Static(ELEMS_I4 as i64)], DType::I4),
                backing: TensorBacking::ExternalFile {
                    path: shard_path.clone(),
                    offset: i4_offset,
                    length: ELEMS_I4 as u64,
                },
            });

            fs::write(&shard_path, &shard_bytes).expect("write onnx shard");
        }
        let _ = writeln!(mlir, "    func.return {acc} : tensor<32xf32>\n  }}\n}}");

        let mut module = parse_mlir(&mlir).expect("parse onnx_cache_test");
        for entry in entries {
            module.tensor_store.insert(entry);
        }

        // Directly instrument encode_constant_initializer across inline, 4-bit, and sidecar paths.
        let mut ext_reader = ExternalSliceReader::new();
        let inst_model_path = dir.join("inst.onnx");
        let resolved_sidecar =
            resolve_sidecar_output_path(&inst_model_path, Some("inst.onnx.data"))
                .expect("sidecar path");
        let mut sidecar = SidecarWriter::new(resolved_sidecar, 64);
        for shard_idx in 0..NUM_SHARDS {
            for t_idx in 0..TENSORS_PER_SHARD {
                let key = format!("w_{shard_idx}_{t_idx:02}");
                let ty = TensorType::new(vec![Dim::Static(ELEMS_F32 as i64)], DType::F32);
                let attr = Attribute::TensorRef {
                    key: key.clone(),
                    ty: ty.clone(),
                };
                // Half inline, half sidecar-spilled.
                let sc = (t_idx % 2 == 0).then_some(&mut sidecar);
                let _proto = encode_constant_initializer(
                    &module,
                    key,
                    &ty,
                    Some(&attr),
                    sc,
                    &mut ext_reader,
                )
                .expect("encode f32 external initializer");
            }
            let q4_key = format!("q4_{shard_idx}");
            let q4_ty = TensorType::new(vec![Dim::Static(ELEMS_I4 as i64)], DType::I4);
            let q4_attr = Attribute::TensorRef {
                key: q4_key.clone(),
                ty: q4_ty.clone(),
            };
            let _q4_proto = encode_constant_initializer(
                &module,
                q4_key,
                &q4_ty,
                Some(&q4_attr),
                None,
                &mut ext_reader,
            )
            .expect("encode i4 external initializer");
        }
        assert_eq!(
            ext_reader.open_count(),
            NUM_SHARDS,
            "93 external ONNX initializers across 3 shards must open only 3 file handles"
        );
        assert_eq!(ext_reader.cached_handles(), NUM_SHARDS);

        // Full end-to-end binary ONNX export (inline + sidecar) round-trips cleanly.
        let inline_bytes = export_onnx_bytes(&module).expect("export inline onnx");
        let imported_inline = import_onnx_bytes(&inline_bytes).expect("import inline onnx");
        assert_eq!(
            imported_inline.tensor_store.len(),
            NUM_SHARDS * TENSORS_PER_SHARD
        );

        let onnx_file = dir.join("model.onnx");
        let opts = OnnxExportOptions {
            external_data_mode: OnnxExternalDataMode::Always,
            size_threshold_bytes: 64,
            ..OnnxExportOptions::default()
        };
        export_onnx_binary_file_with_options(&module, &onnx_file, &opts)
            .expect("export sidecar onnx");
        let imported_sidecar = import_onnx_file(&onnx_file).expect("import sidecar onnx");
        assert_eq!(
            imported_sidecar.tensor_store.len(),
            NUM_SHARDS * TENSORS_PER_SHARD
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
