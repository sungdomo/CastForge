//! Binary ONNX protobuf graph-to-StableHLO IR lowering with multi-dtype `TensorStore` loading,
//! shape inference, multi-output graphs/nodes, and transformer/vision operator coverage.

use super::onnx_proto::{
    OnnxDim, OnnxGraphProto, OnnxNodeProto, OnnxTensorProto, OnnxValueInfoProto,
    decode_model_proto, decode_tensor_entry_with_base_dir, onnx_dtype_to_ir, validate_static_dims,
};
use super::sanitize_name;
use crate::{DType, Dim, Module, TensorBacking, TensorEntry, TensorStore, TensorType, parse_mlir};
use anyhow::{Context, Result, anyhow, bail};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Imports a binary ONNX protobuf byte buffer into a CastForge [`Module`] + [`TensorStore`].
pub(crate) fn import_onnx_proto_bytes(bytes: &[u8]) -> Result<Module> {
    import_onnx_proto_bytes_with_base_dir(bytes, None)
}

/// Imports a binary ONNX protobuf byte buffer with an optional base directory for resolving
/// `TensorProto.external_data` sidecar files into lazy [`TensorBacking::ExternalFile`] slices.
pub(crate) fn import_onnx_proto_bytes_with_base_dir(
    bytes: &[u8],
    base_dir: Option<&Path>,
) -> Result<Module> {
    let canonical_base = match base_dir {
        Some(dir) => Some(std::fs::canonicalize(dir).with_context(|| {
            format!(
                "Failed to resolve ONNX external data base directory `{}`",
                dir.display()
            )
        })?),
        None => None,
    };
    let model = decode_model_proto(bytes).context("Failed to decode binary ONNX protobuf")?;
    let graph = model
        .graph
        .ok_or_else(|| anyhow!("ONNX ModelProto is missing required `graph` field"))?;
    lower_onnx_graph(&graph, canonical_base)
}

struct LowerCtx {
    mlir: String,
    store: TensorStore,
    base_dir: Option<PathBuf>,
    types: HashMap<String, TensorType>,
    hint_types: HashMap<String, TensorType>,
    ssa_names: HashMap<String, String>,
    used_ssa: HashSet<String>,
    const_ints: HashMap<String, Vec<i64>>,
    const_floats: HashMap<String, Vec<f64>>,
    tmp_counter: usize,
}

impl LowerCtx {
    fn new(base_dir: Option<PathBuf>) -> Self {
        Self {
            mlir: String::new(),
            store: TensorStore::new(),
            base_dir,
            types: HashMap::new(),
            hint_types: HashMap::new(),
            ssa_names: HashMap::new(),
            used_ssa: HashSet::new(),
            const_ints: HashMap::new(),
            const_floats: HashMap::new(),
            tmp_counter: 0,
        }
    }

    fn fresh_tmp(&mut self, prefix: &str) -> String {
        loop {
            let cand = format!("{prefix}_{}", self.tmp_counter);
            self.tmp_counter += 1;
            if self.used_ssa.insert(cand.clone()) {
                return cand;
            }
        }
    }

    fn bind_ssa(&mut self, orig: &str) -> String {
        if let Some(existing) = self.ssa_names.get(orig) {
            return existing.clone();
        }
        let mut base = sanitize_name(orig);
        if base.is_empty()
            || !base
                .as_bytes()
                .first()
                .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
        {
            base = format!("v_{base}");
        }
        let mut cand = base.clone();
        let mut suffix = 1usize;
        while !self.used_ssa.insert(cand.clone()) {
            cand = format!("{base}_{suffix}");
            suffix += 1;
        }
        self.ssa_names.insert(orig.to_string(), cand.clone());
        cand
    }

    fn ssa_of(&self, orig: &str) -> Result<String> {
        self.ssa_names
            .get(orig)
            .cloned()
            .ok_or_else(|| anyhow!("ONNX graph references undefined value `{orig}`"))
    }

    fn type_of(&self, orig: &str) -> Result<TensorType> {
        self.types
            .get(orig)
            .cloned()
            .ok_or_else(|| anyhow!("Missing inferred type for ONNX value `{orig}`"))
    }

    fn record_scalar_float(&mut self, name: &str, entry: &TensorEntry) {
        let val = match &entry.backing {
            TensorBacking::F32Data(v) if v.len() <= 16 => {
                Some(v.iter().map(|&x| f64::from(x)).collect())
            }
            TensorBacking::InMemory(raw) if entry.ty.dtype == DType::F64 && raw.len() <= 128 => {
                Some(
                    raw.as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| f64::from_le_bytes(*c))
                        .collect(),
                )
            }
            TensorBacking::ExternalFile {
                path,
                offset,
                length,
            } if entry.ty.dtype == DType::F32 && *length <= 64 => {
                TensorStore::read_external_slice(path, *offset, *length)
                    .ok()
                    .map(|raw| {
                        raw.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f64::from(f32::from_le_bytes(*c)))
                            .collect()
                    })
            }
            TensorBacking::ExternalFile {
                path,
                offset,
                length,
            } if entry.ty.dtype == DType::F64 && *length <= 128 => {
                TensorStore::read_external_slice(path, *offset, *length)
                    .ok()
                    .map(|raw| {
                        raw.as_chunks::<8>()
                            .0
                            .iter()
                            .map(|c| f64::from_le_bytes(*c))
                            .collect()
                    })
            }
            _ => None,
        };
        if let Some(vals) = val {
            self.const_floats.insert(name.to_string(), vals);
        }
    }

    fn emit_scalar_const(&mut self, val: f64, dtype: &DType, shape: &[Dim]) -> Result<String> {
        let name = self.fresh_tmp("c");
        let ty = TensorType::new(shape.to_vec(), dtype.clone());
        let lit = format_scalar_literal(val, dtype);
        writeln!(
            self.mlir,
            "    %{name} = stablehlo.constant dense<{lit}> : {ty}"
        )?;
        Ok(name)
    }

    fn emit_broadcast(
        &mut self,
        src_ssa: &str,
        src_ty: &TensorType,
        target_shape: &[Dim],
    ) -> Result<String> {
        if src_ty.shape == target_shape {
            return Ok(src_ssa.to_string());
        }
        let target_ty = TensorType::new(target_shape.to_vec(), src_ty.dtype.clone());
        let in_rank = src_ty.shape.len();
        let out_rank = target_shape.len();
        if in_rank > out_rank {
            let tmp = self.fresh_tmp("bc_r");
            writeln!(
                self.mlir,
                "    %{tmp} = stablehlo.reshape %{src_ssa} : ({src_ty}) -> {target_ty}"
            )?;
            return Ok(tmp);
        }
        let offset = out_rank - in_rank;
        let dims_str = (offset..out_rank)
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let tmp = self.fresh_tmp("bc");
        writeln!(
            self.mlir,
            "    %{tmp} = stablehlo.broadcast_in_dim %{src_ssa}, dims = [{dims_str}] \
             : ({src_ty}) -> {target_ty}"
        )?;
        Ok(tmp)
    }

    fn emit_broadcast_channel(
        &mut self,
        src_ssa: &str,
        src_ty: &TensorType,
        target_shape: &[Dim],
        axis: usize,
    ) -> Result<String> {
        if src_ty.shape == target_shape {
            return Ok(src_ssa.to_string());
        }
        let target_ty = TensorType::new(target_shape.to_vec(), src_ty.dtype.clone());
        let dims_str = if src_ty.shape.is_empty() {
            String::new()
        } else if src_ty.shape.len() == 1 {
            axis.to_string()
        } else {
            let offset = target_shape.len().saturating_sub(src_ty.shape.len());
            (offset..target_shape.len())
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let tmp = self.fresh_tmp("bc_ch");
        writeln!(
            self.mlir,
            "    %{tmp} = stablehlo.broadcast_in_dim %{src_ssa}, dims = [{dims_str}] \
             : ({src_ty}) -> {target_ty}"
        )?;
        Ok(tmp)
    }
}

fn format_scalar_literal(val: f64, dtype: &DType) -> String {
    if dtype.is_float() {
        let s = format!("{val}");
        if s.contains('.') || s.contains('e') || s.contains('E') {
            s
        } else {
            format!("{s}.0")
        }
    } else if *dtype == DType::I1 {
        if val != 0.0 {
            "true".to_string()
        } else {
            "false".to_string()
        }
    } else {
        format!("{}", val as i64)
    }
}

fn value_info_to_type(vi: &OnnxValueInfoProto, ctx_label: &str) -> Result<Option<TensorType>> {
    if vi.elem_type == 0 {
        return Ok(None);
    }
    let dtype = onnx_dtype_to_ir(vi.elem_type)
        .map_err(|e| anyhow!("ONNX {ctx_label} `{}`: {e}", vi.name))?;
    let Some(raw_dims) = &vi.dims else {
        return Ok(None);
    };
    let mut dims = Vec::with_capacity(raw_dims.len());
    let mut static_vals = Vec::new();
    for d in raw_dims {
        match d {
            OnnxDim::Value(v) => {
                if *v < 0 {
                    dims.push(Dim::Dynamic);
                } else {
                    static_vals.push(*v);
                    dims.push(Dim::Static(*v));
                }
            }
            OnnxDim::Param(s) if !s.is_empty() => dims.push(Dim::Dynamic),
            _ => dims.push(Dim::Dynamic),
        }
    }
    if static_vals.len() == dims.len() {
        let _ = validate_static_dims(&static_vals, &format!("{ctx_label} `{}`", vi.name))?;
    }
    Ok(Some(TensorType::new(dims, dtype)))
}

fn validate_ir_shape(shape: &[Dim], context: &str) -> Result<()> {
    let static_dims: Vec<i64> = shape
        .iter()
        .filter_map(|d| match d {
            Dim::Static(n) => Some(*n),
            _ => None,
        })
        .collect();
    if static_dims.len() == shape.len() {
        let _ = validate_static_dims(&static_dims, context)?;
    }
    Ok(())
}

fn static_dims_of(shape: &[Dim]) -> Option<Vec<i64>> {
    let mut out = Vec::with_capacity(shape.len());
    for d in shape {
        match d {
            Dim::Static(n) => out.push(*n),
            _ => return None,
        }
    }
    Some(out)
}

fn broadcast_shapes(a: &[Dim], b: &[Dim]) -> Vec<Dim> {
    let max_rank = a.len().max(b.len());
    let mut out = Vec::with_capacity(max_rank);
    for i in 0..max_rank {
        let da = if i < max_rank - a.len() {
            Dim::Static(1)
        } else {
            a[i - (max_rank - a.len())].clone()
        };
        let db = if i < max_rank - b.len() {
            Dim::Static(1)
        } else {
            b[i - (max_rank - b.len())].clone()
        };
        let merged = match (da, db) {
            (Dim::Static(1), other) | (other, Dim::Static(1)) => other,
            (Dim::Static(x), Dim::Static(y)) => Dim::Static(x.max(y)),
            (Dim::Dynamic, _) | (_, Dim::Dynamic) => Dim::Dynamic,
            (lhs, _) => lhs,
        };
        out.push(merged);
    }
    out
}

fn norm_axis(raw: i64, rank: usize) -> usize {
    let r = rank.max(1) as i64;
    let a = if raw < 0 { r + raw } else { raw };
    a.clamp(0, r - 1) as usize
}

fn checked_axis(raw: i64, rank: usize, op: &str, idx: usize) -> Result<usize> {
    if rank == 0 {
        bail!("ONNX {op} node {idx} has invalid axis {raw} for 0-D scalar tensor");
    }
    let rank_i128 = rank as i128;
    let raw_i128 = i128::from(raw);
    let normalized = if raw_i128 < 0 {
        rank_i128 + raw_i128
    } else {
        raw_i128
    };
    if normalized < 0 || normalized >= rank_i128 {
        bail!(
            "ONNX {op} node {idx} axis {raw} is out of bounds for rank {rank} \
             (expected [{}, {}])",
            -rank_i128,
            rank_i128 - 1,
        );
    }
    Ok(normalized as usize)
}

fn attr_i64(node: &OnnxNodeProto, name: &str) -> Option<i64> {
    node.attribute
        .iter()
        .find(|a| a.name == name)
        .and_then(|a| a.i)
}

fn attr_f32(node: &OnnxNodeProto, name: &str) -> Option<f32> {
    node.attribute
        .iter()
        .find(|a| a.name == name)
        .and_then(|a| a.f)
}

fn attr_ints<'a>(node: &'a OnnxNodeProto, name: &str) -> Option<&'a [i64]> {
    node.attribute
        .iter()
        .find(|a| a.name == name && !a.ints.is_empty())
        .map(|a| a.ints.as_slice())
}

fn attr_str(node: &OnnxNodeProto, name: &str) -> Option<String> {
    node.attribute
        .iter()
        .find(|a| a.name == name)
        .and_then(|a| a.s.as_ref())
        .map(|b| String::from_utf8_lossy(b).into_owned())
}

fn attr_tensor<'a>(node: &'a OnnxNodeProto, name: &str) -> Option<&'a OnnxTensorProto> {
    node.attribute
        .iter()
        .find(|a| a.name == name)
        .and_then(|a| a.t.as_ref())
}

fn lower_onnx_graph(graph: &OnnxGraphProto, base_dir: Option<PathBuf>) -> Result<Module> {
    let mut ctx = LowerCtx::new(base_dir);
    let mod_name = {
        let s = sanitize_name(&graph.name);
        if s.is_empty() {
            "onnx_model".to_string()
        } else {
            s
        }
    };

    for vi in &graph.value_info {
        if let Some(ty) = value_info_to_type(vi, "value_info")? {
            ctx.hint_types.insert(vi.name.clone(), ty);
        }
    }
    for vi in &graph.output {
        if let Some(ty) = value_info_to_type(vi, "output")? {
            ctx.hint_types.insert(vi.name.clone(), ty);
        }
    }

    let init_names: HashSet<&str> = graph.initializer.iter().map(|t| t.name.as_str()).collect();
    let mut fn_args = Vec::new();
    for inp in &graph.input {
        if init_names.contains(inp.name.as_str()) {
            continue;
        }
        let ty = value_info_to_type(inp, "input")?
            .ok_or_else(|| anyhow!("ONNX graph input `{}` missing tensor type/shape", inp.name))?;
        let ssa = ctx.bind_ssa(&inp.name);
        ctx.types.insert(inp.name.clone(), ty.clone());
        fn_args.push(format!("%{ssa}: {ty}"));
    }

    // Emit initializers into body buffer first (we assemble func header after lowering so
    // graph output types inferred from nodes are guaranteed to be known).
    for init in &graph.initializer {
        let ssa = ctx.bind_ssa(&init.name);
        let (entry, ints) =
            decode_tensor_entry_with_base_dir(init, ssa.clone(), ctx.base_dir.as_deref())?;
        let ty = entry.ty.clone();
        ctx.record_scalar_float(&init.name, &entry);
        if let Some(iv) = ints {
            ctx.const_ints.insert(init.name.clone(), iv);
        }
        ctx.store
            .try_insert(entry)
            .context("ONNX initializer exceeds TensorStore memory budget")?;
        ctx.types.insert(init.name.clone(), ty.clone());
        writeln!(
            ctx.mlir,
            "    %{ssa} = stablehlo.constant dense_resource<{ssa}> : {ty}"
        )?;
    }

    for (idx, node) in graph.node.iter().enumerate() {
        lower_node(&mut ctx, node, idx)?;
    }

    if graph.output.is_empty() {
        bail!("ONNX graph must have at least one output");
    }
    let mut ret_ssas = Vec::with_capacity(graph.output.len());
    let mut ret_tys = Vec::with_capacity(graph.output.len());
    for out in &graph.output {
        let ssa = ctx.ssa_of(&out.name)?;
        let ty = ctx
            .types
            .get(&out.name)
            .or_else(|| ctx.hint_types.get(&out.name))
            .cloned()
            .ok_or_else(|| anyhow!("ONNX graph output `{}` has unknown type", out.name))?;
        ret_ssas.push(format!("%{ssa}"));
        ret_tys.push(ty.to_string());
    }

    let ret_sig = if ret_tys.len() == 1 {
        ret_tys[0].clone()
    } else {
        format!("({})", ret_tys.join(", "))
    };

    let mut full_mlir = String::with_capacity(ctx.mlir.len() + 256);
    writeln!(full_mlir, "module @{mod_name} {{")?;
    writeln!(
        full_mlir,
        "  func.func @main({}) -> {ret_sig} {{",
        fn_args.join(", ")
    )?;
    full_mlir.push_str(&ctx.mlir);
    writeln!(
        full_mlir,
        "    func.return {} : {}",
        ret_ssas.join(", "),
        ret_tys.join(", ")
    )?;
    writeln!(full_mlir, "  }}")?;
    writeln!(full_mlir, "}}")?;

    let mut module = parse_mlir(&full_mlir).context("Failed to parse imported binary ONNX MLIR")?;
    module.tensor_store = ctx.store;
    module
        .verify_strict()
        .map_err(|e| anyhow!("Imported binary ONNX module failed strict IR verification: {e}"))?;
    Ok(module)
}

fn lower_node(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    match node.op_type.as_str() {
        "Constant" => lower_constant(ctx, node, idx),
        "ConstantOfShape" => lower_constant_of_shape(ctx, node, idx),
        "Shape" => lower_shape(ctx, node, idx),
        "Cast" => lower_cast(ctx, node, idx),
        "Split" => lower_split(ctx, node, idx),
        "Expand" => lower_expand(ctx, node, idx),
        "LayerNormalization" => lower_layer_norm(ctx, node, idx),
        "BatchNormalization" => lower_batch_norm(ctx, node, idx),
        "QuantizeLinear" => lower_quantize_linear(ctx, node, idx),
        "DequantizeLinear" => lower_dequantize_linear(ctx, node, idx),
        "Gelu" => lower_gelu(ctx, node, idx),
        "Erf" => lower_erf(ctx, node, idx),
        "Range" => lower_range(ctx, node, idx),
        "MatMul" | "Gemm" => lower_matmul_or_gemm(ctx, node, idx),
        "Add" | "Sub" | "Mul" | "Div" | "Max" | "Min" | "Pow" => lower_binary(ctx, node, idx),
        "Relu" => lower_relu(ctx, node, idx),
        "Tanh" | "Exp" | "Log" | "Sqrt" | "Rsqrt" | "Sigmoid" | "Sin" | "Cos" | "Abs" | "Neg" => {
            lower_unary(ctx, node, idx)
        }
        "Reciprocal" => lower_reciprocal(ctx, node, idx),
        "Clip" => lower_clip(ctx, node, idx),
        "Gather" => lower_gather(ctx, node, idx),
        "Concat" => lower_concat(ctx, node, idx),
        "Where" => lower_where(ctx, node, idx),
        "ReduceSum" | "ReduceMax" | "ReduceMin" | "ReduceProd" | "ReduceMean" => {
            lower_reduce(ctx, node, idx)
        }
        "Reshape" | "Unsqueeze" | "Squeeze" | "Flatten" => lower_shape_view(ctx, node, idx),
        "Transpose" => lower_transpose(ctx, node, idx),
        "Conv" => lower_conv(ctx, node, idx),
        "Softmax" => lower_softmax(ctx, node, idx),
        "Slice" | "slice" => lower_slice(ctx, node, idx),
        "Pad" | "pad" => lower_pad(ctx, node, idx),
        "Tile" => lower_tile(ctx, node, idx),
        "TopK" => lower_topk(ctx, node, idx),
        "Einsum" => lower_einsum(ctx, node, idx),
        "BroadcastInDim" | "broadcast_in_dim" => lower_broadcast_in_dim(ctx, node, idx),
        "ScatterElements" | "ScatterND" | "scatter" => lower_scatter(ctx, node, idx),
        "Identity" | "Dropout" => lower_identity(ctx, node, idx),
        s if s.starts_with("castforge.") => lower_castforge_op(ctx, node, idx),
        other => bail!(
            "Unsupported ONNX op_type `{other}` at node {idx} (`{}`)",
            node.name
        ),
    }
}

fn first_output(node: &OnnxNodeProto, idx: usize) -> Result<&str> {
    node.output
        .first()
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("ONNX {} node {idx} missing output", node.op_type))
}

fn input_at<'a>(node: &'a OnnxNodeProto, pos: usize, label: &str) -> Result<&'a str> {
    node.input
        .get(pos)
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("ONNX {} missing input `{label}`", node.op_type))
}

fn optional_input(node: &OnnxNodeProto, pos: usize) -> Option<&str> {
    node.input
        .get(pos)
        .map(String::as_str)
        .filter(|s| !s.is_empty())
}

fn lower_constant(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    if let Some(tp) = attr_tensor(node, "value") {
        let (entry, ints) =
            decode_tensor_entry_with_base_dir(tp, out_ssa.clone(), ctx.base_dir.as_deref())?;
        let ty = entry.ty.clone();
        ctx.record_scalar_float(out_orig, &entry);
        if let Some(iv) = ints {
            ctx.const_ints.insert(out_orig.to_string(), iv);
        }
        ctx.store
            .try_insert(entry)
            .context("ONNX Constant node exceeds TensorStore memory budget")?;
        ctx.types.insert(out_orig.to_string(), ty.clone());
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.constant dense_resource<{out_ssa}> : {ty}"
        )?;
        return Ok(());
    }
    if let Some(v) = attr_f32(node, "value_float") {
        let ty = TensorType::new(Vec::new(), DType::F32);
        let entry = TensorEntry::from_f32(out_ssa.clone(), ty.clone(), vec![v]);
        ctx.const_floats
            .insert(out_orig.to_string(), vec![f64::from(v)]);
        ctx.store
            .try_insert(entry)
            .context("ONNX Constant node exceeds TensorStore memory budget")?;
        ctx.types.insert(out_orig.to_string(), ty.clone());
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.constant dense_resource<{out_ssa}> : {ty}"
        )?;
        return Ok(());
    }
    if let Some(v) = attr_i64(node, "value_int") {
        let ty = TensorType::new(Vec::new(), DType::I64);
        let entry = TensorEntry {
            name: out_ssa.clone(),
            ty: ty.clone(),
            backing: TensorBacking::InMemory(v.to_le_bytes().to_vec()),
        };
        ctx.const_ints.insert(out_orig.to_string(), vec![v]);
        ctx.store
            .try_insert(entry)
            .context("ONNX Constant node exceeds TensorStore memory budget")?;
        ctx.types.insert(out_orig.to_string(), ty.clone());
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.constant dense_resource<{out_ssa}> : {ty}"
        )?;
        return Ok(());
    }
    if let Some(ints) = attr_ints(node, "value_ints") {
        let ty = TensorType::static_shape(&[ints.len() as i64], DType::I64);
        let mut raw = Vec::with_capacity(ints.len() * 8);
        for &v in ints {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let entry = TensorEntry {
            name: out_ssa.clone(),
            ty: ty.clone(),
            backing: TensorBacking::InMemory(raw),
        };
        ctx.const_ints.insert(out_orig.to_string(), ints.to_vec());
        ctx.store
            .try_insert(entry)
            .context("ONNX Constant node exceeds TensorStore memory budget")?;
        ctx.types.insert(out_orig.to_string(), ty.clone());
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.constant dense_resource<{out_ssa}> : {ty}"
        )?;
        return Ok(());
    }
    if let Some(attr) = node.attribute.iter().find(|a| a.name == "value_floats") {
        let ty = TensorType::static_shape(&[attr.floats.len() as i64], DType::F32);
        let entry = TensorEntry::from_f32(out_ssa.clone(), ty.clone(), attr.floats.clone());
        ctx.store
            .try_insert(entry)
            .context("ONNX Constant node exceeds TensorStore memory budget")?;
        ctx.types.insert(out_orig.to_string(), ty.clone());
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.constant dense_resource<{out_ssa}> : {ty}"
        )?;
        return Ok(());
    }
    bail!("ONNX Constant node {idx} missing supported value attribute")
}

fn lower_constant_of_shape(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let shape_in = input_at(node, 0, "input")?;

    let (fill_dtype, fill_val_f64) = if let Some(tp) = attr_tensor(node, "value") {
        let (entry, ints) =
            decode_tensor_entry_with_base_dir(tp, format!("cos_{idx}"), ctx.base_dir.as_deref())?;
        let val = if let Some(iv) = ints.and_then(|v| v.first().copied()) {
            iv as f64
        } else if let Some(fv) = entry.as_f32_slice().and_then(|s| s.first().copied()) {
            f64::from(fv)
        } else if let TensorBacking::ExternalFile {
            path,
            offset,
            length,
        } = &entry.backing
        {
            if *length > 0 && *length <= 8 {
                let raw = TensorStore::read_external_slice(path, *offset, *length).with_context(
                    || {
                        format!(
                            "Failed to read external ConstantOfShape scalar from `{}`",
                            path.display()
                        )
                    },
                )?;
                decode_scalar_raw_to_f64(&raw, &entry.ty.dtype).unwrap_or(0.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        (entry.ty.dtype, val)
    } else {
        (DType::F32, 0.0)
    };

    let out_shape = if let Some(dims) = ctx.const_ints.get(shape_in) {
        let _ = validate_static_dims(dims, &format!("ConstantOfShape node {idx}"))?;
        dims.iter().copied().map(Dim::Static).collect()
    } else if let Some(hint) = ctx.hint_types.get(out_orig) {
        hint.shape.clone()
    } else {
        vec![Dim::Static(1)]
    };

    let out_ty = TensorType::new(out_shape, fill_dtype.clone());
    let lit = format_scalar_literal(fill_val_f64, &fill_dtype);
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.constant dense<{lit}> : {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_shape(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "data")?;
    let in0_ty = ctx.type_of(in0)?;
    let rank = in0_ty.shape.len() as i64;
    let start = attr_i64(node, "start")
        .map(|s| {
            if s < 0 {
                (rank + s).max(0)
            } else {
                s.min(rank)
            }
        })
        .unwrap_or(0) as usize;
    let end = attr_i64(node, "end")
        .map(|e| {
            if e < 0 {
                (rank + e).max(0)
            } else {
                e.min(rank)
            }
        })
        .unwrap_or(rank) as usize;
    let slice_dims = if start <= end {
        &in0_ty.shape[start..end]
    } else {
        &[]
    };
    let out_len = slice_dims.len() as i64;
    let out_ty = TensorType::static_shape(&[out_len], DType::I64);

    if let Some(static_vals) = static_dims_of(slice_dims) {
        let mut raw = Vec::with_capacity(static_vals.len() * 8);
        for &d in &static_vals {
            raw.extend_from_slice(&d.to_le_bytes());
        }
        ctx.const_ints.insert(out_orig.to_string(), static_vals);
        ctx.store
            .try_insert(TensorEntry {
                name: out_ssa.clone(),
                ty: out_ty.clone(),
                backing: TensorBacking::InMemory(raw),
            })
            .context("ONNX Shape node exceeds TensorStore memory budget")?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.constant dense_resource<{out_ssa}> : {out_ty}"
        )?;
    } else {
        let in0_ssa = ctx.ssa_of(in0)?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = \"castforge.shape\"(%{in0_ssa}) : ({in0_ty}) -> {out_ty}"
        )?;
    }
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_cast(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "input")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let to_code = attr_i64(node, "to")
        .ok_or_else(|| anyhow!("ONNX Cast node {idx} missing `to` attribute"))?;
    let dst_dtype = onnx_dtype_to_ir(to_code as i32)?;
    let out_ty = TensorType::new(in0_ty.shape.clone(), dst_dtype);
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.convert %{in0_ssa} : ({in0_ty}) -> {out_ty}"
    )?;
    if let Some(ints) = ctx.const_ints.get(in0).cloned() {
        ctx.const_ints.insert(out_orig.to_string(), ints);
    }
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_split(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let in0 = input_at(node, 0, "input")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let rank = in0_ty.shape.len();
    let axis = norm_axis(attr_i64(node, "axis").unwrap_or(0), rank);
    let num_outputs = node.output.len();
    if num_outputs == 0 {
        bail!("ONNX Split node {idx} has no outputs");
    }

    let axis_dim = match in0_ty.shape.get(axis) {
        Some(Dim::Static(d)) => *d,
        _ => bail!("ONNX Split node {idx} requires static dimension along axis {axis}"),
    };
    if axis_dim < 0 {
        bail!("ONNX Split node {idx} has negative axis dimension {axis_dim}");
    }

    let splits: Vec<i64> = if let Some(sp_in) = optional_input(node, 1)
        && let Some(vals) = ctx.const_ints.get(sp_in)
    {
        vals.clone()
    } else if let Some(vals) = attr_ints(node, "split") {
        vals.to_vec()
    } else {
        let n = if let Some(v) = attr_i64(node, "num_outputs") {
            if v <= 0 {
                bail!("ONNX Split node {idx} has invalid non-positive num_outputs={v}");
            }
            let attr_n = usize::try_from(v).map_err(|_| {
                anyhow!("ONNX Split node {idx} num_outputs={v} exceeds platform address size")
            })?;
            if attr_n != num_outputs {
                bail!(
                    "ONNX Split node {idx} num_outputs={v} does not match output count \
                     ({num_outputs})"
                );
            }
            attr_n
        } else {
            num_outputs
        };
        let n_u64 = u64::try_from(n)
            .map_err(|_| anyhow!("ONNX Split node {idx} output count ({n}) exceeds u64::MAX"))?;
        let axis_u64 = u64::try_from(axis_dim)
            .map_err(|_| anyhow!("ONNX Split node {idx} has negative axis dimension {axis_dim}"))?;
        let chunk = i64::try_from(axis_u64.div_ceil(n_u64))
            .map_err(|_| anyhow!("ONNX Split node {idx} chunk size exceeds i64::MAX"))?;
        let mut s = Vec::with_capacity(n);
        let mut rem = axis_dim;
        for _ in 0..n {
            let cur = rem.min(chunk);
            s.push(cur);
            rem -= cur;
        }
        s
    };

    let mut offset = 0i64;
    for (out_idx, out_orig) in node.output.iter().enumerate() {
        let len = splits
            .get(out_idx)
            .copied()
            .ok_or_else(|| anyhow!("ONNX Split node {idx} split count mismatch"))?;
        let mut out_shape = in0_ty.shape.clone();
        out_shape[axis] = Dim::Static(len);
        let out_ty = TensorType::new(out_shape, in0_ty.dtype.clone());
        if out_orig.is_empty() {
            offset += len;
            continue;
        }
        let out_ssa = ctx.bind_ssa(out_orig);
        let mut starts = vec![0i64; rank];
        let mut limits = Vec::with_capacity(rank);
        for (d_idx, d) in in0_ty.shape.iter().enumerate() {
            match d {
                Dim::Static(n) => limits.push(*n),
                _ => bail!("ONNX Split node {idx} requires static input shape at axis {d_idx}"),
            }
        }
        starts[axis] = offset;
        limits[axis] = offset + len;
        let strides = vec![1i64; rank];
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.slice %{in0_ssa} \
             {{start_indices = [{}], limit_indices = [{}], strides = [{}]}} \
             : ({in0_ty}) -> {out_ty}",
            fmt_i64_list(&starts),
            fmt_i64_list(&limits),
            fmt_i64_list(&strides),
        )?;
        ctx.types.insert(out_orig.clone(), out_ty);
        offset += len;
    }
    Ok(())
}

fn lower_expand(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "input")?;
    let shape_in = input_at(node, 1, "shape")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;

    let out_shape = if let Some(target) = ctx.const_ints.get(shape_in) {
        let target_dims: Vec<Dim> = target.iter().copied().map(Dim::Static).collect();
        broadcast_shapes(&in0_ty.shape, &target_dims)
    } else if let Some(hint) = ctx.hint_types.get(out_orig) {
        hint.shape.clone()
    } else {
        in0_ty.shape.clone()
    };
    validate_ir_shape(&out_shape, &format!("Expand node {idx}"))?;
    let out_ty = TensorType::new(out_shape.clone(), in0_ty.dtype.clone());

    let in_rank = in0_ty.shape.len();
    let out_rank = out_shape.len();
    if in_rank > out_rank {
        bail!("ONNX Expand node {idx} cannot shrink rank from {in_rank} to {out_rank}");
    }
    let offset = out_rank - in_rank;
    let dims_str = (offset..out_rank)
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.broadcast_in_dim %{in0_ssa}, dims = [{dims_str}] \
         : ({in0_ty}) -> {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_layer_norm(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "X")?;
    let scale_name = input_at(node, 1, "Scale")?;
    let bias_opt = optional_input(node, 2);

    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let scale_ssa = ctx.ssa_of(scale_name)?;
    let scale_ty = ctx.type_of(scale_name)?;
    let dtype = x_ty.dtype.clone();
    let rank = x_ty.shape.len();
    let axis = norm_axis(attr_i64(node, "axis").unwrap_or(-1), rank);
    let eps = f64::from(attr_f32(node, "epsilon").unwrap_or(1e-5));

    let norm_axes: Vec<usize> = (axis..rank).collect();
    let mut norm_elems: i64 = 1;
    for &a in &norm_axes {
        if let Some(Dim::Static(d)) = x_ty.shape.get(a) {
            norm_elems = norm_elems.saturating_mul((*d).max(1));
        }
    }
    let reduced_shape: Vec<Dim> = x_ty.shape[..axis].to_vec();
    let reduced_ty = TensorType::new(reduced_shape.clone(), dtype.clone());
    let keep_shape: Vec<Dim> = x_ty
        .shape
        .iter()
        .enumerate()
        .map(|(i, d)| if i >= axis { Dim::Static(1) } else { d.clone() })
        .collect();
    let keep_ty = TensorType::new(keep_shape, dtype.clone());
    let scalar_ty = TensorType::new(Vec::new(), dtype.clone());
    let axes_str = norm_axes
        .iter()
        .map(|a| a.to_string())
        .collect::<Vec<_>>()
        .join(", ");

    let zero = ctx.emit_scalar_const(0.0, &dtype, &[])?;
    let inv_n = ctx.emit_scalar_const(1.0 / (norm_elems.max(1) as f64), &dtype, &reduced_shape)?;
    let eps_c = ctx.emit_scalar_const(eps, &dtype, &reduced_shape)?;

    let sum_ssa = ctx.fresh_tmp("ln_sum");
    writeln!(
        ctx.mlir,
        "    %{sum_ssa} = stablehlo.reduce %{x_ssa}, %{zero} \
         {{dimensions = [{axes_str}], reducer = \"stablehlo.add\"}} \
         : ({x_ty}, {scalar_ty}) -> {reduced_ty}"
    )?;
    let mean_ssa = ctx.fresh_tmp("ln_mean");
    writeln!(
        ctx.mlir,
        "    %{mean_ssa} = stablehlo.multiply %{sum_ssa}, %{inv_n} : {reduced_ty}"
    )?;
    let keep_dims: String = (0..axis)
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let mean_bc = ctx.fresh_tmp("ln_mean_bc");
    writeln!(
        ctx.mlir,
        "    %{mean_bc} = stablehlo.broadcast_in_dim %{mean_ssa}, dims = [{keep_dims}] \
         : ({reduced_ty}) -> {x_ty}"
    )?;
    let diff = ctx.fresh_tmp("ln_diff");
    writeln!(
        ctx.mlir,
        "    %{diff} = stablehlo.subtract %{x_ssa}, %{mean_bc} : {x_ty}"
    )?;
    let sq = ctx.fresh_tmp("ln_sq");
    writeln!(
        ctx.mlir,
        "    %{sq} = stablehlo.multiply %{diff}, %{diff} : {x_ty}"
    )?;
    let var_sum = ctx.fresh_tmp("ln_vsum");
    writeln!(
        ctx.mlir,
        "    %{var_sum} = stablehlo.reduce %{sq}, %{zero} \
         {{dimensions = [{axes_str}], reducer = \"stablehlo.add\"}} \
         : ({x_ty}, {scalar_ty}) -> {reduced_ty}"
    )?;
    let var = ctx.fresh_tmp("ln_var");
    writeln!(
        ctx.mlir,
        "    %{var} = stablehlo.multiply %{var_sum}, %{inv_n} : {reduced_ty}"
    )?;
    let var_eps = ctx.fresh_tmp("ln_veps");
    writeln!(
        ctx.mlir,
        "    %{var_eps} = stablehlo.add %{var}, %{eps_c} : {reduced_ty}"
    )?;
    let inv_std = ctx.fresh_tmp("ln_rstd");
    writeln!(
        ctx.mlir,
        "    %{inv_std} = stablehlo.rsqrt %{var_eps} : {reduced_ty}"
    )?;
    let inv_std_bc = ctx.fresh_tmp("ln_rstd_bc");
    writeln!(
        ctx.mlir,
        "    %{inv_std_bc} = stablehlo.broadcast_in_dim %{inv_std}, dims = [{keep_dims}] \
         : ({reduced_ty}) -> {x_ty}"
    )?;
    let norm = ctx.fresh_tmp("ln_norm");
    writeln!(
        ctx.mlir,
        "    %{norm} = stablehlo.multiply %{diff}, %{inv_std_bc} : {x_ty}"
    )?;

    let scale_bc = ctx.emit_broadcast(&scale_ssa, &scale_ty, &x_ty.shape)?;
    if let Some(bias_name) = bias_opt {
        let bias_ssa = ctx.ssa_of(bias_name)?;
        let bias_ty = ctx.type_of(bias_name)?;
        let bias_bc = ctx.emit_broadcast(&bias_ssa, &bias_ty, &x_ty.shape)?;
        let scaled = ctx.fresh_tmp("ln_scaled");
        writeln!(
            ctx.mlir,
            "    %{scaled} = stablehlo.multiply %{norm}, %{scale_bc} : {x_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.add %{scaled}, %{bias_bc} : {x_ty}"
        )?;
    } else {
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.multiply %{norm}, %{scale_bc} : {x_ty}"
        )?;
    }
    ctx.types.insert(out_orig.to_string(), x_ty);

    // Optional outputs: Mean (index 1) and InvStdDev (index 2)
    if let Some(mean_out) = node.output.get(1).filter(|s| !s.is_empty()) {
        let ssa = ctx.bind_ssa(mean_out);
        writeln!(
            ctx.mlir,
            "    %{ssa} = stablehlo.reshape %{mean_ssa} : ({reduced_ty}) -> {keep_ty}"
        )?;
        ctx.types.insert(mean_out.clone(), keep_ty.clone());
    }
    if let Some(rstd_out) = node.output.get(2).filter(|s| !s.is_empty()) {
        let ssa = ctx.bind_ssa(rstd_out);
        writeln!(
            ctx.mlir,
            "    %{ssa} = stablehlo.reshape %{inv_std} : ({reduced_ty}) -> {keep_ty}"
        )?;
        ctx.types.insert(rstd_out.clone(), keep_ty);
    }
    Ok(())
}

fn lower_batch_norm(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "X")?;
    let scale_name = input_at(node, 1, "scale")?;
    let bias_name = input_at(node, 2, "B")?;
    let mean_name = input_at(node, 3, "input_mean")?;
    let var_name = input_at(node, 4, "input_var")?;

    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let scale_ssa = ctx.ssa_of(scale_name)?;
    let scale_ty = ctx.type_of(scale_name)?;
    let bias_ssa = ctx.ssa_of(bias_name)?;
    let bias_ty = ctx.type_of(bias_name)?;
    let mean_ssa = ctx.ssa_of(mean_name)?;
    let mean_ty = ctx.type_of(mean_name)?;
    let var_ssa = ctx.ssa_of(var_name)?;
    let var_ty = ctx.type_of(var_name)?;

    let eps = f64::from(attr_f32(node, "epsilon").unwrap_or(1e-5));
    let ch_axis = if x_ty.shape.len() >= 2 { 1 } else { 0 };
    let mean_bc = ctx.emit_broadcast_channel(&mean_ssa, &mean_ty, &x_ty.shape, ch_axis)?;
    let var_bc = ctx.emit_broadcast_channel(&var_ssa, &var_ty, &x_ty.shape, ch_axis)?;
    let scale_bc = ctx.emit_broadcast_channel(&scale_ssa, &scale_ty, &x_ty.shape, ch_axis)?;
    let bias_bc = ctx.emit_broadcast_channel(&bias_ssa, &bias_ty, &x_ty.shape, ch_axis)?;
    let eps_c = ctx.emit_scalar_const(eps, &x_ty.dtype, &x_ty.shape)?;

    let diff = ctx.fresh_tmp("bn_diff");
    let var_eps = ctx.fresh_tmp("bn_veps");
    let rstd = ctx.fresh_tmp("bn_rstd");
    let norm = ctx.fresh_tmp("bn_norm");
    let scaled = ctx.fresh_tmp("bn_scaled");
    writeln!(
        ctx.mlir,
        "    %{diff} = stablehlo.subtract %{x_ssa}, %{mean_bc} : {x_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{var_eps} = stablehlo.add %{var_bc}, %{eps_c} : {x_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{rstd} = stablehlo.rsqrt %{var_eps} : {x_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{norm} = stablehlo.multiply %{diff}, %{rstd} : {x_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{scaled} = stablehlo.multiply %{norm}, %{scale_bc} : {x_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.add %{scaled}, %{bias_bc} : {x_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), x_ty);
    Ok(())
}

fn lower_quantize_linear(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "x")?;
    let scale_name = input_at(node, 1, "y_scale")?;
    let zp_opt = optional_input(node, 2);

    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    if !x_ty.dtype.is_float() {
        bail!(
            "ONNX QuantizeLinear node {idx} requires floating-point input, got {}",
            x_ty.dtype
        );
    }
    if attr_i64(node, "block_size").unwrap_or(0) != 0 {
        bail!("ONNX QuantizeLinear node {idx} does not support blocked quantization");
    }
    let scale_ssa = ctx.ssa_of(scale_name)?;
    let scale_ty = ctx.type_of(scale_name)?;
    if scale_ty.dtype != x_ty.dtype {
        bail!(
            "ONNX QuantizeLinear node {idx} scale dtype {} does not match input dtype {}",
            scale_ty.dtype,
            x_ty.dtype
        );
    }
    let axis = norm_axis(attr_i64(node, "axis").unwrap_or(1), x_ty.shape.len());
    validate_quant_param_shape(&scale_ty.shape, &x_ty.shape, axis, "y_scale", idx)?;
    let scale_bc = ctx.emit_broadcast_channel(&scale_ssa, &scale_ty, &x_ty.shape, axis)?;

    let out_dtype = if let Some(hint) = ctx.hint_types.get(out_orig) {
        hint.dtype.clone()
    } else if let Some(zp_name) = zp_opt {
        ctx.type_of(zp_name)?.dtype
    } else {
        DType::U8
    };
    let (q_min, q_max) = match out_dtype {
        DType::U8 => (0.0, 255.0),
        DType::I8 => (-128.0, 127.0),
        DType::U16 => (0.0, 65535.0),
        DType::I16 => (-32768.0, 32767.0),
        other => bail!("ONNX QuantizeLinear node {idx} unsupported output dtype {other}"),
    };
    let out_ty = TensorType::new(x_ty.shape.clone(), out_dtype.clone());

    let scaled = ctx.fresh_tmp("ql_div");
    writeln!(
        ctx.mlir,
        "    %{scaled} = stablehlo.divide %{x_ssa}, %{scale_bc} : {x_ty}"
    )?;
    let shifted = if let Some(zp_name) = zp_opt {
        let zp_ssa = ctx.ssa_of(zp_name)?;
        let zp_ty = ctx.type_of(zp_name)?;
        if zp_ty.dtype != out_dtype {
            bail!(
                "ONNX QuantizeLinear node {idx} zero-point dtype {} does not match output {}",
                zp_ty.dtype,
                out_dtype
            );
        }
        validate_quant_param_shape(&zp_ty.shape, &x_ty.shape, axis, "y_zero_point", idx)?;
        let zp_f = ctx.fresh_tmp("ql_zpf");
        let zp_f_ty = TensorType::new(zp_ty.shape.clone(), x_ty.dtype.clone());
        writeln!(
            ctx.mlir,
            "    %{zp_f} = stablehlo.convert %{zp_ssa} : ({zp_ty}) -> {zp_f_ty}"
        )?;
        let zp_bc = ctx.emit_broadcast_channel(&zp_f, &zp_f_ty, &x_ty.shape, axis)?;
        let added = ctx.fresh_tmp("ql_add");
        writeln!(
            ctx.mlir,
            "    %{added} = stablehlo.add %{scaled}, %{zp_bc} : {x_ty}"
        )?;
        added
    } else {
        scaled
    };
    let lo_c = ctx.emit_scalar_const(q_min, &x_ty.dtype, &x_ty.shape)?;
    let hi_c = ctx.emit_scalar_const(q_max, &x_ty.dtype, &x_ty.shape)?;
    let clamped = ctx.fresh_tmp("ql_clamp");
    writeln!(
        ctx.mlir,
        "    %{clamped} = \"stablehlo.clamp\"(%{lo_c}, %{shifted}, %{hi_c}) \
         : ({x_ty}, {x_ty}, {x_ty}) -> {x_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.convert %{clamped} : ({x_ty}) -> {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_dequantize_linear(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "x")?;
    let scale_name = input_at(node, 1, "x_scale")?;
    let zp_opt = optional_input(node, 2);

    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let scale_ssa = ctx.ssa_of(scale_name)?;
    let scale_ty = ctx.type_of(scale_name)?;
    let out_dtype = scale_ty.dtype.clone();
    let out_ty = TensorType::new(x_ty.shape.clone(), out_dtype.clone());
    let axis = norm_axis(attr_i64(node, "axis").unwrap_or(1), x_ty.shape.len());
    let scale_bc = ctx.emit_broadcast_channel(&scale_ssa, &scale_ty, &x_ty.shape, axis)?;

    let xf = ctx.fresh_tmp("dql_f");
    writeln!(
        ctx.mlir,
        "    %{xf} = stablehlo.convert %{x_ssa} : ({x_ty}) -> {out_ty}"
    )?;
    let shifted = if let Some(zp_name) = zp_opt {
        let zp_ssa = ctx.ssa_of(zp_name)?;
        let zp_ty = ctx.type_of(zp_name)?;
        let zp_f = ctx.fresh_tmp("dql_zpf");
        let zp_f_ty = TensorType::new(zp_ty.shape.clone(), out_dtype);
        writeln!(
            ctx.mlir,
            "    %{zp_f} = stablehlo.convert %{zp_ssa} : ({zp_ty}) -> {zp_f_ty}"
        )?;
        let zp_bc = ctx.emit_broadcast_channel(&zp_f, &zp_f_ty, &x_ty.shape, axis)?;
        let sub = ctx.fresh_tmp("dql_sub");
        writeln!(
            ctx.mlir,
            "    %{sub} = stablehlo.subtract %{xf}, %{zp_bc} : {out_ty}"
        )?;
        sub
    } else {
        xf
    };
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.multiply %{shifted}, %{scale_bc} : {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_gelu(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "X")?;
    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let dtype = x_ty.dtype.clone();
    let shape = x_ty.shape.clone();

    let half = ctx.emit_scalar_const(0.5, &dtype, &shape)?;
    let one = ctx.emit_scalar_const(1.0, &dtype, &shape)?;
    let approx = attr_str(node, "approximate").unwrap_or_else(|| "none".to_string());

    let inner_act = if approx == "tanh" {
        let k = ctx.emit_scalar_const(0.7978845608, &dtype, &shape)?;
        let c = ctx.emit_scalar_const(0.044715, &dtype, &shape)?;
        let x2 = ctx.fresh_tmp("gelu_x2");
        let x3 = ctx.fresh_tmp("gelu_x3");
        let cx3 = ctx.fresh_tmp("gelu_cx3");
        let sum = ctx.fresh_tmp("gelu_sum");
        let arg = ctx.fresh_tmp("gelu_arg");
        let th = ctx.fresh_tmp("gelu_th");
        writeln!(
            ctx.mlir,
            "    %{x2} = stablehlo.multiply %{x_ssa}, %{x_ssa} : {x_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{x3} = stablehlo.multiply %{x2}, %{x_ssa} : {x_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{cx3} = stablehlo.multiply %{c}, %{x3} : {x_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{sum} = stablehlo.add %{x_ssa}, %{cx3} : {x_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{arg} = stablehlo.multiply %{k}, %{sum} : {x_ty}"
        )?;
        writeln!(ctx.mlir, "    %{th} = stablehlo.tanh %{arg} : {x_ty}")?;
        th
    } else {
        let inv_sqrt2 = ctx.emit_scalar_const(0.7071067811865475, &dtype, &shape)?;
        let scaled = ctx.fresh_tmp("gelu_sc");
        let erf = ctx.fresh_tmp("gelu_erf");
        writeln!(
            ctx.mlir,
            "    %{scaled} = stablehlo.multiply %{x_ssa}, %{inv_sqrt2} : {x_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{erf} = \"chlo.erf\"(%{scaled}) : ({x_ty}) -> {x_ty}"
        )?;
        erf
    };

    let one_plus = ctx.fresh_tmp("gelu_op");
    let half_x = ctx.fresh_tmp("gelu_hx");
    writeln!(
        ctx.mlir,
        "    %{one_plus} = stablehlo.add %{one}, %{inner_act} : {x_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{half_x} = stablehlo.multiply %{half}, %{x_ssa} : {x_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.multiply %{half_x}, %{one_plus} : {x_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), x_ty);
    Ok(())
}

fn lower_erf(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "input")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = \"chlo.erf\"(%{in0_ssa}) : ({in0_ty}) -> {in0_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), in0_ty);
    Ok(())
}

fn lower_range(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let start_name = input_at(node, 0, "start")?;
    let limit_name = input_at(node, 1, "limit")?;
    let delta_name = input_at(node, 2, "delta")?;

    let start_ssa = ctx.ssa_of(start_name)?;
    let start_ty = ctx.type_of(start_name)?;
    let delta_ssa = ctx.ssa_of(delta_name)?;
    let delta_ty = ctx.type_of(delta_name)?;
    let dtype = start_ty.dtype.clone();

    let out_len = if let Some(hint) = ctx.hint_types.get(out_orig)
        && let Some(Dim::Static(n)) = hint.shape.first()
    {
        *n
    } else if let (Some(s), Some(l), Some(d)) = (
        ctx.const_ints.get(start_name).and_then(|v| v.first()),
        ctx.const_ints.get(limit_name).and_then(|v| v.first()),
        ctx.const_ints.get(delta_name).and_then(|v| v.first()),
    ) {
        if *d == 0 {
            bail!("ONNX Range node {idx} has zero delta");
        }
        let span = l
            .checked_sub(*s)
            .ok_or_else(|| anyhow!("ONNX Range node {idx} (limit - start) overflow"))?;
        let num = span as f64 / (*d as f64);
        num.ceil().max(0.0) as i64
    } else if let (Some(s), Some(l), Some(d)) = (
        ctx.const_floats.get(start_name).and_then(|v| v.first()),
        ctx.const_floats.get(limit_name).and_then(|v| v.first()),
        ctx.const_floats.get(delta_name).and_then(|v| v.first()),
    ) {
        if *d == 0.0 {
            bail!("ONNX Range node {idx} has zero delta");
        }
        ((*l - *s) / *d).ceil().max(0.0) as i64
    } else {
        1
    };

    let _ = validate_static_dims(&[out_len], &format!("Range node {idx}"))?;
    let out_ty = TensorType::static_shape(&[out_len], dtype);
    let iota = ctx.fresh_tmp("range_iota");
    let scaled = ctx.fresh_tmp("range_sc");
    let delta_bc = ctx.emit_broadcast(&delta_ssa, &delta_ty, &out_ty.shape)?;
    let start_bc = ctx.emit_broadcast(&start_ssa, &start_ty, &out_ty.shape)?;
    writeln!(ctx.mlir, "    %{iota} = stablehlo.iota dim = 0 : {out_ty}")?;
    writeln!(
        ctx.mlir,
        "    %{scaled} = stablehlo.multiply %{iota}, %{delta_bc} : {out_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.add %{scaled}, %{start_bc} : {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_matmul_or_gemm(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let a_name = input_at(node, 0, "A")?;
    let b_name = input_at(node, 1, "B")?;
    let a_ssa = ctx.ssa_of(a_name)?;
    let b_ssa = ctx.ssa_of(b_name)?;
    let a_ty = ctx.type_of(a_name)?;
    let b_ty = ctx.type_of(b_name)?;

    let trans_a = attr_i64(node, "transA").unwrap_or(0) != 0;
    let trans_b = attr_i64(node, "transB").unwrap_or(0) != 0;
    let alpha = f64::from(attr_f32(node, "alpha").unwrap_or(1.0));
    let beta = f64::from(attr_f32(node, "beta").unwrap_or(1.0));
    let a_rank = a_ty.shape.len();
    let b_rank = b_ty.shape.len();
    let is_gemm = node.op_type == "Gemm";

    if is_gemm && (a_rank != 2 || b_rank != 2) {
        bail!("ONNX Gemm node {idx} requires 2D inputs, got ranks {a_rank} and {b_rank}");
    }

    let (lhs_c, rhs_c, batch_clause, out_shape) = if a_rank >= 3 && b_rank >= 3 && a_rank == b_rank
    {
        if a_ty.shape[..a_rank - 2] != b_ty.shape[..b_rank - 2] {
            bail!(
                "ONNX {} node {idx} does not support broadcasted batch dimensions ({:?} vs {:?})",
                node.op_type,
                &a_ty.shape[..a_rank - 2],
                &b_ty.shape[..b_rank - 2]
            );
        }
        let batch_dims: Vec<String> = (0..a_rank - 2).map(|d| d.to_string()).collect();
        let b_str = batch_dims.join(", ");
        let mut sh = a_ty.shape[..a_rank - 2].to_vec();
        sh.push(a_ty.shape[a_rank - 2].clone());
        sh.push(b_ty.shape[b_rank - 1].clone());
        (
            (a_rank - 1) as i64,
            (b_rank - 2) as i64,
            format!("batching_dims = [{b_str}] x [{b_str}], "),
            sh,
        )
    } else if a_rank >= 2 && b_rank == 2 {
        let lhs_c = if trans_a { 0 } else { (a_rank - 1) as i64 };
        let rhs_c = if trans_b { 1 } else { 0 };
        let mut sh = if trans_a && a_rank == 2 {
            vec![a_ty.shape[1].clone()]
        } else {
            a_ty.shape[..a_rank - 1].to_vec()
        };
        sh.push(if trans_b {
            b_ty.shape[0].clone()
        } else {
            b_ty.shape[1].clone()
        });
        (lhs_c, rhs_c, String::new(), sh)
    } else {
        bail!(
            "ONNX {} node {idx} unsupported input ranks {a_rank} and {b_rank} \
             (broadcast MatMul with rank mismatch is not supported)",
            node.op_type
        );
    };

    let out_ty = TensorType::new(out_shape, a_ty.dtype.clone());
    let has_c = is_gemm && optional_input(node, 2).is_some();
    let need_alpha = is_gemm && alpha != 1.0;
    let mm_target = if has_c || need_alpha {
        ctx.fresh_tmp("gemm_mm")
    } else {
        out_ssa.clone()
    };
    writeln!(
        ctx.mlir,
        "    %{mm_target} = stablehlo.dot_general %{a_ssa}, %{b_ssa}, \
         {batch_clause}contracting_dims = [{lhs_c}] x [{rhs_c}] \
         : ({a_ty}, {b_ty}) -> {out_ty}"
    )?;
    let prod_ssa = if need_alpha {
        let alpha_c = ctx.emit_scalar_const(alpha, &out_ty.dtype, &out_ty.shape)?;
        let dst = if has_c {
            ctx.fresh_tmp("gemm_scaled")
        } else {
            out_ssa.clone()
        };
        writeln!(
            ctx.mlir,
            "    %{dst} = stablehlo.multiply %{mm_target}, %{alpha_c} : {out_ty}"
        )?;
        dst
    } else {
        mm_target
    };
    if is_gemm && let Some(c_name) = optional_input(node, 2) {
        let c_ssa = ctx.ssa_of(c_name)?;
        let c_ty = ctx.type_of(c_name)?;
        let c_bc = ctx.emit_broadcast(&c_ssa, &c_ty, &out_ty.shape)?;
        let c_term = if beta != 1.0 {
            let beta_c = ctx.emit_scalar_const(beta, &out_ty.dtype, &out_ty.shape)?;
            let cb = ctx.fresh_tmp("gemm_c_scaled");
            writeln!(
                ctx.mlir,
                "    %{cb} = stablehlo.multiply %{c_bc}, %{beta_c} : {out_ty}"
            )?;
            cb
        } else {
            c_bc
        };
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.add %{prod_ssa}, %{c_term} : {out_ty}"
        )?;
    }
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_binary(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let lhs_name = input_at(node, 0, "A")?;
    let rhs_name = input_at(node, 1, "B")?;
    let lhs_ssa = ctx.ssa_of(lhs_name)?;
    let rhs_ssa = ctx.ssa_of(rhs_name)?;
    let lhs_ty = ctx.type_of(lhs_name)?;
    let rhs_ty = ctx.type_of(rhs_name)?;

    let out_shape = broadcast_shapes(&lhs_ty.shape, &rhs_ty.shape);
    validate_ir_shape(&out_shape, &format!("{} node {idx}", node.op_type))?;
    let out_ty = TensorType::new(out_shape.clone(), lhs_ty.dtype.clone());

    let lhs_bc = ctx.emit_broadcast(&lhs_ssa, &lhs_ty, &out_shape)?;
    let rhs_bc = ctx.emit_broadcast(&rhs_ssa, &rhs_ty, &out_shape)?;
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
        ctx.mlir,
        "    %{out_ssa} = stablehlo.{hlo} %{lhs_bc}, %{rhs_bc} : {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_relu(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "X")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let zero = ctx.emit_scalar_const(0.0, &in0_ty.dtype, &in0_ty.shape)?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.maximum %{in0_ssa}, %{zero} : {in0_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), in0_ty);
    Ok(())
}

fn lower_unary(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "X")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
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
        _ => "logistic",
    };
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.{hlo} %{in0_ssa} : {in0_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), in0_ty);
    Ok(())
}

fn lower_reciprocal(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "X")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let one = ctx.emit_scalar_const(1.0, &in0_ty.dtype, &in0_ty.shape)?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.divide %{one}, %{in0_ssa} : {in0_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), in0_ty);
    Ok(())
}

fn lower_clip(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "input")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let lo_ssa = if let Some(m) = optional_input(node, 1) {
        let s = ctx.ssa_of(m)?;
        let t = ctx.type_of(m)?;
        ctx.emit_broadcast(&s, &t, &in0_ty.shape)?
    } else {
        let v = f64::from(attr_f32(node, "min").unwrap_or(f32::MIN));
        ctx.emit_scalar_const(v, &in0_ty.dtype, &in0_ty.shape)?
    };
    let hi_ssa = if let Some(m) = optional_input(node, 2) {
        let s = ctx.ssa_of(m)?;
        let t = ctx.type_of(m)?;
        ctx.emit_broadcast(&s, &t, &in0_ty.shape)?
    } else {
        let v = f64::from(attr_f32(node, "max").unwrap_or(f32::MAX));
        ctx.emit_scalar_const(v, &in0_ty.dtype, &in0_ty.shape)?
    };
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = \"stablehlo.clamp\"(%{lo_ssa}, %{in0_ssa}, %{hi_ssa}) \
         : ({in0_ty}, {in0_ty}, {in0_ty}) -> {in0_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), in0_ty);
    Ok(())
}

fn lower_gather(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let data = input_at(node, 0, "data")?;
    let indices = input_at(node, 1, "indices")?;
    let data_ssa = ctx.ssa_of(data)?;
    let idx_ssa = ctx.ssa_of(indices)?;
    let data_ty = ctx.type_of(data)?;
    let idx_ty = ctx.type_of(indices)?;
    let raw_axis = attr_i64(node, "axis").unwrap_or(0);
    let axis = norm_axis(raw_axis, data_ty.shape.len());
    if data_ty.shape.len() != 2 || axis != 0 {
        bail!(
            "ONNX Gather node {idx} only supports 2D data with axis=0 \
             (got rank {} and axis={raw_axis})",
            data_ty.shape.len()
        );
    }

    let out_shape = if let Some(hint) = ctx.hint_types.get(out_orig) {
        hint.shape.clone()
    } else {
        let mut sh = Vec::new();
        sh.extend_from_slice(&data_ty.shape[..axis]);
        sh.extend_from_slice(&idx_ty.shape);
        if axis + 1 < data_ty.shape.len() {
            sh.extend_from_slice(&data_ty.shape[axis + 1..]);
        }
        sh
    };
    let out_ty = TensorType::new(out_shape.clone(), data_ty.dtype.clone());
    let row_w = match out_shape.last() {
        Some(Dim::Static(n)) => *n,
        _ => 1,
    };
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = \"stablehlo.gather\"(%{data_ssa}, %{idx_ssa}) \
         {{slice_sizes = [1, {row_w}]}} : ({data_ty}, {idx_ty}) -> {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_concat(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    if node.input.is_empty() {
        bail!("ONNX Concat node {idx} has no inputs");
    }
    let first_ty = ctx.type_of(&node.input[0])?;
    let axis = norm_axis(attr_i64(node, "axis").unwrap_or(0), first_ty.shape.len());
    let mut ins = Vec::with_capacity(node.input.len());
    let mut in_tys = Vec::with_capacity(node.input.len());
    let mut axis_sum = 0i64;
    let mut all_static = true;
    for inp in &node.input {
        let ssa = ctx.ssa_of(inp)?;
        let ty = ctx.type_of(inp)?;
        if let Some(Dim::Static(n)) = ty.shape.get(axis) {
            axis_sum += *n;
        } else {
            all_static = false;
        }
        ins.push(format!("%{ssa}"));
        in_tys.push(ty.to_string());
    }
    let mut out_shape = first_ty.shape.clone();
    if axis < out_shape.len() {
        out_shape[axis] = if all_static {
            Dim::Static(axis_sum)
        } else {
            Dim::Dynamic
        };
    }
    let out_ty = TensorType::new(out_shape, first_ty.dtype);
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = \"stablehlo.concatenate\"({}) {{dimension = {axis}}} : ({}) -> {out_ty}",
        ins.join(", "),
        in_tys.join(", ")
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_where(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let cond_name = input_at(node, 0, "condition")?;
    let x_name = input_at(node, 1, "X")?;
    let y_name = input_at(node, 2, "Y")?;
    let cond_ssa = ctx.ssa_of(cond_name)?;
    let x_ssa = ctx.ssa_of(x_name)?;
    let y_ssa = ctx.ssa_of(y_name)?;
    let cond_ty = ctx.type_of(cond_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let y_ty = ctx.type_of(y_name)?;

    let xy_shape = broadcast_shapes(&x_ty.shape, &y_ty.shape);
    let out_shape = broadcast_shapes(&cond_ty.shape, &xy_shape);
    let out_ty = TensorType::new(out_shape.clone(), x_ty.dtype.clone());
    let cond_bc = ctx.emit_broadcast(&cond_ssa, &cond_ty, &out_shape)?;
    let cond_bc_ty = TensorType::new(out_shape.clone(), cond_ty.dtype);
    let x_bc = ctx.emit_broadcast(&x_ssa, &x_ty, &out_shape)?;
    let y_bc = ctx.emit_broadcast(&y_ssa, &y_ty, &out_shape)?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.select %{cond_bc}, %{x_bc}, %{y_bc} \
         : ({cond_bc_ty}, {out_ty}, {out_ty}) -> {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_reduce(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "data")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let rank = in0_ty.shape.len();
    let keepdims = attr_i64(node, "keepdims").unwrap_or(1) != 0;

    let raw_axes: Vec<i64> = if let Some(ax_in) = optional_input(node, 1)
        && let Some(vals) = ctx.const_ints.get(ax_in)
    {
        vals.clone()
    } else if let Some(vals) = attr_ints(node, "axes") {
        vals.to_vec()
    } else {
        (0..rank as i64).collect()
    };
    let axes: Vec<usize> = raw_axes.iter().map(|&a| norm_axis(a, rank)).collect();
    let axes_str = axes
        .iter()
        .map(|a| a.to_string())
        .collect::<Vec<_>>()
        .join(", ");

    let reduced_shape: Vec<Dim> = in0_ty
        .shape
        .iter()
        .enumerate()
        .filter(|(i, _)| !axes.contains(i))
        .map(|(_, d)| d.clone())
        .collect();
    let keep_shape: Vec<Dim> = in0_ty
        .shape
        .iter()
        .enumerate()
        .map(|(i, d)| {
            if axes.contains(&i) {
                Dim::Static(1)
            } else {
                d.clone()
            }
        })
        .collect();
    let reduced_ty = TensorType::new(reduced_shape.clone(), in0_ty.dtype.clone());
    let final_shape = if keepdims { keep_shape } else { reduced_shape };
    let final_ty = TensorType::new(final_shape, in0_ty.dtype.clone());

    let (reducer, init_val) = match node.op_type.as_str() {
        "ReduceMax" => ("stablehlo.maximum", -3.402823e38_f64),
        "ReduceMin" => ("stablehlo.minimum", 3.402823e38_f64),
        "ReduceProd" => ("stablehlo.multiply", 1.0_f64),
        _ => ("stablehlo.add", 0.0_f64),
    };
    let z = ctx.emit_scalar_const(init_val, &in0_ty.dtype, &[])?;
    let scalar_ty = TensorType::new(Vec::new(), in0_ty.dtype.clone());

    let red_ssa = if keepdims || node.op_type == "ReduceMean" {
        ctx.fresh_tmp("red")
    } else {
        out_ssa.clone()
    };
    writeln!(
        ctx.mlir,
        "    %{red_ssa} = stablehlo.reduce %{in0_ssa}, %{z} \
         {{dimensions = [{axes_str}], reducer = \"{reducer}\"}} \
         : ({in0_ty}, {scalar_ty}) -> {reduced_ty}"
    )?;

    let cur = if node.op_type == "ReduceMean" {
        let mut count = 1i64;
        for &a in &axes {
            if let Some(Dim::Static(d)) = in0_ty.shape.get(a) {
                count = count.saturating_mul((*d).max(1));
            }
        }
        let inv = ctx.emit_scalar_const(
            1.0 / (count.max(1) as f64),
            &in0_ty.dtype,
            &reduced_ty.shape,
        )?;
        let mean_ssa = if keepdims {
            ctx.fresh_tmp("red_mean")
        } else {
            out_ssa.clone()
        };
        writeln!(
            ctx.mlir,
            "    %{mean_ssa} = stablehlo.multiply %{red_ssa}, %{inv} : {reduced_ty}"
        )?;
        mean_ssa
    } else {
        red_ssa
    };

    if keepdims {
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.reshape %{cur} : ({reduced_ty}) -> {final_ty}"
        )?;
    }
    ctx.types.insert(out_orig.to_string(), final_ty);
    Ok(())
}

fn lower_shape_view(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "data")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;

    let out_shape = infer_shape_view(ctx, node, &in0_ty.shape, out_orig, idx)?;
    validate_ir_shape(&out_shape, &format!("{} node {idx}", node.op_type))?;
    let out_ty = TensorType::new(out_shape, in0_ty.dtype.clone());
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.reshape %{in0_ssa} : ({in0_ty}) -> {out_ty}"
    )?;
    if let Some(ints) = ctx.const_ints.get(in0).cloned() {
        ctx.const_ints.insert(out_orig.to_string(), ints);
    }
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn infer_shape_view(
    ctx: &LowerCtx,
    node: &OnnxNodeProto,
    in_shape: &[Dim],
    out_orig: &str,
    idx: usize,
) -> Result<Vec<Dim>> {
    if let Some(hint) = ctx.hint_types.get(out_orig)
        && !hint.shape.is_empty()
    {
        return Ok(hint.shape.clone());
    }
    match node.op_type.as_str() {
        "Reshape" => {
            if let Some(sh_in) = optional_input(node, 1)
                && let Some(raw) = ctx.const_ints.get(sh_in)
            {
                let in_elems: Option<i64> = static_dims_of(in_shape)
                    .map(|ds| {
                        ds.iter().try_fold(
                            1i64,
                            |acc, &d| {
                                if d < 0 { None } else { acc.checked_mul(d) }
                            },
                        )
                    })
                    .unwrap_or(None);
                let mut resolved = Vec::with_capacity(raw.len());
                let mut neg_idx = None;
                let mut known_prod = 1i64;
                for (i, &d) in raw.iter().enumerate() {
                    if d == 0 {
                        let inherited = in_shape.get(i).cloned().unwrap_or(Dim::Static(1));
                        if let Dim::Static(v) = inherited {
                            known_prod = known_prod
                                .checked_mul(v)
                                .ok_or_else(|| anyhow!("ONNX Reshape node {idx} dim overflow"))?;
                        }
                        resolved.push(inherited);
                    } else if d == -1 {
                        if neg_idx.is_some() {
                            bail!("ONNX Reshape node {idx} has multiple -1 dimensions");
                        }
                        neg_idx = Some(i);
                        resolved.push(Dim::Dynamic);
                    } else if d < -1 {
                        bail!("ONNX Reshape node {idx} has invalid negative dimension {d}");
                    } else {
                        known_prod = known_prod
                            .checked_mul(d)
                            .ok_or_else(|| anyhow!("ONNX Reshape node {idx} dim overflow"))?;
                        resolved.push(Dim::Static(d));
                    }
                }
                if let (Some(ni), Some(total)) = (neg_idx, in_elems) {
                    if known_prod <= 0 || total % known_prod != 0 {
                        bail!(
                            "ONNX Reshape node {idx} cannot infer -1 dim: \
                             total={total}, known_prod={known_prod}"
                        );
                    }
                    resolved[ni] = Dim::Static(total / known_prod);
                }
                return Ok(resolved);
            }
            Ok(in_shape.to_vec())
        }
        "Unsqueeze" => {
            let axes: Vec<i64> = if let Some(ax_in) = optional_input(node, 1)
                && let Some(vals) = ctx.const_ints.get(ax_in)
            {
                vals.clone()
            } else {
                attr_ints(node, "axes")
                    .map(<[i64]>::to_vec)
                    .unwrap_or_default()
            };
            let new_rank = in_shape.len() + axes.len();
            let mut norm_axes: Vec<usize> = axes.iter().map(|&a| norm_axis(a, new_rank)).collect();
            norm_axes.sort_unstable();
            let mut out = in_shape.to_vec();
            for a in norm_axes {
                let pos = a.min(out.len());
                out.insert(pos, Dim::Static(1));
            }
            Ok(out)
        }
        "Squeeze" => {
            let axes: Option<Vec<usize>> = if let Some(ax_in) = optional_input(node, 1)
                && let Some(vals) = ctx.const_ints.get(ax_in)
            {
                Some(vals.iter().map(|&a| norm_axis(a, in_shape.len())).collect())
            } else {
                attr_ints(node, "axes")
                    .map(|vals| vals.iter().map(|&a| norm_axis(a, in_shape.len())).collect())
            };
            let out = in_shape
                .iter()
                .enumerate()
                .filter(|(i, d)| match &axes {
                    Some(ax) => !ax.contains(i),
                    None => **d != Dim::Static(1),
                })
                .map(|(_, d)| d.clone())
                .collect();
            Ok(out)
        }
        "Flatten" => {
            let axis = norm_axis(attr_i64(node, "axis").unwrap_or(1), in_shape.len());
            if let Some(ds) = static_dims_of(in_shape) {
                let d0 = ds[..axis]
                    .iter()
                    .try_fold(1i64, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| anyhow!("ONNX Flatten node {idx} dim overflow"))?;
                let d1 = ds[axis..]
                    .iter()
                    .try_fold(1i64, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| anyhow!("ONNX Flatten node {idx} dim overflow"))?;
                Ok(vec![Dim::Static(d0), Dim::Static(d1)])
            } else {
                Ok(vec![Dim::Dynamic, Dim::Dynamic])
            }
        }
        _ => Ok(in_shape.to_vec()),
    }
}

fn lower_transpose(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "data")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let rank = in0_ty.shape.len();
    let perm: Vec<i64> = attr_ints(node, "perm")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| (0..rank as i64).rev().collect());
    let out_shape: Vec<Dim> = perm
        .iter()
        .map(|&p| {
            in0_ty
                .shape
                .get(p as usize)
                .cloned()
                .unwrap_or(Dim::Dynamic)
        })
        .collect();
    let out_ty = TensorType::new(out_shape, in0_ty.dtype.clone());
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.transpose %{in0_ssa}, dims = [{}] : ({in0_ty}) -> {out_ty}",
        fmt_i64_list(&perm)
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_conv(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "X")?;
    let w_name = input_at(node, 1, "W")?;
    let bias_opt = optional_input(node, 2);
    let x_ssa = ctx.ssa_of(x_name)?;
    let w_ssa = ctx.ssa_of(w_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let w_ty = ctx.type_of(w_name)?;

    let group = attr_i64(node, "group").unwrap_or(1);
    if group != 1 {
        bail!("ONNX Conv node {idx} does not support group={group} (only group=1 is supported)");
    }
    if let Some(auto_pad) = attr_str(node, "auto_pad")
        && auto_pad != "NOTSET"
    {
        bail!(
            "ONNX Conv node {idx} does not support auto_pad=`{auto_pad}` \
             (only NOTSET is supported)"
        );
    }
    let spatial_rank = x_ty.shape.len().saturating_sub(2);
    let strides: Vec<i64> = attr_ints(node, "strides")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![1; spatial_rank.max(1)]);
    let pads: Vec<i64> = attr_ints(node, "pads")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![0; spatial_rank.max(1) * 2]);
    let dilations: Vec<i64> = attr_ints(node, "dilations")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![1; spatial_rank.max(1)]);
    if dilations.iter().any(|&d| d != 1) {
        bail!("ONNX Conv node {idx} does not support non-unit dilations ({dilations:?})");
    }
    if strides.iter().any(|&s| s <= 0) {
        bail!("ONNX Conv node {idx} has non-positive stride in {strides:?}");
    }
    if pads.iter().any(|&p| p < 0) {
        bail!("ONNX Conv node {idx} has negative padding in {pads:?}");
    }
    if !pads.len().is_multiple_of(2) {
        bail!("ONNX Conv node {idx} has odd pads length {}", pads.len());
    }

    let out_shape = if let Some(hint) = ctx.hint_types.get(out_orig) {
        hint.shape.clone()
    } else if x_ty.shape.len() >= 3 && w_ty.shape.len() == x_ty.shape.len() {
        let mut sh = vec![x_ty.shape[0].clone(), w_ty.shape[0].clone()];
        for s in 0..spatial_rank {
            let dim = match (&x_ty.shape[2 + s], &w_ty.shape[2 + s]) {
                (Dim::Static(in_d), Dim::Static(k_d)) => {
                    let pad_lo = pads.get(s).copied().unwrap_or(0);
                    let pad_hi = pads.get(s + spatial_rank).copied().unwrap_or(pad_lo);
                    let stride = strides.get(s).copied().unwrap_or(1);
                    let padded = in_d
                        .checked_add(pad_lo)
                        .and_then(|v| v.checked_add(pad_hi))
                        .ok_or_else(|| anyhow!("ONNX Conv node {idx} padded extent overflow"))?;
                    let numer = padded.checked_sub(*k_d).ok_or_else(|| {
                        anyhow!("ONNX Conv node {idx} kernel larger than padded input")
                    })?;
                    if numer < 0 {
                        bail!(
                            "ONNX Conv node {idx} kernel {k_d} larger than padded input {padded}"
                        );
                    }
                    let out_d = (numer / stride)
                        .checked_add(1)
                        .ok_or_else(|| anyhow!("ONNX Conv node {idx} output extent overflow"))?;
                    Dim::Static(out_d)
                }
                _ => Dim::Dynamic,
            };
            sh.push(dim);
        }
        sh
    } else {
        x_ty.shape.clone()
    };
    let out_ty = TensorType::new(out_shape.clone(), x_ty.dtype.clone());

    let conv_ssa = if bias_opt.is_some() {
        ctx.fresh_tmp("conv")
    } else {
        out_ssa.clone()
    };
    let pad_rank = pads.len() / 2;
    let mut hlo_pads = Vec::with_capacity(pads.len());
    for s in 0..pad_rank {
        hlo_pads.push(pads[s]);
        hlo_pads.push(pads[s + pad_rank]);
    }
    writeln!(
        ctx.mlir,
        "    %{conv_ssa} = stablehlo.convolution %{x_ssa}, %{w_ssa} \
         {{window_strides = [{}], padding = [{}]}} : ({x_ty}, {w_ty}) -> {out_ty}",
        fmt_i64_list(&strides),
        fmt_i64_list(&hlo_pads)
    )?;

    if let Some(b_name) = bias_opt {
        let b_ssa = ctx.ssa_of(b_name)?;
        let b_ty = ctx.type_of(b_name)?;
        let b_bc = ctx.emit_broadcast_channel(&b_ssa, &b_ty, &out_shape, 1)?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.add %{conv_ssa}, %{b_bc} : {out_ty}"
        )?;
    }
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_softmax(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "input")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let rank = in0_ty.shape.len();
    let axis = norm_axis(attr_i64(node, "axis").unwrap_or(-1), rank);

    let reduced_shape: Vec<Dim> = in0_ty
        .shape
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != axis)
        .map(|(_, d)| d.clone())
        .collect();
    let reduced_ty = TensorType::new(reduced_shape, in0_ty.dtype.clone());
    let scalar_ty = TensorType::new(Vec::new(), in0_ty.dtype.clone());
    let bc_dims: String = (0..rank)
        .filter(|&i| i != axis)
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(", ");

    let neg_inf = ctx.emit_scalar_const(-3.402823e38_f64, &in0_ty.dtype, &[])?;
    let z = ctx.emit_scalar_const(0.0, &in0_ty.dtype, &[])?;
    let max_v = ctx.fresh_tmp("sm_max");
    let max_bc = ctx.fresh_tmp("sm_max_bc");
    let shifted = ctx.fresh_tmp("sm_shifted");
    let ex = ctx.fresh_tmp("sm_ex");
    let sum = ctx.fresh_tmp("sm_sum");
    let bc = ctx.fresh_tmp("sm_bc");
    writeln!(
        ctx.mlir,
        "    %{max_v} = stablehlo.reduce %{in0_ssa}, %{neg_inf} \
         {{dimensions = [{axis}], reducer = \"stablehlo.maximum\"}} \
         : ({in0_ty}, {scalar_ty}) -> {reduced_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{max_bc} = stablehlo.broadcast_in_dim %{max_v}, dims = [{bc_dims}] \
         : ({reduced_ty}) -> {in0_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{shifted} = stablehlo.subtract %{in0_ssa}, %{max_bc} : {in0_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{ex} = stablehlo.exponential %{shifted} : {in0_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{sum} = stablehlo.reduce %{ex}, %{z} \
         {{dimensions = [{axis}], reducer = \"stablehlo.add\"}} \
         : ({in0_ty}, {scalar_ty}) -> {reduced_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{bc} = stablehlo.broadcast_in_dim %{sum}, dims = [{bc_dims}] \
         : ({reduced_ty}) -> {in0_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.divide %{ex}, %{bc} : {in0_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), in0_ty);
    Ok(())
}

fn lower_slice(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "data")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let rank = in0_ty.shape.len();
    let in_dims = static_dims_of(&in0_ty.shape)
        .ok_or_else(|| anyhow!("ONNX Slice node {idx} requires static input shape"))?;

    let mut starts = vec![0i64; rank];
    let mut limits = in_dims.clone();
    let mut strides = vec![1i64; rank];

    let raw_starts = optional_input(node, 1)
        .and_then(|s| ctx.const_ints.get(s).cloned())
        .or_else(|| attr_ints(node, "starts").map(<[i64]>::to_vec))
        .unwrap_or_default();
    let raw_ends = optional_input(node, 2)
        .and_then(|s| ctx.const_ints.get(s).cloned())
        .or_else(|| attr_ints(node, "ends").map(<[i64]>::to_vec))
        .unwrap_or_default();
    let raw_axes = optional_input(node, 3)
        .and_then(|s| ctx.const_ints.get(s).cloned())
        .or_else(|| attr_ints(node, "axes").map(<[i64]>::to_vec))
        .unwrap_or_else(|| (0..raw_starts.len() as i64).collect());
    let raw_steps = optional_input(node, 4)
        .and_then(|s| ctx.const_ints.get(s).cloned())
        .unwrap_or_else(|| vec![1; raw_starts.len()]);

    if rank == 0 && (!raw_starts.is_empty() || !raw_ends.is_empty() || !raw_axes.is_empty()) {
        bail!(
            "ONNX Slice node {idx} cannot slice 0-D scalar tensor \
             (starts={}, ends={}, axes={})",
            raw_starts.len(),
            raw_ends.len(),
            raw_axes.len(),
        );
    }

    for i in 0..raw_starts.len().min(raw_ends.len()).min(raw_axes.len()) {
        let ax = checked_axis(raw_axes[i], rank, "Slice", idx)?;
        let d = in_dims[ax];
        let s = if raw_starts[i] < 0 {
            d.saturating_add(raw_starts[i]).clamp(0, d)
        } else {
            raw_starts[i].clamp(0, d)
        };
        let e = if raw_ends[i] < 0 {
            d.saturating_add(raw_ends[i]).clamp(0, d)
        } else {
            raw_ends[i].clamp(0, d)
        };
        let step = raw_steps.get(i).copied().unwrap_or(1);
        if step <= 0 {
            bail!(
                "ONNX Slice node {idx} does not support non-positive step {step} along axis {ax}"
            );
        }
        starts[ax] = s;
        limits[ax] = e;
        strides[ax] = step;
    }

    let mut out_shape = Vec::with_capacity(rank);
    for i in 0..rank {
        let len = limits[i]
            .checked_sub(starts[i])
            .ok_or_else(|| anyhow!("ONNX Slice node {idx} span overflow on axis {i}"))?
            .max(0);
        let dim = len
            .checked_add(strides[i] - 1)
            .ok_or_else(|| anyhow!("ONNX Slice node {idx} output dim overflow on axis {i}"))?
            / strides[i];
        out_shape.push(Dim::Static(dim));
    }
    let out_ty = TensorType::new(out_shape, in0_ty.dtype.clone());
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.slice %{in0_ssa} \
         {{start_indices = [{}], limit_indices = [{}], strides = [{}]}} \
         : ({in0_ty}) -> {out_ty}",
        fmt_i64_list(&starts),
        fmt_i64_list(&limits),
        fmt_i64_list(&strides),
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_pad(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "data")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let rank = in0_ty.shape.len();

    let raw_pads = optional_input(node, 1)
        .and_then(|p| ctx.const_ints.get(p).cloned())
        .or_else(|| attr_ints(node, "pads").map(<[i64]>::to_vec))
        .unwrap_or_else(|| vec![0; rank * 2]);
    let low: Vec<i64> = (0..rank)
        .map(|i| raw_pads.get(i).copied().unwrap_or(0))
        .collect();
    let high: Vec<i64> = (0..rank)
        .map(|i| raw_pads.get(rank + i).copied().unwrap_or(0))
        .collect();
    let inter = vec![0i64; rank];

    if let Some(mode) = attr_str(node, "mode")
        && mode != "constant"
    {
        bail!("ONNX Pad node {idx} does not support mode=`{mode}` (only `constant` is supported)");
    }
    let pv_ssa = if let Some(pv_name) = optional_input(node, 2) {
        ctx.ssa_of(pv_name)?
    } else {
        ctx.emit_scalar_const(0.0, &in0_ty.dtype, &[])?
    };
    let scalar_ty = TensorType::new(Vec::new(), in0_ty.dtype.clone());
    let mut out_shape = Vec::with_capacity(rank);
    for (i, d) in in0_ty.shape.iter().enumerate() {
        if low[i] < 0 || high[i] < 0 {
            bail!("ONNX Pad node {idx} has negative padding on axis {i}");
        }
        let dim = match d {
            Dim::Static(n) => Dim::Static(
                n.checked_add(low[i])
                    .and_then(|v| v.checked_add(high[i]))
                    .ok_or_else(|| {
                        anyhow!("ONNX Pad node {idx} output dim overflow on axis {i}")
                    })?,
            ),
            other => other.clone(),
        };
        out_shape.push(dim);
    }
    let out_ty = TensorType::new(out_shape, in0_ty.dtype.clone());
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.pad %{in0_ssa}, %{pv_ssa} \
         {{edge_padding_low = [{}], edge_padding_high = [{}], interior_padding = [{}]}} \
         : ({in0_ty}, {scalar_ty}) -> {out_ty}",
        fmt_i64_list(&low),
        fmt_i64_list(&high),
        fmt_i64_list(&inter),
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_tile(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "input")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let reps = optional_input(node, 1)
        .and_then(|r| ctx.const_ints.get(r).cloned())
        .unwrap_or_else(|| vec![1; in0_ty.shape.len()]);

    let mut cur_ssa = in0_ssa;
    let mut cur_ty = in0_ty;
    let mut active_axes = Vec::new();
    for (ax, &rep) in reps.iter().enumerate() {
        if !(0..=1024).contains(&rep) {
            bail!("ONNX Tile node {idx} repeat {rep} out of valid range 0..=1024");
        }
        if rep > 1 {
            active_axes.push((ax, rep as usize));
        }
    }
    if active_axes.is_empty() {
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.reshape %{cur_ssa} : ({cur_ty}) -> {cur_ty}"
        )?;
        ctx.types.insert(out_orig.to_string(), cur_ty);
        return Ok(());
    }
    for (step, &(ax, rep)) in active_axes.iter().enumerate() {
        let mut next_shape = cur_ty.shape.clone();
        if let Some(Dim::Static(d)) = next_shape.get_mut(ax) {
            *d = d
                .checked_mul(rep as i64)
                .ok_or_else(|| anyhow!("ONNX Tile node {idx} output dim overflow on axis {ax}"))?;
        }
        let next_ty = TensorType::new(next_shape, cur_ty.dtype.clone());
        let target = if step + 1 == active_axes.len() {
            out_ssa.clone()
        } else {
            ctx.fresh_tmp("tile")
        };
        let ins = vec![format!("%{cur_ssa}"); rep].join(", ");
        let in_tys = vec![cur_ty.to_string(); rep].join(", ");
        writeln!(
            ctx.mlir,
            "    %{target} = \"stablehlo.concatenate\"({ins}) \
             {{dimension = {ax}}} : ({in_tys}) -> {next_ty}"
        )?;
        cur_ssa = target;
        cur_ty = next_ty;
    }
    ctx.types.insert(out_orig.to_string(), cur_ty);
    Ok(())
}

fn lower_topk(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "X")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    if attr_i64(node, "largest").unwrap_or(1) == 0 {
        bail!("ONNX TopK node {idx} does not support largest=0");
    }
    if attr_i64(node, "sorted").unwrap_or(1) == 0 {
        bail!("ONNX TopK node {idx} does not support sorted=0");
    }
    let axis = norm_axis(attr_i64(node, "axis").unwrap_or(-1), in0_ty.shape.len());
    let k = optional_input(node, 1)
        .and_then(|s| ctx.const_ints.get(s))
        .and_then(|v| v.first().copied())
        .or_else(|| attr_i64(node, "k"))
        .unwrap_or(1);
    if k < 0 {
        bail!("ONNX TopK node {idx} has negative k={k}");
    }
    let mut out_shape = in0_ty.shape.clone();
    if axis < out_shape.len() {
        out_shape[axis] = Dim::Static(k);
    }
    let out_ty = TensorType::new(out_shape.clone(), in0_ty.dtype.clone());
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = \"castforge.topk\"(%{in0_ssa}) {{k = {k}}} : ({in0_ty}) -> {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);

    if let Some(idx_out) = node.output.get(1).filter(|s| !s.is_empty()) {
        let idx_ssa = ctx.bind_ssa(idx_out);
        let idx_ty = TensorType::new(out_shape, DType::I64);
        writeln!(
            ctx.mlir,
            "    %{idx_ssa} = \"castforge.topk_indices\"(%{in0_ssa}) {{k = {k}}} \
             : ({in0_ty}) -> {idx_ty}"
        )?;
        ctx.types.insert(idx_out.clone(), idx_ty);
    }
    Ok(())
}

fn lower_einsum(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "Inputs[0]")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let eq = attr_str(node, "equation")
        .unwrap_or_else(|| "ij,jk->ik".to_string())
        .replace(' ', "");
    if let Some(in1) = optional_input(node, 1) {
        let in1_ssa = ctx.ssa_of(in1)?;
        let in1_ty = ctx.type_of(in1)?;
        let (lhs_c, rhs_c) = match eq.as_str() {
            "ij,jk->ik" => (1, 0),
            "ik,jk->ij" => (1, 1),
            other => bail!("ONNX Einsum node {idx} unsupported equation `{other}`"),
        };
        if in0_ty.shape.len() != 2 || in1_ty.shape.len() != 2 {
            bail!(
                "ONNX Einsum node {idx} equation `{eq}` requires 2D inputs, got {} and {}",
                in0_ty.shape.len(),
                in1_ty.shape.len()
            );
        }
        let out_n = if rhs_c == 0 {
            in1_ty.shape[1].clone()
        } else {
            in1_ty.shape[0].clone()
        };
        let out_shape = vec![in0_ty.shape[0].clone(), out_n];
        let out_ty = TensorType::new(out_shape, in0_ty.dtype.clone());
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.dot_general %{in0_ssa}, %{in1_ssa}, \
             contracting_dims = [{lhs_c}] x [{rhs_c}] : ({in0_ty}, {in1_ty}) -> {out_ty}"
        )?;
        ctx.types.insert(out_orig.to_string(), out_ty);
    } else if eq == "ij->ji" || eq == "ji->ij" {
        if in0_ty.shape.len() != 2 {
            bail!("ONNX Einsum node {idx} equation `{eq}` requires a 2D input");
        }
        let perm = [1i64, 0i64];
        let out_shape = vec![in0_ty.shape[1].clone(), in0_ty.shape[0].clone()];
        let out_ty = TensorType::new(out_shape, in0_ty.dtype.clone());
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.transpose %{in0_ssa}, dims = [{}] \
             : ({in0_ty}) -> {out_ty}",
            fmt_i64_list(&perm)
        )?;
        ctx.types.insert(out_orig.to_string(), out_ty);
    } else {
        bail!("ONNX Einsum node {idx} unsupported equation `{eq}`");
    }
    Ok(())
}

fn lower_broadcast_in_dim(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "input")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let dims_str = attr_ints(node, "broadcast_dimensions")
        .map(fmt_i64_list)
        .unwrap_or_default();
    let out_ty = ctx
        .hint_types
        .get(out_orig)
        .cloned()
        .unwrap_or_else(|| in0_ty.clone());
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.broadcast_in_dim %{in0_ssa}, dims = [{dims_str}] \
         : ({in0_ty}) -> {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_scatter(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    if node.op_type != "scatter" {
        bail!(
            "ONNX {} node {idx} is not supported (only direct `scatter` lowering is supported)",
            node.op_type
        );
    }
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let data = input_at(node, 0, "data")?;
    let indices = input_at(node, 1, "indices")?;
    let updates = input_at(node, 2, "updates")?;
    let data_ssa = ctx.ssa_of(data)?;
    let idx_ssa = ctx.ssa_of(indices)?;
    let upd_ssa = ctx.ssa_of(updates)?;
    let data_ty = ctx.type_of(data)?;
    let idx_ty = ctx.type_of(indices)?;
    let upd_ty = ctx.type_of(updates)?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.scatter %{data_ssa}, %{idx_ssa}, %{upd_ssa} \
         : ({data_ty}, {idx_ty}, {upd_ty}) -> {data_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), data_ty);
    Ok(())
}

fn validate_quant_param_shape(
    param_shape: &[Dim],
    x_shape: &[Dim],
    axis: usize,
    param_name: &str,
    idx: usize,
) -> Result<()> {
    let ok = param_shape.is_empty()
        || (param_shape.len() == 1
            && (param_shape[0] == Dim::Static(1)
                || x_shape.get(axis).is_some_and(|d| *d == param_shape[0])));
    if !ok {
        bail!(
            "ONNX QuantizeLinear node {idx} `{param_name}` shape {param_shape:?} is incompatible \
             with input shape {x_shape:?} at axis {axis}"
        );
    }
    Ok(())
}

fn lower_identity(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let in0 = input_at(node, 0, "input")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    ctx.ssa_names.insert(out_orig.to_string(), in0_ssa);
    ctx.types.insert(out_orig.to_string(), in0_ty);
    if let Some(ints) = ctx.const_ints.get(in0).cloned() {
        ctx.const_ints.insert(out_orig.to_string(), ints);
    }
    Ok(())
}

fn lower_castforge_op(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let s = node.op_type.as_str();
    if s.ends_with('.')
        || !s
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
    {
        bail!("Invalid castforge op_type `{s}` in binary ONNX node {idx}");
    }
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let mut ins = Vec::with_capacity(node.input.len());
    let mut in_tys = Vec::with_capacity(node.input.len());
    let mut first_ty = None;
    for inp in &node.input {
        let ssa = ctx.ssa_of(inp)?;
        let ty = ctx.type_of(inp)?;
        if first_ty.is_none() {
            first_ty = Some(ty.clone());
        }
        ins.push(format!("%{ssa}"));
        in_tys.push(ty.to_string());
    }
    let out_ty = ctx
        .hint_types
        .get(out_orig)
        .cloned()
        .or(first_ty)
        .unwrap_or_else(|| TensorType::new(Vec::new(), DType::F32));
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = \"{s}\"({}) : ({}) -> {out_ty}",
        ins.join(", "),
        in_tys.join(", ")
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn decode_scalar_raw_to_f64(raw: &[u8], dtype: &DType) -> Option<f64> {
    if matches!(dtype, DType::F64) && raw.len() == 8 {
        let arr: [u8; 8] = raw.try_into().ok()?;
        return Some(f64::from_le_bytes(arr));
    }
    TensorStore::decode_raw_bytes_to_f32(raw, dtype, 1)
        .and_then(|vals| vals.first().copied())
        .map(f64::from)
}

fn fmt_i64_list(vals: &[i64]) -> String {
    vals.iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn fresh_temp_dir(tag: &str) -> PathBuf {
        let id = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "castforge_onnx_bin_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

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

    fn pb_tag(buf: &mut Vec<u8>, field: u32, wire: u32) {
        pb_varint(buf, u64::from((field << 3) | wire));
    }

    fn pb_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
        pb_tag(buf, field, 2);
        pb_varint(buf, data.len() as u64);
        buf.extend_from_slice(data);
    }

    fn pb_str(buf: &mut Vec<u8>, field: u32, s: &str) {
        pb_bytes(buf, field, s.as_bytes());
    }

    fn pb_i64(buf: &mut Vec<u8>, field: u32, v: i64) {
        pb_tag(buf, field, 0);
        pb_varint(buf, v as u64);
    }

    fn enc_value_info(name: &str, elem_type: i32, dims: &[i64]) -> Vec<u8> {
        let mut shape = Vec::new();
        for &d in dims {
            let mut dim = Vec::new();
            pb_i64(&mut dim, 1, d);
            pb_bytes(&mut shape, 1, &dim);
        }
        let mut tensor_ty = Vec::new();
        pb_i64(&mut tensor_ty, 1, i64::from(elem_type));
        pb_bytes(&mut tensor_ty, 2, &shape);
        let mut ty = Vec::new();
        pb_bytes(&mut ty, 1, &tensor_ty);
        let mut vi = Vec::new();
        pb_str(&mut vi, 1, name);
        pb_bytes(&mut vi, 2, &ty);
        vi
    }

    fn enc_attr_i64(name: &str, val: i64) -> Vec<u8> {
        let mut a = Vec::new();
        pb_bytes(&mut a, 1, name.as_bytes());
        pb_i64(&mut a, 3, val);
        pb_i64(&mut a, 20, 2); // INT
        a
    }

    fn build_split_model(
        in_dims: &[i64],
        out_specs: &[(&str, &[i64])],
        num_outputs_attr: Option<i64>,
    ) -> Vec<u8> {
        let mut node = Vec::new();
        pb_bytes(&mut node, 1, b"x");
        for &(name, _) in out_specs {
            pb_bytes(&mut node, 2, name.as_bytes());
        }
        pb_bytes(&mut node, 4, b"Split");
        if let Some(v) = num_outputs_attr {
            let attr = enc_attr_i64("num_outputs", v);
            pb_bytes(&mut node, 5, &attr);
        }

        let mut graph = Vec::new();
        pb_bytes(&mut graph, 1, &node);
        pb_bytes(&mut graph, 2, b"split_test");
        let inp = enc_value_info("x", 1, in_dims);
        pb_bytes(&mut graph, 11, &inp);
        for &(name, dims) in out_specs {
            let out = enc_value_info(name, 1, dims);
            pb_bytes(&mut graph, 12, &out);
        }

        let mut model = Vec::new();
        pb_i64(&mut model, 1, 7);
        pb_bytes(&mut model, 7, &graph);
        model
    }

    #[test]
    fn split_rejects_huge_and_invalid_num_outputs() {
        for bad in [100_000_000_000_i64, i64::MAX, 0, -1, 2] {
            let bytes = build_split_model(&[4], &[("y", &[4])], Some(bad));
            let err = import_onnx_proto_bytes(&bytes)
                .expect_err("invalid Split num_outputs must return Err");
            assert!(
                err.to_string().contains("num_outputs"),
                "unexpected error for num_outputs={bad}: {err}"
            );
        }

        // num_outputs < node.output.len() must also fail.
        let bytes = build_split_model(&[4], &[("y0", &[2]), ("y1", &[2])], Some(1));
        let err = import_onnx_proto_bytes(&bytes)
            .expect_err("mismatched Split num_outputs < output count must fail");
        assert!(
            err.to_string().contains("does not match output count"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn split_accepts_matching_num_outputs_and_zero_axis_dim() {
        // Single output control model matching the reproduction case.
        let single = build_split_model(&[4], &[("y", &[4])], Some(1));
        let module =
            import_onnx_proto_bytes(&single).expect("valid single-output Split must succeed");
        assert!(module.verify_strict().is_ok());

        // Multi-output uneven split: [5] -> [3], [2].
        let uneven = build_split_model(&[5], &[("y0", &[3]), ("y1", &[2])], Some(2));
        let module = import_onnx_proto_bytes(&uneven).expect("valid uneven Split must succeed");
        assert!(module.verify_strict().is_ok());

        // Zero-length axis dimension: [0] with num_outputs=2 -> [0], [0].
        let zero_dim = build_split_model(&[0], &[("y0", &[0]), ("y1", &[0])], Some(2));
        let module = import_onnx_proto_bytes(&zero_dim).expect("zero axis_dim Split must succeed");
        assert!(module.verify_strict().is_ok());
    }

    fn enc_ext_tensor(
        name: &str,
        elem_type: i32,
        dims: &[i64],
        location: &str,
        offset: Option<u64>,
        length: Option<u64>,
    ) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            pb_i64(&mut t, 1, d);
        }
        pb_i64(&mut t, 2, i64::from(elem_type));
        if !name.is_empty() {
            pb_str(&mut t, 8, name);
        }
        let mut kv_loc = Vec::new();
        pb_str(&mut kv_loc, 1, "location");
        pb_str(&mut kv_loc, 2, location);
        pb_bytes(&mut t, 13, &kv_loc);
        if let Some(off) = offset {
            let mut kv_off = Vec::new();
            pb_str(&mut kv_off, 1, "offset");
            pb_str(&mut kv_off, 2, &off.to_string());
            pb_bytes(&mut t, 13, &kv_off);
        }
        if let Some(len) = length {
            let mut kv_len = Vec::new();
            pb_str(&mut kv_len, 1, "length");
            pb_str(&mut kv_len, 2, &len.to_string());
            pb_bytes(&mut t, 13, &kv_len);
        }
        pb_i64(&mut t, 14, 1); // EXTERNAL
        t
    }

    fn enc_attr_tensor(name: &str, tensor: &[u8]) -> Vec<u8> {
        let mut a = Vec::new();
        pb_str(&mut a, 1, name);
        pb_bytes(&mut a, 5, tensor);
        pb_i64(&mut a, 20, 4); // TENSOR
        a
    }

    fn enc_node(
        op_type: &str,
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut n = Vec::new();
        for &i in inputs {
            pb_str(&mut n, 1, i);
        }
        for &o in outputs {
            pb_str(&mut n, 2, o);
        }
        pb_str(&mut n, 3, name);
        pb_str(&mut n, 4, op_type);
        for a in attrs {
            pb_bytes(&mut n, 5, a);
        }
        n
    }

    fn enc_model(
        graph_name: &str,
        inputs: &[Vec<u8>],
        outputs: &[Vec<u8>],
        inits: &[Vec<u8>],
        nodes: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut g = Vec::new();
        for n in nodes {
            pb_bytes(&mut g, 1, n);
        }
        pb_str(&mut g, 2, graph_name);
        for t in inits {
            pb_bytes(&mut g, 5, t);
        }
        for i in inputs {
            pb_bytes(&mut g, 11, i);
        }
        for o in outputs {
            pb_bytes(&mut g, 12, o);
        }
        let mut m = Vec::new();
        pb_i64(&mut m, 1, 9);
        pb_bytes(&mut m, 7, &g);
        m
    }

    #[test]
    fn test_single_and_multi_file_external_data_dtypes_and_constant_of_shape() {
        let dir = fresh_temp_dir("valid_multi");
        let sub = dir.join("shards");
        std::fs::create_dir_all(&sub).expect("create shards subdir");

        // Single sidecar packing F32 (offset 16), F16 (offset 32), BF16 (offset 36),
        // and I64 (offset 40).
        let mut shared = vec![0xAAu8; 16];
        let f32_off = shared.len() as u64;
        for v in [1.0_f32, 2.0, 3.0, 4.0] {
            shared.extend_from_slice(&v.to_le_bytes());
        }
        let f16_off = shared.len() as u64;
        // IEEE 754 f16: 1.0 = 0x3C00, -2.0 = 0xC000
        for bits in [0x3C00_u16, 0xC000_u16] {
            shared.extend_from_slice(&bits.to_le_bytes());
        }
        let bf16_off = shared.len() as u64;
        // bf16: 1.5 = 0x3FC0, 4.0 = 0x4080
        for bits in [0x3FC0_u16, 0x4080_u16] {
            shared.extend_from_slice(&bits.to_le_bytes());
        }
        let i64_off = shared.len() as u64;
        for v in [2_i64, 2_i64] {
            shared.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(dir.join("model.onnx_data"), &shared).expect("write shared sidecar");

        // Separate shard in subdirectory for ConstantOfShape scalar F32 = 3.5
        let mut scalar_shard = vec![0u8; 4];
        scalar_shard.extend_from_slice(&3.5_f32.to_le_bytes());
        std::fs::write(sub.join("scalar.bin"), &scalar_shard).expect("write scalar shard");

        let w_f32 = enc_ext_tensor(
            "w_f32",
            1,
            &[2, 2],
            "model.onnx_data",
            Some(f32_off),
            Some(16),
        );
        let w_f16 = enc_ext_tensor("w_f16", 10, &[2], "model.onnx_data", Some(f16_off), Some(4));
        let w_bf16 = enc_ext_tensor(
            "w_bf16",
            16,
            &[2],
            "model.onnx_data",
            Some(bf16_off),
            Some(4),
        );
        let sh_i64 = enc_ext_tensor(
            "sh_i64",
            7,
            &[2],
            "model.onnx_data",
            Some(i64_off),
            Some(16),
        );
        let cos_val = enc_ext_tensor("cos_val", 1, &[1], "shards/scalar.bin", Some(4), Some(4));

        let n_mm = enc_node("MatMul", "mm0", &["x", "w_f32"], &["h0"], &[]);
        let n_cos = enc_node(
            "ConstantOfShape",
            "cos0",
            &["sh_i64"],
            &["fill"],
            &[enc_attr_tensor("value", &cos_val)],
        );
        let n_add = enc_node("Add", "add0", &["h0", "fill"], &["y"], &[]);

        let model_bytes = enc_model(
            "ext_multi",
            &[enc_value_info("x", 1, &[2, 2])],
            &[enc_value_info("y", 1, &[2, 2])],
            &[w_f32, w_f16, w_bf16, sh_i64],
            &[n_mm, n_cos, n_add],
        );

        let module = import_onnx_proto_bytes_with_base_dir(&model_bytes, Some(&dir))
            .expect("import external onnx");

        assert_eq!(
            module.tensor_store.materialized_bytes(),
            0,
            "external tensors must consume 0 materialized heap bytes"
        );
        for key in ["w_f32", "w_f16", "w_bf16", "sh_i64"] {
            let entry = module.tensor_store.get(key).expect("tensor present");
            assert!(
                matches!(entry.backing, TensorBacking::ExternalFile { .. }),
                "expected ExternalFile backing for `{key}`"
            );
        }
        assert_eq!(
            module
                .tensor_store
                .get("w_f32")
                .expect("w_f32")
                .to_f32_vec()
                .expect("read w_f32"),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            module
                .tensor_store
                .get("w_f16")
                .expect("w_f16")
                .to_f32_vec()
                .expect("read w_f16"),
            vec![1.0, -2.0]
        );
        assert_eq!(
            module
                .tensor_store
                .get("w_bf16")
                .expect("w_bf16")
                .to_f32_vec()
                .expect("read w_bf16"),
            vec![1.5, 4.0]
        );
        assert_eq!(
            module
                .tensor_store
                .get("sh_i64")
                .expect("sh_i64")
                .to_f32_vec()
                .expect("read sh_i64"),
            vec![2.0, 2.0]
        );
        // ConstantOfShape should have read the external scalar 3.5 and shape [2, 2]
        let mlir_text = crate::print_mlir(&module);
        assert!(
            mlir_text.contains("3.5"),
            "ConstantOfShape should emit external scalar 3.5: {mlir_text}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_external_data_security_and_truncation_errors() {
        let root = fresh_temp_dir("security_root");
        let model_dir = root.join("model");
        std::fs::create_dir_all(&model_dir).expect("create model dir");
        std::fs::create_dir_all(model_dir.join("subdir")).expect("create subdir");

        let outside = root.join("secret.bin");
        std::fs::write(&outside, vec![0u8; 64]).expect("write outside file");
        std::fs::write(model_dir.join("short.bin"), vec![0u8; 8]).expect("write short file");

        let build_single = |loc: &str, off: Option<u64>, len: Option<u64>| {
            let w = enc_ext_tensor("bad_w", 1, &[2, 2], loc, off, len);
            let n = enc_node("MatMul", "mm0", &["x", "bad_w"], &["y"], &[]);
            enc_model(
                "sec_test",
                &[enc_value_info("x", 1, &[2, 2])],
                &[enc_value_info("y", 1, &[2, 2])],
                &[w],
                &[n],
            )
        };

        // 1. Directory traversal via ../
        let m_trav = build_single("../secret.bin", Some(0), Some(16));
        let err = import_onnx_proto_bytes_with_base_dir(&m_trav, Some(&model_dir))
            .expect_err("traversal must fail");
        assert!(err.to_string().contains("bad_w"));

        // 2. Absolute path
        let abs_loc = outside.to_string_lossy().into_owned();
        let m_abs = build_single(&abs_loc, Some(0), Some(16));
        let err = import_onnx_proto_bytes_with_base_dir(&m_abs, Some(&model_dir))
            .expect_err("absolute path must fail");
        assert!(err.to_string().contains("bad_w"));

        // 3. Windows backslash path
        let m_bs = build_single("subdir\\weights.bin", Some(0), Some(16));
        let err = import_onnx_proto_bytes_with_base_dir(&m_bs, Some(&model_dir))
            .expect_err("backslash path must fail");
        assert!(err.to_string().contains("bad_w"));

        // 4. Non-regular file (directory)
        let m_dir = build_single("subdir", Some(0), Some(16));
        let err = import_onnx_proto_bytes_with_base_dir(&m_dir, Some(&model_dir))
            .expect_err("directory location must fail");
        assert!(err.to_string().contains("bad_w"));

        // 5. Missing sidecar
        let m_miss = build_single("missing.onnx_data", Some(0), Some(16));
        let err = import_onnx_proto_bytes_with_base_dir(&m_miss, Some(&model_dir))
            .expect_err("missing sidecar must fail");
        assert!(err.to_string().contains("bad_w"));

        // 6. Truncated sidecar (offset + length > file size)
        let m_trunc = build_single("short.bin", Some(0), Some(16));
        let err = import_onnx_proto_bytes_with_base_dir(&m_trunc, Some(&model_dir))
            .expect_err("truncated sidecar must fail");
        assert!(err.to_string().contains("bad_w"));
        assert!(err.to_string().contains("exceeds sidecar file"));

        // 7. Symlink escape outside model directory
        #[cfg(unix)]
        {
            let link = model_dir.join("escape.bin");
            std::os::unix::fs::symlink(&outside, &link).expect("create symlink");
            let m_sym = build_single("escape.bin", Some(0), Some(16));
            let err = import_onnx_proto_bytes_with_base_dir(&m_sym, Some(&model_dir))
                .expect_err("symlink escape must fail");
            assert!(err.to_string().contains("bad_w"));
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
