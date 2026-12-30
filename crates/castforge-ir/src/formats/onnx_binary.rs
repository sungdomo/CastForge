//! Binary ONNX protobuf graph-to-StableHLO IR lowering with multi-dtype `TensorStore` loading,
//! shape inference, multi-output graphs/nodes, and transformer/vision operator coverage.

use super::onnx_proto::{
    OnnxDim, OnnxGraphProto, OnnxNodeProto, OnnxTensorProto, OnnxValueInfoProto,
    decode_model_proto, decode_tensor_entry_with_base_dir, onnx_dtype_to_ir, unpack_4bit_nibbles,
    validate_static_dims,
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

struct ScopeFrame {
    types: HashMap<String, TensorType>,
    hint_types: HashMap<String, TensorType>,
    ssa_names: HashMap<String, String>,
    local_bindings: HashSet<String>,
    const_ints: HashMap<String, Vec<i64>>,
    const_floats: HashMap<String, Vec<f64>>,
}

struct LowerCtx {
    mlir: String,
    store: TensorStore,
    base_dir: Option<PathBuf>,
    types: HashMap<String, TensorType>,
    hint_types: HashMap<String, TensorType>,
    ssa_names: HashMap<String, String>,
    local_bindings: HashSet<String>,
    used_ssa: HashSet<String>,
    const_ints: HashMap<String, Vec<i64>>,
    const_floats: HashMap<String, Vec<f64>>,
    parent_scopes: Vec<ScopeFrame>,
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
            local_bindings: HashSet::new(),
            used_ssa: HashSet::new(),
            const_ints: HashMap::new(),
            const_floats: HashMap::new(),
            parent_scopes: Vec::new(),
            tmp_counter: 0,
        }
    }

    fn push_scope(&mut self) {
        let frame = ScopeFrame {
            types: self.types.clone(),
            hint_types: std::mem::take(&mut self.hint_types),
            ssa_names: self.ssa_names.clone(),
            local_bindings: std::mem::take(&mut self.local_bindings),
            const_ints: self.const_ints.clone(),
            const_floats: self.const_floats.clone(),
        };
        self.parent_scopes.push(frame);
    }

    fn pop_scope(&mut self) {
        if let Some(frame) = self.parent_scopes.pop() {
            self.types = frame.types;
            self.hint_types = frame.hint_types;
            self.ssa_names = frame.ssa_names;
            self.local_bindings = frame.local_bindings;
            self.const_ints = frame.const_ints;
            self.const_floats = frame.const_floats;
        }
    }

    fn take_buffer(&mut self) -> String {
        std::mem::take(&mut self.mlir)
    }

    fn restore_buffer(&mut self, prev: String) -> String {
        std::mem::replace(&mut self.mlir, prev)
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
        if self.local_bindings.contains(orig)
            && let Some(existing) = self.ssa_names.get(orig)
        {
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
        self.local_bindings.insert(orig.to_string());
        cand
    }

    fn bind_existing_ssa(&mut self, orig: &str, ssa: String) {
        self.ssa_names.insert(orig.to_string(), ssa);
        self.local_bindings.insert(orig.to_string());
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

    fn emit_dtype_min_const(&mut self, dtype: &DType) -> Result<String> {
        let lit = if dtype.is_float() {
            "-inf".to_string()
        } else {
            match dtype {
                DType::I8 => i8::MIN.to_string(),
                DType::I16 => i16::MIN.to_string(),
                DType::I32 => i32::MIN.to_string(),
                DType::I64 => i64::MIN.to_string(),
                DType::I4 => "-8".to_string(),
                DType::U8 | DType::U16 | DType::U32 | DType::U64 | DType::U4 => "0".to_string(),
                DType::I1 => "false".to_string(),
                other => bail!("MaxPool does not support dtype {other}"),
            }
        };
        let name = self.fresh_tmp("cmin");
        let ty = TensorType::new(Vec::new(), dtype.clone());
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
        if val.is_nan() {
            return "NaN".to_string();
        }
        if val.is_infinite() {
            return if val.is_sign_negative() {
                "-inf".to_string()
            } else {
                "inf".to_string()
            };
        }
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
    if raw_dims.len() > TensorType::MAX_TENSOR_RANK {
        bail!(
            "ONNX {ctx_label} `{}` rank ({}) exceeds MAX_TENSOR_RANK ({})",
            vi.name,
            raw_dims.len(),
            TensorType::MAX_TENSOR_RANK
        );
    }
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
            OnnxDim::Param(s) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    dims.push(Dim::Dynamic);
                } else {
                    dims.push(Dim::Symbolic(trimmed.to_string()));
                }
            }
            _ => dims.push(Dim::Dynamic),
        }
    }
    if static_vals.len() == dims.len() {
        let _ = validate_static_dims(&static_vals, &format!("{ctx_label} `{}`", vi.name))?;
    }
    Ok(Some(TensorType::new(dims, dtype)))
}

fn validate_ir_shape(shape: &[Dim], context: &str) -> Result<()> {
    if shape.len() > TensorType::MAX_TENSOR_RANK {
        bail!(
            "ONNX {context} rank ({}) exceeds MAX_TENSOR_RANK ({})",
            shape.len(),
            TensorType::MAX_TENSOR_RANK
        );
    }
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

fn attr_tensor<'a, 'b>(node: &'a OnnxNodeProto<'b>, name: &str) -> Option<&'a OnnxTensorProto<'b>> {
    node.attribute
        .iter()
        .find(|a| a.name == name)
        .and_then(|a| a.t.as_ref())
}

fn attr_graph<'a, 'b>(node: &'a OnnxNodeProto<'b>, name: &str) -> Option<&'a OnnxGraphProto<'b>> {
    node.attribute
        .iter()
        .find(|a| a.name == name)
        .and_then(|a| a.g.as_deref())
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
        "QLinearMatMul" => lower_qlinear_matmul(ctx, node, idx),
        "MatMulInteger" => lower_matmul_integer(ctx, node, idx),
        "MatMulNBits" => lower_matmul_nbits(ctx, node, idx),
        "QLinearConv" => lower_qlinear_conv(ctx, node, idx),
        "ConvInteger" => lower_conv_integer(ctx, node, idx),
        "If" => lower_if(ctx, node, idx),
        "Loop" => lower_loop(ctx, node, idx),
        "Scan" => lower_scan(ctx, node, idx),
        "Equal" | "Less" | "LessOrEqual" | "Greater" | "GreaterOrEqual" => {
            lower_compare(ctx, node, idx)
        }
        "Add" | "Sub" | "Mul" | "Div" | "Max" | "Min" | "Pow" => lower_binary(ctx, node, idx),
        "Relu" => lower_relu(ctx, node, idx),
        "Tanh" | "Exp" | "Log" | "Sqrt" | "Rsqrt" | "Sigmoid" | "Sin" | "Cos" | "Abs" | "Neg"
        | "Round" => lower_unary(ctx, node, idx),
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
        "ConvTranspose" => lower_conv_transpose(ctx, node, idx),
        "MaxPool" | "AveragePool" => lower_pool(ctx, node, idx),
        "GlobalAveragePool" => lower_global_average_pool(ctx, node, idx),
        "Resize" => lower_resize(ctx, node, idx),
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

fn first_output<'a>(node: &'a OnnxNodeProto<'_>, idx: usize) -> Result<&'a str> {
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

fn optional_input<'a>(node: &'a OnnxNodeProto<'_>, pos: usize) -> Option<&'a str> {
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

fn quant_clamp_bounds(out_dtype: &DType, idx: usize) -> Result<(f64, f64)> {
    match out_dtype {
        DType::I4 => Ok((-8.0, 7.0)),
        DType::U4 => Ok((0.0, 15.0)),
        DType::U8 => Ok((0.0, 255.0)),
        DType::I8 => Ok((-128.0, 127.0)),
        DType::U16 => Ok((0.0, 65535.0)),
        DType::I16 => Ok((-32768.0, 32767.0)),
        other => bail!("ONNX QuantizeLinear node {idx} unsupported output dtype {other}"),
    }
}

fn validate_blocked_quant_shape(
    param_shape: &[Dim],
    x_shape: &[Dim],
    axis: usize,
    block_size: i64,
    param_name: &str,
    op_name: &str,
    idx: usize,
) -> Result<(i64, i64)> {
    if param_shape.len() != x_shape.len() {
        bail!(
            "ONNX {op_name} node {idx} blocked `{param_name}` rank {} does not match input rank {}",
            param_shape.len(),
            x_shape.len()
        );
    }
    let axis_dim = match x_shape.get(axis) {
        Some(Dim::Static(d)) if *d > 0 => *d,
        other => bail!(
            "ONNX {op_name} node {idx} blocked quantization requires positive static axis {axis} \
             dimension, got {other:?}"
        ),
    };
    let n_blocks = (axis_dim as u64).div_ceil(block_size as u64) as i64;
    for (i, (pd, xd)) in param_shape.iter().zip(x_shape.iter()).enumerate() {
        if i == axis {
            if *pd != Dim::Static(n_blocks) {
                bail!(
                    "ONNX {op_name} node {idx} blocked `{param_name}` axis {axis} dim {pd:?} \
                     does not match expected blocks {n_blocks} (axis_dim={axis_dim}, \
                     block_size={block_size})"
                );
            }
        } else if pd != xd {
            bail!(
                "ONNX {op_name} node {idx} blocked `{param_name}` dim {i} ({pd:?}) does not match \
                 input dim ({xd:?})"
            );
        }
    }
    Ok((axis_dim, n_blocks))
}

fn emit_broadcast_blocked(
    ctx: &mut LowerCtx,
    src_ssa: &str,
    src_ty: &TensorType,
    blocked_shape: &[Dim],
    axis: usize,
) -> Result<String> {
    let rank = src_ty.shape.len();
    let dims: Vec<String> = (0..rank)
        .map(|i| if i <= axis { i } else { i + 1 }.to_string())
        .collect();
    let target_ty = TensorType::new(blocked_shape.to_vec(), src_ty.dtype.clone());
    let tmp = ctx.fresh_tmp("bc_blk");
    writeln!(
        ctx.mlir,
        "    %{tmp} = stablehlo.broadcast_in_dim %{src_ssa}, dims = [{}] \
         : ({src_ty}) -> {target_ty}",
        dims.join(", ")
    )?;
    Ok(tmp)
}

fn emit_pad_for_blocks(
    ctx: &mut LowerCtx,
    x_ssa: &str,
    x_ty: &TensorType,
    axis: usize,
    pad_len: i64,
) -> Result<(String, TensorType)> {
    if pad_len == 0 {
        return Ok((x_ssa.to_string(), x_ty.clone()));
    }
    let rank = x_ty.shape.len();
    let low = vec![0i64; rank];
    let mut high = vec![0i64; rank];
    high[axis] = pad_len;
    let inter = vec![0i64; rank];
    let zero = ctx.emit_scalar_const(0.0, &x_ty.dtype, &[])?;
    let scalar_ty = TensorType::new(Vec::new(), x_ty.dtype.clone());
    let mut padded_shape = x_ty.shape.clone();
    if let Dim::Static(d) = padded_shape[axis] {
        padded_shape[axis] = Dim::Static(d + pad_len);
    }
    let padded_ty = TensorType::new(padded_shape, x_ty.dtype.clone());
    let padded = ctx.fresh_tmp("blk_pad");
    writeln!(
        ctx.mlir,
        "    %{padded} = stablehlo.pad %{x_ssa}, %{zero} \
         {{edge_padding_low = [{}], edge_padding_high = [{}], interior_padding = [{}]}} \
         : ({x_ty}, {scalar_ty}) -> {padded_ty}",
        fmt_i64_list(&low),
        fmt_i64_list(&high),
        fmt_i64_list(&inter),
    )?;
    Ok((padded, padded_ty))
}

fn emit_unpad_from_blocks(
    ctx: &mut LowerCtx,
    src_ssa: &str,
    src_ty: &TensorType,
    out_ssa: &str,
    out_ty: &TensorType,
) -> Result<()> {
    let rank = out_ty.shape.len();
    let starts = vec![0i64; rank];
    let limits = static_dims_of(&out_ty.shape)
        .ok_or_else(|| anyhow!("Blocked quantization unpad requires static output shape"))?;
    let strides = vec![1i64; rank];
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.slice %{src_ssa} \
         {{start_indices = [{}], limit_indices = [{}], strides = [{}]}} \
         : ({src_ty}) -> {out_ty}",
        fmt_i64_list(&starts),
        fmt_i64_list(&limits),
        fmt_i64_list(&strides),
    )?;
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
    let block_size = attr_i64(node, "block_size").unwrap_or(0);
    if block_size < 0 {
        bail!("ONNX QuantizeLinear node {idx} has negative block_size={block_size}");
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
    let output_dtype_attr = attr_i64(node, "output_dtype");
    let out_dtype = if let Some(code) = output_dtype_attr {
        onnx_dtype_to_ir(code as i32)?
    } else if let Some(hint) = ctx.hint_types.get(out_orig) {
        hint.dtype.clone()
    } else if let Some(zp_name) = zp_opt {
        ctx.type_of(zp_name)?.dtype
    } else {
        DType::U8
    };
    let (q_min, q_max) = quant_clamp_bounds(&out_dtype, idx)?;
    let out_ty = TensorType::new(x_ty.shape.clone(), out_dtype.clone());

    if block_size == 0 {
        validate_quant_param_shape(&scale_ty.shape, &x_ty.shape, axis, "y_scale", idx)?;
        let scale_bc = ctx.emit_broadcast_channel(&scale_ssa, &scale_ty, &x_ty.shape, axis)?;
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
        let rounded = ctx.fresh_tmp("ql_round");
        writeln!(
            ctx.mlir,
            "    %{rounded} = stablehlo.round_nearest_even %{shifted} : {x_ty}"
        )?;
        let lo_c = ctx.emit_scalar_const(q_min, &x_ty.dtype, &x_ty.shape)?;
        let hi_c = ctx.emit_scalar_const(q_max, &x_ty.dtype, &x_ty.shape)?;
        let clamped = ctx.fresh_tmp("ql_clamp");
        writeln!(
            ctx.mlir,
            "    %{clamped} = \"stablehlo.clamp\"(%{lo_c}, %{rounded}, %{hi_c}) \
             : ({x_ty}, {x_ty}, {x_ty}) -> {x_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.convert %{clamped} : ({x_ty}) -> {out_ty}"
        )?;
        ctx.types.insert(out_orig.to_string(), out_ty);
        return Ok(());
    }

    // Blocked opset-21 QuantizeLinear (block_size > 0)
    let (axis_dim, n_blocks) = validate_blocked_quant_shape(
        &scale_ty.shape,
        &x_ty.shape,
        axis,
        block_size,
        "y_scale",
        "QuantizeLinear",
        idx,
    )?;
    let pad_len = n_blocks
        .checked_mul(block_size)
        .and_then(|p| p.checked_sub(axis_dim))
        .ok_or_else(|| {
            anyhow!(
                "ONNX QuantizeLinear node {idx} blocked shape overflow \
                 (n_blocks={n_blocks}, block_size={block_size}, axis_dim={axis_dim})"
            )
        })?;
    let (x_pad_ssa, x_pad_ty) = emit_pad_for_blocks(ctx, &x_ssa, &x_ty, axis, pad_len)?;

    let mut blocked_shape = Vec::with_capacity(x_ty.shape.len() + 1);
    for (i, d) in x_ty.shape.iter().enumerate() {
        if i == axis {
            blocked_shape.push(Dim::Static(n_blocks));
            blocked_shape.push(Dim::Static(block_size));
        } else {
            blocked_shape.push(d.clone());
        }
    }
    let blocked_f_ty = TensorType::new(blocked_shape.clone(), x_ty.dtype.clone());
    let blocked_q_ty = TensorType::new(blocked_shape.clone(), out_dtype.clone());

    let x_blk = ctx.fresh_tmp("ql_blk");
    writeln!(
        ctx.mlir,
        "    %{x_blk} = stablehlo.reshape %{x_pad_ssa} : ({x_pad_ty}) -> {blocked_f_ty}"
    )?;
    let scale_bc = emit_broadcast_blocked(ctx, &scale_ssa, &scale_ty, &blocked_shape, axis)?;
    let scaled = ctx.fresh_tmp("ql_div");
    writeln!(
        ctx.mlir,
        "    %{scaled} = stablehlo.divide %{x_blk}, %{scale_bc} : {blocked_f_ty}"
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
        let _ = validate_blocked_quant_shape(
            &zp_ty.shape,
            &x_ty.shape,
            axis,
            block_size,
            "y_zero_point",
            "QuantizeLinear",
            idx,
        )?;
        let zp_f = ctx.fresh_tmp("ql_zpf");
        let zp_f_ty = TensorType::new(zp_ty.shape.clone(), x_ty.dtype.clone());
        writeln!(
            ctx.mlir,
            "    %{zp_f} = stablehlo.convert %{zp_ssa} : ({zp_ty}) -> {zp_f_ty}"
        )?;
        let zp_bc = emit_broadcast_blocked(ctx, &zp_f, &zp_f_ty, &blocked_shape, axis)?;
        let added = ctx.fresh_tmp("ql_add");
        writeln!(
            ctx.mlir,
            "    %{added} = stablehlo.add %{scaled}, %{zp_bc} : {blocked_f_ty}"
        )?;
        added
    } else {
        scaled
    };
    let rounded = ctx.fresh_tmp("ql_round");
    writeln!(
        ctx.mlir,
        "    %{rounded} = stablehlo.round_nearest_even %{shifted} : {blocked_f_ty}"
    )?;
    let lo_c = ctx.emit_scalar_const(q_min, &x_ty.dtype, &blocked_shape)?;
    let hi_c = ctx.emit_scalar_const(q_max, &x_ty.dtype, &blocked_shape)?;
    let clamped = ctx.fresh_tmp("ql_clamp");
    writeln!(
        ctx.mlir,
        "    %{clamped} = \"stablehlo.clamp\"(%{lo_c}, %{rounded}, %{hi_c}) \
         : ({blocked_f_ty}, {blocked_f_ty}, {blocked_f_ty}) -> {blocked_f_ty}"
    )?;
    let q_blk = ctx.fresh_tmp("ql_qblk");
    writeln!(
        ctx.mlir,
        "    %{q_blk} = stablehlo.convert %{clamped} : ({blocked_f_ty}) -> {blocked_q_ty}"
    )?;
    if pad_len == 0 {
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.reshape %{q_blk} : ({blocked_q_ty}) -> {out_ty}"
        )?;
    } else {
        let padded_q_ty = TensorType::new(x_pad_ty.shape, out_dtype);
        let q_pad = ctx.fresh_tmp("ql_qpad");
        writeln!(
            ctx.mlir,
            "    %{q_pad} = stablehlo.reshape %{q_blk} : ({blocked_q_ty}) -> {padded_q_ty}"
        )?;
        emit_unpad_from_blocks(ctx, &q_pad, &padded_q_ty, &out_ssa, &out_ty)?;
    }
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
    let block_size = attr_i64(node, "block_size").unwrap_or(0);
    if block_size < 0 {
        bail!("ONNX DequantizeLinear node {idx} has negative block_size={block_size}");
    }
    let out_dtype = scale_ty.dtype.clone();
    let out_ty = TensorType::new(x_ty.shape.clone(), out_dtype.clone());
    let axis = norm_axis(attr_i64(node, "axis").unwrap_or(1), x_ty.shape.len());

    if block_size == 0 {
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
        return Ok(());
    }

    // Blocked opset-21 DequantizeLinear (block_size > 0)
    let (axis_dim, n_blocks) = validate_blocked_quant_shape(
        &scale_ty.shape,
        &x_ty.shape,
        axis,
        block_size,
        "x_scale",
        "DequantizeLinear",
        idx,
    )?;
    let pad_len = n_blocks
        .checked_mul(block_size)
        .and_then(|p| p.checked_sub(axis_dim))
        .ok_or_else(|| {
            anyhow!(
                "ONNX DequantizeLinear node {idx} blocked shape overflow \
                 (n_blocks={n_blocks}, block_size={block_size}, axis_dim={axis_dim})"
            )
        })?;
    let xf = ctx.fresh_tmp("dql_f");
    writeln!(
        ctx.mlir,
        "    %{xf} = stablehlo.convert %{x_ssa} : ({x_ty}) -> {out_ty}"
    )?;
    let (xf_pad, xf_pad_ty) = emit_pad_for_blocks(ctx, &xf, &out_ty, axis, pad_len)?;

    let mut blocked_shape = Vec::with_capacity(x_ty.shape.len() + 1);
    for (i, d) in x_ty.shape.iter().enumerate() {
        if i == axis {
            blocked_shape.push(Dim::Static(n_blocks));
            blocked_shape.push(Dim::Static(block_size));
        } else {
            blocked_shape.push(d.clone());
        }
    }
    let blocked_f_ty = TensorType::new(blocked_shape.clone(), out_dtype.clone());
    let xf_blk = ctx.fresh_tmp("dql_blk");
    writeln!(
        ctx.mlir,
        "    %{xf_blk} = stablehlo.reshape %{xf_pad} : ({xf_pad_ty}) -> {blocked_f_ty}"
    )?;
    let scale_bc = emit_broadcast_blocked(ctx, &scale_ssa, &scale_ty, &blocked_shape, axis)?;
    let shifted = if let Some(zp_name) = zp_opt {
        let zp_ssa = ctx.ssa_of(zp_name)?;
        let zp_ty = ctx.type_of(zp_name)?;
        let _ = validate_blocked_quant_shape(
            &zp_ty.shape,
            &x_ty.shape,
            axis,
            block_size,
            "x_zero_point",
            "DequantizeLinear",
            idx,
        )?;
        let zp_f = ctx.fresh_tmp("dql_zpf");
        let zp_f_ty = TensorType::new(zp_ty.shape.clone(), out_dtype);
        writeln!(
            ctx.mlir,
            "    %{zp_f} = stablehlo.convert %{zp_ssa} : ({zp_ty}) -> {zp_f_ty}"
        )?;
        let zp_bc = emit_broadcast_blocked(ctx, &zp_f, &zp_f_ty, &blocked_shape, axis)?;
        let sub = ctx.fresh_tmp("dql_sub");
        writeln!(
            ctx.mlir,
            "    %{sub} = stablehlo.subtract %{xf_blk}, %{zp_bc} : {blocked_f_ty}"
        )?;
        sub
    } else {
        xf_blk
    };
    let prod_blk = ctx.fresh_tmp("dql_mul");
    writeln!(
        ctx.mlir,
        "    %{prod_blk} = stablehlo.multiply %{shifted}, %{scale_bc} : {blocked_f_ty}"
    )?;
    if pad_len == 0 {
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.reshape %{prod_blk} : ({blocked_f_ty}) -> {out_ty}"
        )?;
    } else {
        let prod_pad = ctx.fresh_tmp("dql_unblk");
        writeln!(
            ctx.mlir,
            "    %{prod_pad} = stablehlo.reshape %{prod_blk} : ({blocked_f_ty}) -> {xf_pad_ty}"
        )?;
        emit_unpad_from_blocks(ctx, &prod_pad, &xf_pad_ty, &out_ssa, &out_ty)?;
    }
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
        "Round" => "round_nearest_even",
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

    let hint = ctx.hint_types.get(out_orig).cloned();
    let (strides, hlo_pads, dilations, group, out_shape) =
        parse_conv_attrs_and_out_shape(node, &x_ty, &w_ty, hint.as_ref(), idx)?;
    let out_ty = TensorType::new(out_shape.clone(), x_ty.dtype.clone());

    let conv_ssa = if bias_opt.is_some() {
        ctx.fresh_tmp("conv")
    } else {
        out_ssa.clone()
    };

    emit_nchw_convolution(
        ctx,
        (&x_ssa, &x_ty),
        (&w_ssa, &w_ty),
        (&conv_ssa, &out_ty),
        &strides,
        &hlo_pads,
        &dilations,
        group,
    )?;

    if let Some(b_name) = bias_opt {
        let b_ssa = ctx.ssa_of(b_name)?;
        let b_ty = ctx.type_of(b_name)?;
        if b_ty.shape.len() != 1 || b_ty.shape[0] != w_ty.shape[0] {
            bail!(
                "ONNX Conv node {idx} bias B must be 1D with length matching output channels \
                 ({}), got {b_ty}",
                w_ty.shape[0]
            );
        }
        if b_ty.dtype != x_ty.dtype {
            bail!(
                "ONNX Conv node {idx} bias B dtype {} does not match input dtype {}",
                b_ty.dtype,
                x_ty.dtype
            );
        }
        let b_bc = ctx.emit_broadcast_channel(&b_ssa, &b_ty, &out_shape, 1)?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.add %{conv_ssa}, %{b_bc} : {out_ty}"
        )?;
    }
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

const MAX_POOL_MASK_ELEMS: i64 = 16 * 1024 * 1024;

fn lower_pool(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let op_name = node.op_type.as_str();
    let is_max = op_name == "MaxPool";
    if is_max && node.output.len() > 1 && !node.output[1].is_empty() {
        bail!("ONNX MaxPool node {idx} does not support secondary Indices output");
    }
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "X")?;
    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    if !is_max && !x_ty.dtype.is_float() {
        bail!(
            "ONNX {op_name} node {idx} requires floating-point input dtype, got {}",
            x_ty.dtype
        );
    }
    let rank = x_ty.shape.len();
    if rank < 3 {
        bail!("ONNX {op_name} node {idx} requires rank >= 3 (N, C, spatial...), got rank {rank}");
    }
    let spatial_rank = rank - 2;
    if spatial_rank > 2 {
        bail!(
            "ONNX {op_name} node {idx} does not support {spatial_rank}D volumetric pooling \
             (only 1D and 2D spatial pooling are supported)"
        );
    }

    let kernel_shape: Vec<i64> = attr_ints(node, "kernel_shape")
        .map(<[i64]>::to_vec)
        .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} missing required `kernel_shape`"))?;
    if kernel_shape.len() != spatial_rank || kernel_shape.iter().any(|&k| k <= 0) {
        bail!("ONNX {op_name} node {idx} has invalid kernel_shape {kernel_shape:?}");
    }
    let strides: Vec<i64> = attr_ints(node, "strides")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![1; spatial_rank]);
    if strides.len() != spatial_rank || strides.iter().any(|&s| s <= 0) {
        bail!("ONNX {op_name} node {idx} has invalid strides {strides:?}");
    }
    let dilations: Vec<i64> = attr_ints(node, "dilations")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![1; spatial_rank]);
    if dilations.len() != spatial_rank || dilations.iter().any(|&d| d <= 0) {
        bail!("ONNX {op_name} node {idx} has invalid dilations {dilations:?}");
    }
    let auto_pad_raw = attr_str(node, "auto_pad");
    let auto_pad = auto_pad_raw.as_deref().unwrap_or("NOTSET");
    let ceil_mode = attr_i64(node, "ceil_mode").unwrap_or(0) != 0;
    let count_include_pad = attr_i64(node, "count_include_pad").unwrap_or(0) != 0;
    if ceil_mode && matches!(auto_pad, "SAME_UPPER" | "SAME_LOWER") {
        bail!(
            "ONNX {op_name} node {idx} does not support ceil_mode=1 combined with \
             auto_pad=`{auto_pad}`"
        );
    }

    let mut pad_lo = vec![0i64; spatial_rank];
    let mut pad_hi = vec![0i64; spatial_rank];
    match auto_pad {
        "NOTSET" => {
            if let Some(raw_pads) = attr_ints(node, "pads") {
                if raw_pads.len() != 2 * spatial_rank || raw_pads.iter().any(|&p| p < 0) {
                    bail!("ONNX {op_name} node {idx} has invalid pads {raw_pads:?}");
                }
                pad_lo[..spatial_rank].copy_from_slice(&raw_pads[..spatial_rank]);
                pad_hi[..spatial_rank].copy_from_slice(&raw_pads[spatial_rank..2 * spatial_rank]);
            }
        }
        "VALID" => {}
        "SAME_UPPER" | "SAME_LOWER" => {
            for s in 0..spatial_rank {
                let Dim::Static(in_d) = x_ty.shape[2 + s] else {
                    bail!(
                        "ONNX {op_name} node {idx} with auto_pad=`{auto_pad}` requires static \
                         spatial dimensions"
                    );
                };
                if in_d <= 0 {
                    bail!("ONNX {op_name} node {idx} requires positive spatial dim, got {in_d}");
                }
                let eff_k = (kernel_shape[s] - 1)
                    .checked_mul(dilations[s])
                    .and_then(|v| v.checked_add(1))
                    .ok_or_else(|| {
                        anyhow!("ONNX {op_name} node {idx} effective kernel overflow")
                    })?;
                let out_d = in_d
                    .checked_add(strides[s] - 1)
                    .map(|v| v / strides[s])
                    .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} output dim overflow"))?;
                let total = (out_d - 1)
                    .checked_mul(strides[s])
                    .and_then(|v| v.checked_add(eff_k))
                    .and_then(|v| v.checked_sub(in_d))
                    .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} padding overflow"))?
                    .max(0);
                if auto_pad == "SAME_UPPER" {
                    pad_lo[s] = total / 2;
                    pad_hi[s] = total - pad_lo[s];
                } else {
                    pad_hi[s] = total / 2;
                    pad_lo[s] = total - pad_hi[s];
                }
            }
        }
        other => bail!("ONNX {op_name} node {idx} has unsupported auto_pad=`{other}`"),
    }

    let mut out_shape = vec![x_ty.shape[0].clone(), x_ty.shape[1].clone()];
    let mut eff_pad_hi = pad_hi.clone();
    let mut has_extra_ceil_pad = false;
    for s in 0..spatial_rank {
        let dim = match &x_ty.shape[2 + s] {
            Dim::Static(in_d) => {
                if *in_d <= 0 {
                    bail!("ONNX {op_name} node {idx} requires positive spatial dim, got {in_d}");
                }
                let eff_k = (kernel_shape[s] - 1)
                    .checked_mul(dilations[s])
                    .and_then(|v| v.checked_add(1))
                    .ok_or_else(|| {
                        anyhow!("ONNX {op_name} node {idx} effective kernel overflow")
                    })?;
                let padded = in_d
                    .checked_add(pad_lo[s])
                    .and_then(|v| v.checked_add(pad_hi[s]))
                    .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} padded extent overflow"))?;
                if padded < eff_k {
                    bail!(
                        "ONNX {op_name} node {idx} effective kernel {eff_k} exceeds padded \
                         input {padded}"
                    );
                }
                let mut out_d = if ceil_mode {
                    (padded - eff_k)
                        .checked_add(strides[s] - 1)
                        .and_then(|v| (v / strides[s]).checked_add(1))
                        .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} output dim overflow"))?
                } else {
                    ((padded - eff_k) / strides[s])
                        .checked_add(1)
                        .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} output dim overflow"))?
                };
                if ceil_mode && out_d > 1 {
                    let last_start = (out_d - 1)
                        .checked_mul(strides[s])
                        .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} stride overflow"))?;
                    let valid_end = in_d
                        .checked_add(pad_lo[s])
                        .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} pad overflow"))?;
                    if last_start >= valid_end {
                        out_d -= 1;
                    }
                }
                let needed_hi = (out_d - 1)
                    .checked_mul(strides[s])
                    .and_then(|v| v.checked_add(eff_k))
                    .and_then(|v| v.checked_sub(*in_d))
                    .and_then(|v| v.checked_sub(pad_lo[s]))
                    .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} ceil pad overflow"))?
                    .max(0);
                if needed_hi > pad_hi[s] {
                    eff_pad_hi[s] = needed_hi;
                    has_extra_ceil_pad = true;
                }
                Dim::Static(out_d)
            }
            _ => {
                if ceil_mode {
                    bail!(
                        "ONNX {op_name} node {idx} with ceil_mode=1 requires static spatial \
                         dimensions"
                    );
                }
                Dim::Dynamic
            }
        };
        out_shape.push(dim);
    }
    let out_ty = TensorType::new(out_shape.clone(), x_ty.dtype.clone());

    let mut win_dims = vec![1i64, 1i64];
    win_dims.extend_from_slice(&kernel_shape);
    let mut win_strides = vec![1i64, 1i64];
    win_strides.extend_from_slice(&strides);
    let mut win_dils = vec![1i64, 1i64];
    win_dils.extend_from_slice(&dilations);
    let mut hlo_pads = vec![0i64, 0, 0, 0];
    for s in 0..spatial_rank {
        hlo_pads.push(pad_lo[s]);
        hlo_pads.push(eff_pad_hi[s]);
    }

    let dil_attr = if dilations.iter().any(|&d| d != 1) {
        format!(", window_dilations = [{}]", fmt_i64_list(&win_dils))
    } else {
        String::new()
    };
    let scalar_ty = TensorType::new(Vec::new(), x_ty.dtype.clone());

    if is_max {
        let init_ssa = ctx.emit_dtype_min_const(&x_ty.dtype)?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.reduce_window %{x_ssa}, %{init_ssa} \
             {{window_dimensions = [{}], window_strides = [{}], padding = [{}]{dil_attr}, \
             reducer = \"stablehlo.maximum\"}} : ({x_ty}, {scalar_ty}) -> {out_ty}",
            fmt_i64_list(&win_dims),
            fmt_i64_list(&win_strides),
            fmt_i64_list(&hlo_pads),
        )?;
    } else {
        let zero_ssa = ctx.emit_scalar_const(0.0, &x_ty.dtype, &[])?;
        let sum_ssa = ctx.fresh_tmp("avgpool_sum");
        writeln!(
            ctx.mlir,
            "    %{sum_ssa} = stablehlo.reduce_window %{x_ssa}, %{zero_ssa} \
             {{window_dimensions = [{}], window_strides = [{}], padding = [{}]{dil_attr}, \
             reducer = \"stablehlo.add\"}} : ({x_ty}, {scalar_ty}) -> {out_ty}",
            fmt_i64_list(&win_dims),
            fmt_i64_list(&win_strides),
            fmt_i64_list(&hlo_pads),
        )?;

        let any_pad =
            pad_lo.iter().any(|&p| p > 0) || pad_hi.iter().any(|&p| p > 0) || has_extra_ceil_pad;
        if !any_pad || (count_include_pad && !has_extra_ceil_pad) {
            let area: i64 = kernel_shape
                .iter()
                .try_fold(1i64, |acc, &k| acc.checked_mul(k))
                .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} kernel area overflow"))?;
            let inv = ctx.emit_scalar_const(1.0 / (area.max(1) as f64), &x_ty.dtype, &out_shape)?;
            writeln!(
                ctx.mlir,
                "    %{out_ssa} = stablehlo.multiply %{sum_ssa}, %{inv} : {out_ty}"
            )?;
        } else {
            // Compute per-position valid element count via reduce_window over a 1x1x... ones mask.
            let mut mask_shape = vec![Dim::Static(1), Dim::Static(1)];
            let mut mask_pads = vec![0i64, 0, 0, 0];
            let mut mask_elems = 1i64;
            for s in 0..spatial_rank {
                let Dim::Static(in_d) = x_ty.shape[2 + s] else {
                    bail!(
                        "ONNX AveragePool node {idx} with padding and count_include_pad=0 \
                         requires static spatial dimensions"
                    );
                };
                let m_d = if count_include_pad {
                    // Explicit pads count as valid; only extra ceil_mode padding is excluded.
                    mask_pads.push(0);
                    mask_pads.push(eff_pad_hi[s] - pad_hi[s]);
                    in_d.checked_add(pad_lo[s])
                        .and_then(|v| v.checked_add(pad_hi[s]))
                        .ok_or_else(|| {
                            anyhow!("ONNX AveragePool node {idx} mask extent overflow")
                        })?
                } else {
                    mask_pads.push(pad_lo[s]);
                    mask_pads.push(eff_pad_hi[s]);
                    in_d
                };
                mask_elems = mask_elems.checked_mul(m_d).ok_or_else(|| {
                    anyhow!("ONNX AveragePool node {idx} mask element count overflow")
                })?;
                if mask_elems > MAX_POOL_MASK_ELEMS {
                    bail!(
                        "ONNX AveragePool node {idx} mask tensor size {mask_elems} exceeds \
                         limit {MAX_POOL_MASK_ELEMS}"
                    );
                }
                mask_shape.push(Dim::Static(m_d));
            }
            let mask_ty = TensorType::new(mask_shape.clone(), x_ty.dtype.clone());
            let mut cnt_shape = vec![Dim::Static(1), Dim::Static(1)];
            cnt_shape.extend_from_slice(&out_shape[2..]);
            let cnt_ty = TensorType::new(cnt_shape.clone(), x_ty.dtype.clone());
            let ones_ssa = ctx.emit_scalar_const(1.0, &x_ty.dtype, &mask_shape)?;
            let cnt_ssa = ctx.fresh_tmp("avgpool_cnt");
            writeln!(
                ctx.mlir,
                "    %{cnt_ssa} = stablehlo.reduce_window %{ones_ssa}, %{zero_ssa} \
                 {{window_dimensions = [{}], window_strides = [{}], padding = [{}]{dil_attr}, \
                 reducer = \"stablehlo.add\"}} : ({mask_ty}, {scalar_ty}) -> {cnt_ty}",
                fmt_i64_list(&win_dims),
                fmt_i64_list(&win_strides),
                fmt_i64_list(&mask_pads),
            )?;
            // Guard against 0/0 = NaN on windows that land completely inside explicit padding.
            let one_cnt_ssa = ctx.emit_scalar_const(1.0, &x_ty.dtype, &cnt_shape)?;
            let safe_cnt_ssa = ctx.fresh_tmp("avgpool_safe_cnt");
            writeln!(
                ctx.mlir,
                "    %{safe_cnt_ssa} = stablehlo.maximum %{cnt_ssa}, %{one_cnt_ssa} : {cnt_ty}"
            )?;
            let cnt_bc = ctx.emit_broadcast(&safe_cnt_ssa, &cnt_ty, &out_shape)?;
            writeln!(
                ctx.mlir,
                "    %{out_ssa} = stablehlo.divide %{sum_ssa}, %{cnt_bc} : {out_ty}"
            )?;
        }
    }
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_global_average_pool(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "X")?;
    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    if !x_ty.dtype.is_float() {
        bail!(
            "ONNX GlobalAveragePool node {idx} requires floating-point input dtype, got {}",
            x_ty.dtype
        );
    }
    let rank = x_ty.shape.len();
    if rank < 3 {
        bail!(
            "ONNX GlobalAveragePool node {idx} requires rank >= 3 (N, C, spatial...), \
             got rank {rank}"
        );
    }

    let mut spatial_area = 1i64;
    for dim in &x_ty.shape[2..rank] {
        match *dim {
            Dim::Static(d) if d > 0 => {
                spatial_area = spatial_area.checked_mul(d).ok_or_else(|| {
                    anyhow!("ONNX GlobalAveragePool node {idx} spatial area overflow")
                })?;
            }
            _ => bail!(
                "ONNX GlobalAveragePool node {idx} requires static positive spatial dimensions"
            ),
        }
    }
    let axes: Vec<i64> = (2..rank).map(|a| a as i64).collect();
    let reduced_shape = vec![x_ty.shape[0].clone(), x_ty.shape[1].clone()];
    let reduced_ty = TensorType::new(reduced_shape.clone(), x_ty.dtype.clone());
    let mut final_shape = reduced_shape;
    final_shape.resize(rank, Dim::Static(1));
    let final_ty = TensorType::new(final_shape, x_ty.dtype.clone());

    let zero_ssa = ctx.emit_scalar_const(0.0, &x_ty.dtype, &[])?;
    let scalar_ty = TensorType::new(Vec::new(), x_ty.dtype.clone());
    let red_ssa = ctx.fresh_tmp("gap_sum");
    writeln!(
        ctx.mlir,
        "    %{red_ssa} = stablehlo.reduce %{x_ssa}, %{zero_ssa} \
         {{dimensions = [{}], reducer = \"stablehlo.add\"}} : ({x_ty}, {scalar_ty}) -> \
         {reduced_ty}",
        fmt_i64_list(&axes),
    )?;
    let inv_ssa =
        ctx.emit_scalar_const(1.0 / (spatial_area as f64), &x_ty.dtype, &reduced_ty.shape)?;
    let mean_ssa = ctx.fresh_tmp("gap_mean");
    writeln!(
        ctx.mlir,
        "    %{mean_ssa} = stablehlo.multiply %{red_ssa}, %{inv_ssa} : {reduced_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.reshape %{mean_ssa} : ({reduced_ty}) -> {final_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), final_ty);
    Ok(())
}

fn lower_conv_transpose(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "X")?;
    let w_name = input_at(node, 1, "W")?;
    let bias_opt = optional_input(node, 2);
    let x_ssa = ctx.ssa_of(x_name)?;
    let w_ssa = ctx.ssa_of(w_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let w_ty = ctx.type_of(w_name)?;

    let rank = x_ty.shape.len();
    if rank != 4 || w_ty.shape.len() != 4 {
        bail!(
            "ONNX ConvTranspose node {idx} only supports 4D NCHW tensors (2D spatial), \
             got input rank {rank} and weight rank {}",
            w_ty.shape.len()
        );
    }
    let spatial_rank = rank - 2;
    let group = attr_i64(node, "group").unwrap_or(1);
    if group <= 0 {
        bail!("ONNX ConvTranspose node {idx} has non-positive group={group}");
    }
    let (Dim::Static(c_in), Dim::Static(w_in), Dim::Static(w_out_g)) =
        (&x_ty.shape[1], &w_ty.shape[0], &w_ty.shape[1])
    else {
        bail!("ONNX ConvTranspose node {idx} requires static channel dimensions");
    };
    if *c_in <= 0 || *w_out_g <= 0 {
        bail!("ONNX ConvTranspose node {idx} requires positive channel dimensions");
    }
    if *c_in != *w_in {
        bail!("ONNX ConvTranspose node {idx} input channels {c_in} != weight dim[0] {w_in}");
    }
    if *c_in % group != 0 {
        bail!("ONNX ConvTranspose node {idx} input channels {c_in} not divisible by group={group}");
    }
    let c_in_g = *c_in / group;
    let c_out = w_out_g
        .checked_mul(group)
        .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} output channel overflow"))?;

    let strides: Vec<i64> = attr_ints(node, "strides")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![1; spatial_rank]);
    let dilations: Vec<i64> = attr_ints(node, "dilations")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![1; spatial_rank]);
    let output_padding: Vec<i64> = attr_ints(node, "output_padding")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![0; spatial_rank]);
    if strides.len() != spatial_rank || strides.iter().any(|&s| s <= 0) {
        bail!("ONNX ConvTranspose node {idx} has invalid strides {strides:?}");
    }
    if dilations.len() != spatial_rank || dilations.iter().any(|&d| d <= 0) {
        bail!("ONNX ConvTranspose node {idx} has invalid dilations {dilations:?}");
    }
    if output_padding.len() != spatial_rank || output_padding.iter().any(|&p| p < 0) {
        bail!("ONNX ConvTranspose node {idx} has invalid output_padding {output_padding:?}");
    }

    let auto_pad_raw = attr_str(node, "auto_pad");
    let auto_pad = auto_pad_raw.as_deref().unwrap_or("NOTSET");
    let explicit_out_shape = attr_ints(node, "output_shape").map(<[i64]>::to_vec);
    let mut pad_lo = vec![0i64; spatial_rank];
    let mut pad_hi = vec![0i64; spatial_rank];
    let mut out_spatial = Vec::with_capacity(spatial_rank);
    let mut k_dims = Vec::with_capacity(spatial_rank);
    let mut in_spatial = Vec::with_capacity(spatial_rank);

    for s in 0..spatial_rank {
        let (Dim::Static(in_d), Dim::Static(k_d)) = (&x_ty.shape[2 + s], &w_ty.shape[2 + s]) else {
            bail!("ONNX ConvTranspose node {idx} requires static spatial dimensions");
        };
        if *in_d <= 0 || *k_d <= 0 {
            bail!(
                "ONNX ConvTranspose node {idx} requires positive spatial/kernel dims, \
                 got in={in_d}, k={k_d}"
            );
        }
        in_spatial.push(*in_d);
        k_dims.push(*k_d);
    }
    if let Some(ks) = attr_ints(node, "kernel_shape")
        && (ks.len() != spatial_rank || ks != k_dims.as_slice())
    {
        bail!(
            "ONNX ConvTranspose node {idx} kernel_shape {ks:?} does not match weight spatial \
             dims {k_dims:?}"
        );
    }

    let explicit_spatial: Option<Vec<i64>> = if let Some(ref eos) = explicit_out_shape {
        if eos.len() == spatial_rank {
            if eos.iter().any(|&d| d <= 0) {
                bail!("ONNX ConvTranspose node {idx} has non-positive output_shape {eos:?}");
            }
            Some(eos.clone())
        } else if eos.len() == rank {
            if eos.iter().any(|&d| d <= 0) {
                bail!("ONNX ConvTranspose node {idx} has non-positive output_shape {eos:?}");
            }
            if let Dim::Static(n) = x_ty.shape[0]
                && eos[0] != n
            {
                bail!(
                    "ONNX ConvTranspose node {idx} output_shape batch {} != input batch {n}",
                    eos[0]
                );
            }
            if eos[1] != c_out {
                bail!(
                    "ONNX ConvTranspose node {idx} output_shape channels {} != {c_out}",
                    eos[1]
                );
            }
            Some(eos[2..].to_vec())
        } else {
            bail!(
                "ONNX ConvTranspose node {idx} output_shape {eos:?} must have length \
                 {spatial_rank} or {rank}"
            );
        }
    } else {
        None
    };

    if !matches!(auto_pad, "NOTSET" | "VALID" | "SAME_UPPER" | "SAME_LOWER") {
        bail!("ONNX ConvTranspose node {idx} has unsupported auto_pad=`{auto_pad}`");
    }

    if let Some(ref targets) = explicit_spatial {
        for s in 0..spatial_rank {
            let eff_k = (k_dims[s] - 1)
                .checked_mul(dilations[s])
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} eff_k overflow"))?;
            let base = strides[s]
                .checked_mul(in_spatial[s] - 1)
                .and_then(|v| v.checked_add(output_padding[s]))
                .and_then(|v| v.checked_add(eff_k))
                .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} extent overflow"))?;
            let total_pad = base
                .checked_sub(targets[s])
                .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} pad overflow"))?;
            if total_pad < 0 {
                bail!(
                    "ONNX ConvTranspose node {idx} output_shape {targets:?} exceeds \
                     stride/kernel extent on axis {s} (total_pad={total_pad})"
                );
            }
            if auto_pad == "VALID" && total_pad != 0 {
                bail!(
                    "ONNX ConvTranspose node {idx} with auto_pad=VALID cannot apply \
                     non-zero padding (total_pad={total_pad} on axis {s}) for \
                     output_shape {targets:?}"
                );
            }
            if auto_pad == "SAME_LOWER" {
                pad_hi[s] = total_pad / 2;
                pad_lo[s] = total_pad - pad_hi[s];
            } else {
                pad_lo[s] = total_pad / 2;
                pad_hi[s] = total_pad - pad_lo[s];
            }
            out_spatial.push(targets[s]);
        }
    } else {
        match auto_pad {
            "NOTSET" => {
                if let Some(raw_pads) = attr_ints(node, "pads") {
                    if raw_pads.len() != 2 * spatial_rank || raw_pads.iter().any(|&p| p < 0) {
                        bail!("ONNX ConvTranspose node {idx} has invalid pads {raw_pads:?}");
                    }
                    pad_lo[..spatial_rank].copy_from_slice(&raw_pads[..spatial_rank]);
                    pad_hi[..spatial_rank]
                        .copy_from_slice(&raw_pads[spatial_rank..2 * spatial_rank]);
                }
                for s in 0..spatial_rank {
                    let eff_k = (k_dims[s] - 1)
                        .checked_mul(dilations[s])
                        .and_then(|v| v.checked_add(1))
                        .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} eff_k overflow"))?;
                    let od = strides[s]
                        .checked_mul(in_spatial[s] - 1)
                        .and_then(|v| v.checked_add(output_padding[s]))
                        .and_then(|v| v.checked_add(eff_k))
                        .and_then(|v| v.checked_sub(pad_lo[s]))
                        .and_then(|v| v.checked_sub(pad_hi[s]))
                        .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} output overflow"))?;
                    if od <= 0 {
                        bail!(
                            "ONNX ConvTranspose node {idx} computed non-positive output dim {od}"
                        );
                    }
                    out_spatial.push(od);
                }
            }
            "VALID" => {
                for s in 0..spatial_rank {
                    let eff_k = (k_dims[s] - 1)
                        .checked_mul(dilations[s])
                        .and_then(|v| v.checked_add(1))
                        .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} eff_k overflow"))?;
                    let od = strides[s]
                        .checked_mul(in_spatial[s] - 1)
                        .and_then(|v| v.checked_add(output_padding[s]))
                        .and_then(|v| v.checked_add(eff_k))
                        .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} output overflow"))?;
                    out_spatial.push(od);
                }
            }
            "SAME_UPPER" | "SAME_LOWER" => {
                for s in 0..spatial_rank {
                    let eff_k = (k_dims[s] - 1)
                        .checked_mul(dilations[s])
                        .and_then(|v| v.checked_add(1))
                        .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} eff_k overflow"))?;
                    let od = in_spatial[s]
                        .checked_mul(strides[s])
                        .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} output overflow"))?;
                    let total_pad = strides[s]
                        .checked_mul(in_spatial[s] - 1)
                        .and_then(|v| v.checked_add(output_padding[s]))
                        .and_then(|v| v.checked_add(eff_k))
                        .and_then(|v| v.checked_sub(od))
                        .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} pad overflow"))?;
                    if total_pad < 0 {
                        // Keep negative shortfall on the high edge so output pixels stay anchored.
                        pad_lo[s] = 0;
                        pad_hi[s] = total_pad;
                    } else if auto_pad == "SAME_UPPER" {
                        pad_lo[s] = total_pad / 2;
                        pad_hi[s] = total_pad - pad_lo[s];
                    } else {
                        pad_hi[s] = total_pad / 2;
                        pad_lo[s] = total_pad - pad_hi[s];
                    }
                    out_spatial.push(od);
                }
            }
            _ => unreachable!(),
        }
    }

    // 1. Pad X with interior_padding = stride - 1 and edge padding = eff_k - 1 - pad (+ out_pad).
    let mut edge_lo = vec![0i64, 0];
    let mut edge_hi = vec![0i64, 0];
    let mut interior = vec![0i64, 0];
    let mut padded_shape = vec![x_ty.shape[0].clone(), x_ty.shape[1].clone()];
    let mut slice_lo = vec![0i64, 0];
    let mut slice_hi_crop = vec![0i64, 0];
    let mut needs_slice = false;

    for s in 0..spatial_rank {
        let eff_k = (k_dims[s] - 1)
            .checked_mul(dilations[s])
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} eff_k overflow"))?;
        let cp_lo = (eff_k - 1)
            .checked_sub(pad_lo[s])
            .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} cp_lo overflow"))?;
        let cp_hi = (eff_k - 1)
            .checked_sub(pad_hi[s])
            .and_then(|v| v.checked_add(output_padding[s]))
            .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} cp_hi overflow"))?;
        let e_lo = cp_lo.max(0);
        let e_hi = cp_hi.max(0);
        let intr = strides[s] - 1;
        edge_lo.push(e_lo);
        edge_hi.push(e_hi);
        interior.push(intr);
        let padded_d = (in_spatial[s] - 1)
            .checked_mul(intr)
            .and_then(|v| v.checked_add(in_spatial[s]))
            .and_then(|v| v.checked_add(e_lo))
            .and_then(|v| v.checked_add(e_hi))
            .ok_or_else(|| anyhow!("ONNX ConvTranspose node {idx} padded extent overflow"))?;
        padded_shape.push(Dim::Static(padded_d));
        let crop_lo = cp_lo.checked_neg().unwrap_or(0).max(0);
        let crop_hi = cp_hi.checked_neg().unwrap_or(0).max(0);
        if crop_lo > 0 || crop_hi > 0 {
            needs_slice = true;
        }
        slice_lo.push(crop_lo);
        slice_hi_crop.push(crop_hi);
    }

    let zero_ssa = ctx.emit_scalar_const(0.0, &x_ty.dtype, &[])?;
    let scalar_ty = TensorType::new(Vec::new(), x_ty.dtype.clone());
    let x_pad_ty = TensorType::new(padded_shape.clone(), x_ty.dtype.clone());
    let x_pad_ssa = ctx.fresh_tmp("ct_xpad");
    writeln!(
        ctx.mlir,
        "    %{x_pad_ssa} = stablehlo.pad %{x_ssa}, %{zero_ssa} \
         {{edge_padding_low = [{}], edge_padding_high = [{}], interior_padding = [{}]}} \
         : ({x_ty}, {scalar_ty}) -> {x_pad_ty}",
        fmt_i64_list(&edge_lo),
        fmt_i64_list(&edge_hi),
        fmt_i64_list(&interior),
    )?;

    let (x_ready_ssa, x_ready_ty) = if needs_slice {
        let mut limits = Vec::with_capacity(rank);
        let mut sliced_shape = Vec::with_capacity(rank);
        for d in 0..rank {
            let Dim::Static(pd) = padded_shape[d] else {
                bail!("ONNX ConvTranspose node {idx} dynamic dim during slice");
            };
            let lim = pd - slice_hi_crop[d];
            if lim <= slice_lo[d] {
                bail!(
                    "ONNX ConvTranspose node {idx} invalid slice range [{}, {lim})",
                    slice_lo[d]
                );
            }
            limits.push(lim);
            sliced_shape.push(Dim::Static(lim - slice_lo[d]));
        }
        let s_ty = TensorType::new(sliced_shape, x_ty.dtype.clone());
        let s_ssa = ctx.fresh_tmp("ct_xslice");
        let ones = vec![1i64; rank];
        writeln!(
            ctx.mlir,
            "    %{s_ssa} = stablehlo.slice %{x_pad_ssa} \
             {{start_indices = [{}], limit_indices = [{}], strides = [{}]}} \
             : ({x_pad_ty}) -> {s_ty}",
            fmt_i64_list(&slice_lo),
            fmt_i64_list(&limits),
            fmt_i64_list(&ones),
        )?;
        (s_ssa, s_ty)
    } else {
        (x_pad_ssa, x_pad_ty)
    };

    // 2. Transform weight from IOHW [C_in, C_out/g, k...] to OIHW [C_out, C_in/g, k...] and
    //    reverse along spatial kernel axes.
    let mut w_oihw_shape = vec![Dim::Static(c_out), Dim::Static(c_in_g)];
    w_oihw_shape.extend_from_slice(&w_ty.shape[2..]);
    let w_oihw_ty = TensorType::new(w_oihw_shape, w_ty.dtype.clone());
    let w_oihw_ssa = if group == 1 {
        let mut perm: Vec<i64> = vec![1, 0];
        perm.extend((2..rank).map(|a| a as i64));
        let tmp = ctx.fresh_tmp("ct_w_oihw");
        writeln!(
            ctx.mlir,
            "    %{tmp} = stablehlo.transpose %{w_ssa}, dims = [{}] : ({w_ty}) -> {w_oihw_ty}",
            fmt_i64_list(&perm),
        )?;
        tmp
    } else {
        let mut r1_shape = vec![
            Dim::Static(group),
            Dim::Static(c_in_g),
            Dim::Static(*w_out_g),
        ];
        r1_shape.extend_from_slice(&w_ty.shape[2..]);
        let r1_ty = TensorType::new(r1_shape, w_ty.dtype.clone());
        let r1_ssa = ctx.fresh_tmp("ct_w_grp");
        writeln!(
            ctx.mlir,
            "    %{r1_ssa} = stablehlo.reshape %{w_ssa} : ({w_ty}) -> {r1_ty}"
        )?;
        let mut r2_shape = vec![
            Dim::Static(group),
            Dim::Static(*w_out_g),
            Dim::Static(c_in_g),
        ];
        r2_shape.extend_from_slice(&w_ty.shape[2..]);
        let r2_ty = TensorType::new(r2_shape, w_ty.dtype.clone());
        let mut perm: Vec<i64> = vec![0, 2, 1];
        perm.extend((3..rank + 1).map(|a| a as i64));
        let r2_ssa = ctx.fresh_tmp("ct_w_t");
        writeln!(
            ctx.mlir,
            "    %{r2_ssa} = stablehlo.transpose %{r1_ssa}, dims = [{}] : ({r1_ty}) -> {r2_ty}",
            fmt_i64_list(&perm),
        )?;
        let r3_ssa = ctx.fresh_tmp("ct_w_oihw");
        writeln!(
            ctx.mlir,
            "    %{r3_ssa} = stablehlo.reshape %{r2_ssa} : ({r2_ty}) -> {w_oihw_ty}"
        )?;
        r3_ssa
    };

    let rev_axes: Vec<i64> = (2..rank).map(|a| a as i64).collect();
    let w_rev_ssa = ctx.fresh_tmp("ct_w_rev");
    writeln!(
        ctx.mlir,
        "    %{w_rev_ssa} = stablehlo.reverse %{w_oihw_ssa} {{dimensions = [{}]}} \
         : ({w_oihw_ty}) -> {w_oihw_ty}",
        fmt_i64_list(&rev_axes),
    )?;

    // 3. Emit stride-1, zero-pad convolution.
    let mut out_shape = vec![x_ty.shape[0].clone(), Dim::Static(c_out)];
    for &od in &out_spatial {
        out_shape.push(Dim::Static(od));
    }
    let out_ty = TensorType::new(out_shape.clone(), x_ty.dtype.clone());
    let conv_ssa = if bias_opt.is_some() {
        ctx.fresh_tmp("ct_conv")
    } else {
        out_ssa.clone()
    };
    let unit_strides = vec![1i64; spatial_rank];
    let zero_pads = vec![0i64; spatial_rank * 2];
    emit_nchw_convolution(
        ctx,
        (&x_ready_ssa, &x_ready_ty),
        (&w_rev_ssa, &w_oihw_ty),
        (&conv_ssa, &out_ty),
        &unit_strides,
        &zero_pads,
        &dilations,
        group,
    )?;

    if let Some(b_name) = bias_opt {
        let b_ssa = ctx.ssa_of(b_name)?;
        let b_ty = ctx.type_of(b_name)?;
        if b_ty.shape != [Dim::Static(c_out)] {
            bail!(
                "ONNX ConvTranspose node {idx} bias B must be 1D with length {c_out}, got {b_ty}"
            );
        }
        if b_ty.dtype != x_ty.dtype {
            bail!(
                "ONNX ConvTranspose node {idx} bias B dtype {} does not match input dtype {}",
                b_ty.dtype,
                x_ty.dtype
            );
        }
        let b_bc = ctx.emit_broadcast_channel(&b_ssa, &b_ty, &out_shape, 1)?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.add %{conv_ssa}, %{b_bc} : {out_ty}"
        )?;
    }
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

const MAX_RESIZE_AXIS_LEN: i64 = 1_048_576;
const MAX_RESIZE_TOTAL_ELEMS: i64 = 64 * 1024 * 1024;

fn resize_transform_coord(
    x_resized: f64,
    in_len: i64,
    out_len: i64,
    scale: f64,
    coord_mode: &str,
) -> Result<f64> {
    match coord_mode {
        "half_pixel" => Ok((x_resized + 0.5) / scale - 0.5),
        "half_pixel_symmetric" => {
            let adjustment = (out_len as f64) / ((in_len as f64) * scale);
            let center = (in_len as f64) / 2.0;
            let offset = center * (1.0 - adjustment);
            Ok(offset + (x_resized + 0.5) / scale - 0.5)
        }
        "pytorch_half_pixel" => {
            if out_len <= 1 {
                Ok(0.0)
            } else {
                Ok((x_resized + 0.5) / scale - 0.5)
            }
        }
        "asymmetric" => Ok(x_resized / scale),
        "align_corners" => {
            if out_len <= 1 {
                Ok(0.0)
            } else {
                Ok(x_resized * ((in_len - 1) as f64) / ((out_len - 1) as f64))
            }
        }
        other => bail!("ONNX Resize does not support coordinate_transformation_mode=`{other}`"),
    }
}

fn resize_nearest_index(x_orig: f64, in_len: i64, nearest_mode: &str) -> Result<i64> {
    let raw = match nearest_mode {
        "round_prefer_floor" => {
            if (x_orig - x_orig.floor() - 0.5).abs() <= 1e-12 {
                x_orig.floor()
            } else {
                x_orig.round()
            }
        }
        "round_prefer_ceil" => (x_orig + 0.5).floor(),
        "floor" => x_orig.floor(),
        "ceil" => x_orig.ceil(),
        other => bail!("ONNX Resize does not support nearest_mode=`{other}`"),
    };
    Ok((raw as i64).clamp(0, in_len - 1))
}

fn emit_1d_i64_resource(ctx: &mut LowerCtx, prefix: &str, vals: &[i64]) -> Result<String> {
    let name = ctx.fresh_tmp(prefix);
    let ty = TensorType::new(vec![Dim::Static(vals.len() as i64)], DType::I64);
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let entry = TensorEntry {
        name: name.clone(),
        ty: ty.clone(),
        backing: TensorBacking::InMemory(raw),
    };
    ctx.store
        .try_insert(entry)
        .context("ONNX Resize index constant exceeds TensorStore memory budget")?;
    writeln!(
        ctx.mlir,
        "    %{name} = stablehlo.constant dense_resource<{name}> : {ty}"
    )?;
    Ok(name)
}

fn emit_1d_f32_resource(
    ctx: &mut LowerCtx,
    prefix: &str,
    vals: Vec<f32>,
    target_dtype: &DType,
) -> Result<String> {
    let name = ctx.fresh_tmp(prefix);
    let f32_ty = TensorType::new(vec![Dim::Static(vals.len() as i64)], DType::F32);
    let entry = TensorEntry::from_f32(name.clone(), f32_ty.clone(), vals);
    ctx.store
        .try_insert(entry)
        .context("ONNX Resize weight constant exceeds TensorStore memory budget")?;
    writeln!(
        ctx.mlir,
        "    %{name} = stablehlo.constant dense_resource<{name}> : {f32_ty}"
    )?;
    if *target_dtype != DType::F32 {
        let conv = ctx.fresh_tmp("rsz_w_cast");
        let dst_ty = TensorType::new(f32_ty.shape.clone(), target_dtype.clone());
        writeln!(
            ctx.mlir,
            "    %{conv} = stablehlo.convert %{name} : ({f32_ty}) -> {dst_ty}"
        )?;
        Ok(conv)
    } else {
        Ok(name)
    }
}

fn lower_resize(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "X")?;
    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let rank = x_ty.shape.len();

    let mode_raw = attr_str(node, "mode");
    let mode = mode_raw.as_deref().unwrap_or("nearest");
    if mode == "cubic" {
        bail!("ONNX Resize node {idx} does not support cubic interpolation mode");
    }
    let is_linear = match mode {
        "nearest" => false,
        "linear" => true,
        other => bail!("ONNX Resize node {idx} does not support mode=`{other}`"),
    };
    if is_linear && !x_ty.dtype.is_float() {
        bail!(
            "ONNX Resize node {idx} linear mode requires floating-point dtype, got {}",
            x_ty.dtype
        );
    }
    if attr_ints(node, "axes").is_some_and(|a| !a.is_empty()) {
        bail!("ONNX Resize node {idx} does not support `axes` attribute");
    }
    if attr_i64(node, "antialias").unwrap_or(0) != 0 {
        bail!("ONNX Resize node {idx} does not support antialias != 0");
    }
    if attr_i64(node, "exclude_outside").unwrap_or(0) != 0 {
        bail!("ONNX Resize node {idx} does not support exclude_outside != 0");
    }
    if attr_f32(node, "extrapolation_value").is_some_and(|v| !v.is_finite() || v != 0.0) {
        bail!("ONNX Resize node {idx} does not support non-zero extrapolation_value");
    }
    if let Some(policy) = attr_str(node, "keep_aspect_ratio_policy")
        && policy != "stretch"
    {
        bail!(
            "ONNX Resize node {idx} does not support keep_aspect_ratio_policy=`{policy}` \
             (only `stretch` is supported)"
        );
    }
    let coord_mode_raw = attr_str(node, "coordinate_transformation_mode");
    let coord_mode = coord_mode_raw.as_deref().unwrap_or("half_pixel");
    if !matches!(
        coord_mode,
        "half_pixel"
            | "half_pixel_symmetric"
            | "pytorch_half_pixel"
            | "asymmetric"
            | "align_corners"
    ) {
        bail!(
            "ONNX Resize node {idx} does not support \
             coordinate_transformation_mode=`{coord_mode}`"
        );
    }
    let nearest_mode_raw = attr_str(node, "nearest_mode");
    let nearest_mode = nearest_mode_raw.as_deref().unwrap_or("round_prefer_floor");
    if !is_linear
        && !matches!(
            nearest_mode,
            "round_prefer_floor" | "round_prefer_ceil" | "floor" | "ceil"
        )
    {
        bail!("ONNX Resize node {idx} does not support nearest_mode=`{nearest_mode}`");
    }

    let in_dims = static_dims_of(&x_ty.shape).ok_or_else(|| {
        anyhow!("ONNX Resize node {idx} requires static input dimensions (got {x_ty})")
    })?;
    if in_dims.iter().any(|&d| d <= 0) {
        bail!("ONNX Resize node {idx} requires positive input dimensions, got {in_dims:?}");
    }

    // Opset 10 uses (X, scales); opset 11+ uses (X, roi, scales, sizes).
    let (scales_opt, sizes_opt) = if node.input.len() == 2 {
        (optional_input(node, 1), None)
    } else {
        (optional_input(node, 2), optional_input(node, 3))
    };

    let (out_dims, scales): (Vec<i64>, Vec<f64>) = if let Some(sz_name) = sizes_opt {
        let sz = ctx.const_ints.get(sz_name).cloned().ok_or_else(|| {
            anyhow!("ONNX Resize node {idx} requires constant static `sizes` input")
        })?;
        if sz.len() != rank || sz.iter().any(|&d| d <= 0 || d > MAX_RESIZE_AXIS_LEN) {
            bail!("ONNX Resize node {idx} has invalid or oversized sizes {sz:?} for rank {rank}");
        }
        let sc: Vec<f64> = (0..rank)
            .map(|d| (sz[d] as f64) / (in_dims[d] as f64))
            .collect();
        (sz, sc)
    } else if let Some(sc_name) = scales_opt {
        let sc = ctx.const_floats.get(sc_name).cloned().ok_or_else(|| {
            anyhow!("ONNX Resize node {idx} requires constant static `scales` input")
        })?;
        if sc.len() != rank || sc.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            bail!("ONNX Resize node {idx} has invalid scales {sc:?} for rank {rank}");
        }
        let mut od = Vec::with_capacity(rank);
        for d in 0..rank {
            let scaled = ((in_dims[d] as f64) * sc[d]).floor();
            if !scaled.is_finite() || scaled < 1.0 || scaled > (MAX_RESIZE_AXIS_LEN as f64) {
                bail!(
                    "ONNX Resize node {idx} scaled dim {scaled} on axis {d} out of supported \
                     range [1, {MAX_RESIZE_AXIS_LEN}]"
                );
            }
            od.push(scaled as i64);
        }
        (od, sc)
    } else {
        bail!("ONNX Resize node {idx} requires either `scales` or `sizes` input");
    };
    let total_out_elems = out_dims
        .iter()
        .try_fold(1i64, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| anyhow!("ONNX Resize node {idx} output element count overflow"))?;
    if total_out_elems > MAX_RESIZE_TOTAL_ELEMS {
        bail!(
            "ONNX Resize node {idx} output element count {total_out_elems} exceeds limit \
             {MAX_RESIZE_TOTAL_ELEMS}"
        );
    }

    let mut cur_ssa = x_ssa;
    let mut cur_dims = in_dims;
    let dtype = x_ty.dtype.clone();

    let resized_axes: Vec<usize> = (0..rank)
        .filter(|&d| out_dims[d] != cur_dims[d] || (scales[d] - 1.0).abs() > 1e-12)
        .collect();
    if resized_axes.is_empty() {
        let out_ty = x_ty.clone();
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.reshape %{cur_ssa} : ({x_ty}) -> {out_ty}"
        )?;
        ctx.types.insert(out_orig.to_string(), out_ty);
        return Ok(());
    }

    for (step_idx, &ax) in resized_axes.iter().enumerate() {
        let is_last = step_idx + 1 == resized_axes.len();
        let in_len = cur_dims[ax];
        let out_len = out_dims[ax];
        let scale = scales[ax];

        // Transpose `ax` to axis 0 so `stablehlo.gather` gathers along axis 0.
        let mut perm: Vec<i64> = Vec::with_capacity(rank);
        perm.push(ax as i64);
        for d in 0..rank {
            if d != ax {
                perm.push(d as i64);
            }
        }
        let mut inv_perm = vec![0i64; rank];
        for (new_pos, &old_pos) in perm.iter().enumerate() {
            inv_perm[old_pos as usize] = new_pos as i64;
        }
        let t_in_dims: Vec<i64> = perm.iter().map(|&p| cur_dims[p as usize]).collect();
        let t_in_ty = TensorType::new(
            t_in_dims.iter().map(|&d| Dim::Static(d)).collect(),
            dtype.clone(),
        );
        let cur_ty = TensorType::new(
            cur_dims.iter().map(|&d| Dim::Static(d)).collect(),
            dtype.clone(),
        );
        let t_in_ssa = if ax == 0 {
            cur_ssa.clone()
        } else {
            let tmp = ctx.fresh_tmp("rsz_tin");
            writeln!(
                ctx.mlir,
                "    %{tmp} = stablehlo.transpose %{cur_ssa}, dims = [{}] \
                 : ({cur_ty}) -> {t_in_ty}",
                fmt_i64_list(&perm),
            )?;
            tmp
        };

        let mut t_out_dims = t_in_dims.clone();
        t_out_dims[0] = out_len;
        let t_out_shape: Vec<Dim> = t_out_dims.iter().map(|&d| Dim::Static(d)).collect();
        let t_out_ty = TensorType::new(t_out_shape.clone(), dtype.clone());
        let mut slice_sizes = vec![1i64];
        slice_sizes.extend_from_slice(&t_in_dims[1..]);
        let idx_ty = TensorType::new(vec![Dim::Static(out_len)], DType::I64);
        let w1d_ty = TensorType::new(vec![Dim::Static(out_len)], dtype.clone());

        let t_out_ssa = if !is_linear {
            let mut indices = Vec::with_capacity(out_len as usize);
            for o in 0..out_len {
                let x_orig = resize_transform_coord(o as f64, in_len, out_len, scale, coord_mode)?;
                indices.push(resize_nearest_index(x_orig, in_len, nearest_mode)?);
            }
            let idx_ssa = emit_1d_i64_resource(ctx, "rsz_idx", &indices)?;
            let g_ssa = if is_last && ax == 0 {
                out_ssa.clone()
            } else {
                ctx.fresh_tmp("rsz_near")
            };
            writeln!(
                ctx.mlir,
                "    %{g_ssa} = \"stablehlo.gather\"(%{t_in_ssa}, %{idx_ssa}) \
                 {{slice_sizes = [{}]}} : ({t_in_ty}, {idx_ty}) -> {t_out_ty}",
                fmt_i64_list(&slice_sizes),
            )?;
            g_ssa
        } else {
            let mut idx_lo = Vec::with_capacity(out_len as usize);
            let mut idx_hi = Vec::with_capacity(out_len as usize);
            let mut w_lo = Vec::with_capacity(out_len as usize);
            let mut w_hi = Vec::with_capacity(out_len as usize);
            for o in 0..out_len {
                let x_orig = resize_transform_coord(o as f64, in_len, out_len, scale, coord_mode)?;
                let clamped = x_orig.clamp(0.0, (in_len - 1) as f64);
                let lo = clamped.floor() as i64;
                let hi = (lo + 1).min(in_len - 1);
                let alpha = (clamped - lo as f64) as f32;
                idx_lo.push(lo);
                idx_hi.push(hi);
                w_lo.push(1.0 - alpha);
                w_hi.push(alpha);
            }
            let lo_idx_ssa = emit_1d_i64_resource(ctx, "rsz_lo_idx", &idx_lo)?;
            let hi_idx_ssa = emit_1d_i64_resource(ctx, "rsz_hi_idx", &idx_hi)?;
            let w_lo_ssa = emit_1d_f32_resource(ctx, "rsz_wlo", w_lo, &dtype)?;
            let w_hi_ssa = emit_1d_f32_resource(ctx, "rsz_whi", w_hi, &dtype)?;

            let v_lo = ctx.fresh_tmp("rsz_vlo");
            let v_hi = ctx.fresh_tmp("rsz_vhi");
            writeln!(
                ctx.mlir,
                "    %{v_lo} = \"stablehlo.gather\"(%{t_in_ssa}, %{lo_idx_ssa}) \
                 {{slice_sizes = [{}]}} : ({t_in_ty}, {idx_ty}) -> {t_out_ty}",
                fmt_i64_list(&slice_sizes),
            )?;
            writeln!(
                ctx.mlir,
                "    %{v_hi} = \"stablehlo.gather\"(%{t_in_ssa}, %{hi_idx_ssa}) \
                 {{slice_sizes = [{}]}} : ({t_in_ty}, {idx_ty}) -> {t_out_ty}",
                fmt_i64_list(&slice_sizes),
            )?;
            let w_lo_bc = ctx.emit_broadcast_channel(&w_lo_ssa, &w1d_ty, &t_out_shape, 0)?;
            let w_hi_bc = ctx.emit_broadcast_channel(&w_hi_ssa, &w1d_ty, &t_out_shape, 0)?;
            let m_lo = ctx.fresh_tmp("rsz_mlo");
            let m_hi = ctx.fresh_tmp("rsz_mhi");
            let sum_ssa = if is_last && ax == 0 {
                out_ssa.clone()
            } else {
                ctx.fresh_tmp("rsz_lin")
            };
            writeln!(
                ctx.mlir,
                "    %{m_lo} = stablehlo.multiply %{v_lo}, %{w_lo_bc} : {t_out_ty}"
            )?;
            writeln!(
                ctx.mlir,
                "    %{m_hi} = stablehlo.multiply %{v_hi}, %{w_hi_bc} : {t_out_ty}"
            )?;
            writeln!(
                ctx.mlir,
                "    %{sum_ssa} = stablehlo.add %{m_lo}, %{m_hi} : {t_out_ty}"
            )?;
            sum_ssa
        };

        cur_dims[ax] = out_len;
        let next_ty = TensorType::new(
            cur_dims.iter().map(|&d| Dim::Static(d)).collect(),
            dtype.clone(),
        );
        cur_ssa = if ax == 0 {
            t_out_ssa
        } else {
            let dst = if is_last {
                out_ssa.clone()
            } else {
                ctx.fresh_tmp("rsz_tout")
            };
            writeln!(
                ctx.mlir,
                "    %{dst} = stablehlo.transpose %{t_out_ssa}, dims = [{}] \
                 : ({t_out_ty}) -> {next_ty}",
                fmt_i64_list(&inv_perm),
            )?;
            dst
        };
    }

    let final_ty = TensorType::new(cur_dims.iter().map(|&d| Dim::Static(d)).collect(), dtype);
    ctx.types.insert(out_orig.to_string(), final_ty);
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

    let raw_pads = if let Some(pads_in) = optional_input(node, 1) {
        ctx.const_ints.get(pads_in).cloned().ok_or_else(|| {
            anyhow!(
                "ONNX Pad node {idx} requires constant `pads` input `{pads_in}` \
                 (dynamic pads are not supported)"
            )
        })?
    } else if let Some(attr) = node.attribute.iter().find(|a| a.name == "pads") {
        attr.ints.clone()
    } else {
        bail!("ONNX Pad node {idx} is missing required `pads` input or attribute");
    };

    let (low, high) = if let Some(axes_in) = optional_input(node, 3) {
        let raw_axes = ctx.const_ints.get(axes_in).cloned().ok_or_else(|| {
            anyhow!(
                "ONNX Pad node {idx} requires constant `axes` input `{axes_in}` \
                 (dynamic axes are not supported)"
            )
        })?;
        let num_axes = raw_axes.len();
        if raw_pads.len() != num_axes * 2 {
            bail!(
                "ONNX Pad node {idx} `pads` length {} does not match 2 * axes length {num_axes}",
                raw_pads.len(),
            );
        }
        let mut low = vec![0i64; rank];
        let mut high = vec![0i64; rank];
        let mut seen = vec![false; rank];
        for (i, &raw_ax) in raw_axes.iter().enumerate() {
            let ax = checked_axis(raw_ax, rank, "Pad", idx)?;
            if seen[ax] {
                bail!("ONNX Pad node {idx} has duplicate axis {ax} in `axes`");
            }
            seen[ax] = true;
            low[ax] = raw_pads[i];
            high[ax] = raw_pads[num_axes + i];
        }
        (low, high)
    } else {
        if raw_pads.len() != rank * 2 {
            bail!(
                "ONNX Pad node {idx} `pads` length {} does not match 2 * input rank {rank}",
                raw_pads.len(),
            );
        }
        (raw_pads[..rank].to_vec(), raw_pads[rank..].to_vec())
    };
    let inter = vec![0i64; rank];

    if let Some(mode) = attr_str(node, "mode")
        && mode != "constant"
    {
        bail!("ONNX Pad node {idx} does not support mode=`{mode}` (only `constant` is supported)");
    }
    let pv_ssa = if let Some(pv_name) = optional_input(node, 2) {
        ctx.ssa_of(pv_name)?
    } else {
        let fill_val = f64::from(attr_f32(node, "value").unwrap_or(0.0));
        ctx.emit_scalar_const(fill_val, &in0_ty.dtype, &[])?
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
    let reps_in = optional_input(node, 1)
        .ok_or_else(|| anyhow!("ONNX Tile node {idx} is missing required `repeats` input"))?;
    let reps = ctx.const_ints.get(reps_in).cloned().ok_or_else(|| {
        anyhow!(
            "ONNX Tile node {idx} requires constant `repeats` input `{reps_in}` \
             (dynamic repeats are not supported)"
        )
    })?;
    let rank = in0_ty.shape.len();
    if reps.len() != rank {
        bail!(
            "ONNX Tile node {idx} `repeats` length {} does not match input rank {rank}",
            reps.len(),
        );
    }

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

fn fmt_type_list(tys: &[TensorType]) -> String {
    if tys.len() == 1 {
        tys[0].to_string()
    } else {
        format!(
            "({})",
            tys.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

fn emit_reshape_to_scalar(
    ctx: &mut LowerCtx,
    ssa: &str,
    ty: &TensorType,
    prefix: &str,
) -> Result<(String, TensorType)> {
    if ty.shape.is_empty() {
        return Ok((ssa.to_string(), ty.clone()));
    }
    let scalar_ty = TensorType::new(Vec::new(), ty.dtype.clone());
    let tmp = ctx.fresh_tmp(prefix);
    writeln!(
        ctx.mlir,
        "    %{tmp} = stablehlo.reshape %{ssa} : ({ty}) -> {scalar_ty}"
    )?;
    Ok((tmp, scalar_ty))
}

fn load_subgraph_hints_and_inits(ctx: &mut LowerCtx, graph: &OnnxGraphProto) -> Result<()> {
    for vi in &graph.value_info {
        if let Some(ty) = value_info_to_type(vi, "subgraph value_info")? {
            ctx.hint_types.insert(vi.name.clone(), ty);
        }
    }
    for vi in &graph.output {
        if let Some(ty) = value_info_to_type(vi, "subgraph output")? {
            ctx.hint_types.insert(vi.name.clone(), ty);
        }
    }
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
            .context("ONNX subgraph initializer exceeds TensorStore memory budget")?;
        ctx.types.insert(init.name.clone(), ty.clone());
        writeln!(
            ctx.mlir,
            "    %{ssa} = stablehlo.constant dense_resource<{ssa}> : {ty}"
        )?;
    }
    Ok(())
}

fn lower_compare(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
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
    let bc_ty = TensorType::new(out_shape.clone(), lhs_ty.dtype.clone());
    let out_ty = TensorType::new(out_shape.clone(), DType::I1);
    let lhs_bc = ctx.emit_broadcast(&lhs_ssa, &lhs_ty, &out_shape)?;
    let rhs_bc = ctx.emit_broadcast(&rhs_ssa, &rhs_ty, &out_shape)?;
    let dir = match node.op_type.as_str() {
        "Equal" => "EQ",
        "Less" => "LT",
        "LessOrEqual" => "LE",
        "Greater" => "GT",
        "GreaterOrEqual" => "GE",
        other => bail!("ONNX compare node {idx} unsupported op `{other}`"),
    };
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.compare %{lhs_bc}, %{rhs_bc}, {dir} \
         : ({bc_ty}, {bc_ty}) -> {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_if_branch(
    ctx: &mut LowerCtx,
    branch: &OnnxGraphProto,
    label: &str,
    idx: usize,
) -> Result<(String, Vec<TensorType>)> {
    let saved = ctx.take_buffer();
    ctx.push_scope();
    let res = (|| -> Result<Vec<TensorType>> {
        load_subgraph_hints_and_inits(ctx, branch)?;
        for (sub_idx, sub_node) in branch.node.iter().enumerate() {
            lower_node(ctx, sub_node, sub_idx)?;
        }
        let mut ret_ssas = Vec::with_capacity(branch.output.len());
        let mut ret_tys = Vec::with_capacity(branch.output.len());
        for out in &branch.output {
            let ssa = ctx.ssa_of(&out.name)?;
            let ty = ctx
                .types
                .get(&out.name)
                .or_else(|| ctx.hint_types.get(&out.name))
                .cloned()
                .ok_or_else(|| {
                    anyhow!(
                        "ONNX If node {idx} {label} output `{}` has unknown type",
                        out.name
                    )
                })?;
            ret_ssas.push(format!("%{ssa}"));
            ret_tys.push(ty);
        }
        let tys_str = ret_tys
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(
            ctx.mlir,
            "    stablehlo.return {} : {tys_str}",
            ret_ssas.join(", ")
        )?;
        Ok(ret_tys)
    })();
    ctx.pop_scope();
    let body_mlir = ctx.restore_buffer(saved);
    Ok((body_mlir, res?))
}

fn lower_if(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let cond_name = input_at(node, 0, "cond")?;
    let cond_ssa = ctx.ssa_of(cond_name)?;
    let cond_ty = ctx.type_of(cond_name)?;
    let then_branch = attr_graph(node, "then_branch")
        .ok_or_else(|| anyhow!("ONNX If node {idx} missing `then_branch` graph attribute"))?;
    let else_branch = attr_graph(node, "else_branch")
        .ok_or_else(|| anyhow!("ONNX If node {idx} missing `else_branch` graph attribute"))?;
    if node.output.is_empty() {
        bail!("ONNX If node {idx} must have at least one output");
    }
    if then_branch.output.len() != node.output.len()
        || else_branch.output.len() != node.output.len()
    {
        bail!(
            "ONNX If node {idx} output count ({}) does not match branch outputs \
             (then={}, else={})",
            node.output.len(),
            then_branch.output.len(),
            else_branch.output.len()
        );
    }

    let (cond_sc, cond_sc_ty) = emit_reshape_to_scalar(ctx, &cond_ssa, &cond_ty, "if_cond")?;
    let idx_ssa = ctx.fresh_tmp("if_idx");
    let idx_ty = TensorType::new(Vec::new(), DType::I32);
    writeln!(
        ctx.mlir,
        "    %{idx_ssa} = stablehlo.convert %{cond_sc} : ({cond_sc_ty}) -> {idx_ty}"
    )?;

    // Region 0 = else_branch (index 0 / false), Region 1 = then_branch (index 1 / true).
    let (else_mlir, else_tys) = lower_if_branch(ctx, else_branch, "else_branch", idx)?;
    let (then_mlir, then_tys) = lower_if_branch(ctx, then_branch, "then_branch", idx)?;
    if else_tys != then_tys {
        bail!(
            "ONNX If node {idx} branch output types mismatch: \
             else={else_tys:?} vs then={then_tys:?}"
        );
    }

    let mut out_ssas = Vec::with_capacity(node.output.len());
    for (out_orig, ty) in node.output.iter().zip(then_tys.iter()) {
        let ssa = if out_orig.is_empty() {
            ctx.fresh_tmp("if_unused")
        } else {
            ctx.bind_ssa(out_orig)
        };
        if !out_orig.is_empty() {
            ctx.types.insert(out_orig.clone(), ty.clone());
        }
        out_ssas.push(format!("%{ssa}"));
    }

    let ret_sig = fmt_type_list(&then_tys);
    writeln!(
        ctx.mlir,
        "    {} = \"stablehlo.case\"(%{idx_ssa}) ({{",
        out_ssas.join(", ")
    )?;
    ctx.mlir.push_str(&else_mlir);
    writeln!(ctx.mlir, "    }}, {{")?;
    ctx.mlir.push_str(&then_mlir);
    writeln!(ctx.mlir, "    }}) : ({idx_ty}) -> {ret_sig}")?;
    Ok(())
}

fn emit_dynamic_slice_axis(
    ctx: &mut LowerCtx,
    src_ssa: &str,
    src_ty: &TensorType,
    axis: usize,
    idx_i32_ssa: &str,
) -> Result<(String, TensorType)> {
    let rank = src_ty.shape.len();
    let dims = static_dims_of(&src_ty.shape)
        .ok_or_else(|| anyhow!("ONNX Scan dynamic_slice requires static scan input shape"))?;
    let i32_ty = TensorType::new(Vec::new(), DType::I32);
    let zero_i32 = ctx.emit_scalar_const(0.0, &DType::I32, &[])?;
    let mut start_args = Vec::with_capacity(rank);
    let mut start_tys = Vec::with_capacity(rank);
    let mut slice_sizes = Vec::with_capacity(rank);
    let mut sliced_shape = Vec::with_capacity(rank);
    let mut elem_shape = Vec::with_capacity(rank.saturating_sub(1));
    for (ax, &d) in dims.iter().enumerate() {
        if ax == axis {
            start_args.push(format!("%{idx_i32_ssa}"));
            slice_sizes.push(1i64);
            sliced_shape.push(Dim::Static(1));
        } else {
            start_args.push(format!("%{zero_i32}"));
            slice_sizes.push(d);
            sliced_shape.push(Dim::Static(d));
            elem_shape.push(Dim::Static(d));
        }
        start_tys.push(i32_ty.to_string());
    }
    let sliced_ty = TensorType::new(sliced_shape, src_ty.dtype.clone());
    let elem_ty = TensorType::new(elem_shape, src_ty.dtype.clone());
    let sliced = ctx.fresh_tmp("scan_ds");
    writeln!(
        ctx.mlir,
        "    %{sliced} = \"stablehlo.dynamic_slice\"(%{src_ssa}, {}) \
         {{slice_sizes = [{}]}} : ({src_ty}, {}) -> {sliced_ty}",
        start_args.join(", "),
        fmt_i64_list(&slice_sizes),
        start_tys.join(", ")
    )?;
    let reshaped = ctx.fresh_tmp("scan_elem");
    writeln!(
        ctx.mlir,
        "    %{reshaped} = stablehlo.reshape %{sliced} : ({sliced_ty}) -> {elem_ty}"
    )?;
    Ok((reshaped, elem_ty))
}

fn emit_dynamic_update_slice_axis(
    ctx: &mut LowerCtx,
    buf_ssa: &str,
    buf_ty: &TensorType,
    val_ssa: &str,
    val_ty: &TensorType,
    axis: usize,
    idx_i32_ssa: &str,
) -> Result<String> {
    let rank = buf_ty.shape.len();
    let i32_ty = TensorType::new(Vec::new(), DType::I32);
    let zero_i32 = ctx.emit_scalar_const(0.0, &DType::I32, &[])?;
    let mut upd_shape = val_ty.shape.clone();
    upd_shape.insert(axis.min(upd_shape.len()), Dim::Static(1));
    let upd_ty = TensorType::new(upd_shape, val_ty.dtype.clone());
    let upd_ssa = ctx.fresh_tmp("scan_upd");
    writeln!(
        ctx.mlir,
        "    %{upd_ssa} = stablehlo.reshape %{val_ssa} : ({val_ty}) -> {upd_ty}"
    )?;
    let mut start_args = Vec::with_capacity(rank);
    let mut start_tys = Vec::with_capacity(rank);
    for ax in 0..rank {
        if ax == axis {
            start_args.push(format!("%{idx_i32_ssa}"));
        } else {
            start_args.push(format!("%{zero_i32}"));
        }
        start_tys.push(i32_ty.to_string());
    }
    let next_buf = ctx.fresh_tmp("scan_buf_next");
    writeln!(
        ctx.mlir,
        "    %{next_buf} = \"stablehlo.dynamic_update_slice\"(%{buf_ssa}, %{upd_ssa}, {}) \
         : ({buf_ty}, {upd_ty}, {}) -> {buf_ty}",
        start_args.join(", "),
        start_tys.join(", ")
    )?;
    Ok(next_buf)
}

type WhileBodyOutputs = (Vec<String>, Vec<(String, TensorType)>);

fn collect_while_body_outputs(
    ctx: &LowerCtx,
    op_name: &str,
    idx: usize,
    body_outputs: &[OnnxValueInfoProto],
    expected_state_tys: &[TensorType],
    n_state: usize,
    n_scan: usize,
) -> Result<WhileBodyOutputs> {
    let mut next_states = Vec::with_capacity(n_state);
    for (i, out) in body_outputs.iter().take(n_state).enumerate() {
        let (out_ty, expected_ty) = (ctx.type_of(&out.name)?, &expected_state_tys[i]);
        if out_ty != *expected_ty {
            bail!(
                "ONNX {op_name} node {idx} body state output {i} type {out_ty} \
                 does not match initial state type {expected_ty}"
            );
        }
        next_states.push(ctx.ssa_of(&out.name)?);
    }
    let mut scan_vals = Vec::with_capacity(n_scan);
    for so in &body_outputs[n_state..n_state + n_scan] {
        scan_vals.push((ctx.ssa_of(&so.name)?, ctx.type_of(&so.name)?));
    }
    Ok((next_states, scan_vals))
}

#[allow(clippy::too_many_arguments)]
fn alloc_scan_output_buffers(
    ctx: &mut LowerCtx,
    trip_count: i64,
    scan_vals: &[(String, TensorType)],
    axes: impl IntoIterator<Item = usize>,
    arg_prefix: &str,
    state_inits: &mut Vec<String>,
    state_tys: &mut Vec<TensorType>,
    b_all_args: &mut Vec<String>,
) -> Result<()> {
    for ((_, elem_ty), axis) in scan_vals.iter().zip(axes) {
        let mut buf_shape = elem_ty.shape.clone();
        buf_shape.insert(axis, Dim::Static(trip_count));
        let buf_ty = TensorType::new(buf_shape.clone(), elem_ty.dtype.clone());
        state_inits.push(ctx.emit_scalar_const(0.0, &elem_ty.dtype, &buf_shape)?);
        state_tys.push(buf_ty);
        b_all_args.push(ctx.fresh_tmp(arg_prefix));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_while_body_epilogue(
    ctx: &mut LowerCtx,
    body_ops_mlir: &mut String,
    prefix: &str,
    b_all_args: &[String],
    next_states: &[String],
    scan_vals: &[(String, TensorType)],
    scan_targets: &[(usize, &str)],
    state_tys: &[TensorType],
) -> Result<String> {
    let b_iter = &b_all_args[0];
    let saved_after = ctx.take_buffer();
    ctx.mlir = std::mem::take(body_ops_mlir);
    let one = ctx.emit_scalar_const(1.0, &DType::I64, &[])?;
    let next_iter = ctx.fresh_tmp(&format!("{prefix}_next_iter"));
    writeln!(
        ctx.mlir,
        "    %{next_iter} = stablehlo.add %{b_iter}, %{one} : tensor<i64>"
    )?;
    let mut body_rets = vec![format!("%{next_iter}")];
    body_rets.extend(next_states.iter().map(|s| format!("%{s}")));
    let scan_off = state_tys.len() - scan_targets.len();
    for (k, &(ax, idx_ssa)) in scan_targets.iter().enumerate() {
        let (buf, bty) = (&b_all_args[scan_off + k], &state_tys[scan_off + k]);
        let (val, vty) = (&scan_vals[k].0, &scan_vals[k].1);
        let nb = emit_dynamic_update_slice_axis(ctx, buf, bty, val, vty, ax, idx_ssa)?;
        body_rets.push(format!("%{nb}"));
    }
    let state_tys_csv = state_tys
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let rets_csv = body_rets.join(", ");
    writeln!(
        ctx.mlir,
        "    stablehlo.return {rets_csv} : {state_tys_csv}"
    )?;
    *body_ops_mlir = ctx.restore_buffer(saved_after);
    Ok(state_tys_csv)
}

#[allow(clippy::too_many_arguments)]
fn emit_stablehlo_while(
    ctx: &mut LowerCtx,
    prefix: &str,
    leading_res_names: &[&str],
    node_outputs: &[String],
    state_inits: &[String],
    state_tys: &[TensorType],
    state_tys_csv: &str,
    b_all_args: &[String],
    body_ops_mlir: &str,
    build_cond: impl FnOnce(&mut LowerCtx, &[String]) -> Result<()>,
) -> Result<()> {
    let c_args: Vec<String> = (0..state_tys.len())
        .map(|i| ctx.fresh_tmp(&format!("{prefix}_c_{i}")))
        .collect();
    let saved_cond = ctx.take_buffer();
    build_cond(ctx, &c_args)?;
    let cond_ops_mlir = ctx.restore_buffer(saved_cond);

    let leading = leading_res_names.len();
    let mut while_res_ssas: Vec<String> =
        leading_res_names.iter().map(|n| ctx.fresh_tmp(n)).collect();
    for (i, out) in node_outputs.iter().enumerate() {
        while_res_ssas.push(if out.is_empty() {
            ctx.fresh_tmp(&format!("{prefix}_unused_{i}"))
        } else {
            ctx.types
                .insert(out.clone(), state_tys[leading + i].clone());
            ctx.bind_ssa(out)
        });
    }

    let fmt_args = |args: &[String]| {
        args.iter()
            .zip(state_tys)
            .map(|(a, t)| format!("%{a}: {t}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let fmt_ssas = |ssas: &[String]| {
        ssas.iter()
            .map(|s| format!("%{s}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let state_sig = fmt_type_list(state_tys);
    writeln!(
        ctx.mlir,
        "    {} = \"stablehlo.while\"({}) ({{\n    ^bb0({}):",
        fmt_ssas(&while_res_ssas),
        fmt_ssas(state_inits),
        fmt_args(&c_args)
    )?;
    ctx.mlir.push_str(&cond_ops_mlir);
    writeln!(ctx.mlir, "    }}, {{\n    ^bb0({}):", fmt_args(b_all_args))?;
    ctx.mlir.push_str(body_ops_mlir);
    writeln!(ctx.mlir, "    }}) : ({state_tys_csv}) -> {state_sig}")?;
    Ok(())
}

fn lower_loop(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let body = attr_graph(node, "body")
        .ok_or_else(|| anyhow!("ONNX Loop node {idx} missing `body` graph attribute"))?;
    let m_opt = optional_input(node, 0);
    let cond_opt = optional_input(node, 1);
    let v_inputs: Vec<&str> = node.input.iter().skip(2).map(String::as_str).collect();
    let n_state = v_inputs.len();

    if body.input.len() < 2 + n_state {
        bail!(
            "ONNX Loop node {idx} body has {} inputs, expected at least {}",
            body.input.len(),
            2 + n_state
        );
    }
    if body.output.len() < 1 + n_state {
        bail!(
            "ONNX Loop node {idx} body has {} outputs, expected at least {}",
            body.output.len(),
            1 + n_state
        );
    }
    let n_scan = body.output.len() - (1 + n_state);
    if node.output.len() < n_state + n_scan {
        bail!(
            "ONNX Loop node {idx} has {} outputs, expected {}",
            node.output.len(),
            n_state + n_scan
        );
    }

    let i64_ty = TensorType::new(Vec::new(), DType::I64);
    let i1_ty = TensorType::new(Vec::new(), DType::I1);
    let iter_init = ctx.emit_scalar_const(0.0, &DType::I64, &[])?;

    let m_scalar_opt = if let Some(m_name) = m_opt {
        let m_ssa = ctx.ssa_of(m_name)?;
        let m_ty = ctx.type_of(m_name)?;
        let (m_sc, m_sc_ty) = emit_reshape_to_scalar(ctx, &m_ssa, &m_ty, "loop_m")?;
        if m_sc_ty.dtype == DType::I64 {
            Some(m_sc)
        } else {
            let conv = ctx.fresh_tmp("loop_m_i64");
            writeln!(
                ctx.mlir,
                "    %{conv} = stablehlo.convert %{m_sc} : ({m_sc_ty}) -> {i64_ty}"
            )?;
            Some(conv)
        }
    } else {
        None
    };

    let cond_init = if let Some(c_name) = cond_opt {
        let c_ssa = ctx.ssa_of(c_name)?;
        let c_ty = ctx.type_of(c_name)?;
        let (c_sc, c_sc_ty) = emit_reshape_to_scalar(ctx, &c_ssa, &c_ty, "loop_c")?;
        if c_sc_ty.dtype == DType::I1 {
            c_sc
        } else {
            let conv = ctx.fresh_tmp("loop_c_i1");
            writeln!(
                ctx.mlir,
                "    %{conv} = stablehlo.convert %{c_sc} : ({c_sc_ty}) -> {i1_ty}"
            )?;
            conv
        }
    } else {
        ctx.emit_scalar_const(1.0, &DType::I1, &[])?
    };

    let mut state_inits = vec![iter_init, cond_init];
    let mut state_tys = vec![i64_ty.clone(), i1_ty.clone()];
    for &v_name in &v_inputs {
        state_inits.push(ctx.ssa_of(v_name)?);
        state_tys.push(ctx.type_of(v_name)?);
    }

    // Allocate body block arg names for iter, cond, and v_state; scan buffers are added after
    // lowering the body nodes so we know exact scan element types.
    let b_iter = ctx.fresh_tmp("loop_b_iter");
    let b_cond = ctx.fresh_tmp("loop_b_cond");
    let mut b_v_args = Vec::with_capacity(n_state);
    for _ in 0..n_state {
        b_v_args.push(ctx.fresh_tmp("loop_b_v"));
    }

    type LoopBodyOut = (String, Vec<String>, Vec<(String, TensorType)>);
    let saved_mlir = ctx.take_buffer();
    ctx.push_scope();
    let body_res = (|| -> Result<LoopBodyOut> {
        load_subgraph_hints_and_inits(ctx, body)?;

        let iter_inp = &body.input[0];
        if !iter_inp.name.is_empty() {
            let iter_hint = value_info_to_type(iter_inp, "Loop iter_num")?;
            if let Some(ht) = iter_hint
                && !ht.shape.is_empty()
            {
                let r = ctx.fresh_tmp("loop_iter_sh");
                writeln!(
                    ctx.mlir,
                    "    %{r} = stablehlo.reshape %{b_iter} : ({i64_ty}) -> {ht}"
                )?;
                ctx.bind_existing_ssa(&iter_inp.name, r);
                ctx.types.insert(iter_inp.name.clone(), ht);
            } else {
                ctx.bind_existing_ssa(&iter_inp.name, b_iter.clone());
                ctx.types.insert(iter_inp.name.clone(), i64_ty.clone());
            }
        }
        let cond_inp = &body.input[1];
        if !cond_inp.name.is_empty() {
            let cond_hint = value_info_to_type(cond_inp, "Loop cond")?;
            if let Some(ht) = cond_hint
                && !ht.shape.is_empty()
            {
                let r = ctx.fresh_tmp("loop_cond_sh");
                writeln!(
                    ctx.mlir,
                    "    %{r} = stablehlo.reshape %{b_cond} : ({i1_ty}) -> {ht}"
                )?;
                ctx.bind_existing_ssa(&cond_inp.name, r);
                ctx.types.insert(cond_inp.name.clone(), ht);
            } else {
                ctx.bind_existing_ssa(&cond_inp.name, b_cond.clone());
                ctx.types.insert(cond_inp.name.clone(), i1_ty.clone());
            }
        }
        for i in 0..n_state {
            let vi = &body.input[2 + i];
            ctx.bind_existing_ssa(&vi.name, b_v_args[i].clone());
            ctx.types.insert(vi.name.clone(), state_tys[2 + i].clone());
        }

        for (sub_idx, sub_node) in body.node.iter().enumerate() {
            lower_node(ctx, sub_node, sub_idx)?;
        }

        let cond_out_name = &body.output[0].name;
        let cond_out_ssa = ctx.ssa_of(cond_out_name)?;
        let cond_out_ty = ctx.type_of(cond_out_name)?;
        let (cond_out_sc, cond_out_sc_ty) =
            emit_reshape_to_scalar(ctx, &cond_out_ssa, &cond_out_ty, "loop_cout")?;
        let next_cond = if cond_out_sc_ty.dtype == DType::I1 {
            cond_out_sc
        } else {
            let c = ctx.fresh_tmp("loop_cout_i1");
            writeln!(
                ctx.mlir,
                "    %{c} = stablehlo.convert %{cond_out_sc} : ({cond_out_sc_ty}) -> {i1_ty}"
            )?;
            c
        };

        let (next_vs, scan_vals) = collect_while_body_outputs(
            ctx,
            "Loop",
            idx,
            &body.output[1..],
            &state_tys[2..],
            n_state,
            n_scan,
        )?;

        Ok((next_cond, next_vs, scan_vals))
    })();
    ctx.pop_scope();
    let mut body_ops_mlir = ctx.restore_buffer(saved_mlir);
    let (next_cond, mut next_vs, scan_vals) = body_res?;

    // Resolve scan output buffer shapes and append dynamic_update_slice to body_ops_mlir.
    let mut b_all_args = vec![b_iter, b_cond];
    b_all_args.extend(b_v_args);
    if n_scan > 0 {
        let trip_count = m_opt
            .and_then(|m| ctx.const_ints.get(m))
            .and_then(|v| v.first().copied())
            .or_else(|| {
                node.output
                    .get(n_state)
                    .and_then(|o| ctx.hint_types.get(o))
                    .and_then(|t| t.shape.first())
                    .and_then(|d| match d {
                        Dim::Static(n) => Some(*n),
                        _ => None,
                    })
            })
            .ok_or_else(|| {
                anyhow!(
                    "ONNX Loop node {idx} scan outputs require a statically known trip count `M` \
                     or static output shape hint"
                )
            })?;
        if trip_count <= 0 {
            bail!(
                "ONNX Loop node {idx} scan outputs require positive static trip count, \
                 got {trip_count}"
            );
        }
        alloc_scan_output_buffers(
            ctx,
            trip_count,
            &scan_vals,
            std::iter::repeat_n(0, n_scan),
            "loop_b_scan",
            &mut state_inits,
            &mut state_tys,
            &mut b_all_args,
        )?;
    }

    // Finish body region: increment iter, update scan buffers, return next state.
    let loop_iter_i32 = if n_scan > 0 {
        let t = ctx.fresh_tmp("loop_iter_i32");
        let bi = &b_all_args[0];
        writeln!(
            body_ops_mlir,
            "    %{t} = stablehlo.convert %{bi} : ({i64_ty}) -> tensor<i32>"
        )?;
        Some(t)
    } else {
        None
    };
    next_vs.insert(0, next_cond);
    let scan_targets = loop_iter_i32
        .as_deref()
        .map_or_else(Vec::new, |s| vec![(0, s); n_scan]);
    let state_tys_csv = emit_while_body_epilogue(
        ctx,
        &mut body_ops_mlir,
        "loop",
        &b_all_args,
        &next_vs,
        &scan_vals,
        &scan_targets,
        &state_tys,
    )?;

    // Build condition region and emit stablehlo.while.
    emit_stablehlo_while(
        ctx,
        "loop",
        &["loop_w_iter", "loop_w_cond"],
        &node.output[..n_state + n_scan],
        &state_inits,
        &state_tys,
        &state_tys_csv,
        &b_all_args,
        &body_ops_mlir,
        |ctx, c_args| {
            let (c_iter, c_cond) = (&c_args[0], &c_args[1]);
            if let Some(m_sc) = &m_scalar_opt {
                let lt = ctx.fresh_tmp("loop_lt");
                writeln!(
                    ctx.mlir,
                    "    %{lt} = stablehlo.compare %{c_iter}, %{m_sc}, LT : \
                     ({i64_ty}, {i64_ty}) -> {i1_ty}"
                )?;
                let keep = ctx.fresh_tmp("loop_keep");
                writeln!(
                    ctx.mlir,
                    "    %{keep} = stablehlo.multiply %{lt}, %{c_cond} : {i1_ty}"
                )?;
                writeln!(ctx.mlir, "    stablehlo.return %{keep} : {i1_ty}")?;
            } else {
                writeln!(ctx.mlir, "    stablehlo.return %{c_cond} : {i1_ty}")?;
            }
            Ok(())
        },
    )
}

fn lower_scan(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let body = attr_graph(node, "body")
        .ok_or_else(|| anyhow!("ONNX Scan node {idx} missing `body` graph attribute"))?;
    let num_scan_inputs = attr_i64(node, "num_scan_inputs")
        .ok_or_else(|| anyhow!("ONNX Scan node {idx} missing `num_scan_inputs` attribute"))?;
    if num_scan_inputs <= 0 {
        bail!("ONNX Scan node {idx} requires positive num_scan_inputs, got {num_scan_inputs}");
    }
    let m_scan = num_scan_inputs as usize;
    if node.input.len() < m_scan {
        bail!(
            "ONNX Scan node {idx} has {} inputs, fewer than num_scan_inputs={m_scan}",
            node.input.len()
        );
    }
    let n_state = node.input.len() - m_scan;
    if node.output.len() < n_state {
        bail!(
            "ONNX Scan node {idx} has {} outputs, fewer than state count {n_state}",
            node.output.len()
        );
    }
    let n_scan_out = node.output.len() - n_state;
    if body.input.len() < n_state + m_scan || body.output.len() < n_state + n_scan_out {
        bail!("ONNX Scan node {idx} body input/output count mismatch");
    }

    let in_axes_raw = attr_ints(node, "scan_input_axes")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![0; m_scan]);
    let in_dirs = attr_ints(node, "scan_input_directions")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![0; m_scan]);
    let out_axes_raw = attr_ints(node, "scan_output_axes")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![0; n_scan_out]);
    let out_dirs = attr_ints(node, "scan_output_directions")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![0; n_scan_out]);

    let mut scan_in_info = Vec::with_capacity(m_scan);
    let mut seq_len: Option<i64> = None;
    for j in 0..m_scan {
        let name = &node.input[n_state + j];
        let ssa = ctx.ssa_of(name)?;
        let ty = ctx.type_of(name)?;
        let ax = checked_axis(
            in_axes_raw.get(j).copied().unwrap_or(0),
            ty.shape.len(),
            "Scan",
            idx,
        )?;
        let len = match ty.shape[ax] {
            Dim::Static(d) if d > 0 => d,
            Dim::Static(d) => {
                bail!(
                    "ONNX Scan node {idx} requires positive sequence length on axis {ax}, got {d}"
                )
            }
            _ => bail!("ONNX Scan node {idx} requires static sequence length on axis {ax}"),
        };
        if let Some(prev) = seq_len
            && prev != len
        {
            bail!("ONNX Scan node {idx} scan inputs disagree on sequence length ({prev} vs {len})");
        }
        seq_len = Some(len);
        let dir = in_dirs.get(j).copied().unwrap_or(0);
        scan_in_info.push((ssa, ty, ax, dir));
    }
    let trip_count = seq_len.unwrap_or(0);

    let i64_ty = TensorType::new(Vec::new(), DType::I64);
    let i32_ty = TensorType::new(Vec::new(), DType::I32);
    let i1_ty = TensorType::new(Vec::new(), DType::I1);
    let iter_init = ctx.emit_scalar_const(0.0, &DType::I64, &[])?;

    let mut state_inits = vec![iter_init];
    let mut state_tys = vec![i64_ty.clone()];
    for name in node.input.iter().take(n_state) {
        state_inits.push(ctx.ssa_of(name)?);
        state_tys.push(ctx.type_of(name)?);
    }

    let b_iter = ctx.fresh_tmp("scan_b_iter");
    let mut b_state_args = Vec::with_capacity(n_state);
    for _ in 0..n_state {
        b_state_args.push(ctx.fresh_tmp("scan_b_st"));
    }

    type ScanBodyOut = (
        String,
        Option<String>,
        Vec<String>,
        Vec<(String, TensorType)>,
    );
    let saved_mlir = ctx.take_buffer();
    ctx.push_scope();
    let body_res = (|| -> Result<ScanBodyOut> {
        load_subgraph_hints_and_inits(ctx, body)?;

        let fwd_idx = ctx.fresh_tmp("scan_idx_fwd");
        writeln!(
            ctx.mlir,
            "    %{fwd_idx} = stablehlo.convert %{b_iter} : ({i64_ty}) -> {i32_ty}"
        )?;
        let need_rev = in_dirs.iter().any(|&d| d != 0) || out_dirs.iter().any(|&d| d != 0);
        let rev_idx = if need_rev {
            let last_c = ctx.emit_scalar_const((trip_count - 1).max(0) as f64, &DType::I64, &[])?;
            let rev_i64 = ctx.fresh_tmp("scan_rev_i64");
            writeln!(
                ctx.mlir,
                "    %{rev_i64} = stablehlo.subtract %{last_c}, %{b_iter} : {i64_ty}"
            )?;
            let r = ctx.fresh_tmp("scan_idx_rev");
            writeln!(
                ctx.mlir,
                "    %{r} = stablehlo.convert %{rev_i64} : ({i64_ty}) -> {i32_ty}"
            )?;
            Some(r)
        } else {
            None
        };

        for i in 0..n_state {
            let vi = &body.input[i];
            ctx.bind_existing_ssa(&vi.name, b_state_args[i].clone());
            ctx.types.insert(vi.name.clone(), state_tys[1 + i].clone());
        }
        for (j, (in_ssa, in_ty, ax, dir)) in scan_in_info.iter().enumerate() {
            let slice_idx = if *dir != 0 {
                rev_idx.as_deref().unwrap_or(&fwd_idx)
            } else {
                &fwd_idx
            };
            let (elem_ssa, elem_ty) = emit_dynamic_slice_axis(ctx, in_ssa, in_ty, *ax, slice_idx)?;
            let vi = &body.input[n_state + j];
            ctx.bind_existing_ssa(&vi.name, elem_ssa);
            ctx.types.insert(vi.name.clone(), elem_ty);
        }

        for (sub_idx, sub_node) in body.node.iter().enumerate() {
            lower_node(ctx, sub_node, sub_idx)?;
        }

        let (next_states, scan_vals) = collect_while_body_outputs(
            ctx,
            "Scan",
            idx,
            &body.output,
            &state_tys[1..],
            n_state,
            n_scan_out,
        )?;
        Ok((fwd_idx, rev_idx, next_states, scan_vals))
    })();
    ctx.pop_scope();
    let mut body_ops_mlir = ctx.restore_buffer(saved_mlir);
    let (fwd_idx, rev_idx, next_states, scan_vals) = body_res?;

    let mut b_all_args = vec![b_iter];
    b_all_args.extend(b_state_args);
    let mut scan_targets = Vec::with_capacity(n_scan_out);
    for (k, (_, ty)) in scan_vals.iter().enumerate() {
        let raw_ax = out_axes_raw.get(k).copied().unwrap_or(0);
        let ax = checked_axis(raw_ax, ty.shape.len() + 1, "Scan", idx)?;
        let dir = out_dirs.get(k).copied().unwrap_or(0);
        let idx_ssa = if dir != 0 {
            rev_idx.as_deref().unwrap_or(&fwd_idx)
        } else {
            &fwd_idx
        };
        scan_targets.push((ax, idx_ssa));
    }
    alloc_scan_output_buffers(
        ctx,
        trip_count,
        &scan_vals,
        scan_targets.iter().map(|&(ax, _)| ax),
        "scan_b_buf",
        &mut state_inits,
        &mut state_tys,
        &mut b_all_args,
    )?;

    let state_tys_csv = emit_while_body_epilogue(
        ctx,
        &mut body_ops_mlir,
        "scan",
        &b_all_args,
        &next_states,
        &scan_vals,
        &scan_targets,
        &state_tys,
    )?;

    // Condition region: iter < trip_count; emit stablehlo.while.
    emit_stablehlo_while(
        ctx,
        "scan",
        &["scan_w_iter"],
        &node.output,
        &state_inits,
        &state_tys,
        &state_tys_csv,
        &b_all_args,
        &body_ops_mlir,
        |ctx, c_args| {
            let limit_c = ctx.emit_scalar_const(trip_count as f64, &DType::I64, &[])?;
            let c_iter = &c_args[0];
            let keep = ctx.fresh_tmp("scan_keep");
            writeln!(
                ctx.mlir,
                "    %{keep} = stablehlo.compare %{c_iter}, %{limit_c}, LT : \
                 ({i64_ty}, {i64_ty}) -> {i1_ty}"
            )?;
            writeln!(ctx.mlir, "    stablehlo.return %{keep} : {i1_ty}")?;
            Ok(())
        },
    )
}

fn emit_broadcast_quant_param(
    ctx: &mut LowerCtx,
    src_ssa: &str,
    src_ty: &TensorType,
    target_shape: &[Dim],
    axis_1d: usize,
) -> Result<String> {
    if src_ty.shape == target_shape {
        return Ok(src_ssa.to_string());
    }
    if src_ty.shape.len() == 1 && src_ty.shape[0] != Dim::Static(1) {
        return ctx.emit_broadcast_channel(src_ssa, src_ty, target_shape, axis_1d);
    }
    ctx.emit_broadcast(src_ssa, src_ty, target_shape)
}

fn matmul_dims_and_shape(
    a_ty: &TensorType,
    b_ty: &TensorType,
    op_name: &str,
    idx: usize,
) -> Result<(i64, i64, String, Vec<Dim>)> {
    let a_rank = a_ty.shape.len();
    let b_rank = b_ty.shape.len();
    if a_rank >= 3 && b_rank >= 3 && a_rank == b_rank {
        if a_ty.shape[..a_rank - 2] != b_ty.shape[..b_rank - 2] {
            bail!(
                "ONNX {op_name} node {idx} does not support broadcasted batch dimensions \
                 ({:?} vs {:?})",
                &a_ty.shape[..a_rank - 2],
                &b_ty.shape[..b_rank - 2]
            );
        }
        let batch_dims: Vec<String> = (0..a_rank - 2).map(|d| d.to_string()).collect();
        let b_str = batch_dims.join(", ");
        let mut sh = a_ty.shape[..a_rank - 2].to_vec();
        sh.push(a_ty.shape[a_rank - 2].clone());
        sh.push(b_ty.shape[b_rank - 1].clone());
        Ok((
            (a_rank - 1) as i64,
            (b_rank - 2) as i64,
            format!("batching_dims = [{b_str}] x [{b_str}], "),
            sh,
        ))
    } else if a_rank >= 2 && b_rank == 2 {
        let mut sh = a_ty.shape[..a_rank - 1].to_vec();
        sh.push(b_ty.shape[1].clone());
        Ok(((a_rank - 1) as i64, 0, String::new(), sh))
    } else {
        bail!("ONNX {op_name} node {idx} unsupported input ranks {a_rank} and {b_rank}")
    }
}

fn lower_matmul_integer(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let a_name = input_at(node, 0, "A")?;
    let b_name = input_at(node, 1, "B")?;
    let a_ssa = ctx.ssa_of(a_name)?;
    let b_ssa = ctx.ssa_of(b_name)?;
    let a_ty = ctx.type_of(a_name)?;
    let b_ty = ctx.type_of(b_name)?;

    let a_i32_ty = TensorType::new(a_ty.shape.clone(), DType::I32);
    let b_i32_ty = TensorType::new(b_ty.shape.clone(), DType::I32);
    let a_conv = ctx.fresh_tmp("mmi_a");
    let b_conv = ctx.fresh_tmp("mmi_b");
    writeln!(
        ctx.mlir,
        "    %{a_conv} = stablehlo.convert %{a_ssa} : ({a_ty}) -> {a_i32_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{b_conv} = stablehlo.convert %{b_ssa} : ({b_ty}) -> {b_i32_ty}"
    )?;

    let a_shifted = if let Some(azp) = optional_input(node, 2) {
        let zp_ssa = ctx.ssa_of(azp)?;
        let zp_ty = ctx.type_of(azp)?;
        let zp_i32_ty = TensorType::new(zp_ty.shape.clone(), DType::I32);
        let zp_c = ctx.fresh_tmp("mmi_azp");
        writeln!(
            ctx.mlir,
            "    %{zp_c} = stablehlo.convert %{zp_ssa} : ({zp_ty}) -> {zp_i32_ty}"
        )?;
        let ax = a_ty.shape.len().saturating_sub(2);
        let zp_bc = emit_broadcast_quant_param(ctx, &zp_c, &zp_i32_ty, &a_ty.shape, ax)?;
        let sub = ctx.fresh_tmp("mmi_asub");
        writeln!(
            ctx.mlir,
            "    %{sub} = stablehlo.subtract %{a_conv}, %{zp_bc} : {a_i32_ty}"
        )?;
        sub
    } else {
        a_conv
    };

    let b_shifted = if let Some(bzp) = optional_input(node, 3) {
        let zp_ssa = ctx.ssa_of(bzp)?;
        let zp_ty = ctx.type_of(bzp)?;
        let zp_i32_ty = TensorType::new(zp_ty.shape.clone(), DType::I32);
        let zp_c = ctx.fresh_tmp("mmi_bzp");
        writeln!(
            ctx.mlir,
            "    %{zp_c} = stablehlo.convert %{zp_ssa} : ({zp_ty}) -> {zp_i32_ty}"
        )?;
        let ax = b_ty.shape.len().saturating_sub(1);
        let zp_bc = emit_broadcast_quant_param(ctx, &zp_c, &zp_i32_ty, &b_ty.shape, ax)?;
        let sub = ctx.fresh_tmp("mmi_bsub");
        writeln!(
            ctx.mlir,
            "    %{sub} = stablehlo.subtract %{b_conv}, %{zp_bc} : {b_i32_ty}"
        )?;
        sub
    } else {
        b_conv
    };

    let (lhs_c, rhs_c, batch_clause, out_shape) =
        matmul_dims_and_shape(&a_ty, &b_ty, "MatMulInteger", idx)?;
    let out_ty = TensorType::new(out_shape, DType::I32);
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.dot_general %{a_shifted}, %{b_shifted}, \
         {batch_clause}contracting_dims = [{lhs_c}] x [{rhs_c}] \
         : ({a_i32_ty}, {b_i32_ty}) -> {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_qlinear_matmul(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let a_name = input_at(node, 0, "a")?;
    let a_sc_name = input_at(node, 1, "a_scale")?;
    let a_zp_name = input_at(node, 2, "a_zero_point")?;
    let b_name = input_at(node, 3, "b")?;
    let b_sc_name = input_at(node, 4, "b_scale")?;
    let b_zp_name = input_at(node, 5, "b_zero_point")?;
    let y_sc_name = input_at(node, 6, "y_scale")?;
    let y_zp_name = input_at(node, 7, "y_zero_point")?;

    let a_ssa = ctx.ssa_of(a_name)?;
    let a_ty = ctx.type_of(a_name)?;
    let a_sc_ssa = ctx.ssa_of(a_sc_name)?;
    let a_sc_ty = ctx.type_of(a_sc_name)?;
    let a_zp_ssa = ctx.ssa_of(a_zp_name)?;
    let a_zp_ty = ctx.type_of(a_zp_name)?;
    let b_ssa = ctx.ssa_of(b_name)?;
    let b_ty = ctx.type_of(b_name)?;
    let b_sc_ssa = ctx.ssa_of(b_sc_name)?;
    let b_sc_ty = ctx.type_of(b_sc_name)?;
    let b_zp_ssa = ctx.ssa_of(b_zp_name)?;
    let b_zp_ty = ctx.type_of(b_zp_name)?;
    let y_sc_ssa = ctx.ssa_of(y_sc_name)?;
    let y_sc_ty = ctx.type_of(y_sc_name)?;
    let y_zp_ssa = ctx.ssa_of(y_zp_name)?;
    let y_zp_ty = ctx.type_of(y_zp_name)?;

    let f_dtype = a_sc_ty.dtype.clone();
    let a_f_ty = TensorType::new(a_ty.shape.clone(), f_dtype.clone());
    let b_f_ty = TensorType::new(b_ty.shape.clone(), f_dtype.clone());
    let a_ax = a_ty.shape.len().saturating_sub(2);
    let b_ax = b_ty.shape.len().saturating_sub(1);

    // Dequantize A
    let a_f = ctx.fresh_tmp("qlmm_af");
    writeln!(
        ctx.mlir,
        "    %{a_f} = stablehlo.convert %{a_ssa} : ({a_ty}) -> {a_f_ty}"
    )?;
    let azp_f = ctx.fresh_tmp("qlmm_azpf");
    let azp_f_ty = TensorType::new(a_zp_ty.shape.clone(), f_dtype.clone());
    writeln!(
        ctx.mlir,
        "    %{azp_f} = stablehlo.convert %{a_zp_ssa} : ({a_zp_ty}) -> {azp_f_ty}"
    )?;
    let azp_bc = emit_broadcast_quant_param(ctx, &azp_f, &azp_f_ty, &a_ty.shape, a_ax)?;
    let asc_bc = emit_broadcast_quant_param(ctx, &a_sc_ssa, &a_sc_ty, &a_ty.shape, a_ax)?;
    let a_sub = ctx.fresh_tmp("qlmm_asub");
    let a_dq = ctx.fresh_tmp("qlmm_adq");
    writeln!(
        ctx.mlir,
        "    %{a_sub} = stablehlo.subtract %{a_f}, %{azp_bc} : {a_f_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{a_dq} = stablehlo.multiply %{a_sub}, %{asc_bc} : {a_f_ty}"
    )?;

    // Dequantize B
    let b_f = ctx.fresh_tmp("qlmm_bf");
    writeln!(
        ctx.mlir,
        "    %{b_f} = stablehlo.convert %{b_ssa} : ({b_ty}) -> {b_f_ty}"
    )?;
    let bzp_f = ctx.fresh_tmp("qlmm_bzpf");
    let bzp_f_ty = TensorType::new(b_zp_ty.shape.clone(), f_dtype.clone());
    writeln!(
        ctx.mlir,
        "    %{bzp_f} = stablehlo.convert %{b_zp_ssa} : ({b_zp_ty}) -> {bzp_f_ty}"
    )?;
    let bzp_bc = emit_broadcast_quant_param(ctx, &bzp_f, &bzp_f_ty, &b_ty.shape, b_ax)?;
    let bsc_bc = emit_broadcast_quant_param(ctx, &b_sc_ssa, &b_sc_ty, &b_ty.shape, b_ax)?;
    let b_sub = ctx.fresh_tmp("qlmm_bsub");
    let b_dq = ctx.fresh_tmp("qlmm_bdq");
    writeln!(
        ctx.mlir,
        "    %{b_sub} = stablehlo.subtract %{b_f}, %{bzp_bc} : {b_f_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{b_dq} = stablehlo.multiply %{b_sub}, %{bsc_bc} : {b_f_ty}"
    )?;

    let (lhs_c, rhs_c, batch_clause, out_shape) =
        matmul_dims_and_shape(&a_ty, &b_ty, "QLinearMatMul", idx)?;
    let out_f_ty = TensorType::new(out_shape.clone(), f_dtype.clone());
    let mm_f = ctx.fresh_tmp("qlmm_dot");
    writeln!(
        ctx.mlir,
        "    %{mm_f} = stablehlo.dot_general %{a_dq}, %{b_dq}, \
         {batch_clause}contracting_dims = [{lhs_c}] x [{rhs_c}] \
         : ({a_f_ty}, {b_f_ty}) -> {out_f_ty}"
    )?;

    // Requantize Y
    let y_dtype = y_zp_ty.dtype.clone();
    let (q_min, q_max) = quant_clamp_bounds(&y_dtype, idx)?;
    let out_ty = TensorType::new(out_shape.clone(), y_dtype);
    let ysc_bc = ctx.emit_broadcast(&y_sc_ssa, &y_sc_ty, &out_shape)?;
    let yzp_f = ctx.fresh_tmp("qlmm_yzpf");
    let yzp_f_ty = TensorType::new(y_zp_ty.shape.clone(), f_dtype.clone());
    writeln!(
        ctx.mlir,
        "    %{yzp_f} = stablehlo.convert %{y_zp_ssa} : ({y_zp_ty}) -> {yzp_f_ty}"
    )?;
    let yzp_bc = ctx.emit_broadcast(&yzp_f, &yzp_f_ty, &out_shape)?;
    let div = ctx.fresh_tmp("qlmm_div");
    let add = ctx.fresh_tmp("qlmm_add");
    writeln!(
        ctx.mlir,
        "    %{div} = stablehlo.divide %{mm_f}, %{ysc_bc} : {out_f_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{add} = stablehlo.add %{div}, %{yzp_bc} : {out_f_ty}"
    )?;
    let rounded = ctx.fresh_tmp("qlmm_round");
    writeln!(
        ctx.mlir,
        "    %{rounded} = stablehlo.round_nearest_even %{add} : {out_f_ty}"
    )?;
    let lo_c = ctx.emit_scalar_const(q_min, &f_dtype, &out_shape)?;
    let hi_c = ctx.emit_scalar_const(q_max, &f_dtype, &out_shape)?;
    let clamped = ctx.fresh_tmp("qlmm_clamp");
    writeln!(
        ctx.mlir,
        "    %{clamped} = \"stablehlo.clamp\"(%{lo_c}, %{rounded}, %{hi_c}) \
         : ({out_f_ty}, {out_f_ty}, {out_f_ty}) -> {out_f_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.convert %{clamped} : ({out_f_ty}) -> {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn read_store_raw_u8(store: &TensorStore, key: &str) -> Result<Option<Vec<u8>>> {
    let Some(entry) = store.get(key) else {
        return Ok(None);
    };
    match &entry.backing {
        TensorBacking::InMemory(bytes) => Ok(Some(bytes.clone())),
        TensorBacking::ExternalFile {
            path,
            offset,
            length,
        } => Ok(Some(TensorStore::read_external_slice(
            path, *offset, *length,
        )?)),
        _ => Ok(None),
    }
}

fn lower_matmul_nbits(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let a_name = input_at(node, 0, "A")?;
    let b_name = input_at(node, 1, "B")?;
    let sc_name = input_at(node, 2, "scales")?;
    let zp_opt = optional_input(node, 3);
    if optional_input(node, 4).is_some() {
        bail!("ONNX MatMulNBits node {idx}: `g_idx` (act-order) input is not supported");
    }
    let bias_opt = optional_input(node, 5);

    let a_ssa = ctx.ssa_of(a_name)?;
    let a_ty = ctx.type_of(a_name)?;
    let b_ssa = ctx.ssa_of(b_name)?;
    let b_ty = ctx.type_of(b_name)?;
    let sc_ssa = ctx.ssa_of(sc_name)?;
    let sc_ty = ctx.type_of(sc_name)?;

    let k_dim = attr_i64(node, "K")
        .ok_or_else(|| anyhow!("ONNX MatMulNBits node {idx} missing `K` attribute"))?;
    let n_dim = attr_i64(node, "N")
        .ok_or_else(|| anyhow!("ONNX MatMulNBits node {idx} missing `N` attribute"))?;
    let bits = attr_i64(node, "bits").unwrap_or(4);
    let block_size = attr_i64(node, "block_size")
        .ok_or_else(|| anyhow!("ONNX MatMulNBits node {idx} missing `block_size` attribute"))?;
    if k_dim <= 0 || n_dim <= 0 || block_size <= 0 {
        bail!(
            "ONNX MatMulNBits node {idx} requires positive K={k_dim}, N={n_dim}, \
             block_size={block_size}"
        );
    }
    if bits != 4 && bits != 8 {
        bail!("ONNX MatMulNBits node {idx} unsupported bits={bits} (expected 4 or 8)");
    }

    let n_blocks = (k_dim as u64).div_ceil(block_size as u64) as i64;
    let padded_k = n_blocks.checked_mul(block_size).ok_or_else(|| {
        anyhow!("ONNX MatMulNBits node {idx} padded_k overflow ({n_blocks} * {block_size})")
    })?;
    let f_dtype = a_ty.dtype.clone();
    let blk_shape = vec![
        Dim::Static(n_dim),
        Dim::Static(n_blocks),
        Dim::Static(block_size),
    ];
    let blk_f_ty = TensorType::new(blk_shape.clone(), f_dtype.clone());

    // Unpack packed 4-bit B from TensorStore if stored as [N, n_blocks, blob_size] uint8.
    let blob_size = block_size
        .checked_mul(bits)
        .map(|v| (v as u64).div_ceil(8) as i64)
        .ok_or_else(|| anyhow!("ONNX MatMulNBits node {idx} blob_size overflow"))?;
    let n_u = usize::try_from(n_dim)
        .map_err(|_| anyhow!("ONNX MatMulNBits node {idx} N overflows usize"))?;
    let nb_u = usize::try_from(n_blocks)
        .map_err(|_| anyhow!("ONNX MatMulNBits node {idx} n_blocks overflows usize"))?;
    let bs_u = usize::try_from(block_size)
        .map_err(|_| anyhow!("ONNX MatMulNBits node {idx} block_size overflows usize"))?;
    let total_unpacked_b = n_u
        .checked_mul(nb_u)
        .and_then(|v| v.checked_mul(bs_u))
        .ok_or_else(|| anyhow!("ONNX MatMulNBits node {idx} unpacked weight size overflow"))?;
    let is_packed_4bit = bits == 4
        && b_ty.shape
            == vec![
                Dim::Static(n_dim),
                Dim::Static(n_blocks),
                Dim::Static(blob_size),
            ];
    let b_blk_f = if is_packed_4bit {
        let raw_bytes = read_store_raw_u8(&ctx.store, &b_ssa)?.ok_or_else(|| {
            anyhow!(
                "ONNX MatMulNBits node {idx} packed 4-bit weight `{b_name}` must be a static \
                 initializer in TensorStore"
            )
        })?;
        let blob_u = blob_size as usize;
        let mut unpacked = Vec::with_capacity(total_unpacked_b);
        for blk_idx in 0..(n_u * nb_u) {
            let start = blk_idx * blob_u;
            let end = start + blob_u;
            let slice = raw_bytes.get(start..end).ok_or_else(|| {
                anyhow!("ONNX MatMulNBits node {idx} weight `{b_name}` raw data truncated")
            })?;
            unpacked.extend_from_slice(&unpack_4bit_nibbles(slice, bs_u, false));
        }
        let u8_ty = TensorType::new(blk_shape.clone(), DType::U8);
        let b_unp = ctx.fresh_tmp("mmnb_b_u8");
        ctx.store
            .try_insert(TensorEntry {
                name: b_unp.clone(),
                ty: u8_ty.clone(),
                backing: TensorBacking::InMemory(unpacked),
            })
            .context("ONNX MatMulNBits unpacked weight exceeds TensorStore memory budget")?;
        writeln!(
            ctx.mlir,
            "    %{b_unp} = stablehlo.constant dense_resource<{b_unp}> : {u8_ty}"
        )?;
        let bf = ctx.fresh_tmp("mmnb_bf");
        writeln!(
            ctx.mlir,
            "    %{bf} = stablehlo.convert %{b_unp} : ({u8_ty}) -> {blk_f_ty}"
        )?;
        bf
    } else {
        if let Some(b_elems) = b_ty.num_elements()
            && usize::try_from(b_elems).ok() != Some(total_unpacked_b)
        {
            bail!(
                "ONNX MatMulNBits node {idx} weight `{b_name}` shape {b_ty} ({b_elems} elements) \
                 does not match expected {total_unpacked_b} ({n_dim}x{n_blocks}x{block_size})"
            );
        }
        let bf_raw_ty = TensorType::new(b_ty.shape.clone(), f_dtype.clone());
        let bf_raw = ctx.fresh_tmp("mmnb_bf_raw");
        writeln!(
            ctx.mlir,
            "    %{bf_raw} = stablehlo.convert %{b_ssa} : ({b_ty}) -> {bf_raw_ty}"
        )?;
        let bf = ctx.fresh_tmp("mmnb_bf");
        writeln!(
            ctx.mlir,
            "    %{bf} = stablehlo.reshape %{bf_raw} : ({bf_raw_ty}) -> {blk_f_ty}"
        )?;
        bf
    };

    // Subtract zero_points (default 2^(bits - 1) if omitted).
    let b_shifted = if let Some(zp_name) = zp_opt {
        let zp_ssa = ctx.ssa_of(zp_name)?;
        let zp_ty = ctx.type_of(zp_name)?;
        let expected_zp_elems = (n_dim * n_blocks) as usize;
        let zp_2d_ty = TensorType::new(
            vec![Dim::Static(n_dim), Dim::Static(n_blocks)],
            f_dtype.clone(),
        );
        let zp_2d_f = if bits == 4
            && zp_ty.dtype == DType::U8
            && static_dims_of(&zp_ty.shape)
                .map(|ds| ds.iter().product::<i64>() as usize)
                .is_some_and(|n| n < expected_zp_elems)
        {
            let raw_zp = read_store_raw_u8(&ctx.store, &zp_ssa)?.ok_or_else(|| {
                anyhow!(
                    "ONNX MatMulNBits node {idx} packed 4-bit zero_points `{zp_name}` must be \
                     an initializer in TensorStore"
                )
            })?;
            let n_u = n_dim as usize;
            let nb_u = n_blocks as usize;
            let row_bytes = nb_u.div_ceil(2);
            let packed_row_total = n_u
                .checked_mul(row_bytes)
                .ok_or_else(|| anyhow!("ONNX MatMulNBits node {idx} zero_points size overflow"))?;
            let packed_flat_total = expected_zp_elems.div_ceil(2);
            let mut unp_zp = Vec::with_capacity(expected_zp_elems);
            if raw_zp.len() == packed_row_total {
                for r in 0..n_u {
                    let sl = &raw_zp[r * row_bytes..(r + 1) * row_bytes];
                    unp_zp.extend_from_slice(&unpack_4bit_nibbles(sl, nb_u, false));
                }
            } else if raw_zp.len() == packed_flat_total {
                unp_zp.extend_from_slice(&unpack_4bit_nibbles(&raw_zp, expected_zp_elems, false));
            } else {
                bail!(
                    "ONNX MatMulNBits node {idx} packed 4-bit zero_points `{zp_name}` byte length \
                     {} does not match expected {packed_row_total} (row-packed) or \
                     {packed_flat_total} (flat-packed)",
                    raw_zp.len()
                );
            }
            let zp_u8_ty =
                TensorType::new(vec![Dim::Static(n_dim), Dim::Static(n_blocks)], DType::U8);
            let zp_u8 = ctx.fresh_tmp("mmnb_zp_u8");
            ctx.store
                .try_insert(TensorEntry {
                    name: zp_u8.clone(),
                    ty: zp_u8_ty.clone(),
                    backing: TensorBacking::InMemory(unp_zp),
                })
                .context("ONNX MatMulNBits zero_points exceeds TensorStore memory budget")?;
            writeln!(
                ctx.mlir,
                "    %{zp_u8} = stablehlo.constant dense_resource<{zp_u8}> : {zp_u8_ty}"
            )?;
            let zf = ctx.fresh_tmp("mmnb_zpf");
            writeln!(
                ctx.mlir,
                "    %{zf} = stablehlo.convert %{zp_u8} : ({zp_u8_ty}) -> {zp_2d_ty}"
            )?;
            zf
        } else {
            let zf_raw_ty = TensorType::new(zp_ty.shape.clone(), f_dtype.clone());
            let zf_raw = ctx.fresh_tmp("mmnb_zpf_raw");
            writeln!(
                ctx.mlir,
                "    %{zf_raw} = stablehlo.convert %{zp_ssa} : ({zp_ty}) -> {zf_raw_ty}"
            )?;
            let zf = ctx.fresh_tmp("mmnb_zpf");
            writeln!(
                ctx.mlir,
                "    %{zf} = stablehlo.reshape %{zf_raw} : ({zf_raw_ty}) -> {zp_2d_ty}"
            )?;
            zf
        };
        let zp_bc = ctx.fresh_tmp("mmnb_zp_bc");
        writeln!(
            ctx.mlir,
            "    %{zp_bc} = stablehlo.broadcast_in_dim %{zp_2d_f}, dims = [0, 1] \
             : ({zp_2d_ty}) -> {blk_f_ty}"
        )?;
        let sub = ctx.fresh_tmp("mmnb_sub");
        writeln!(
            ctx.mlir,
            "    %{sub} = stablehlo.subtract %{b_blk_f}, %{zp_bc} : {blk_f_ty}"
        )?;
        sub
    } else {
        let def_zp = f64::from(1u32 << (bits - 1));
        let zp_c = ctx.emit_scalar_const(def_zp, &f_dtype, &blk_shape)?;
        let sub = ctx.fresh_tmp("mmnb_sub");
        writeln!(
            ctx.mlir,
            "    %{sub} = stablehlo.subtract %{b_blk_f}, %{zp_c} : {blk_f_ty}"
        )?;
        sub
    };

    // Scale per-block
    let sc_2d_ty = TensorType::new(
        vec![Dim::Static(n_dim), Dim::Static(n_blocks)],
        f_dtype.clone(),
    );
    let sc_2d = if sc_ty.shape == sc_2d_ty.shape && sc_ty.dtype == f_dtype {
        sc_ssa
    } else {
        let sc_c = if sc_ty.dtype == f_dtype {
            sc_ssa
        } else {
            let c = ctx.fresh_tmp("mmnb_sc_f");
            let c_ty = TensorType::new(sc_ty.shape.clone(), f_dtype.clone());
            writeln!(
                ctx.mlir,
                "    %{c} = stablehlo.convert %{sc_ssa} : ({sc_ty}) -> {c_ty}"
            )?;
            c
        };
        let sc_r = ctx.fresh_tmp("mmnb_sc_2d");
        let sc_c_ty = TensorType::new(sc_ty.shape.clone(), f_dtype.clone());
        writeln!(
            ctx.mlir,
            "    %{sc_r} = stablehlo.reshape %{sc_c} : ({sc_c_ty}) -> {sc_2d_ty}"
        )?;
        sc_r
    };
    let sc_bc = ctx.fresh_tmp("mmnb_sc_bc");
    writeln!(
        ctx.mlir,
        "    %{sc_bc} = stablehlo.broadcast_in_dim %{sc_2d}, dims = [0, 1] \
         : ({sc_2d_ty}) -> {blk_f_ty}"
    )?;
    let b_dq_blk = ctx.fresh_tmp("mmnb_dq_blk");
    writeln!(
        ctx.mlir,
        "    %{b_dq_blk} = stablehlo.multiply %{b_shifted}, %{sc_bc} : {blk_f_ty}"
    )?;

    // Reshape [N, n_blocks, block_size] -> [N, padded_k] and slice to [N, K] if needed.
    let b_pad_ty = TensorType::new(
        vec![Dim::Static(n_dim), Dim::Static(padded_k)],
        f_dtype.clone(),
    );
    let b_pad = ctx.fresh_tmp("mmnb_b_pad");
    writeln!(
        ctx.mlir,
        "    %{b_pad} = stablehlo.reshape %{b_dq_blk} : ({blk_f_ty}) -> {b_pad_ty}"
    )?;
    let b_nk_ty = TensorType::new(
        vec![Dim::Static(n_dim), Dim::Static(k_dim)],
        f_dtype.clone(),
    );
    let b_nk = if padded_k == k_dim {
        b_pad
    } else {
        let sl = ctx.fresh_tmp("mmnb_b_nk");
        writeln!(
            ctx.mlir,
            "    %{sl} = stablehlo.slice %{b_pad} \
             {{start_indices = [0, 0], limit_indices = [{n_dim}, {k_dim}], strides = [1, 1]}} \
             : ({b_pad_ty}) -> {b_nk_ty}"
        )?;
        sl
    };

    // DotGeneral: A[..., K] x B[N, K] -> [..., N]
    let a_rank = a_ty.shape.len();
    if a_rank < 2 {
        bail!("ONNX MatMulNBits node {idx} requires A rank >= 2, got {a_rank}");
    }
    let mut out_shape = a_ty.shape[..a_rank - 1].to_vec();
    out_shape.push(Dim::Static(n_dim));
    let out_ty = TensorType::new(out_shape.clone(), f_dtype);
    let dot_target = if bias_opt.is_some() {
        ctx.fresh_tmp("mmnb_dot")
    } else {
        out_ssa.clone()
    };
    let lhs_c = a_rank - 1;
    writeln!(
        ctx.mlir,
        "    %{dot_target} = stablehlo.dot_general %{a_ssa}, %{b_nk}, \
         contracting_dims = [{lhs_c}] x [1] : ({a_ty}, {b_nk_ty}) -> {out_ty}"
    )?;

    if let Some(bias_name) = bias_opt {
        let bias_ssa = ctx.ssa_of(bias_name)?;
        let bias_ty = ctx.type_of(bias_name)?;
        let bias_bc = ctx.emit_broadcast(&bias_ssa, &bias_ty, &out_shape)?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.add %{dot_target}, %{bias_bc} : {out_ty}"
        )?;
    }
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

type ConvAttrsResult = (Vec<i64>, Vec<i64>, Vec<i64>, i64, Vec<Dim>);

fn fmt_conv_attrs(strides: &[i64], hlo_pads: &[i64], dilations: &[i64], group: i64) -> String {
    let mut parts = vec![
        format!("window_strides = [{}]", fmt_i64_list(strides)),
        format!("padding = [{}]", fmt_i64_list(hlo_pads)),
    ];
    if dilations.iter().any(|&d| d != 1) {
        parts.push(format!("rhs_dilation = [{}]", fmt_i64_list(dilations)));
    }
    if group != 1 {
        parts.push(format!("feature_group_count = {group} : i64"));
    }
    parts.join(", ")
}

fn parse_conv_attrs_and_out_shape(
    node: &OnnxNodeProto,
    x_ty: &TensorType,
    w_ty: &TensorType,
    hint: Option<&TensorType>,
    idx: usize,
) -> Result<ConvAttrsResult> {
    let op_name = &node.op_type;
    if x_ty.shape.len() != 4 || w_ty.shape.len() != 4 {
        bail!(
            "ONNX {op_name} node {idx} only supports 4D NCHW tensors (2D spatial), \
             got input rank {} and weight rank {}",
            x_ty.shape.len(),
            w_ty.shape.len()
        );
    }
    let group = attr_i64(node, "group").unwrap_or(1);
    if group <= 0 {
        bail!("ONNX {op_name} node {idx} has non-positive group={group}");
    }
    if let (Dim::Static(c_in), Dim::Static(w_c)) = (&x_ty.shape[1], &w_ty.shape[1]) {
        let expected_c_in = w_c
            .checked_mul(group)
            .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} channel*group overflow"))?;
        if *c_in != expected_c_in {
            bail!(
                "ONNX {op_name} node {idx} input channels {c_in} != weight_channels ({w_c}) \
                 * group ({group})"
            );
        }
    }
    if let Dim::Static(m_out) = &w_ty.shape[0]
        && *m_out % group != 0
    {
        bail!("ONNX {op_name} node {idx} output channels {m_out} not divisible by group={group}");
    }
    let spatial_rank = 2usize;
    if let Some(ks) = attr_ints(node, "kernel_shape") {
        if ks.len() != spatial_rank || ks.iter().any(|&k| k <= 0) {
            bail!("ONNX {op_name} node {idx} has invalid kernel_shape {ks:?}");
        }
        for s in 0..spatial_rank {
            if let Dim::Static(w_k) = w_ty.shape[2 + s]
                && ks[s] != w_k
            {
                bail!(
                    "ONNX {op_name} node {idx} kernel_shape[{s}]={} != weight dim {w_k}",
                    ks[s]
                );
            }
        }
    }
    let strides: Vec<i64> = attr_ints(node, "strides")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![1; spatial_rank]);
    let dilations: Vec<i64> = attr_ints(node, "dilations")
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![1; spatial_rank]);
    if dilations.iter().any(|&d| d <= 0) {
        bail!("ONNX {op_name} node {idx} has non-positive dilation in {dilations:?}");
    }
    if dilations.len() != spatial_rank {
        bail!(
            "ONNX {op_name} node {idx} expected {spatial_rank} dilations, got {}",
            dilations.len()
        );
    }
    if strides.iter().any(|&s| s <= 0) {
        bail!("ONNX {op_name} node {idx} has non-positive stride in {strides:?}");
    }
    if strides.len() != spatial_rank {
        bail!(
            "ONNX {op_name} node {idx} expected {spatial_rank} strides, got {}",
            strides.len()
        );
    }

    let auto_pad_raw = attr_str(node, "auto_pad");
    let auto_pad = auto_pad_raw.as_deref().unwrap_or("NOTSET");
    let pads: Vec<i64> = match auto_pad {
        "NOTSET" => {
            let p = attr_ints(node, "pads")
                .map(<[i64]>::to_vec)
                .unwrap_or_else(|| vec![0; spatial_rank * 2]);
            if p.iter().any(|&v| v < 0) || p.len() != 2 * spatial_rank {
                bail!("ONNX {op_name} node {idx} has invalid pads {p:?}");
            }
            p
        }
        "VALID" => vec![0; spatial_rank * 2],
        "SAME_UPPER" | "SAME_LOWER" => {
            let mut p_lo = Vec::with_capacity(spatial_rank);
            let mut p_hi = Vec::with_capacity(spatial_rank);
            for s in 0..spatial_rank {
                let (Dim::Static(in_d), Dim::Static(k_d)) =
                    (&x_ty.shape[2 + s], &w_ty.shape[2 + s])
                else {
                    bail!(
                        "ONNX {op_name} node {idx} with auto_pad=`{auto_pad}` requires static \
                         spatial dimensions"
                    );
                };
                if *in_d <= 0 || *k_d <= 0 {
                    bail!(
                        "ONNX {op_name} node {idx} requires positive spatial/kernel dims, \
                         got in={in_d}, k={k_d}"
                    );
                }
                let eff_k = (k_d - 1)
                    .checked_mul(dilations[s])
                    .and_then(|v| v.checked_add(1))
                    .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} eff_k overflow"))?;
                let out_d = in_d
                    .checked_add(strides[s] - 1)
                    .map(|v| v / strides[s])
                    .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} output dim overflow"))?;
                let pad_total = (out_d - 1)
                    .checked_mul(strides[s])
                    .and_then(|v| v.checked_add(eff_k))
                    .and_then(|v| v.checked_sub(*in_d))
                    .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} padding overflow"))?
                    .max(0);
                if auto_pad == "SAME_UPPER" {
                    let lo = pad_total / 2;
                    p_lo.push(lo);
                    p_hi.push(pad_total - lo);
                } else {
                    let hi = pad_total / 2;
                    p_lo.push(pad_total - hi);
                    p_hi.push(hi);
                }
            }
            p_lo.extend(p_hi);
            p_lo
        }
        other => bail!("ONNX {op_name} node {idx} has unsupported auto_pad=`{other}`"),
    };

    let mut computed_shape = vec![x_ty.shape[0].clone(), w_ty.shape[0].clone()];
    for s in 0..spatial_rank {
        let dim = match (&x_ty.shape[2 + s], &w_ty.shape[2 + s]) {
            (Dim::Static(in_d), Dim::Static(k_d)) => {
                if *in_d <= 0 || *k_d <= 0 {
                    bail!(
                        "ONNX {op_name} node {idx} requires positive spatial/kernel dims, \
                         got in={in_d}, k={k_d}"
                    );
                }
                let pad_lo = pads[s];
                let pad_hi = pads[s + spatial_rank];
                let stride = strides[s];
                let dil = dilations[s];
                let eff_k = (k_d - 1)
                    .checked_mul(dil)
                    .and_then(|v| v.checked_add(1))
                    .ok_or_else(|| {
                        anyhow!("ONNX {op_name} node {idx} effective kernel overflow")
                    })?;
                let padded = in_d
                    .checked_add(pad_lo)
                    .and_then(|v| v.checked_add(pad_hi))
                    .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} padded extent overflow"))?;
                if padded < eff_k {
                    bail!(
                        "ONNX {op_name} node {idx} effective kernel {eff_k} > padded \
                         input {padded}"
                    );
                }
                let out_d = ((padded - eff_k) / stride)
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("ONNX {op_name} node {idx} output extent overflow"))?;
                Dim::Static(out_d)
            }
            _ => Dim::Dynamic,
        };
        computed_shape.push(dim);
    }

    let out_shape = if let Some(h) = hint {
        if h.shape.len() == 4 {
            computed_shape
                .into_iter()
                .zip(h.shape.iter())
                .map(|(c, hd)| match c {
                    Dim::Dynamic => hd.clone(),
                    static_dim => static_dim,
                })
                .collect()
        } else {
            computed_shape
        }
    } else {
        computed_shape
    };

    let pad_rank = pads.len() / 2;
    let mut hlo_pads = Vec::with_capacity(pads.len());
    for s in 0..pad_rank {
        hlo_pads.push(pads[s]);
        hlo_pads.push(pads[s + pad_rank]);
    }
    Ok((strides, hlo_pads, dilations, group, out_shape))
}

#[allow(clippy::too_many_arguments)]
fn emit_nchw_convolution(
    ctx: &mut LowerCtx,
    x: (&str, &TensorType),
    w: (&str, &TensorType),
    out: (&str, &TensorType),
    strides: &[i64],
    hlo_pads: &[i64],
    dilations: &[i64],
    group: i64,
) -> Result<()> {
    let (x_ssa, x_ty) = x;
    let (w_ssa, w_ty) = w;
    let (out_ssa, out_ty) = out;
    if x_ty.shape.len() == 4 && w_ty.shape.len() == 4 && out_ty.shape.len() == 4 {
        // Transpose NCHW->NHWC and OIHW->HWIO so eval_conv_2d evaluates accurately.
        let x_nhwc_ty = TensorType::new(
            vec![
                x_ty.shape[0].clone(),
                x_ty.shape[2].clone(),
                x_ty.shape[3].clone(),
                x_ty.shape[1].clone(),
            ],
            x_ty.dtype.clone(),
        );
        let w_hwio_ty = TensorType::new(
            vec![
                w_ty.shape[2].clone(),
                w_ty.shape[3].clone(),
                w_ty.shape[1].clone(),
                w_ty.shape[0].clone(),
            ],
            w_ty.dtype.clone(),
        );
        let out_nhwc_ty = TensorType::new(
            vec![
                out_ty.shape[0].clone(),
                out_ty.shape[2].clone(),
                out_ty.shape[3].clone(),
                out_ty.shape[1].clone(),
            ],
            out_ty.dtype.clone(),
        );
        let x_nhwc = ctx.fresh_tmp("qconv_x_nhwc");
        let w_hwio = ctx.fresh_tmp("qconv_w_hwio");
        let c_nhwc = ctx.fresh_tmp("qconv_nhwc");
        let attr_str = fmt_conv_attrs(strides, hlo_pads, dilations, group);
        writeln!(
            ctx.mlir,
            "    %{x_nhwc} = stablehlo.transpose %{x_ssa}, dims = [0, 2, 3, 1] \
             : ({x_ty}) -> {x_nhwc_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{w_hwio} = stablehlo.transpose %{w_ssa}, dims = [2, 3, 1, 0] \
             : ({w_ty}) -> {w_hwio_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{c_nhwc} = stablehlo.convolution %{x_nhwc}, %{w_hwio} \
             {{{attr_str}}} \
             : ({x_nhwc_ty}, {w_hwio_ty}) -> {out_nhwc_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.transpose %{c_nhwc}, dims = [0, 3, 1, 2] \
             : ({out_nhwc_ty}) -> {out_ty}"
        )?;
    } else {
        bail!(
            "ONNX quantized convolution only supports 4D (NCHW/OIHW) tensors, got \
             input={x_ty}, weight={w_ty}, output={out_ty}"
        );
    }
    Ok(())
}

fn lower_conv_integer(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "x")?;
    let w_name = input_at(node, 1, "w")?;
    let x_ssa = ctx.ssa_of(x_name)?;
    let w_ssa = ctx.ssa_of(w_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let w_ty = ctx.type_of(w_name)?;

    let x_i32_ty = TensorType::new(x_ty.shape.clone(), DType::I32);
    let w_i32_ty = TensorType::new(w_ty.shape.clone(), DType::I32);
    let x_c = ctx.fresh_tmp("ci_x");
    let w_c = ctx.fresh_tmp("ci_w");
    writeln!(
        ctx.mlir,
        "    %{x_c} = stablehlo.convert %{x_ssa} : ({x_ty}) -> {x_i32_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{w_c} = stablehlo.convert %{w_ssa} : ({w_ty}) -> {w_i32_ty}"
    )?;

    let x_shifted = if let Some(xzp) = optional_input(node, 2) {
        let zp_ssa = ctx.ssa_of(xzp)?;
        let zp_ty = ctx.type_of(xzp)?;
        let zp_i32_ty = TensorType::new(zp_ty.shape.clone(), DType::I32);
        let zp_c = ctx.fresh_tmp("ci_xzp");
        writeln!(
            ctx.mlir,
            "    %{zp_c} = stablehlo.convert %{zp_ssa} : ({zp_ty}) -> {zp_i32_ty}"
        )?;
        let zp_bc = ctx.emit_broadcast(&zp_c, &zp_i32_ty, &x_ty.shape)?;
        let sub = ctx.fresh_tmp("ci_xsub");
        writeln!(
            ctx.mlir,
            "    %{sub} = stablehlo.subtract %{x_c}, %{zp_bc} : {x_i32_ty}"
        )?;
        sub
    } else {
        x_c
    };

    let w_shifted = if let Some(wzp) = optional_input(node, 3) {
        let zp_ssa = ctx.ssa_of(wzp)?;
        let zp_ty = ctx.type_of(wzp)?;
        let zp_i32_ty = TensorType::new(zp_ty.shape.clone(), DType::I32);
        let zp_c = ctx.fresh_tmp("ci_wzp");
        writeln!(
            ctx.mlir,
            "    %{zp_c} = stablehlo.convert %{zp_ssa} : ({zp_ty}) -> {zp_i32_ty}"
        )?;
        let zp_bc = emit_broadcast_quant_param(ctx, &zp_c, &zp_i32_ty, &w_ty.shape, 0)?;
        let sub = ctx.fresh_tmp("ci_wsub");
        writeln!(
            ctx.mlir,
            "    %{sub} = stablehlo.subtract %{w_c}, %{zp_bc} : {w_i32_ty}"
        )?;
        sub
    } else {
        w_c
    };

    let hint = ctx.hint_types.get(out_orig).cloned();
    let (strides, hlo_pads, dilations, group, out_shape) =
        parse_conv_attrs_and_out_shape(node, &x_ty, &w_ty, hint.as_ref(), idx)?;
    let out_ty = TensorType::new(out_shape, DType::I32);
    emit_nchw_convolution(
        ctx,
        (&x_shifted, &x_i32_ty),
        (&w_shifted, &w_i32_ty),
        (&out_ssa, &out_ty),
        &strides,
        &hlo_pads,
        &dilations,
        group,
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_qlinear_conv(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "x")?;
    let x_sc_name = input_at(node, 1, "x_scale")?;
    let x_zp_name = input_at(node, 2, "x_zero_point")?;
    let w_name = input_at(node, 3, "w")?;
    let w_sc_name = input_at(node, 4, "w_scale")?;
    let w_zp_name = input_at(node, 5, "w_zero_point")?;
    let y_sc_name = input_at(node, 6, "y_scale")?;
    let y_zp_name = input_at(node, 7, "y_zero_point")?;
    let bias_opt = optional_input(node, 8);

    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let x_sc_ssa = ctx.ssa_of(x_sc_name)?;
    let x_sc_ty = ctx.type_of(x_sc_name)?;
    let x_zp_ssa = ctx.ssa_of(x_zp_name)?;
    let x_zp_ty = ctx.type_of(x_zp_name)?;
    let w_ssa = ctx.ssa_of(w_name)?;
    let w_ty = ctx.type_of(w_name)?;
    let w_sc_ssa = ctx.ssa_of(w_sc_name)?;
    let w_sc_ty = ctx.type_of(w_sc_name)?;
    let w_zp_ssa = ctx.ssa_of(w_zp_name)?;
    let w_zp_ty = ctx.type_of(w_zp_name)?;
    let y_sc_ssa = ctx.ssa_of(y_sc_name)?;
    let y_sc_ty = ctx.type_of(y_sc_name)?;
    let y_zp_ssa = ctx.ssa_of(y_zp_name)?;
    let y_zp_ty = ctx.type_of(y_zp_name)?;

    let f_dtype = x_sc_ty.dtype.clone();
    let x_f_ty = TensorType::new(x_ty.shape.clone(), f_dtype.clone());
    let w_f_ty = TensorType::new(w_ty.shape.clone(), f_dtype.clone());

    // Dequantize X
    let x_f = ctx.fresh_tmp("qlc_xf");
    writeln!(
        ctx.mlir,
        "    %{x_f} = stablehlo.convert %{x_ssa} : ({x_ty}) -> {x_f_ty}"
    )?;
    let xzp_f = ctx.fresh_tmp("qlc_xzpf");
    let xzp_f_ty = TensorType::new(x_zp_ty.shape.clone(), f_dtype.clone());
    writeln!(
        ctx.mlir,
        "    %{xzp_f} = stablehlo.convert %{x_zp_ssa} : ({x_zp_ty}) -> {xzp_f_ty}"
    )?;
    let xzp_bc = ctx.emit_broadcast(&xzp_f, &xzp_f_ty, &x_ty.shape)?;
    let xsc_bc = ctx.emit_broadcast(&x_sc_ssa, &x_sc_ty, &x_ty.shape)?;
    let x_sub = ctx.fresh_tmp("qlc_xsub");
    let x_dq = ctx.fresh_tmp("qlc_xdq");
    writeln!(
        ctx.mlir,
        "    %{x_sub} = stablehlo.subtract %{x_f}, %{xzp_bc} : {x_f_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{x_dq} = stablehlo.multiply %{x_sub}, %{xsc_bc} : {x_f_ty}"
    )?;

    // Dequantize W (per-tensor or per-output-channel axis 0)
    let w_f = ctx.fresh_tmp("qlc_wf");
    writeln!(
        ctx.mlir,
        "    %{w_f} = stablehlo.convert %{w_ssa} : ({w_ty}) -> {w_f_ty}"
    )?;
    let wzp_f = ctx.fresh_tmp("qlc_wzpf");
    let wzp_f_ty = TensorType::new(w_zp_ty.shape.clone(), f_dtype.clone());
    writeln!(
        ctx.mlir,
        "    %{wzp_f} = stablehlo.convert %{w_zp_ssa} : ({w_zp_ty}) -> {wzp_f_ty}"
    )?;
    let wzp_bc = emit_broadcast_quant_param(ctx, &wzp_f, &wzp_f_ty, &w_ty.shape, 0)?;
    let wsc_bc = emit_broadcast_quant_param(ctx, &w_sc_ssa, &w_sc_ty, &w_ty.shape, 0)?;
    let w_sub = ctx.fresh_tmp("qlc_wsub");
    let w_dq = ctx.fresh_tmp("qlc_wdq");
    writeln!(
        ctx.mlir,
        "    %{w_sub} = stablehlo.subtract %{w_f}, %{wzp_bc} : {w_f_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{w_dq} = stablehlo.multiply %{w_sub}, %{wsc_bc} : {w_f_ty}"
    )?;

    let hint = ctx.hint_types.get(out_orig).cloned();
    let (strides, hlo_pads, dilations, group, out_shape) =
        parse_conv_attrs_and_out_shape(node, &x_ty, &w_ty, hint.as_ref(), idx)?;
    let out_f_ty = TensorType::new(out_shape.clone(), f_dtype.clone());
    let conv_f = ctx.fresh_tmp("qlc_conv");
    emit_nchw_convolution(
        ctx,
        (&x_dq, &x_f_ty),
        (&w_dq, &w_f_ty),
        (&conv_f, &out_f_ty),
        &strides,
        &hlo_pads,
        &dilations,
        group,
    )?;

    // Optional int32 bias B scaled by x_scale * w_scale along channel axis 1
    let biased_f = if let Some(b_name) = bias_opt {
        let b_ssa = ctx.ssa_of(b_name)?;
        let b_ty = ctx.type_of(b_name)?;
        let b_f_ty = TensorType::new(b_ty.shape.clone(), f_dtype.clone());
        let b_f = ctx.fresh_tmp("qlc_bf");
        writeln!(
            ctx.mlir,
            "    %{b_f} = stablehlo.convert %{b_ssa} : ({b_ty}) -> {b_f_ty}"
        )?;
        let b_bc = ctx.emit_broadcast_channel(&b_f, &b_f_ty, &out_shape, 1)?;
        let xsc_out = ctx.emit_broadcast(&x_sc_ssa, &x_sc_ty, &out_shape)?;
        let wsc_out = emit_broadcast_quant_param(ctx, &w_sc_ssa, &w_sc_ty, &out_shape, 1)?;
        let xw_sc = ctx.fresh_tmp("qlc_xwsc");
        let b_scaled = ctx.fresh_tmp("qlc_bsc");
        let b_added = ctx.fresh_tmp("qlc_badd");
        writeln!(
            ctx.mlir,
            "    %{xw_sc} = stablehlo.multiply %{xsc_out}, %{wsc_out} : {out_f_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{b_scaled} = stablehlo.multiply %{b_bc}, %{xw_sc} : {out_f_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{b_added} = stablehlo.add %{conv_f}, %{b_scaled} : {out_f_ty}"
        )?;
        b_added
    } else {
        conv_f
    };

    // Requantize Y
    let y_dtype = y_zp_ty.dtype.clone();
    let (q_min, q_max) = quant_clamp_bounds(&y_dtype, idx)?;
    let out_ty = TensorType::new(out_shape.clone(), y_dtype);
    let ysc_bc = ctx.emit_broadcast(&y_sc_ssa, &y_sc_ty, &out_shape)?;
    let yzp_f = ctx.fresh_tmp("qlc_yzpf");
    let yzp_f_ty = TensorType::new(y_zp_ty.shape.clone(), f_dtype.clone());
    writeln!(
        ctx.mlir,
        "    %{yzp_f} = stablehlo.convert %{y_zp_ssa} : ({y_zp_ty}) -> {yzp_f_ty}"
    )?;
    let yzp_bc = ctx.emit_broadcast(&yzp_f, &yzp_f_ty, &out_shape)?;
    let div = ctx.fresh_tmp("qlc_div");
    let add = ctx.fresh_tmp("qlc_add");
    writeln!(
        ctx.mlir,
        "    %{div} = stablehlo.divide %{biased_f}, %{ysc_bc} : {out_f_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{add} = stablehlo.add %{div}, %{yzp_bc} : {out_f_ty}"
    )?;
    let rounded = ctx.fresh_tmp("qlc_round");
    writeln!(
        ctx.mlir,
        "    %{rounded} = stablehlo.round_nearest_even %{add} : {out_f_ty}"
    )?;
    let lo_c = ctx.emit_scalar_const(q_min, &f_dtype, &out_shape)?;
    let hi_c = ctx.emit_scalar_const(q_max, &f_dtype, &out_shape)?;
    let clamped = ctx.fresh_tmp("qlc_clamp");
    writeln!(
        ctx.mlir,
        "    %{clamped} = \"stablehlo.clamp\"(%{lo_c}, %{rounded}, %{hi_c}) \
         : ({out_f_ty}, {out_f_ty}, {out_f_ty}) -> {out_f_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.convert %{clamped} : ({out_f_ty}) -> {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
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
