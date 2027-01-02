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

    fn register_dense_resource(
        &mut self,
        orig_name: &str,
        entry: TensorEntry,
        budget_ctx: &'static str,
    ) -> Result<()> {
        let ssa = entry.name.clone();
        let ty = entry.ty.clone();
        self.store.try_insert(entry).context(budget_ctx)?;
        writeln!(
            self.mlir,
            "    %{ssa} = stablehlo.constant dense_resource<{ssa}> : {ty}"
        )?;
        self.types.insert(orig_name.to_string(), ty);
        Ok(())
    }

    fn register_tensor_proto(
        &mut self,
        orig_name: &str,
        ssa: String,
        tensor: &OnnxTensorProto<'_>,
        budget_ctx: &'static str,
    ) -> Result<()> {
        let (entry, ints) =
            decode_tensor_entry_with_base_dir(tensor, ssa, self.base_dir.as_deref())?;
        self.record_scalar_float(orig_name, &entry);
        if let Some(iv) = ints {
            self.const_ints.insert(orig_name.to_string(), iv);
        }
        self.register_dense_resource(orig_name, entry, budget_ctx)
    }

    fn register_initializers(
        &mut self,
        initializers: &[OnnxTensorProto<'_>],
        budget_ctx: &'static str,
    ) -> Result<()> {
        for init in initializers {
            let ssa = self.bind_ssa(&init.name);
            self.register_tensor_proto(&init.name, ssa, init, budget_ctx)?;
        }
        Ok(())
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

    fn emit_dtype_max_const(&mut self, dtype: &DType) -> Result<String> {
        let lit = if dtype.is_float() {
            "inf".to_string()
        } else {
            match dtype {
                DType::I8 => i8::MAX.to_string(),
                DType::I16 => i16::MAX.to_string(),
                DType::I32 => i32::MAX.to_string(),
                DType::I64 => i64::MAX.to_string(),
                DType::I4 => "7".to_string(),
                DType::U8 => u8::MAX.to_string(),
                DType::U16 => u16::MAX.to_string(),
                DType::U32 => u32::MAX.to_string(),
                DType::U64 => u64::MAX.to_string(),
                DType::U4 => "15".to_string(),
                DType::I1 => "true".to_string(),
                other => bail!("ArgMin/Max const does not support dtype {other}"),
            }
        };
        let name = self.fresh_tmp("cmax");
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
    ctx.register_initializers(
        &graph.initializer,
        "ONNX initializer exceeds TensorStore memory budget",
    )?;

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
        "GroupNormalization" => lower_group_norm(ctx, node, idx),
        "InstanceNormalization" => lower_instance_norm(ctx, node, idx),
        "RMSNormalization" => lower_rms_norm(ctx, node, idx),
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
        "LSTM" | "GRU" | "RNN" => lower_recurrent(ctx, node, idx),
        "Equal" | "Less" | "LessOrEqual" | "Greater" | "GreaterOrEqual" => {
            lower_compare(ctx, node, idx)
        }
        "Add" | "Sub" | "Mul" | "Div" | "Max" | "Min" | "Pow" | "And" | "Or" | "Xor" => {
            lower_binary(ctx, node, idx)
        }
        "Relu" => lower_relu(ctx, node, idx),
        "LeakyRelu" => lower_leaky_relu(ctx, node, idx),
        "Elu" => lower_elu(ctx, node, idx),
        "HardSigmoid" => lower_hard_sigmoid(ctx, node, idx),
        "HardSwish" => lower_hard_swish(ctx, node, idx),
        "Tanh" | "Exp" | "Log" | "Sqrt" | "Rsqrt" | "Sigmoid" | "Sin" | "Cos" | "Abs" | "Neg"
        | "Round" | "Floor" | "Ceil" | "Not" => lower_unary(ctx, node, idx),
        "Reciprocal" => lower_reciprocal(ctx, node, idx),
        "Clip" => lower_clip(ctx, node, idx),
        "Gather" => lower_gather(ctx, node, idx),
        "GatherElements" => lower_gather_elements(ctx, node, idx),
        "GatherND" => lower_gather_nd(ctx, node, idx),
        "Trilu" => lower_trilu(ctx, node, idx),
        "ArgMax" | "ArgMin" => lower_arg_extremum(ctx, node, idx),
        "OneHot" => lower_one_hot(ctx, node, idx),
        "CumSum" => lower_cumsum(ctx, node, idx),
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
        "LogSoftmax" => lower_log_softmax(ctx, node, idx),
        "Slice" | "slice" => lower_slice(ctx, node, idx),
        "Pad" | "pad" => lower_pad(ctx, node, idx),
        "Tile" => lower_tile(ctx, node, idx),
        "TopK" => lower_topk(ctx, node, idx),
        "Einsum" => lower_einsum(ctx, node, idx),
        "BroadcastInDim" | "broadcast_in_dim" => lower_broadcast_in_dim(ctx, node, idx),
        "ScatterElements" | "ScatterND" | "scatter" => lower_scatter(ctx, node, idx),
        "Identity" | "Dropout" => lower_identity(ctx, node, idx),
        "NonZero" => bail!(
            "ONNX NonZero node {idx} (`{}`) produces a data-dependent dynamic output shape that \
             cannot be represented statically in CastForge IR",
            node.name
        ),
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
    const BUDGET_CTX: &str = "ONNX Constant node exceeds TensorStore memory budget";
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    if let Some(tp) = attr_tensor(node, "value") {
        return ctx.register_tensor_proto(out_orig, out_ssa, tp, BUDGET_CTX);
    }
    if let Some(v) = attr_f32(node, "value_float") {
        let ty = TensorType::new(Vec::new(), DType::F32);
        let entry = TensorEntry::from_f32(out_ssa, ty, vec![v]);
        ctx.const_floats
            .insert(out_orig.to_string(), vec![f64::from(v)]);
        return ctx.register_dense_resource(out_orig, entry, BUDGET_CTX);
    }
    if let Some(v) = attr_i64(node, "value_int") {
        let ty = TensorType::new(Vec::new(), DType::I64);
        let entry = TensorEntry {
            name: out_ssa,
            ty,
            backing: TensorBacking::InMemory(v.to_le_bytes().to_vec()),
        };
        ctx.const_ints.insert(out_orig.to_string(), vec![v]);
        return ctx.register_dense_resource(out_orig, entry, BUDGET_CTX);
    }
    if let Some(ints) = attr_ints(node, "value_ints") {
        let ty = TensorType::static_shape(&[ints.len() as i64], DType::I64);
        let mut raw = Vec::with_capacity(ints.len() * 8);
        for &v in ints {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let entry = TensorEntry {
            name: out_ssa,
            ty,
            backing: TensorBacking::InMemory(raw),
        };
        ctx.const_ints.insert(out_orig.to_string(), ints.to_vec());
        return ctx.register_dense_resource(out_orig, entry, BUDGET_CTX);
    }
    if let Some(attr) = node.attribute.iter().find(|a| a.name == "value_floats") {
        let ty = TensorType::static_shape(&[attr.floats.len() as i64], DType::F32);
        let entry = TensorEntry::from_f32(out_ssa, ty, attr.floats.clone());
        return ctx.register_dense_resource(out_orig, entry, BUDGET_CTX);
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
    let axis = checked_axis(
        attr_i64(node, "axis").unwrap_or(-1),
        rank,
        "LayerNormalization",
        idx,
    )?;
    let eps = f64::from(attr_f32(node, "epsilon").unwrap_or(1e-5));

    let norm_axes: Vec<usize> = (axis..rank).collect();
    let mut norm_elems: i64 = 1;
    for &a in &norm_axes {
        match x_ty.shape.get(a) {
            Some(Dim::Static(d)) if *d > 0 => {
                norm_elems = norm_elems.checked_mul(*d).ok_or_else(|| {
                    anyhow!("ONNX LayerNormalization node {idx} axis size overflow")
                })?;
            }
            other => bail!(
                "ONNX LayerNormalization node {idx} requires static positive normalized axis {a}, \
                 got {other:?}"
            ),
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

fn lower_rms_norm(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "X")?;
    let scale_name = input_at(node, 1, "scale")?;
    let bias_opt = optional_input(node, 2);

    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let scale_ssa = ctx.ssa_of(scale_name)?;
    let scale_ty = ctx.type_of(scale_name)?;
    let dtype = x_ty.dtype.clone();
    let rank = x_ty.shape.len();
    if rank == 0 {
        bail!("ONNX RMSNormalization node {idx} requires rank >= 1");
    }
    let axis = checked_axis(
        attr_i64(node, "axis").unwrap_or(-1),
        rank,
        "RMSNormalization",
        idx,
    )?;
    let eps = f64::from(attr_f32(node, "epsilon").unwrap_or(1e-5));

    let norm_axes: Vec<usize> = (axis..rank).collect();
    let mut norm_elems: i64 = 1;
    for &a in &norm_axes {
        match x_ty.shape.get(a) {
            Some(Dim::Static(d)) if *d > 0 => {
                norm_elems = norm_elems.checked_mul(*d).ok_or_else(|| {
                    anyhow!("ONNX RMSNormalization node {idx} axis size overflow")
                })?;
            }
            other => bail!(
                "ONNX RMSNormalization node {idx} requires static positive normalized axis {a}, \
                 got {other:?}"
            ),
        }
    }
    let reduced_shape: Vec<Dim> = x_ty.shape[..axis].to_vec();
    let reduced_ty = TensorType::new(reduced_shape.clone(), dtype.clone());
    let scalar_ty = TensorType::new(Vec::new(), dtype.clone());
    let axes_str = norm_axes
        .iter()
        .map(|a| a.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let keep_dims: String = (0..axis)
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");

    let zero = ctx.emit_scalar_const(0.0, &dtype, &[])?;
    let inv_n = ctx.emit_scalar_const(1.0 / (norm_elems.max(1) as f64), &dtype, &reduced_shape)?;
    let eps_c = ctx.emit_scalar_const(eps, &dtype, &reduced_shape)?;

    let sq = ctx.fresh_tmp("rms_sq");
    writeln!(
        ctx.mlir,
        "    %{sq} = stablehlo.multiply %{x_ssa}, %{x_ssa} : {x_ty}"
    )?;
    let sum_sq = ctx.fresh_tmp("rms_sum");
    writeln!(
        ctx.mlir,
        "    %{sum_sq} = stablehlo.reduce %{sq}, %{zero} \
         {{dimensions = [{axes_str}], reducer = \"stablehlo.add\"}} \
         : ({x_ty}, {scalar_ty}) -> {reduced_ty}"
    )?;
    let mean_sq = ctx.fresh_tmp("rms_msq");
    writeln!(
        ctx.mlir,
        "    %{mean_sq} = stablehlo.multiply %{sum_sq}, %{inv_n} : {reduced_ty}"
    )?;
    let msq_eps = ctx.fresh_tmp("rms_eps");
    writeln!(
        ctx.mlir,
        "    %{msq_eps} = stablehlo.add %{mean_sq}, %{eps_c} : {reduced_ty}"
    )?;
    let rstd = ctx.fresh_tmp("rms_rstd");
    writeln!(
        ctx.mlir,
        "    %{rstd} = stablehlo.rsqrt %{msq_eps} : {reduced_ty}"
    )?;
    let rstd_bc = ctx.fresh_tmp("rms_rstd_bc");
    writeln!(
        ctx.mlir,
        "    %{rstd_bc} = stablehlo.broadcast_in_dim %{rstd}, dims = [{keep_dims}] \
         : ({reduced_ty}) -> {x_ty}"
    )?;
    let norm = ctx.fresh_tmp("rms_norm");
    writeln!(
        ctx.mlir,
        "    %{norm} = stablehlo.multiply %{x_ssa}, %{rstd_bc} : {x_ty}"
    )?;
    let scale_bc = ctx.emit_broadcast(&scale_ssa, &scale_ty, &x_ty.shape)?;
    if let Some(bias_name) = bias_opt {
        let bias_ssa = ctx.ssa_of(bias_name)?;
        let bias_ty = ctx.type_of(bias_name)?;
        let bias_bc = ctx.emit_broadcast(&bias_ssa, &bias_ty, &x_ty.shape)?;
        let scaled = ctx.fresh_tmp("rms_scaled");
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
    Ok(())
}

fn lower_instance_norm(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "input")?;
    let scale_name = input_at(node, 1, "scale")?;
    let bias_name = input_at(node, 2, "B")?;

    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let scale_ssa = ctx.ssa_of(scale_name)?;
    let scale_ty = ctx.type_of(scale_name)?;
    let bias_ssa = ctx.ssa_of(bias_name)?;
    let bias_ty = ctx.type_of(bias_name)?;
    let dtype = x_ty.dtype.clone();
    let rank = x_ty.shape.len();
    if rank < 2 {
        bail!("ONNX InstanceNormalization node {idx} requires rank >= 2, got {rank}");
    }
    let eps = f64::from(attr_f32(node, "epsilon").unwrap_or(1e-5));
    let scale_bc = ctx.emit_broadcast_channel(&scale_ssa, &scale_ty, &x_ty.shape, 1)?;
    let bias_bc = ctx.emit_broadcast_channel(&bias_ssa, &bias_ty, &x_ty.shape, 1)?;

    if rank == 2 {
        // No spatial dimensions: x - mean == 0, so output is bias broadcast to [N, C].
        let zero = ctx.emit_scalar_const(0.0, &dtype, &x_ty.shape)?;
        let scaled = ctx.fresh_tmp("in_scaled");
        writeln!(
            ctx.mlir,
            "    %{scaled} = stablehlo.multiply %{zero}, %{scale_bc} : {x_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.add %{scaled}, %{bias_bc} : {x_ty}"
        )?;
        ctx.types.insert(out_orig.to_string(), x_ty);
        return Ok(());
    }

    let norm_axes: Vec<usize> = (2..rank).collect();
    let mut norm_elems: i64 = 1;
    for &a in &norm_axes {
        match x_ty.shape.get(a) {
            Some(Dim::Static(d)) if *d > 0 => {
                norm_elems = norm_elems.checked_mul(*d).ok_or_else(|| {
                    anyhow!("ONNX InstanceNormalization node {idx} spatial size overflow")
                })?;
            }
            other => bail!(
                "ONNX InstanceNormalization node {idx} requires static positive spatial axis {a}, \
                 got {other:?}"
            ),
        }
    }
    let reduced_shape: Vec<Dim> = x_ty.shape[..2].to_vec();
    let reduced_ty = TensorType::new(reduced_shape.clone(), dtype.clone());
    let scalar_ty = TensorType::new(Vec::new(), dtype.clone());
    let axes_str = norm_axes
        .iter()
        .map(|a| a.to_string())
        .collect::<Vec<_>>()
        .join(", ");

    let zero = ctx.emit_scalar_const(0.0, &dtype, &[])?;
    let inv_n = ctx.emit_scalar_const(1.0 / (norm_elems.max(1) as f64), &dtype, &reduced_shape)?;
    let eps_c = ctx.emit_scalar_const(eps, &dtype, &reduced_shape)?;

    let sum_ssa = ctx.fresh_tmp("in_sum");
    writeln!(
        ctx.mlir,
        "    %{sum_ssa} = stablehlo.reduce %{x_ssa}, %{zero} \
         {{dimensions = [{axes_str}], reducer = \"stablehlo.add\"}} \
         : ({x_ty}, {scalar_ty}) -> {reduced_ty}"
    )?;
    let mean_ssa = ctx.fresh_tmp("in_mean");
    writeln!(
        ctx.mlir,
        "    %{mean_ssa} = stablehlo.multiply %{sum_ssa}, %{inv_n} : {reduced_ty}"
    )?;
    let mean_bc = ctx.fresh_tmp("in_mean_bc");
    writeln!(
        ctx.mlir,
        "    %{mean_bc} = stablehlo.broadcast_in_dim %{mean_ssa}, dims = [0, 1] \
         : ({reduced_ty}) -> {x_ty}"
    )?;
    let diff = ctx.fresh_tmp("in_diff");
    writeln!(
        ctx.mlir,
        "    %{diff} = stablehlo.subtract %{x_ssa}, %{mean_bc} : {x_ty}"
    )?;
    let sq = ctx.fresh_tmp("in_sq");
    writeln!(
        ctx.mlir,
        "    %{sq} = stablehlo.multiply %{diff}, %{diff} : {x_ty}"
    )?;
    let var_sum = ctx.fresh_tmp("in_vsum");
    writeln!(
        ctx.mlir,
        "    %{var_sum} = stablehlo.reduce %{sq}, %{zero} \
         {{dimensions = [{axes_str}], reducer = \"stablehlo.add\"}} \
         : ({x_ty}, {scalar_ty}) -> {reduced_ty}"
    )?;
    let var = ctx.fresh_tmp("in_var");
    writeln!(
        ctx.mlir,
        "    %{var} = stablehlo.multiply %{var_sum}, %{inv_n} : {reduced_ty}"
    )?;
    let var_eps = ctx.fresh_tmp("in_veps");
    writeln!(
        ctx.mlir,
        "    %{var_eps} = stablehlo.add %{var}, %{eps_c} : {reduced_ty}"
    )?;
    let rstd = ctx.fresh_tmp("in_rstd");
    writeln!(
        ctx.mlir,
        "    %{rstd} = stablehlo.rsqrt %{var_eps} : {reduced_ty}"
    )?;
    let rstd_bc = ctx.fresh_tmp("in_rstd_bc");
    writeln!(
        ctx.mlir,
        "    %{rstd_bc} = stablehlo.broadcast_in_dim %{rstd}, dims = [0, 1] \
         : ({reduced_ty}) -> {x_ty}"
    )?;
    let norm = ctx.fresh_tmp("in_norm");
    writeln!(
        ctx.mlir,
        "    %{norm} = stablehlo.multiply %{diff}, %{rstd_bc} : {x_ty}"
    )?;
    let scaled = ctx.fresh_tmp("in_scaled");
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

fn lower_group_norm(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "X")?;
    let scale_name = input_at(node, 1, "scale")?;
    let bias_name = input_at(node, 2, "bias")?;

    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let scale_ssa = ctx.ssa_of(scale_name)?;
    let scale_ty = ctx.type_of(scale_name)?;
    let bias_ssa = ctx.ssa_of(bias_name)?;
    let bias_ty = ctx.type_of(bias_name)?;
    let dtype = x_ty.dtype.clone();
    let rank = x_ty.shape.len();
    if rank < 2 {
        bail!("ONNX GroupNormalization node {idx} requires rank >= 2, got {rank}");
    }
    let num_groups = attr_i64(node, "num_groups")
        .ok_or_else(|| anyhow!("ONNX GroupNormalization node {idx} missing `num_groups` attr"))?;
    if num_groups <= 0 {
        bail!("ONNX GroupNormalization node {idx} requires num_groups > 0, got {num_groups}");
    }
    let Dim::Static(channels) = x_ty.shape[1] else {
        bail!("ONNX GroupNormalization node {idx} requires static channel dim");
    };
    if channels <= 0 || channels % num_groups != 0 {
        bail!(
            "ONNX GroupNormalization node {idx} channel dim {channels} not divisible by \
             num_groups {num_groups}"
        );
    }
    let c_per_group = channels / num_groups;
    let eps = f64::from(attr_f32(node, "epsilon").unwrap_or(1e-5));

    // Reshape [N, C, D1, ...] -> [N, G, C/G, D1, ...]
    let mut grouped_shape = Vec::with_capacity(rank + 1);
    grouped_shape.push(x_ty.shape[0].clone());
    grouped_shape.push(Dim::Static(num_groups));
    grouped_shape.push(Dim::Static(c_per_group));
    grouped_shape.extend_from_slice(&x_ty.shape[2..]);
    let grouped_ty = TensorType::new(grouped_shape.clone(), dtype.clone());
    let x_g = ctx.fresh_tmp("gn_x");
    writeln!(
        ctx.mlir,
        "    %{x_g} = stablehlo.reshape %{x_ssa} : ({x_ty}) -> {grouped_ty}"
    )?;

    let norm_axes: Vec<usize> = (2..grouped_shape.len()).collect();
    let mut norm_elems: i64 = 1;
    for &a in &norm_axes {
        match grouped_shape.get(a) {
            Some(Dim::Static(d)) if *d > 0 => {
                norm_elems = norm_elems.checked_mul(*d).ok_or_else(|| {
                    anyhow!("ONNX GroupNormalization node {idx} group size overflow")
                })?;
            }
            other => bail!(
                "ONNX GroupNormalization node {idx} requires static positive normalized axis {a}, \
                 got {other:?}"
            ),
        }
    }
    let reduced_shape = vec![x_ty.shape[0].clone(), Dim::Static(num_groups)];
    let reduced_ty = TensorType::new(reduced_shape.clone(), dtype.clone());
    let scalar_ty = TensorType::new(Vec::new(), dtype.clone());
    let axes_str = norm_axes
        .iter()
        .map(|a| a.to_string())
        .collect::<Vec<_>>()
        .join(", ");

    let zero = ctx.emit_scalar_const(0.0, &dtype, &[])?;
    let inv_n = ctx.emit_scalar_const(1.0 / (norm_elems.max(1) as f64), &dtype, &reduced_shape)?;
    let eps_c = ctx.emit_scalar_const(eps, &dtype, &reduced_shape)?;

    let sum_ssa = ctx.fresh_tmp("gn_sum");
    writeln!(
        ctx.mlir,
        "    %{sum_ssa} = stablehlo.reduce %{x_g}, %{zero} \
         {{dimensions = [{axes_str}], reducer = \"stablehlo.add\"}} \
         : ({grouped_ty}, {scalar_ty}) -> {reduced_ty}"
    )?;
    let mean_ssa = ctx.fresh_tmp("gn_mean");
    writeln!(
        ctx.mlir,
        "    %{mean_ssa} = stablehlo.multiply %{sum_ssa}, %{inv_n} : {reduced_ty}"
    )?;
    let mean_bc = ctx.fresh_tmp("gn_mean_bc");
    writeln!(
        ctx.mlir,
        "    %{mean_bc} = stablehlo.broadcast_in_dim %{mean_ssa}, dims = [0, 1] \
         : ({reduced_ty}) -> {grouped_ty}"
    )?;
    let diff = ctx.fresh_tmp("gn_diff");
    writeln!(
        ctx.mlir,
        "    %{diff} = stablehlo.subtract %{x_g}, %{mean_bc} : {grouped_ty}"
    )?;
    let sq = ctx.fresh_tmp("gn_sq");
    writeln!(
        ctx.mlir,
        "    %{sq} = stablehlo.multiply %{diff}, %{diff} : {grouped_ty}"
    )?;
    let var_sum = ctx.fresh_tmp("gn_vsum");
    writeln!(
        ctx.mlir,
        "    %{var_sum} = stablehlo.reduce %{sq}, %{zero} \
         {{dimensions = [{axes_str}], reducer = \"stablehlo.add\"}} \
         : ({grouped_ty}, {scalar_ty}) -> {reduced_ty}"
    )?;
    let var = ctx.fresh_tmp("gn_var");
    writeln!(
        ctx.mlir,
        "    %{var} = stablehlo.multiply %{var_sum}, %{inv_n} : {reduced_ty}"
    )?;
    let var_eps = ctx.fresh_tmp("gn_veps");
    writeln!(
        ctx.mlir,
        "    %{var_eps} = stablehlo.add %{var}, %{eps_c} : {reduced_ty}"
    )?;
    let rstd = ctx.fresh_tmp("gn_rstd");
    writeln!(
        ctx.mlir,
        "    %{rstd} = stablehlo.rsqrt %{var_eps} : {reduced_ty}"
    )?;
    let rstd_bc = ctx.fresh_tmp("gn_rstd_bc");
    writeln!(
        ctx.mlir,
        "    %{rstd_bc} = stablehlo.broadcast_in_dim %{rstd}, dims = [0, 1] \
         : ({reduced_ty}) -> {grouped_ty}"
    )?;
    let norm_g = ctx.fresh_tmp("gn_norm_g");
    writeln!(
        ctx.mlir,
        "    %{norm_g} = stablehlo.multiply %{diff}, %{rstd_bc} : {grouped_ty}"
    )?;

    // Opset 18 uses scale/bias of shape [num_groups]; opset 21 uses [C].
    let per_group_affine = scale_ty.shape.len() == 1
        && matches!(scale_ty.shape.first(), Some(Dim::Static(g)) if *g == num_groups)
        && num_groups != channels;
    if per_group_affine {
        let scale_bc = ctx.emit_broadcast_channel(&scale_ssa, &scale_ty, &grouped_shape, 1)?;
        let bias_bc = ctx.emit_broadcast_channel(&bias_ssa, &bias_ty, &grouped_shape, 1)?;
        let scaled = ctx.fresh_tmp("gn_scaled");
        let added = ctx.fresh_tmp("gn_added");
        writeln!(
            ctx.mlir,
            "    %{scaled} = stablehlo.multiply %{norm_g}, %{scale_bc} : {grouped_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{added} = stablehlo.add %{scaled}, %{bias_bc} : {grouped_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.reshape %{added} : ({grouped_ty}) -> {x_ty}"
        )?;
    } else {
        let norm = ctx.fresh_tmp("gn_norm");
        writeln!(
            ctx.mlir,
            "    %{norm} = stablehlo.reshape %{norm_g} : ({grouped_ty}) -> {x_ty}"
        )?;
        let scale_bc = ctx.emit_broadcast_channel(&scale_ssa, &scale_ty, &x_ty.shape, 1)?;
        let bias_bc = ctx.emit_broadcast_channel(&bias_ssa, &bias_ty, &x_ty.shape, 1)?;
        let scaled = ctx.fresh_tmp("gn_scaled");
        writeln!(
            ctx.mlir,
            "    %{scaled} = stablehlo.multiply %{norm}, %{scale_bc} : {x_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.add %{scaled}, %{bias_bc} : {x_ty}"
        )?;
    }
    ctx.types.insert(out_orig.to_string(), x_ty);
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
        "And" => "and",
        "Or" => "or",
        "Xor" => "xor",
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
        "Floor" => "floor",
        "Ceil" => "ceil",
        "Not" => "not",
        _ => "logistic",
    };
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.{hlo} %{in0_ssa} : {in0_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), in0_ty);
    Ok(())
}

fn lower_leaky_relu(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "X")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let alpha = f64::from(attr_f32(node, "alpha").unwrap_or(0.01));
    let zero = ctx.emit_scalar_const(0.0, &in0_ty.dtype, &in0_ty.shape)?;
    let alpha_c = ctx.emit_scalar_const(alpha, &in0_ty.dtype, &in0_ty.shape)?;
    let mask_ty = TensorType::new(in0_ty.shape.clone(), DType::I1);
    let scaled = ctx.fresh_tmp("lrelu_sc");
    let pred = ctx.fresh_tmp("lrelu_ge");
    writeln!(
        ctx.mlir,
        "    %{scaled} = stablehlo.multiply %{in0_ssa}, %{alpha_c} : {in0_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{pred} = stablehlo.compare %{in0_ssa}, %{zero}, GE \
         : ({in0_ty}, {in0_ty}) -> {mask_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.select %{pred}, %{in0_ssa}, %{scaled} \
         : ({mask_ty}, {in0_ty}, {in0_ty}) -> {in0_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), in0_ty);
    Ok(())
}

fn lower_elu(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "X")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let alpha = f64::from(attr_f32(node, "alpha").unwrap_or(1.0));
    let zero = ctx.emit_scalar_const(0.0, &in0_ty.dtype, &in0_ty.shape)?;
    let one = ctx.emit_scalar_const(1.0, &in0_ty.dtype, &in0_ty.shape)?;
    let alpha_c = ctx.emit_scalar_const(alpha, &in0_ty.dtype, &in0_ty.shape)?;
    let mask_ty = TensorType::new(in0_ty.shape.clone(), DType::I1);
    let ex = ctx.fresh_tmp("elu_exp");
    let exm1 = ctx.fresh_tmp("elu_exm1");
    let neg = ctx.fresh_tmp("elu_neg");
    let pred = ctx.fresh_tmp("elu_gt");
    writeln!(
        ctx.mlir,
        "    %{ex} = stablehlo.exponential %{in0_ssa} : {in0_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{exm1} = stablehlo.subtract %{ex}, %{one} : {in0_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{neg} = stablehlo.multiply %{alpha_c}, %{exm1} : {in0_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{pred} = stablehlo.compare %{in0_ssa}, %{zero}, GT \
         : ({in0_ty}, {in0_ty}) -> {mask_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.select %{pred}, %{in0_ssa}, %{neg} \
         : ({mask_ty}, {in0_ty}, {in0_ty}) -> {in0_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), in0_ty);
    Ok(())
}

fn lower_hard_sigmoid(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "X")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let alpha = f64::from(attr_f32(node, "alpha").unwrap_or(0.2));
    let beta = f64::from(attr_f32(node, "beta").unwrap_or(0.5));
    let zero = ctx.emit_scalar_const(0.0, &in0_ty.dtype, &in0_ty.shape)?;
    let one = ctx.emit_scalar_const(1.0, &in0_ty.dtype, &in0_ty.shape)?;
    let alpha_c = ctx.emit_scalar_const(alpha, &in0_ty.dtype, &in0_ty.shape)?;
    let beta_c = ctx.emit_scalar_const(beta, &in0_ty.dtype, &in0_ty.shape)?;
    let scaled = ctx.fresh_tmp("hsig_mul");
    let shifted = ctx.fresh_tmp("hsig_add");
    writeln!(
        ctx.mlir,
        "    %{scaled} = stablehlo.multiply %{in0_ssa}, %{alpha_c} : {in0_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{shifted} = stablehlo.add %{scaled}, %{beta_c} : {in0_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = \"stablehlo.clamp\"(%{zero}, %{shifted}, %{one}) \
         : ({in0_ty}, {in0_ty}, {in0_ty}) -> {in0_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), in0_ty);
    Ok(())
}

fn lower_hard_swish(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "X")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let zero = ctx.emit_scalar_const(0.0, &in0_ty.dtype, &in0_ty.shape)?;
    let one = ctx.emit_scalar_const(1.0, &in0_ty.dtype, &in0_ty.shape)?;
    let sixth = ctx.emit_scalar_const(1.0 / 6.0, &in0_ty.dtype, &in0_ty.shape)?;
    let half = ctx.emit_scalar_const(0.5, &in0_ty.dtype, &in0_ty.shape)?;
    let scaled = ctx.fresh_tmp("hsw_mul");
    let shifted = ctx.fresh_tmp("hsw_add");
    let gate = ctx.fresh_tmp("hsw_gate");
    writeln!(
        ctx.mlir,
        "    %{scaled} = stablehlo.multiply %{in0_ssa}, %{sixth} : {in0_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{shifted} = stablehlo.add %{scaled}, %{half} : {in0_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{gate} = \"stablehlo.clamp\"(%{zero}, %{shifted}, %{one}) \
         : ({in0_ty}, {in0_ty}, {in0_ty}) -> {in0_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.multiply %{in0_ssa}, %{gate} : {in0_ty}"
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

fn ensure_i64_tensor(
    ctx: &mut LowerCtx,
    ssa: &str,
    ty: &TensorType,
    prefix: &str,
) -> Result<(String, TensorType)> {
    if ty.dtype == DType::I64 {
        return Ok((ssa.to_string(), ty.clone()));
    }
    let dst_ty = TensorType::new(ty.shape.clone(), DType::I64);
    let tmp = ctx.fresh_tmp(prefix);
    writeln!(
        ctx.mlir,
        "    %{tmp} = stablehlo.convert %{ssa} : ({ty}) -> {dst_ty}"
    )?;
    Ok((tmp, dst_ty))
}

fn normalize_indices_along_axis(
    ctx: &mut LowerCtx,
    idx_ssa: &str,
    idx_ty: &TensorType,
    axis_dim: &Dim,
    prefix: &str,
) -> Result<(String, TensorType)> {
    let (idx_i64, i64_ty) = ensure_i64_tensor(ctx, idx_ssa, idx_ty, &format!("{prefix}_i64"))?;
    let Dim::Static(axis_len) = *axis_dim else {
        return Ok((idx_i64, i64_ty));
    };
    let zero = ctx.emit_scalar_const(0.0, &DType::I64, &i64_ty.shape)?;
    let len_c = ctx.emit_scalar_const(axis_len as f64, &DType::I64, &i64_ty.shape)?;
    let mask_ty = TensorType::new(i64_ty.shape.clone(), DType::I1);
    let is_neg = ctx.fresh_tmp(&format!("{prefix}_neg"));
    let shifted = ctx.fresh_tmp(&format!("{prefix}_add"));
    let norm = ctx.fresh_tmp(&format!("{prefix}_norm"));
    writeln!(
        ctx.mlir,
        "    %{is_neg} = stablehlo.compare %{idx_i64}, %{zero}, LT \
         : ({i64_ty}, {i64_ty}) -> {mask_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{shifted} = stablehlo.add %{idx_i64}, %{len_c} : {i64_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{norm} = stablehlo.select %{is_neg}, %{shifted}, %{idx_i64} \
         : ({mask_ty}, {i64_ty}, {i64_ty}) -> {i64_ty}"
    )?;
    Ok((norm, i64_ty))
}

fn build_element_coords(
    ctx: &mut LowerCtx,
    idx_norm_ssa: &str,
    idx_shape: &[Dim],
    axis: usize,
    prefix: &str,
) -> Result<(String, TensorType)> {
    let rank = idx_shape.len();
    let idx_i64_ty = TensorType::new(idx_shape.to_vec(), DType::I64);
    let mut part_shape = idx_shape.to_vec();
    part_shape.push(Dim::Static(1));
    let part_ty = TensorType::new(part_shape, DType::I64);
    let mut coords_shape = idx_shape.to_vec();
    coords_shape.push(Dim::Static(rank as i64));
    let coords_ty = TensorType::new(coords_shape, DType::I64);

    let mut parts = Vec::with_capacity(rank);
    let mut part_tys = Vec::with_capacity(rank);
    for d in 0..rank {
        let src = if d == axis {
            idx_norm_ssa.to_string()
        } else {
            let iota = ctx.fresh_tmp(&format!("{prefix}_iota_{d}"));
            writeln!(
                ctx.mlir,
                "    %{iota} = stablehlo.iota dim = {d} : {idx_i64_ty}"
            )?;
            iota
        };
        let reshaped = ctx.fresh_tmp(&format!("{prefix}_c_{d}"));
        writeln!(
            ctx.mlir,
            "    %{reshaped} = stablehlo.reshape %{src} : ({idx_i64_ty}) -> {part_ty}"
        )?;
        parts.push(format!("%{reshaped}"));
        part_tys.push(part_ty.to_string());
    }
    let coords = ctx.fresh_tmp(&format!("{prefix}_coords"));
    writeln!(
        ctx.mlir,
        "    %{coords} = stablehlo.concatenate {}, dim = {rank} : ({}) -> {coords_ty}",
        parts.join(", "),
        part_tys.join(", ")
    )?;
    Ok((coords, coords_ty))
}

fn normalize_nd_indices(
    ctx: &mut LowerCtx,
    idx_ssa: &str,
    idx_ty: &TensorType,
    indexed_dims: &[Dim],
    prefix: &str,
) -> Result<(String, TensorType)> {
    let (idx_i64, i64_ty) = ensure_i64_tensor(ctx, idx_ssa, idx_ty, &format!("{prefix}_i64"))?;
    let Some(static_dims) = static_dims_of(indexed_dims) else {
        return Ok((idx_i64, i64_ty));
    };
    let k = static_dims.len();
    let dims_1d_ssa = emit_1d_i64_resource(ctx, &format!("{prefix}_dims"), &static_dims)?;
    let dims_1d_ty = TensorType::new(vec![Dim::Static(k as i64)], DType::I64);
    let dims_bc = ctx.emit_broadcast(&dims_1d_ssa, &dims_1d_ty, &i64_ty.shape)?;
    let zero = ctx.emit_scalar_const(0.0, &DType::I64, &i64_ty.shape)?;
    let mask_ty = TensorType::new(i64_ty.shape.clone(), DType::I1);
    let is_neg = ctx.fresh_tmp(&format!("{prefix}_neg"));
    let shifted = ctx.fresh_tmp(&format!("{prefix}_add"));
    let norm = ctx.fresh_tmp(&format!("{prefix}_norm"));
    writeln!(
        ctx.mlir,
        "    %{is_neg} = stablehlo.compare %{idx_i64}, %{zero}, LT \
         : ({i64_ty}, {i64_ty}) -> {mask_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{shifted} = stablehlo.add %{idx_i64}, %{dims_bc} : {i64_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{norm} = stablehlo.select %{is_neg}, %{shifted}, %{idx_i64} \
         : ({mask_ty}, {i64_ty}, {i64_ty}) -> {i64_ty}"
    )?;
    Ok((norm, i64_ty))
}

fn lower_gather_elements(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let data = input_at(node, 0, "data")?;
    let indices = input_at(node, 1, "indices")?;
    let data_ssa = ctx.ssa_of(data)?;
    let idx_ssa = ctx.ssa_of(indices)?;
    let data_ty = ctx.type_of(data)?;
    let idx_ty = ctx.type_of(indices)?;
    let rank = data_ty.shape.len();
    if rank == 0 || idx_ty.shape.len() != rank {
        bail!(
            "ONNX GatherElements node {idx} requires matching non-zero ranks \
             (data rank {rank}, indices rank {})",
            idx_ty.shape.len()
        );
    }
    let axis = checked_axis(
        attr_i64(node, "axis").unwrap_or(0),
        rank,
        "GatherElements",
        idx,
    )?;
    let (idx_norm, _) =
        normalize_indices_along_axis(ctx, &idx_ssa, &idx_ty, &data_ty.shape[axis], "ge")?;
    let (coords_ssa, coords_ty) = build_element_coords(ctx, &idx_norm, &idx_ty.shape, axis, "ge")?;
    let out_ty = TensorType::new(idx_ty.shape.clone(), data_ty.dtype.clone());
    let slice_sizes = vec![1i64; rank];
    let all_dims: Vec<i64> = (0..rank as i64).collect();
    let dims_str = fmt_i64_list(&all_dims);
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.gather %{data_ssa}, %{coords_ssa}, \
         offset_dims = [], collapsed_slice_dims = [{dims_str}], \
         start_index_map = [{dims_str}], index_vector_dim = {rank}, \
         slice_sizes = [{}] : ({data_ty}, {coords_ty}) -> {out_ty}",
        fmt_i64_list(&slice_sizes)
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_gather_nd(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let data = input_at(node, 0, "data")?;
    let indices = input_at(node, 1, "indices")?;
    let data_ssa = ctx.ssa_of(data)?;
    let idx_ssa = ctx.ssa_of(indices)?;
    let data_ty = ctx.type_of(data)?;
    let idx_ty = ctx.type_of(indices)?;
    let r = data_ty.shape.len();
    let q = idx_ty.shape.len();
    if r == 0 || q == 0 {
        bail!("ONNX GatherND node {idx} requires rank >= 1 for data ({r}) and indices ({q})");
    }
    let batch_dims_raw = attr_i64(node, "batch_dims").unwrap_or(0);
    if batch_dims_raw < 0 {
        bail!("ONNX GatherND node {idx} requires batch_dims >= 0, got {batch_dims_raw}");
    }
    let b = batch_dims_raw as usize;
    if b >= q || b >= r {
        bail!("ONNX GatherND node {idx} batch_dims={b} exceeds data ({r}) or indices ({q}) rank");
    }
    if data_ty.shape[..b] != idx_ty.shape[..b] {
        bail!(
            "ONNX GatherND node {idx} batch dims mismatch: data {:?} vs indices {:?}",
            &data_ty.shape[..b],
            &idx_ty.shape[..b]
        );
    }
    let Some(Dim::Static(k_i64)) = idx_ty.shape.last() else {
        bail!("ONNX GatherND node {idx} requires static last dimension on indices");
    };
    if *k_i64 <= 0 {
        bail!("ONNX GatherND node {idx} requires indices last dim > 0, got {k_i64}");
    }
    let k = *k_i64 as usize;
    if b + k > r {
        bail!(
            "ONNX GatherND node {idx} batch_dims ({b}) + indices[-1] ({k}) exceeds data rank ({r})"
        );
    }

    let (idx_norm, idx_norm_ty) =
        normalize_nd_indices(ctx, &idx_ssa, &idx_ty, &data_ty.shape[b..b + k], "gnd")?;

    let mut out_shape = idx_ty.shape[..q - 1].to_vec();
    out_shape.extend_from_slice(&data_ty.shape[b + k..]);
    let out_ty = TensorType::new(out_shape, data_ty.dtype.clone());

    let mut slice_sizes = vec![1i64; b + k];
    for d in &data_ty.shape[b + k..] {
        let Dim::Static(sz) = *d else {
            bail!("ONNX GatherND node {idx} requires static trailing slice dimensions");
        };
        slice_sizes.push(sz);
    }
    let batch_list: Vec<i64> = (0..b as i64).collect();
    let collapsed: Vec<i64> = (b as i64..(b + k) as i64).collect();
    let offset_dims: Vec<i64> = ((q - 1) as i64..(q - 1 + r - b - k) as i64).collect();
    let batch_clause = if b > 0 {
        let bs = fmt_i64_list(&batch_list);
        format!("operand_batching_dims = [{bs}], start_indices_batching_dims = [{bs}], ")
    } else {
        String::new()
    };
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.gather %{data_ssa}, %{idx_norm}, \
         offset_dims = [{}], collapsed_slice_dims = [{}], {batch_clause}\
         start_index_map = [{}], index_vector_dim = {}, slice_sizes = [{}] \
         : ({data_ty}, {idx_norm_ty}) -> {out_ty}",
        fmt_i64_list(&offset_dims),
        fmt_i64_list(&collapsed),
        fmt_i64_list(&collapsed),
        q - 1,
        fmt_i64_list(&slice_sizes)
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_trilu(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "input")?;
    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let rank = x_ty.shape.len();
    if rank < 2 {
        bail!("ONNX Trilu node {idx} requires rank >= 2, got {rank}");
    }
    let upper = attr_i64(node, "upper").unwrap_or(1) != 0;
    let i64_ty = TensorType::new(x_ty.shape.clone(), DType::I64);
    let mask_ty = TensorType::new(x_ty.shape.clone(), DType::I1);

    let row_ssa = ctx.fresh_tmp("trilu_row");
    let col_ssa = ctx.fresh_tmp("trilu_col");
    writeln!(
        ctx.mlir,
        "    %{row_ssa} = stablehlo.iota dim = {} : {i64_ty}",
        rank - 2
    )?;
    writeln!(
        ctx.mlir,
        "    %{col_ssa} = stablehlo.iota dim = {} : {i64_ty}",
        rank - 1
    )?;

    let rhs_ssa = if let Some(k_name) = optional_input(node, 1) {
        let k_ssa = ctx.ssa_of(k_name)?;
        let k_ty = ctx.type_of(k_name)?;
        let (k_i64, k_i64_ty) = ensure_i64_tensor(ctx, &k_ssa, &k_ty, "trilu_k")?;
        let k_bc = ctx.emit_broadcast(&k_i64, &k_i64_ty, &x_ty.shape)?;
        let sum = ctx.fresh_tmp("trilu_rk");
        writeln!(
            ctx.mlir,
            "    %{sum} = stablehlo.add %{row_ssa}, %{k_bc} : {i64_ty}"
        )?;
        sum
    } else {
        row_ssa
    };

    let dir = if upper { "GE" } else { "LE" };
    let mask = ctx.fresh_tmp("trilu_mask");
    writeln!(
        ctx.mlir,
        "    %{mask} = stablehlo.compare %{col_ssa}, %{rhs_ssa}, {dir} \
         : ({i64_ty}, {i64_ty}) -> {mask_ty}"
    )?;
    let zero = ctx.emit_scalar_const(0.0, &x_ty.dtype, &x_ty.shape)?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.select %{mask}, %{x_ssa}, %{zero} \
         : ({mask_ty}, {x_ty}, {x_ty}) -> {x_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), x_ty);
    Ok(())
}

fn lower_arg_extremum(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "data")?;
    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let rank = x_ty.shape.len();
    if rank == 0 {
        bail!("ONNX {} node {idx} requires rank >= 1", node.op_type);
    }
    let axis = checked_axis(
        attr_i64(node, "axis").unwrap_or(0),
        rank,
        &node.op_type,
        idx,
    )?;
    let keepdims = attr_i64(node, "keepdims").unwrap_or(1) != 0;
    let select_last = attr_i64(node, "select_last_index").unwrap_or(0) != 0;
    let is_max = node.op_type == "ArgMax";

    let reduced_shape: Vec<Dim> = x_ty
        .shape
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != axis)
        .map(|(_, d)| d.clone())
        .collect();
    let keep_shape: Vec<Dim> = x_ty
        .shape
        .iter()
        .enumerate()
        .map(|(i, d)| if i == axis { Dim::Static(1) } else { d.clone() })
        .collect();
    let reduced_val_ty = TensorType::new(reduced_shape.clone(), x_ty.dtype.clone());
    let reduced_idx_ty = TensorType::new(reduced_shape, DType::I64);
    let keep_idx_ty = TensorType::new(keep_shape, DType::I64);
    let scalar_val_ty = TensorType::new(Vec::new(), x_ty.dtype.clone());
    let scalar_i64_ty = TensorType::new(Vec::new(), DType::I64);
    let full_i64_ty = TensorType::new(x_ty.shape.clone(), DType::I64);
    let full_i1_ty = TensorType::new(x_ty.shape.clone(), DType::I1);
    let bc_dims: String = (0..rank)
        .filter(|&i| i != axis)
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(", ");

    let (init_val, val_reducer) = if is_max {
        (ctx.emit_dtype_min_const(&x_ty.dtype)?, "stablehlo.maximum")
    } else {
        (ctx.emit_dtype_max_const(&x_ty.dtype)?, "stablehlo.minimum")
    };
    let ext_v = ctx.fresh_tmp("arg_ext");
    writeln!(
        ctx.mlir,
        "    %{ext_v} = stablehlo.reduce %{x_ssa}, %{init_val} \
         {{dimensions = [{axis}], reducer = \"{val_reducer}\"}} \
         : ({x_ty}, {scalar_val_ty}) -> {reduced_val_ty}"
    )?;
    let ext_bc = ctx.fresh_tmp("arg_ext_bc");
    writeln!(
        ctx.mlir,
        "    %{ext_bc} = stablehlo.broadcast_in_dim %{ext_v}, dims = [{bc_dims}] \
         : ({reduced_val_ty}) -> {x_ty}"
    )?;
    let is_ext = ctx.fresh_tmp("arg_eq");
    writeln!(
        ctx.mlir,
        "    %{is_ext} = stablehlo.compare %{x_ssa}, %{ext_bc}, EQ \
         : ({x_ty}, {x_ty}) -> {full_i1_ty}"
    )?;
    let iota = ctx.fresh_tmp("arg_iota");
    writeln!(
        ctx.mlir,
        "    %{iota} = stablehlo.iota dim = {axis} : {full_i64_ty}"
    )?;

    let (sentinel_lit, idx_reducer) = if select_last {
        ("-1", "stablehlo.maximum")
    } else {
        ("9223372036854775807", "stablehlo.minimum")
    };
    let sentinel_full = ctx.fresh_tmp("arg_sfull");
    let sentinel_sc = ctx.fresh_tmp("arg_ssc");
    writeln!(
        ctx.mlir,
        "    %{sentinel_full} = stablehlo.constant dense<{sentinel_lit}> : {full_i64_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{sentinel_sc} = stablehlo.constant dense<{sentinel_lit}> : {scalar_i64_ty}"
    )?;
    let cand = ctx.fresh_tmp("arg_cand");
    writeln!(
        ctx.mlir,
        "    %{cand} = stablehlo.select %{is_ext}, %{iota}, %{sentinel_full} \
         : ({full_i1_ty}, {full_i64_ty}, {full_i64_ty}) -> {full_i64_ty}"
    )?;

    if keepdims {
        let red = ctx.fresh_tmp("arg_red");
        writeln!(
            ctx.mlir,
            "    %{red} = stablehlo.reduce %{cand}, %{sentinel_sc} \
             {{dimensions = [{axis}], reducer = \"{idx_reducer}\"}} \
             : ({full_i64_ty}, {scalar_i64_ty}) -> {reduced_idx_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.reshape %{red} : ({reduced_idx_ty}) -> {keep_idx_ty}"
        )?;
        ctx.types.insert(out_orig.to_string(), keep_idx_ty);
    } else {
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.reduce %{cand}, %{sentinel_sc} \
             {{dimensions = [{axis}], reducer = \"{idx_reducer}\"}} \
             : ({full_i64_ty}, {scalar_i64_ty}) -> {reduced_idx_ty}"
        )?;
        ctx.types.insert(out_orig.to_string(), reduced_idx_ty);
    }
    Ok(())
}

fn lower_one_hot(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let idx_name = input_at(node, 0, "indices")?;
    let depth_name = input_at(node, 1, "depth")?;
    let values_name = input_at(node, 2, "values")?;

    let idx_ssa = ctx.ssa_of(idx_name)?;
    let idx_ty = ctx.type_of(idx_name)?;
    let values_ssa = ctx.ssa_of(values_name)?;
    let values_ty = ctx.type_of(values_name)?;

    let depth = ctx
        .const_ints
        .get(depth_name)
        .and_then(|v| v.first().copied())
        .or_else(|| {
            ctx.const_floats
                .get(depth_name)
                .and_then(|v| v.first().copied())
                .map(|f| f as i64)
        })
        .ok_or_else(|| anyhow!("ONNX OneHot node {idx} requires constant static `depth` input"))?;
    if depth <= 0 {
        bail!("ONNX OneHot node {idx} requires depth > 0, got {depth}");
    }
    if values_ty.shape != [Dim::Static(2)] {
        bail!("ONNX OneHot node {idx} requires `values` shape [2], got {values_ty}");
    }

    let out_rank = idx_ty.shape.len() + 1;
    let axis = checked_axis(
        attr_i64(node, "axis").unwrap_or(-1),
        out_rank,
        "OneHot",
        idx,
    )?;
    let mut out_shape = idx_ty.shape.clone();
    out_shape.insert(axis, Dim::Static(depth));
    validate_ir_shape(&out_shape, &format!("OneHot node {idx}"))?;
    let out_ty = TensorType::new(out_shape.clone(), values_ty.dtype.clone());
    let i64_out_ty = TensorType::new(out_shape.clone(), DType::I64);
    let mask_ty = TensorType::new(out_shape.clone(), DType::I1);

    let (idx_norm, idx_i64_ty) =
        normalize_indices_along_axis(ctx, &idx_ssa, &idx_ty, &Dim::Static(depth), "oh")?;
    let idx_bc_dims: String = (0..out_rank)
        .filter(|&d| d != axis)
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let idx_bc = ctx.fresh_tmp("oh_idx_bc");
    writeln!(
        ctx.mlir,
        "    %{idx_bc} = stablehlo.broadcast_in_dim %{idx_norm}, dims = [{idx_bc_dims}] \
         : ({idx_i64_ty}) -> {i64_out_ty}"
    )?;
    let iota = ctx.fresh_tmp("oh_iota");
    writeln!(
        ctx.mlir,
        "    %{iota} = stablehlo.iota dim = {axis} : {i64_out_ty}"
    )?;
    let eq = ctx.fresh_tmp("oh_eq");
    writeln!(
        ctx.mlir,
        "    %{eq} = stablehlo.compare %{idx_bc}, %{iota}, EQ \
         : ({i64_out_ty}, {i64_out_ty}) -> {mask_ty}"
    )?;

    let one_ty = TensorType::new(vec![Dim::Static(1)], values_ty.dtype.clone());
    let scalar_ty = TensorType::new(Vec::new(), values_ty.dtype.clone());
    let off_s = ctx.fresh_tmp("oh_off_s");
    let on_s = ctx.fresh_tmp("oh_on_s");
    let off_sc = ctx.fresh_tmp("oh_off_sc");
    let on_sc = ctx.fresh_tmp("oh_on_sc");
    writeln!(
        ctx.mlir,
        "    %{off_s} = stablehlo.slice %{values_ssa} [0:1] : ({values_ty}) -> {one_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{on_s} = stablehlo.slice %{values_ssa} [1:2] : ({values_ty}) -> {one_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{off_sc} = stablehlo.reshape %{off_s} : ({one_ty}) -> {scalar_ty}"
    )?;
    writeln!(
        ctx.mlir,
        "    %{on_sc} = stablehlo.reshape %{on_s} : ({one_ty}) -> {scalar_ty}"
    )?;
    let off_bc = ctx.emit_broadcast(&off_sc, &scalar_ty, &out_shape)?;
    let on_bc = ctx.emit_broadcast(&on_sc, &scalar_ty, &out_shape)?;
    writeln!(
        ctx.mlir,
        "    %{out_ssa} = stablehlo.select %{eq}, %{on_bc}, %{off_bc} \
         : ({mask_ty}, {out_ty}, {out_ty}) -> {out_ty}"
    )?;
    ctx.types.insert(out_orig.to_string(), out_ty);
    Ok(())
}

fn lower_cumsum(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let x_name = input_at(node, 0, "x")?;
    let axis_name = input_at(node, 1, "axis")?;
    let x_ssa = ctx.ssa_of(x_name)?;
    let x_ty = ctx.type_of(x_name)?;
    let rank = x_ty.shape.len();
    if rank == 0 {
        bail!("ONNX CumSum node {idx} requires rank >= 1");
    }
    let raw_axis = ctx
        .const_ints
        .get(axis_name)
        .and_then(|v| v.first().copied())
        .ok_or_else(|| anyhow!("ONNX CumSum node {idx} requires constant static `axis` input"))?;
    let axis = checked_axis(raw_axis, rank, "CumSum", idx)?;
    let exclusive = attr_i64(node, "exclusive").unwrap_or(0) != 0;
    let reverse = attr_i64(node, "reverse").unwrap_or(0) != 0;

    let in_dims = static_dims_of(&x_ty.shape)
        .ok_or_else(|| anyhow!("ONNX CumSum node {idx} requires static input shape, got {x_ty}"))?;
    let axis_len = in_dims[axis];
    if axis_len <= 0 {
        let out_ty = x_ty.clone();
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.reshape %{x_ssa} : ({x_ty}) -> {out_ty}"
        )?;
        ctx.types.insert(out_orig.to_string(), out_ty);
        return Ok(());
    }

    // Move `axis` to dim 0 so slice/update always index along leading dim 0.
    let mut perm: Vec<i64> = Vec::with_capacity(rank);
    perm.push(axis as i64);
    for d in 0..rank {
        if d != axis {
            perm.push(d as i64);
        }
    }
    let mut inv_perm = vec![0i64; rank];
    for (new_pos, &old_pos) in perm.iter().enumerate() {
        inv_perm[old_pos as usize] = new_pos as i64;
    }
    let t_dims: Vec<i64> = perm.iter().map(|&p| in_dims[p as usize]).collect();
    let t_shape: Vec<Dim> = t_dims.iter().map(|&d| Dim::Static(d)).collect();
    let t_ty = TensorType::new(t_shape.clone(), x_ty.dtype.clone());
    let t_in_ssa = if axis == 0 {
        x_ssa
    } else {
        let tmp = ctx.fresh_tmp("cs_tin");
        writeln!(
            ctx.mlir,
            "    %{tmp} = stablehlo.transpose %{x_ssa}, dims = [{}] : ({x_ty}) -> {t_ty}",
            fmt_i64_list(&perm)
        )?;
        tmp
    };

    let mut slice_dims = t_dims;
    slice_dims[0] = 1;
    let slice_shape: Vec<Dim> = slice_dims.iter().map(|&d| Dim::Static(d)).collect();
    let slice_ty = TensorType::new(slice_shape.clone(), x_ty.dtype.clone());
    let i64_ty = TensorType::new(Vec::new(), DType::I64);
    let i32_ty = TensorType::new(Vec::new(), DType::I32);
    let i1_ty = TensorType::new(Vec::new(), DType::I1);

    let iter_init = ctx.emit_scalar_const(0.0, &DType::I64, &[])?;
    let acc_init = ctx.emit_scalar_const(0.0, &x_ty.dtype, &slice_shape)?;
    let out_init = ctx.emit_scalar_const(0.0, &x_ty.dtype, &t_shape)?;
    let limit_c = ctx.emit_scalar_const(axis_len as f64, &DType::I64, &[])?;
    let last_c = ctx.emit_scalar_const((axis_len - 1) as f64, &DType::I64, &[])?;
    let one_i64 = ctx.emit_scalar_const(1.0, &DType::I64, &[])?;
    let zero_i32 = ctx.emit_scalar_const(0.0, &DType::I32, &[])?;

    let c_iter = ctx.fresh_tmp("cs_c_iter");
    let c_acc = ctx.fresh_tmp("cs_c_acc");
    let c_out = ctx.fresh_tmp("cs_c_out");
    let b_iter = ctx.fresh_tmp("cs_b_iter");
    let b_acc = ctx.fresh_tmp("cs_b_acc");
    let b_out = ctx.fresh_tmp("cs_b_out");
    let w_iter = ctx.fresh_tmp("cs_w_iter");
    let w_acc = ctx.fresh_tmp("cs_w_acc");
    let w_out = if axis == 0 {
        out_ssa.clone()
    } else {
        ctx.fresh_tmp("cs_w_out")
    };

    let cond_lt = ctx.fresh_tmp("cs_lt");
    let pos_i64 = if reverse {
        ctx.fresh_tmp("cs_rpos")
    } else {
        b_iter.clone()
    };
    let pos_i32 = ctx.fresh_tmp("cs_pos32");
    let cur_sl = ctx.fresh_tmp("cs_cur");
    let next_acc = ctx.fresh_tmp("cs_nacc");
    let next_out = ctx.fresh_tmp("cs_nout");
    let next_iter = ctx.fresh_tmp("cs_niter");

    let mut idx_args = vec![format!("%{pos_i32}")];
    let mut idx_tys = vec![i32_ty.to_string()];
    for _ in 1..rank {
        idx_args.push(format!("%{zero_i32}"));
        idx_tys.push(i32_ty.to_string());
    }
    let idx_args_csv = idx_args.join(", ");
    let idx_tys_csv = idx_tys.join(", ");
    let write_val = if exclusive { &b_acc } else { &next_acc };

    writeln!(
        ctx.mlir,
        "    %{w_iter}, %{w_acc}, %{w_out} = \"stablehlo.while\"(\
         %{iter_init}, %{acc_init}, %{out_init}) ({{\n\
         ^bb0(%{c_iter}: {i64_ty}, %{c_acc}: {slice_ty}, %{c_out}: {t_ty}):\n\
             %{cond_lt} = stablehlo.compare %{c_iter}, %{limit_c}, LT \
         : ({i64_ty}, {i64_ty}) -> {i1_ty}\n\
             stablehlo.return %{cond_lt} : {i1_ty}\n\
         }}, {{\n\
         ^bb0(%{b_iter}: {i64_ty}, %{b_acc}: {slice_ty}, %{b_out}: {t_ty}):"
    )?;
    if reverse {
        writeln!(
            ctx.mlir,
            "      %{pos_i64} = stablehlo.subtract %{last_c}, %{b_iter} : {i64_ty}"
        )?;
    }
    writeln!(
        ctx.mlir,
        "      %{pos_i32} = stablehlo.convert %{pos_i64} : ({i64_ty}) -> {i32_ty}\n\
         %{cur_sl} = \"stablehlo.dynamic_slice\"(%{t_in_ssa}, {idx_args_csv}) \
         {{slice_sizes = [{}]}} : ({t_ty}, {idx_tys_csv}) -> {slice_ty}\n\
         %{next_acc} = stablehlo.add %{b_acc}, %{cur_sl} : {slice_ty}\n\
         %{next_out} = \"stablehlo.dynamic_update_slice\"(%{b_out}, %{write_val}, {idx_args_csv}) \
         : ({t_ty}, {slice_ty}, {idx_tys_csv}) -> {t_ty}\n\
         %{next_iter} = stablehlo.add %{b_iter}, %{one_i64} : {i64_ty}\n\
         stablehlo.return %{next_iter}, %{next_acc}, %{next_out} : {i64_ty}, {slice_ty}, {t_ty}\n\
         }}) : ({i64_ty}, {slice_ty}, {t_ty}) -> ({i64_ty}, {slice_ty}, {t_ty})",
        fmt_i64_list(&slice_dims)
    )?;

    if axis != 0 {
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.transpose %{w_out}, dims = [{}] : ({t_ty}) -> {x_ty}",
            fmt_i64_list(&inv_perm)
        )?;
    }
    ctx.types.insert(out_orig.to_string(), x_ty);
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

fn resize_cubic_weight(dist: f64, a: f64) -> f64 {
    let t = dist.abs();
    if t <= 1.0 {
        ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0
    } else if t < 2.0 {
        (((a * t - 5.0 * a) * t) + 8.0 * a) * t - 4.0 * a
    } else {
        0.0
    }
}

fn resize_linear_weight(dist: f64) -> f64 {
    (1.0 - dist.abs()).max(0.0)
}

type ResizeFilterTaps = (Vec<Vec<i64>>, Vec<Vec<f32>>);

#[allow(clippy::too_many_arguments)]
fn build_resize_filter_taps(
    in_len: i64,
    out_len: i64,
    scale: f64,
    coord_mode: &str,
    is_cubic: bool,
    cubic_a: f64,
    antialias: bool,
) -> Result<ResizeFilterTaps> {
    let out_usize = out_len as usize;
    if antialias && scale < 1.0 {
        const MAX_RESIZE_ANTIALIAS_TAPS: usize = 64;
        let support = if is_cubic { 2.0 } else { 1.0 };
        let scaled_support = support / scale;
        let estimated_taps = (2.0 * scaled_support).ceil() as usize + 2;
        if estimated_taps > MAX_RESIZE_ANTIALIAS_TAPS {
            bail!(
                "ONNX Resize antialias kernel support ({estimated_taps} taps) exceeds \
                 MAX_RESIZE_ANTIALIAS_TAPS ({MAX_RESIZE_ANTIALIAS_TAPS}) for scale={scale}"
            );
        }
        let mut per_out: Vec<Vec<(i64, f64)>> = Vec::with_capacity(out_usize);
        let mut max_taps = 1usize;
        for o in 0..out_len {
            let x_orig = resize_transform_coord(o as f64, in_len, out_len, scale, coord_mode)?;
            let lo = ((x_orig - scaled_support).floor() as i64).max(0);
            let hi = ((x_orig + scaled_support).ceil() as i64).min(in_len - 1);
            let mut taps = Vec::new();
            let mut w_sum = 0.0f64;
            for p in lo..=hi {
                let d = (x_orig - p as f64) * scale;
                let w = if is_cubic {
                    resize_cubic_weight(d, cubic_a)
                } else {
                    resize_linear_weight(d)
                };
                if w.abs() > 1e-12 {
                    taps.push((p, w));
                    w_sum += w;
                }
            }
            if taps.is_empty() || w_sum.abs() <= 1e-12 {
                let clamped = (x_orig.round() as i64).clamp(0, in_len - 1);
                taps.clear();
                taps.push((clamped, 1.0));
            } else {
                for (_, w) in &mut taps {
                    *w /= w_sum;
                }
            }
            if taps.len() > MAX_RESIZE_ANTIALIAS_TAPS {
                bail!(
                    "ONNX Resize antialias tap count {} exceeds MAX_RESIZE_ANTIALIAS_TAPS \
                     ({MAX_RESIZE_ANTIALIAS_TAPS})",
                    taps.len()
                );
            }
            max_taps = max_taps.max(taps.len());
            per_out.push(taps);
        }
        let mut tap_indices = vec![vec![0i64; out_usize]; max_taps];
        let mut tap_weights = vec![vec![0.0f32; out_usize]; max_taps];
        for (o, taps) in per_out.into_iter().enumerate() {
            for (t, (idx_v, w)) in taps.into_iter().enumerate() {
                tap_indices[t][o] = idx_v;
                tap_weights[t][o] = w as f32;
            }
        }
        return Ok((tap_indices, tap_weights));
    }

    if is_cubic {
        let mut tap_indices: Vec<Vec<i64>> =
            (0..4).map(|_| Vec::with_capacity(out_usize)).collect();
        let mut tap_weights: Vec<Vec<f32>> =
            (0..4).map(|_| Vec::with_capacity(out_usize)).collect();
        for o in 0..out_len {
            let x_orig = resize_transform_coord(o as f64, in_len, out_len, scale, coord_mode)?;
            let base = x_orig.floor() as i64;
            for (t, offset) in [-1i64, 0, 1, 2].into_iter().enumerate() {
                let raw = base + offset;
                let idx_v = raw.clamp(0, in_len - 1);
                let w = resize_cubic_weight(x_orig - raw as f64, cubic_a);
                tap_indices[t].push(idx_v);
                tap_weights[t].push(w as f32);
            }
        }
        return Ok((tap_indices, tap_weights));
    }

    let mut idx_lo = Vec::with_capacity(out_usize);
    let mut idx_hi = Vec::with_capacity(out_usize);
    let mut w_lo = Vec::with_capacity(out_usize);
    let mut w_hi = Vec::with_capacity(out_usize);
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
    Ok((vec![idx_lo, idx_hi], vec![w_lo, w_hi]))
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
    let (is_linear, is_cubic) = match mode {
        "nearest" => (false, false),
        "linear" => (true, false),
        "cubic" => (false, true),
        other => bail!("ONNX Resize node {idx} does not support mode=`{other}`"),
    };
    if (is_linear || is_cubic) && !x_ty.dtype.is_float() {
        bail!(
            "ONNX Resize node {idx} {mode} mode requires floating-point dtype, got {}",
            x_ty.dtype
        );
    }
    let cubic_a = f64::from(attr_f32(node, "cubic_coeff_a").unwrap_or(-0.75));
    let antialias = attr_i64(node, "antialias").unwrap_or(0) != 0;
    if attr_i64(node, "exclude_outside").unwrap_or(0) != 0 {
        bail!("ONNX Resize node {idx} does not support exclude_outside != 0");
    }
    if attr_f32(node, "extrapolation_value").is_some_and(|v| !v.is_finite() || v != 0.0) {
        bail!("ONNX Resize node {idx} does not support non-zero extrapolation_value");
    }
    let policy_raw = attr_str(node, "keep_aspect_ratio_policy");
    let policy = policy_raw.as_deref().unwrap_or("stretch");
    if !matches!(policy, "stretch" | "not_larger" | "not_smaller") {
        bail!("ONNX Resize node {idx} does not support keep_aspect_ratio_policy=`{policy}`");
    }

    let active_axes: Vec<usize> = if let Some(raw_axes) = attr_ints(node, "axes")
        && !raw_axes.is_empty()
    {
        let mut seen = HashSet::new();
        let mut out = Vec::with_capacity(raw_axes.len());
        for &a in raw_axes {
            let ax = checked_axis(a, rank, "Resize", idx)?;
            if !seen.insert(ax) {
                bail!("ONNX Resize node {idx} has invalid or duplicate `axes` {raw_axes:?}");
            }
            out.push(ax);
        }
        out
    } else {
        (0..rank).collect()
    };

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
        && !is_cubic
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

    let mut out_dims = in_dims.clone();
    let mut scales = vec![1.0f64; rank];
    if let Some(sz_name) = sizes_opt {
        let sz = ctx.const_ints.get(sz_name).cloned().ok_or_else(|| {
            anyhow!("ONNX Resize node {idx} requires constant static `sizes` input")
        })?;
        if sz.len() != active_axes.len() || sz.iter().any(|&d| d <= 0 || d > MAX_RESIZE_AXIS_LEN) {
            bail!(
                "ONNX Resize node {idx} has invalid or oversized sizes {sz:?} for axes \
                 {active_axes:?}"
            );
        }
        match policy {
            "stretch" => {
                for (k, &ax) in active_axes.iter().enumerate() {
                    out_dims[ax] = sz[k];
                    scales[ax] = (sz[k] as f64) / (in_dims[ax] as f64);
                }
            }
            "not_larger" | "not_smaller" => {
                let mut chosen = if policy == "not_larger" {
                    f64::INFINITY
                } else {
                    0.0
                };
                for (k, &ax) in active_axes.iter().enumerate() {
                    let s = (sz[k] as f64) / (in_dims[ax] as f64);
                    chosen = if policy == "not_larger" {
                        chosen.min(s)
                    } else {
                        chosen.max(s)
                    };
                }
                for &ax in &active_axes {
                    let dim = ((in_dims[ax] as f64) * chosen).round();
                    if !dim.is_finite() || dim < 1.0 || dim > (MAX_RESIZE_AXIS_LEN as f64) {
                        bail!(
                            "ONNX Resize node {idx} aspect-preserved dim {dim} on axis {ax} out \
                             of supported range [1, {MAX_RESIZE_AXIS_LEN}]"
                        );
                    }
                    out_dims[ax] = dim as i64;
                    scales[ax] = chosen;
                }
            }
            _ => unreachable!(),
        }
    } else if let Some(sc_name) = scales_opt {
        let sc = ctx.const_floats.get(sc_name).cloned().ok_or_else(|| {
            anyhow!("ONNX Resize node {idx} requires constant static `scales` input")
        })?;
        if sc.len() != active_axes.len() || sc.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            bail!("ONNX Resize node {idx} has invalid scales {sc:?} for axes {active_axes:?}");
        }
        for (k, &ax) in active_axes.iter().enumerate() {
            let scaled = ((in_dims[ax] as f64) * sc[k]).floor();
            if !scaled.is_finite() || scaled < 1.0 || scaled > (MAX_RESIZE_AXIS_LEN as f64) {
                bail!(
                    "ONNX Resize node {idx} scaled dim {scaled} on axis {ax} out of supported \
                     range [1, {MAX_RESIZE_AXIS_LEN}]"
                );
            }
            out_dims[ax] = scaled as i64;
            scales[ax] = sc[k];
        }
    } else {
        bail!("ONNX Resize node {idx} requires either `scales` or `sizes` input");
    }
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

        let t_out_ssa = if !is_linear && !is_cubic {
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
            let (tap_indices, tap_weights) = build_resize_filter_taps(
                in_len, out_len, scale, coord_mode, is_cubic, cubic_a, antialias,
            )?;
            let n_taps = tap_indices.len();
            let mut acc_ssa: Option<String> = None;
            for (t, (idxs, ws)) in tap_indices.into_iter().zip(tap_weights).enumerate() {
                let idx_ssa = emit_1d_i64_resource(ctx, &format!("rsz_t{t}_idx"), &idxs)?;
                let w_ssa = emit_1d_f32_resource(ctx, &format!("rsz_t{t}_w"), ws, &dtype)?;
                let g_ssa = ctx.fresh_tmp(&format!("rsz_t{t}_v"));
                writeln!(
                    ctx.mlir,
                    "    %{g_ssa} = \"stablehlo.gather\"(%{t_in_ssa}, %{idx_ssa}) \
                     {{slice_sizes = [{}]}} : ({t_in_ty}, {idx_ty}) -> {t_out_ty}",
                    fmt_i64_list(&slice_sizes),
                )?;
                let w_bc = ctx.emit_broadcast_channel(&w_ssa, &w1d_ty, &t_out_shape, 0)?;
                let is_final_op = t + 1 == n_taps && is_last && ax == 0;
                let prod_ssa = if acc_ssa.is_none() && is_final_op {
                    out_ssa.clone()
                } else {
                    ctx.fresh_tmp(&format!("rsz_t{t}_m"))
                };
                writeln!(
                    ctx.mlir,
                    "    %{prod_ssa} = stablehlo.multiply %{g_ssa}, %{w_bc} : {t_out_ty}"
                )?;
                acc_ssa = Some(if let Some(prev) = acc_ssa {
                    let sum_ssa = if is_final_op {
                        out_ssa.clone()
                    } else {
                        ctx.fresh_tmp(&format!("rsz_t{t}_s"))
                    };
                    writeln!(
                        ctx.mlir,
                        "    %{sum_ssa} = stablehlo.add %{prev}, %{prod_ssa} : {t_out_ty}"
                    )?;
                    sum_ssa
                } else {
                    prod_ssa
                });
            }
            acc_ssa.ok_or_else(|| anyhow!("ONNX Resize node {idx} produced zero filter taps"))?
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
    lower_softmax_impl(ctx, node, idx, "Softmax", "sm", false)
}

fn lower_log_softmax(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    lower_softmax_impl(ctx, node, idx, "LogSoftmax", "lsm", true)
}

fn lower_softmax_impl(
    ctx: &mut LowerCtx,
    node: &OnnxNodeProto,
    idx: usize,
    op_name: &str,
    prefix: &str,
    log_space: bool,
) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    let in0 = input_at(node, 0, "input")?;
    let in0_ssa = ctx.ssa_of(in0)?;
    let in0_ty = ctx.type_of(in0)?;
    let rank = in0_ty.shape.len();
    if rank == 0 {
        bail!("ONNX {op_name} node {idx} requires rank >= 1");
    }
    let axis = checked_axis(attr_i64(node, "axis").unwrap_or(-1), rank, op_name, idx)?;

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
    let max_v = ctx.fresh_tmp(&format!("{prefix}_max"));
    let max_bc = ctx.fresh_tmp(&format!("{prefix}_max_bc"));
    let shifted = ctx.fresh_tmp(&format!("{prefix}_shifted"));
    let ex = ctx.fresh_tmp(&format!("{prefix}_ex"));
    let sum = ctx.fresh_tmp(&format!("{prefix}_sum"));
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
    if log_space {
        let log_sum = ctx.fresh_tmp(&format!("{prefix}_log"));
        let bc = ctx.fresh_tmp(&format!("{prefix}_bc"));
        writeln!(
            ctx.mlir,
            "    %{log_sum} = stablehlo.log %{sum} : {reduced_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{bc} = stablehlo.broadcast_in_dim %{log_sum}, dims = [{bc_dims}] \
             : ({reduced_ty}) -> {in0_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.subtract %{shifted}, %{bc} : {in0_ty}"
        )?;
    } else {
        let bc = ctx.fresh_tmp(&format!("{prefix}_bc"));
        writeln!(
            ctx.mlir,
            "    %{bc} = stablehlo.broadcast_in_dim %{sum}, dims = [{bc_dims}] \
             : ({reduced_ty}) -> {in0_ty}"
        )?;
        writeln!(
            ctx.mlir,
            "    %{out_ssa} = stablehlo.divide %{ex}, %{bc} : {in0_ty}"
        )?;
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum EinsumLabel {
    Ellipsis(usize),
    Named(u8),
}

impl std::fmt::Display for EinsumLabel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ellipsis(k) => write!(f, "...[{k}]"),
            Self::Named(b) => write!(f, "{}", *b as char),
        }
    }
}

impl EinsumLabel {
    fn is_ellipsis(self) -> bool {
        matches!(self, Self::Ellipsis(_))
    }
}

fn expand_einsum_subscript(
    sub: &str,
    rank: Option<usize>,
    ellipsis_len: usize,
    idx: usize,
) -> Result<(Vec<EinsumLabel>, usize)> {
    if let Some(pos) = sub.find("...") {
        let before = &sub[..pos];
        let after = &sub[pos + 3..];
        if after.contains("...") {
            bail!("ONNX Einsum node {idx} subscript `{sub}` contains multiple ellipses");
        }
        let explicit = before.len() + after.len();
        let e_len = if let Some(r) = rank {
            if r < explicit {
                bail!("ONNX Einsum node {idx} subscript `{sub}` exceeds input rank {r}");
            }
            r - explicit
        } else {
            ellipsis_len
        };
        let mut out = Vec::with_capacity(explicit + e_len);
        for b in before.bytes() {
            if !b.is_ascii_alphabetic() {
                bail!(
                    "ONNX Einsum node {idx} invalid subscript character `{}`",
                    b as char
                );
            }
            out.push(EinsumLabel::Named(b));
        }
        for k in 0..e_len {
            out.push(EinsumLabel::Ellipsis(k));
        }
        for b in after.bytes() {
            if !b.is_ascii_alphabetic() {
                bail!(
                    "ONNX Einsum node {idx} invalid subscript character `{}`",
                    b as char
                );
            }
            out.push(EinsumLabel::Named(b));
        }
        Ok((out, e_len))
    } else {
        if let Some(r) = rank
            && sub.len() != r
        {
            bail!(
                "ONNX Einsum node {idx} subscript `{sub}` length {} does not match rank {r}",
                sub.len()
            );
        }
        let mut out = Vec::with_capacity(sub.len());
        for b in sub.bytes() {
            if !b.is_ascii_alphabetic() {
                bail!(
                    "ONNX Einsum node {idx} invalid subscript character `{}`",
                    b as char
                );
            }
            out.push(EinsumLabel::Named(b));
        }
        Ok((out, 0))
    }
}

fn einsum_reduce_unused(
    ctx: &mut LowerCtx,
    ssa: String,
    ty: TensorType,
    labels: Vec<EinsumLabel>,
    keep: &HashSet<EinsumLabel>,
) -> Result<(String, TensorType, Vec<EinsumLabel>)> {
    let mut reduce_axes = Vec::new();
    let mut new_shape = Vec::new();
    let mut new_labels = Vec::new();
    for (i, &lbl) in labels.iter().enumerate() {
        if keep.contains(&lbl) {
            new_shape.push(ty.shape[i].clone());
            new_labels.push(lbl);
        } else {
            reduce_axes.push(i as i64);
        }
    }
    if reduce_axes.is_empty() {
        return Ok((ssa, ty, labels));
    }
    let out_ty = TensorType::new(new_shape, ty.dtype.clone());
    let scalar_ty = TensorType::new(Vec::new(), ty.dtype.clone());
    let zero = ctx.emit_scalar_const(0.0, &ty.dtype, &[])?;
    let red = ctx.fresh_tmp("ein_red");
    writeln!(
        ctx.mlir,
        "    %{red} = stablehlo.reduce %{ssa}, %{zero} \
         {{dimensions = [{}], reducer = \"stablehlo.add\"}} : ({ty}, {scalar_ty}) -> {out_ty}",
        fmt_i64_list(&reduce_axes)
    )?;
    Ok((red, out_ty, new_labels))
}

#[expect(clippy::too_many_arguments)]
fn einsum_contract_pair(
    ctx: &mut LowerCtx,
    lhs_ssa: String,
    lhs_ty: TensorType,
    lhs_labels: Vec<EinsumLabel>,
    rhs_ssa: String,
    rhs_ty: TensorType,
    rhs_labels: Vec<EinsumLabel>,
    out_labels: &[EinsumLabel],
    final_ssa: Option<&str>,
    idx: usize,
) -> Result<(String, TensorType)> {
    if lhs_ty.dtype != rhs_ty.dtype {
        bail!(
            "ONNX Einsum node {idx} operand dtype mismatch: {} vs {}",
            lhs_ty.dtype,
            rhs_ty.dtype
        );
    }
    let out_set: HashSet<EinsumLabel> = out_labels.iter().copied().collect();
    let rhs_set: HashSet<EinsumLabel> = rhs_labels.iter().copied().collect();
    let lhs_set: HashSet<EinsumLabel> = lhs_labels.iter().copied().collect();

    let lhs_keep: HashSet<EinsumLabel> = out_set.union(&rhs_set).copied().collect();
    let rhs_keep: HashSet<EinsumLabel> = out_set.union(&lhs_set).copied().collect();
    let (lhs_ssa, lhs_ty, lhs_labels) =
        einsum_reduce_unused(ctx, lhs_ssa, lhs_ty, lhs_labels, &lhs_keep)?;
    let (rhs_ssa, rhs_ty, rhs_labels) =
        einsum_reduce_unused(ctx, rhs_ssa, rhs_ty, rhs_labels, &rhs_keep)?;

    let lhs_pos: HashMap<EinsumLabel, usize> = lhs_labels
        .iter()
        .enumerate()
        .map(|(i, &l)| (l, i))
        .collect();
    let rhs_pos: HashMap<EinsumLabel, usize> = rhs_labels
        .iter()
        .enumerate()
        .map(|(i, &l)| (l, i))
        .collect();

    let mut lhs_batch = Vec::new();
    let mut rhs_batch = Vec::new();
    let mut lhs_contract = Vec::new();
    let mut rhs_contract = Vec::new();
    let mut dot_labels = Vec::new();
    let mut dot_shape = Vec::new();

    for &l in &lhs_labels {
        if let Some(&rp) = rhs_pos.get(&l) {
            let lp = lhs_pos[&l];
            if let (Dim::Static(a), Dim::Static(b)) = (&lhs_ty.shape[lp], &rhs_ty.shape[rp])
                && a != b
            {
                bail!("ONNX Einsum node {idx} mismatched dim for label `{l}`: {a} vs {b}");
            }
            if out_set.contains(&l) {
                lhs_batch.push(lp as i64);
                rhs_batch.push(rp as i64);
                dot_labels.push(l);
                dot_shape.push(lhs_ty.shape[lp].clone());
            } else {
                lhs_contract.push(lp as i64);
                rhs_contract.push(rp as i64);
            }
        }
    }
    for (i, &l) in lhs_labels.iter().enumerate() {
        if !rhs_pos.contains_key(&l) {
            dot_labels.push(l);
            dot_shape.push(lhs_ty.shape[i].clone());
        }
    }
    for (i, &l) in rhs_labels.iter().enumerate() {
        if !lhs_pos.contains_key(&l) {
            dot_labels.push(l);
            dot_shape.push(rhs_ty.shape[i].clone());
        }
    }

    let dot_ty = TensorType::new(dot_shape, lhs_ty.dtype.clone());
    let needs_transpose = dot_labels.as_slice() != out_labels;
    let dot_ssa = if !needs_transpose && let Some(target) = final_ssa {
        target.to_string()
    } else {
        ctx.fresh_tmp("ein_dot")
    };
    let batch_clause = if lhs_batch.is_empty() {
        String::new()
    } else {
        format!(
            "batching_dims = [{}] x [{}], ",
            fmt_i64_list(&lhs_batch),
            fmt_i64_list(&rhs_batch)
        )
    };
    writeln!(
        ctx.mlir,
        "    %{dot_ssa} = stablehlo.dot_general %{lhs_ssa}, %{rhs_ssa}, \
         {batch_clause}contracting_dims = [{}] x [{}] : ({lhs_ty}, {rhs_ty}) -> {dot_ty}",
        fmt_i64_list(&lhs_contract),
        fmt_i64_list(&rhs_contract)
    )?;

    if !needs_transpose {
        return Ok((dot_ssa, dot_ty));
    }
    let dot_pos: HashMap<EinsumLabel, usize> = dot_labels
        .iter()
        .enumerate()
        .map(|(i, &l)| (l, i))
        .collect();
    let mut perm = Vec::with_capacity(out_labels.len());
    let mut out_shape = Vec::with_capacity(out_labels.len());
    for &l in out_labels {
        let p = *dot_pos
            .get(&l)
            .ok_or_else(|| anyhow!("ONNX Einsum node {idx} output label missing"))?;
        perm.push(p as i64);
        out_shape.push(dot_ty.shape[p].clone());
    }
    let out_ty = TensorType::new(out_shape, dot_ty.dtype.clone());
    let tr_ssa = match final_ssa {
        Some(target) => target.to_string(),
        None => ctx.fresh_tmp("ein_tr"),
    };
    writeln!(
        ctx.mlir,
        "    %{tr_ssa} = stablehlo.transpose %{dot_ssa}, dims = [{}] : ({dot_ty}) -> {out_ty}",
        fmt_i64_list(&perm)
    )?;
    Ok((tr_ssa, out_ty))
}

fn lower_einsum(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let out_orig = first_output(node, idx)?;
    let out_ssa = ctx.bind_ssa(out_orig);
    if node.input.is_empty() {
        bail!("ONNX Einsum node {idx} requires at least one input");
    }
    let eq = attr_str(node, "equation")
        .unwrap_or_else(|| "ij,jk->ik".to_string())
        .replace(' ', "");
    let (lhs_str, rhs_opt) = match eq.split_once("->") {
        Some((l, r)) => (l, Some(r)),
        None => (eq.as_str(), None),
    };
    let raw_in_subs: Vec<&str> = lhs_str.split(',').collect();
    if raw_in_subs.len() != node.input.len() {
        bail!(
            "ONNX Einsum node {idx} equation `{eq}` expects {} inputs, got {}",
            raw_in_subs.len(),
            node.input.len()
        );
    }

    let mut inputs: Vec<(String, TensorType, Vec<EinsumLabel>, usize)> =
        Vec::with_capacity(node.input.len());
    let mut ellipsis_len = 0usize;
    for (i, inp_name) in node.input.iter().enumerate() {
        let ssa = ctx.ssa_of(inp_name)?;
        let ty = ctx.type_of(inp_name)?;
        let (labels, e_len) =
            expand_einsum_subscript(raw_in_subs[i], Some(ty.shape.len()), 0, idx)?;
        let mut uniq = HashSet::new();
        for &l in &labels {
            if !uniq.insert(l) {
                bail!(
                    "ONNX Einsum node {idx} repeated label `{l}` within input {i} is not supported"
                );
            }
        }
        ellipsis_len = ellipsis_len.max(e_len);
        inputs.push((ssa, ty, labels, e_len));
    }

    // Right-align mismatched ellipsis ranks per ONNX/NumPy broadcasting semantics.
    for (_, _, labels, e_len) in &mut inputs {
        if *e_len > 0 && *e_len < ellipsis_len {
            let offset = ellipsis_len - *e_len;
            for l in labels.iter_mut() {
                if let EinsumLabel::Ellipsis(k) = l {
                    *l = EinsumLabel::Ellipsis(*k + offset);
                }
            }
        }
    }

    let out_labels: Vec<EinsumLabel> = if let Some(rhs_str) = rhs_opt {
        let (out_l, _) = expand_einsum_subscript(rhs_str, None, ellipsis_len, idx)?;
        let mut seen = HashSet::new();
        for &l in &out_l {
            if !seen.insert(l) {
                bail!("ONNX Einsum node {idx} equation `{eq}` repeats output label `{l}`");
            }
        }
        out_l
    } else {
        let mut counts: HashMap<EinsumLabel, usize> = HashMap::new();
        for (_, _, lbls, _) in &inputs {
            for &l in lbls {
                *counts.entry(l).or_insert(0) += 1;
            }
        }
        let mut implicit: Vec<EinsumLabel> = counts
            .into_iter()
            .filter_map(|(l, c)| (c == 1 || l.is_ellipsis()).then_some(l))
            .collect();
        implicit.sort_unstable();
        implicit
    };

    let all_in_labels: HashSet<EinsumLabel> = inputs
        .iter()
        .flat_map(|(_, _, l, _)| l.iter().copied())
        .collect();
    for &l in &out_labels {
        if !all_in_labels.contains(&l) {
            bail!("ONNX Einsum node {idx} equation `{eq}` output label `{l}` not in inputs");
        }
    }

    if inputs.len() == 1 {
        let (in_ssa, in_ty, in_labels, _) = inputs.remove(0);
        let out_set: HashSet<EinsumLabel> = out_labels.iter().copied().collect();
        let (cur_ssa, cur_ty, cur_labels) =
            einsum_reduce_unused(ctx, in_ssa, in_ty, in_labels, &out_set)?;
        if cur_labels == out_labels {
            writeln!(
                ctx.mlir,
                "    %{out_ssa} = stablehlo.reshape %{cur_ssa} : ({cur_ty}) -> {cur_ty}"
            )?;
            ctx.types.insert(out_orig.to_string(), cur_ty);
        } else {
            let pos: HashMap<EinsumLabel, usize> = cur_labels
                .iter()
                .enumerate()
                .map(|(i, &l)| (l, i))
                .collect();
            let mut perm = Vec::with_capacity(out_labels.len());
            let mut out_shape = Vec::with_capacity(out_labels.len());
            for &l in &out_labels {
                let p = pos[&l];
                perm.push(p as i64);
                out_shape.push(cur_ty.shape[p].clone());
            }
            let out_ty = TensorType::new(out_shape, cur_ty.dtype.clone());
            writeln!(
                ctx.mlir,
                "    %{out_ssa} = stablehlo.transpose %{cur_ssa}, dims = [{}] \
                 : ({cur_ty}) -> {out_ty}",
                fmt_i64_list(&perm)
            )?;
            ctx.types.insert(out_orig.to_string(), out_ty);
        }
        return Ok(());
    }

    let mut iter = inputs.into_iter();
    let (mut acc_ssa, mut acc_ty, mut acc_labels, _) = iter
        .next()
        .ok_or_else(|| anyhow!("ONNX Einsum node {idx} missing first operand"))?;
    let rest: Vec<_> = iter.collect();
    for (step, (rhs_ssa, rhs_ty, rhs_labels, _)) in rest.iter().enumerate() {
        let is_last = step + 1 == rest.len();
        let step_out_labels: Vec<EinsumLabel> = if is_last {
            out_labels.clone()
        } else {
            let mut needed: HashSet<EinsumLabel> = out_labels.iter().copied().collect();
            for (_, _, rem_l, _) in &rest[step + 1..] {
                needed.extend(rem_l.iter().copied());
            }
            let mut next_l = Vec::new();
            for &l in acc_labels.iter().chain(rhs_labels.iter()) {
                if needed.contains(&l) && !next_l.contains(&l) {
                    next_l.push(l);
                }
            }
            next_l
        };
        let (next_ssa, next_ty) = einsum_contract_pair(
            ctx,
            acc_ssa,
            acc_ty,
            acc_labels,
            rhs_ssa.clone(),
            rhs_ty.clone(),
            rhs_labels.clone(),
            &step_out_labels,
            is_last.then_some(out_ssa.as_str()),
            idx,
        )?;
        acc_ssa = next_ssa;
        acc_ty = next_ty;
        acc_labels = step_out_labels;
    }
    ctx.types.insert(out_orig.to_string(), acc_ty);
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RecurrentKind {
    Rnn,
    Gru,
    Lstm,
}

impl RecurrentKind {
    fn gates(self) -> i64 {
        match self {
            Self::Rnn => 1,
            Self::Gru => 3,
            Self::Lstm => 4,
        }
    }
}

fn slice_leading_dir(
    ctx: &mut LowerCtx,
    src_ssa: &str,
    src_ty: &TensorType,
    dir: i64,
    prefix: &str,
) -> Result<(String, TensorType)> {
    let mut slice_ranges = vec![format!("{dir}:{}", dir + 1)];
    let mut sliced_shape = vec![Dim::Static(1)];
    let mut out_shape = Vec::with_capacity(src_ty.shape.len().saturating_sub(1));
    for d in &src_ty.shape[1..] {
        let Dim::Static(sz) = *d else {
            bail!("ONNX recurrent weight/state tensor requires static shape, got {src_ty}");
        };
        slice_ranges.push(format!("0:{sz}"));
        sliced_shape.push(Dim::Static(sz));
        out_shape.push(Dim::Static(sz));
    }
    let sliced_ty = TensorType::new(sliced_shape, src_ty.dtype.clone());
    let out_ty = TensorType::new(out_shape, src_ty.dtype.clone());
    let sl = ctx.fresh_tmp(&format!("{prefix}_sl"));
    let rs = ctx.fresh_tmp(prefix);
    writeln!(
        ctx.mlir,
        "    %{sl} = stablehlo.slice %{src_ssa} [{}] : ({src_ty}) -> {sliced_ty}",
        slice_ranges.join(", ")
    )?;
    writeln!(
        ctx.mlir,
        "    %{rs} = stablehlo.reshape %{sl} : ({sliced_ty}) -> {out_ty}"
    )?;
    Ok((rs, out_ty))
}

#[expect(clippy::too_many_arguments)]
fn slice_2d_cols(
    ctx: &mut LowerCtx,
    src_ssa: &str,
    rows: i64,
    total_cols: i64,
    start: i64,
    end: i64,
    dtype: &DType,
    prefix: &str,
) -> Result<String> {
    let src_ty = TensorType::new(
        vec![Dim::Static(rows), Dim::Static(total_cols)],
        dtype.clone(),
    );
    let dst_ty = TensorType::new(
        vec![Dim::Static(rows), Dim::Static(end - start)],
        dtype.clone(),
    );
    let tmp = ctx.fresh_tmp(prefix);
    writeln!(
        ctx.mlir,
        "    %{tmp} = stablehlo.slice %{src_ssa} [0:{rows}, {start}:{end}] \
         : ({src_ty}) -> {dst_ty}"
    )?;
    Ok(tmp)
}

fn lower_recurrent(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
    let kind = match node.op_type.as_str() {
        "RNN" => RecurrentKind::Rnn,
        "GRU" => RecurrentKind::Gru,
        "LSTM" => RecurrentKind::Lstm,
        other => bail!("Unsupported recurrent op `{other}` at node {idx}"),
    };
    let gates = kind.gates();

    let x_name = input_at(node, 0, "X")?;
    let w_name = input_at(node, 1, "W")?;
    let r_name = input_at(node, 2, "R")?;
    let b_opt = optional_input(node, 3);
    let seq_lens_opt = optional_input(node, 4);
    let init_h_opt = optional_input(node, 5);
    let init_c_opt = if kind == RecurrentKind::Lstm {
        optional_input(node, 6)
    } else {
        None
    };
    let peephole_opt = if kind == RecurrentKind::Lstm {
        optional_input(node, 7)
    } else {
        None
    };

    let x_ssa_raw = ctx.ssa_of(x_name)?;
    let x_ty_raw = ctx.type_of(x_name)?;
    let w_ssa = ctx.ssa_of(w_name)?;
    let w_ty = ctx.type_of(w_name)?;
    let r_ssa = ctx.ssa_of(r_name)?;
    let r_ty = ctx.type_of(r_name)?;
    let dtype = x_ty_raw.dtype.clone();

    let layout = attr_i64(node, "layout").unwrap_or(0);
    if layout != 0 && layout != 1 {
        bail!(
            "ONNX {} node {idx} unsupported layout={layout}",
            node.op_type
        );
    }
    let dir_raw = attr_str(node, "direction");
    let direction = dir_raw.as_deref().unwrap_or("forward");
    let num_dirs: i64 = match direction {
        "forward" | "reverse" => 1,
        "bidirectional" => 2,
        other => bail!(
            "ONNX {} node {idx} unsupported direction=`{other}`",
            node.op_type
        ),
    };
    let linear_before_reset = attr_i64(node, "linear_before_reset").unwrap_or(0) != 0;
    for unsupported in [
        "activations",
        "activation_alpha",
        "activation_beta",
        "clip",
        "input_forget",
    ] {
        if let Some(attr) = node.attribute.iter().find(|a| a.name == unsupported) {
            let is_noop_input_forget = unsupported == "input_forget" && attr.i.unwrap_or(0) == 0;
            if !is_noop_input_forget {
                bail!(
                    "ONNX {} node {idx} does not support attribute `{unsupported}`",
                    node.op_type
                );
            }
        }
    }

    let x_dims_raw = static_dims_of(&x_ty_raw.shape).ok_or_else(|| {
        anyhow!(
            "ONNX {} node {idx} requires static 3D X shape, got {x_ty_raw}",
            node.op_type
        )
    })?;
    if x_dims_raw.len() != 3 || x_dims_raw.iter().any(|&d| d <= 0) {
        bail!(
            "ONNX {} node {idx} requires positive 3D X shape, got {x_dims_raw:?}",
            node.op_type
        );
    }
    let (seq_len, batch_size, input_size) = if layout == 0 {
        (x_dims_raw[0], x_dims_raw[1], x_dims_raw[2])
    } else {
        (x_dims_raw[1], x_dims_raw[0], x_dims_raw[2])
    };

    let r_dims = static_dims_of(&r_ty.shape).ok_or_else(|| {
        anyhow!(
            "ONNX {} node {idx} requires static 3D R shape, got {r_ty}",
            node.op_type
        )
    })?;
    if r_dims.len() != 3 {
        bail!(
            "ONNX {} node {idx} requires 3D R tensor, got {r_ty}",
            node.op_type
        );
    }
    let hidden_size = attr_i64(node, "hidden_size").unwrap_or(r_dims[2]);
    let gate_dim = gates.checked_mul(hidden_size).ok_or_else(|| {
        anyhow!(
            "ONNX {} node {idx} gates*hidden_size overflow for hidden_size={hidden_size}",
            node.op_type
        )
    })?;
    if hidden_size <= 0 || r_dims != [num_dirs, gate_dim, hidden_size] {
        bail!(
            "ONNX {} node {idx} R shape {r_dims:?} incompatible with num_dirs={num_dirs}, \
             hidden_size={hidden_size}",
            node.op_type
        );
    }
    let w_dims = static_dims_of(&w_ty.shape).ok_or_else(|| {
        anyhow!(
            "ONNX {} node {idx} requires static 3D W shape, got {w_ty}",
            node.op_type
        )
    })?;
    if w_dims != [num_dirs, gate_dim, input_size] {
        bail!(
            "ONNX {} node {idx} W shape {w_dims:?} != [{num_dirs}, {gate_dim}, {input_size}]",
            node.op_type
        );
    }
    if w_ty.dtype != dtype || r_ty.dtype != dtype {
        bail!(
            "ONNX {} node {idx} weight dtype mismatch (X={dtype}, W={}, R={})",
            node.op_type,
            w_ty.dtype,
            r_ty.dtype
        );
    }

    let x_tbi_ty = TensorType::new(
        vec![
            Dim::Static(seq_len),
            Dim::Static(batch_size),
            Dim::Static(input_size),
        ],
        dtype.clone(),
    );
    let x_tbi_ssa = if layout == 1 {
        let tmp = ctx.fresh_tmp("rnn_x_tbi");
        writeln!(
            ctx.mlir,
            "    %{tmp} = stablehlo.transpose %{x_ssa_raw}, dims = [1, 0, 2] \
             : ({x_ty_raw}) -> {x_tbi_ty}"
        )?;
        tmp
    } else {
        x_ssa_raw
    };

    let expected_hc_shape = if layout == 0 {
        [num_dirs, batch_size, hidden_size]
    } else {
        [batch_size, num_dirs, hidden_size]
    };
    let init_h_dbh = if let Some(h_name) = init_h_opt {
        let ssa = ctx.ssa_of(h_name)?;
        let ty = ctx.type_of(h_name)?;
        if ty.dtype != dtype || static_dims_of(&ty.shape).as_deref() != Some(&expected_hc_shape) {
            bail!(
                "ONNX {} node {idx} initial_h shape/dtype {ty} != {expected_hc_shape:?} {dtype}",
                node.op_type
            );
        }
        let dbh_ty = TensorType::new(
            vec![
                Dim::Static(num_dirs),
                Dim::Static(batch_size),
                Dim::Static(hidden_size),
            ],
            dtype.clone(),
        );
        if layout == 1 {
            let tmp = ctx.fresh_tmp("rnn_h0_dbh");
            writeln!(
                ctx.mlir,
                "    %{tmp} = stablehlo.transpose %{ssa}, dims = [1, 0, 2] : ({ty}) -> {dbh_ty}"
            )?;
            Some((tmp, dbh_ty))
        } else {
            Some((ssa, ty))
        }
    } else {
        None
    };

    let init_c_dbh = if let Some(c_name) = init_c_opt {
        let ssa = ctx.ssa_of(c_name)?;
        let ty = ctx.type_of(c_name)?;
        if ty.dtype != dtype || static_dims_of(&ty.shape).as_deref() != Some(&expected_hc_shape) {
            bail!(
                "ONNX {} node {idx} initial_c shape/dtype {ty} != {expected_hc_shape:?} {dtype}",
                node.op_type
            );
        }
        let dbh_ty = TensorType::new(
            vec![
                Dim::Static(num_dirs),
                Dim::Static(batch_size),
                Dim::Static(hidden_size),
            ],
            dtype.clone(),
        );
        if layout == 1 {
            let tmp = ctx.fresh_tmp("rnn_c0_dbh");
            writeln!(
                ctx.mlir,
                "    %{tmp} = stablehlo.transpose %{ssa}, dims = [1, 0, 2] : ({ty}) -> {dbh_ty}"
            )?;
            Some((tmp, dbh_ty))
        } else {
            Some((ssa, ty))
        }
    } else {
        None
    };

    let seq_lens_bc = if let Some(sl_name) = seq_lens_opt {
        let sl_ssa = ctx.ssa_of(sl_name)?;
        let sl_ty = ctx.type_of(sl_name)?;
        if static_dims_of(&sl_ty.shape).as_deref() != Some(&[batch_size])
            || !matches!(sl_ty.dtype, DType::I32 | DType::I64)
        {
            bail!(
                "ONNX {} node {idx} sequence_lens shape/dtype {sl_ty} must be [{batch_size}] \
                 i32/i64",
                node.op_type
            );
        }
        let (sl_i64, sl_i64_ty) = ensure_i64_tensor(ctx, &sl_ssa, &sl_ty, "rnn_sl")?;
        let bh_i64_shape = vec![Dim::Static(batch_size), Dim::Static(hidden_size)];
        let sl_bh = ctx.emit_broadcast_channel(&sl_i64, &sl_i64_ty, &bh_i64_shape, 0)?;
        Some(sl_bh)
    } else {
        None
    };

    let y_out_name = node
        .output
        .first()
        .map(String::as_str)
        .filter(|s| !s.is_empty());
    let yh_out_name = node
        .output
        .get(1)
        .map(String::as_str)
        .filter(|s| !s.is_empty());
    let yc_out_name = if kind == RecurrentKind::Lstm {
        node.output
            .get(2)
            .map(String::as_str)
            .filter(|s| !s.is_empty())
    } else {
        None
    };
    let want_y = y_out_name.is_some();

    let gh = gate_dim;
    let bh_shape = vec![Dim::Static(batch_size), Dim::Static(hidden_size)];
    let bh_ty = TensorType::new(bh_shape.clone(), dtype.clone());
    let bh_i64_ty = TensorType::new(bh_shape.clone(), DType::I64);
    let bh_i1_ty = TensorType::new(bh_shape.clone(), DType::I1);
    let bgh_shape = vec![Dim::Static(batch_size), Dim::Static(gh)];
    let bgh_ty = TensorType::new(bgh_shape.clone(), dtype.clone());
    let tbgh_shape = vec![
        Dim::Static(seq_len),
        Dim::Static(batch_size),
        Dim::Static(gh),
    ];
    let tbgh_ty = TensorType::new(tbgh_shape.clone(), dtype.clone());
    let one_bgh_ty = TensorType::new(
        vec![Dim::Static(1), Dim::Static(batch_size), Dim::Static(gh)],
        dtype.clone(),
    );
    let tbh_shape = vec![
        Dim::Static(seq_len),
        Dim::Static(batch_size),
        Dim::Static(hidden_size),
    ];
    let tbh_ty = TensorType::new(tbh_shape.clone(), dtype.clone());
    let one_bh_ty = TensorType::new(
        vec![
            Dim::Static(1),
            Dim::Static(batch_size),
            Dim::Static(hidden_size),
        ],
        dtype.clone(),
    );
    let i64_ty = TensorType::new(Vec::new(), DType::I64);
    let i32_ty = TensorType::new(Vec::new(), DType::I32);
    let i1_ty = TensorType::new(Vec::new(), DType::I1);

    let limit_c = ctx.emit_scalar_const(seq_len as f64, &DType::I64, &[])?;
    let last_c = ctx.emit_scalar_const((seq_len - 1) as f64, &DType::I64, &[])?;
    let one_i64 = ctx.emit_scalar_const(1.0, &DType::I64, &[])?;
    let zero_i32 = ctx.emit_scalar_const(0.0, &DType::I32, &[])?;
    let one_bh = if kind == RecurrentKind::Gru {
        Some(ctx.emit_scalar_const(1.0, &dtype, &bh_shape)?)
    } else {
        None
    };

    let mut dir_ys = Vec::with_capacity(num_dirs as usize);
    let mut dir_yhs = Vec::with_capacity(num_dirs as usize);
    let mut dir_ycs = Vec::with_capacity(num_dirs as usize);

    for d in 0..num_dirs {
        let is_reverse = direction == "reverse" || (direction == "bidirectional" && d == 1);
        let (w_d, w_d_ty) = slice_leading_dir(ctx, &w_ssa, &w_ty, d, "rnn_wd")?;
        let (r_d, r_d_ty) = slice_leading_dir(ctx, &r_ssa, &r_ty, d, "rnn_rd")?;

        let (wb_d_opt, rb_d_opt) = if let Some(b_name) = b_opt {
            let b_ssa = ctx.ssa_of(b_name)?;
            let b_ty = ctx.type_of(b_name)?;
            let expected_b = [num_dirs, 2 * gh];
            if b_ty.dtype != dtype || static_dims_of(&b_ty.shape).as_deref() != Some(&expected_b) {
                bail!(
                    "ONNX {} node {idx} bias B shape/dtype {b_ty} != {expected_b:?} {dtype}",
                    node.op_type
                );
            }
            let (b_d, b_d_ty) = slice_leading_dir(ctx, &b_ssa, &b_ty, d, "rnn_bd")?;
            let half_ty = TensorType::new(vec![Dim::Static(gh)], dtype.clone());
            let wb = ctx.fresh_tmp("rnn_wb");
            let rb = ctx.fresh_tmp("rnn_rb");
            writeln!(
                ctx.mlir,
                "    %{wb} = stablehlo.slice %{b_d} [0:{gh}] : ({b_d_ty}) -> {half_ty}"
            )?;
            writeln!(
                ctx.mlir,
                "    %{rb} = stablehlo.slice %{b_d} [{gh}:{}] : ({b_d_ty}) -> {half_ty}",
                2 * gh
            )?;
            (Some((wb, half_ty.clone())), Some((rb, half_ty)))
        } else {
            (None, None)
        };

        let peep_d_opt = if let Some(p_name) = peephole_opt {
            let p_ssa = ctx.ssa_of(p_name)?;
            let p_ty = ctx.type_of(p_name)?;
            let expected_p = [num_dirs, 3 * hidden_size];
            if p_ty.dtype != dtype || static_dims_of(&p_ty.shape).as_deref() != Some(&expected_p) {
                bail!(
                    "ONNX {} node {idx} peephole P shape/dtype {p_ty} != {expected_p:?} {dtype}",
                    node.op_type
                );
            }
            let (p_d, p_d_ty) = slice_leading_dir(ctx, &p_ssa, &p_ty, d, "lstm_pd")?;
            let h1_ty = TensorType::new(vec![Dim::Static(hidden_size)], dtype.clone());
            let pi = ctx.fresh_tmp("lstm_pi");
            let po = ctx.fresh_tmp("lstm_po");
            let pf = ctx.fresh_tmp("lstm_pf");
            writeln!(
                ctx.mlir,
                "    %{pi} = stablehlo.slice %{p_d} [0:{hidden_size}] : ({p_d_ty}) -> {h1_ty}"
            )?;
            writeln!(
                ctx.mlir,
                "    %{po} = stablehlo.slice %{p_d} [{hidden_size}:{}] : ({p_d_ty}) -> {h1_ty}",
                2 * hidden_size
            )?;
            writeln!(
                ctx.mlir,
                "    %{pf} = stablehlo.slice %{p_d} [{}:{}] : ({p_d_ty}) -> {h1_ty}",
                2 * hidden_size,
                3 * hidden_size
            )?;
            let pi_bc = ctx.emit_broadcast(&pi, &h1_ty, &bh_shape)?;
            let po_bc = ctx.emit_broadcast(&po, &h1_ty, &bh_shape)?;
            let pf_bc = ctx.emit_broadcast(&pf, &h1_ty, &bh_shape)?;
            Some((pi_bc, po_bc, pf_bc))
        } else {
            None
        };

        // Precompute X_proj = X @ W_d^T (+ Wb_d) of shape [T, B, gates*H]
        let x_proj_raw = ctx.fresh_tmp("rnn_xproj");
        writeln!(
            ctx.mlir,
            "    %{x_proj_raw} = stablehlo.dot_general %{x_tbi_ssa}, %{w_d}, \
             contracting_dims = [2] x [1] : ({x_tbi_ty}, {w_d_ty}) -> {tbgh_ty}"
        )?;
        let x_proj = if let Some((wb_ssa, wb_ty)) = wb_d_opt {
            let wb_bc = ctx.emit_broadcast(&wb_ssa, &wb_ty, &tbgh_shape)?;
            let tmp = ctx.fresh_tmp("rnn_xproj_b");
            writeln!(
                ctx.mlir,
                "    %{tmp} = stablehlo.add %{x_proj_raw}, %{wb_bc} : {tbgh_ty}"
            )?;
            tmp
        } else {
            x_proj_raw
        };

        // Precompute Rb broadcast to [B, gates*H] (and split for GRU linear_before_reset == 0)
        let rb_bgh_opt = if let Some((rb_ssa, rb_ty)) = rb_d_opt {
            Some(ctx.emit_broadcast(&rb_ssa, &rb_ty, &bgh_shape)?)
        } else {
            None
        };

        // For GRU with linear_before_reset == 0, pre-slice R_zr ([2H, H]) and R_h ([H, H]).
        let gru_r_parts = if kind == RecurrentKind::Gru && !linear_before_reset {
            let r_zr_ty = TensorType::new(
                vec![Dim::Static(2 * hidden_size), Dim::Static(hidden_size)],
                dtype.clone(),
            );
            let r_h_ty = TensorType::new(
                vec![Dim::Static(hidden_size), Dim::Static(hidden_size)],
                dtype.clone(),
            );
            let r_zr = ctx.fresh_tmp("gru_rzr");
            let r_h = ctx.fresh_tmp("gru_rh");
            writeln!(
                ctx.mlir,
                "    %{r_zr} = stablehlo.slice %{r_d} [0:{}, 0:{hidden_size}] \
                 : ({r_d_ty}) -> {r_zr_ty}",
                2 * hidden_size
            )?;
            writeln!(
                ctx.mlir,
                "    %{r_h} = stablehlo.slice %{r_d} [{}:{}, 0:{hidden_size}] \
                 : ({r_d_ty}) -> {r_h_ty}",
                2 * hidden_size,
                3 * hidden_size
            )?;
            Some((r_zr, r_zr_ty, r_h, r_h_ty))
        } else {
            None
        };

        let h0_d = if let Some((ref h_ssa, ref h_ty)) = init_h_dbh {
            slice_leading_dir(ctx, h_ssa, h_ty, d, "rnn_h0d")?.0
        } else {
            ctx.emit_scalar_const(0.0, &dtype, &bh_shape)?
        };
        let c0_d = if kind == RecurrentKind::Lstm {
            if let Some((ref c_ssa, ref c_ty)) = init_c_dbh {
                Some(slice_leading_dir(ctx, c_ssa, c_ty, d, "lstm_c0d")?.0)
            } else {
                Some(ctx.emit_scalar_const(0.0, &dtype, &bh_shape)?)
            }
        } else {
            None
        };

        let iter_init = ctx.emit_scalar_const(0.0, &DType::I64, &[])?;
        let mut state_inits = vec![iter_init, h0_d];
        let mut state_tys = vec![i64_ty.clone(), bh_ty.clone()];
        if let Some(c0) = c0_d {
            state_inits.push(c0);
            state_tys.push(bh_ty.clone());
        }
        if want_y {
            let y_init = ctx.emit_scalar_const(0.0, &dtype, &tbh_shape)?;
            state_inits.push(y_init);
            state_tys.push(tbh_ty.clone());
        }

        let n_st = state_tys.len();
        let mut c_args = Vec::with_capacity(n_st);
        let mut b_args = Vec::with_capacity(n_st);
        let mut w_res = Vec::with_capacity(n_st);
        for s in 0..n_st {
            c_args.push(ctx.fresh_tmp(&format!("rnn_c{s}")));
            b_args.push(ctx.fresh_tmp(&format!("rnn_b{s}")));
            w_res.push(ctx.fresh_tmp(&format!("rnn_w{s}")));
        }

        let fmt_bargs = |args: &[String]| -> String {
            args.iter()
                .zip(&state_tys)
                .map(|(a, t)| format!("%{a}: {t}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let state_inits_csv = state_inits
            .iter()
            .map(|s| format!("%{s}"))
            .collect::<Vec<_>>()
            .join(", ");
        let state_tys_csv = state_tys
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let w_res_csv = w_res
            .iter()
            .map(|s| format!("%{s}"))
            .collect::<Vec<_>>()
            .join(", ");

        let cond_lt = ctx.fresh_tmp("rnn_lt");
        writeln!(
            ctx.mlir,
            "    {w_res_csv} = \"stablehlo.while\"({state_inits_csv}) ({{\n\
             ^bb0({}):\n\
                 %{cond_lt} = stablehlo.compare %{}, %{limit_c}, LT \
             : ({i64_ty}, {i64_ty}) -> {i1_ty}\n\
                 stablehlo.return %{cond_lt} : {i1_ty}\n\
             }}, {{\n\
             ^bb0({}):",
            fmt_bargs(&c_args),
            c_args[0],
            fmt_bargs(&b_args)
        )?;

        let b_iter = b_args[0].clone();
        let b_h = b_args[1].clone();
        let t_i64 = if is_reverse {
            let rp = ctx.fresh_tmp("rnn_rpos");
            writeln!(
                ctx.mlir,
                "      %{rp} = stablehlo.subtract %{last_c}, %{b_iter} : {i64_ty}"
            )?;
            rp
        } else {
            b_iter.clone()
        };
        let t_i32 = ctx.fresh_tmp("rnn_ti32");
        let x_sl = ctx.fresh_tmp("rnn_xsl");
        let x_t = ctx.fresh_tmp("rnn_xt");
        writeln!(
            ctx.mlir,
            "      %{t_i32} = stablehlo.convert %{t_i64} : ({i64_ty}) -> {i32_ty}\n\
             %{x_sl} = \"stablehlo.dynamic_slice\"(%{x_proj}, %{t_i32}, %{zero_i32}, %{zero_i32}) \
             {{slice_sizes = [1, {batch_size}, {gh}]}} \
             : ({tbgh_ty}, {i32_ty}, {i32_ty}, {i32_ty}) -> {one_bgh_ty}\n\
             %{x_t} = stablehlo.reshape %{x_sl} : ({one_bgh_ty}) -> {bgh_ty}"
        )?;

        let (h_raw, c_raw_opt) = match kind {
            RecurrentKind::Rnn => {
                let h_proj = ctx.fresh_tmp("rnn_hproj");
                writeln!(
                    ctx.mlir,
                    "      %{h_proj} = stablehlo.dot_general %{b_h}, %{r_d}, \
                     contracting_dims = [1] x [1] : ({bh_ty}, {r_d_ty}) -> {bh_ty}"
                )?;
                let sum0 = ctx.fresh_tmp("rnn_sum0");
                writeln!(
                    ctx.mlir,
                    "      %{sum0} = stablehlo.add %{x_t}, %{h_proj} : {bh_ty}"
                )?;
                let pre = if let Some(ref rb_b) = rb_bgh_opt {
                    let s = ctx.fresh_tmp("rnn_pre");
                    writeln!(
                        ctx.mlir,
                        "      %{s} = stablehlo.add %{sum0}, %{rb_b} : {bh_ty}"
                    )?;
                    s
                } else {
                    sum0
                };
                let h_act = ctx.fresh_tmp("rnn_h");
                writeln!(ctx.mlir, "      %{h_act} = stablehlo.tanh %{pre} : {bh_ty}")?;
                (h_act, None)
            }
            RecurrentKind::Gru => {
                let x_z =
                    slice_2d_cols(ctx, &x_t, batch_size, gh, 0, hidden_size, &dtype, "gru_xz")?;
                let x_r = slice_2d_cols(
                    ctx,
                    &x_t,
                    batch_size,
                    gh,
                    hidden_size,
                    2 * hidden_size,
                    &dtype,
                    "gru_xr",
                )?;
                let x_h = slice_2d_cols(
                    ctx,
                    &x_t,
                    batch_size,
                    gh,
                    2 * hidden_size,
                    3 * hidden_size,
                    &dtype,
                    "gru_xh",
                )?;
                let (h_z, h_r, h_h_term) = if linear_before_reset {
                    let h_proj_raw = ctx.fresh_tmp("gru_hproj");
                    writeln!(
                        ctx.mlir,
                        "      %{h_proj_raw} = stablehlo.dot_general %{b_h}, %{r_d}, \
                         contracting_dims = [1] x [1] : ({bh_ty}, {r_d_ty}) -> {bgh_ty}"
                    )?;
                    let h_proj = if let Some(ref rb_b) = rb_bgh_opt {
                        let tmp = ctx.fresh_tmp("gru_hproj_b");
                        writeln!(
                            ctx.mlir,
                            "      %{tmp} = stablehlo.add %{h_proj_raw}, %{rb_b} : {bgh_ty}"
                        )?;
                        tmp
                    } else {
                        h_proj_raw
                    };
                    let hz = slice_2d_cols(
                        ctx,
                        &h_proj,
                        batch_size,
                        gh,
                        0,
                        hidden_size,
                        &dtype,
                        "gru_hz",
                    )?;
                    let hr = slice_2d_cols(
                        ctx,
                        &h_proj,
                        batch_size,
                        gh,
                        hidden_size,
                        2 * hidden_size,
                        &dtype,
                        "gru_hr",
                    )?;
                    let hh = slice_2d_cols(
                        ctx,
                        &h_proj,
                        batch_size,
                        gh,
                        2 * hidden_size,
                        3 * hidden_size,
                        &dtype,
                        "gru_hh",
                    )?;
                    (hz, hr, Some(hh))
                } else {
                    let (ref r_zr, ref r_zr_ty, _, _) = *gru_r_parts
                        .as_ref()
                        .ok_or_else(|| anyhow!("GRU missing r_zr"))?;
                    let b2h_ty = TensorType::new(
                        vec![Dim::Static(batch_size), Dim::Static(2 * hidden_size)],
                        dtype.clone(),
                    );
                    let h_zr_raw = ctx.fresh_tmp("gru_hzr");
                    writeln!(
                        ctx.mlir,
                        "      %{h_zr_raw} = stablehlo.dot_general %{b_h}, %{r_zr}, \
                         contracting_dims = [1] x [1] : ({bh_ty}, {r_zr_ty}) -> {b2h_ty}"
                    )?;
                    let h_zr = if let Some(ref rb_b) = rb_bgh_opt {
                        let rb_zr = slice_2d_cols(
                            ctx,
                            rb_b,
                            batch_size,
                            gh,
                            0,
                            2 * hidden_size,
                            &dtype,
                            "gru_rbzr",
                        )?;
                        let tmp = ctx.fresh_tmp("gru_hzr_b");
                        writeln!(
                            ctx.mlir,
                            "      %{tmp} = stablehlo.add %{h_zr_raw}, %{rb_zr} : {b2h_ty}"
                        )?;
                        tmp
                    } else {
                        h_zr_raw
                    };
                    let hz = slice_2d_cols(
                        ctx,
                        &h_zr,
                        batch_size,
                        2 * hidden_size,
                        0,
                        hidden_size,
                        &dtype,
                        "gru_hz",
                    )?;
                    let hr = slice_2d_cols(
                        ctx,
                        &h_zr,
                        batch_size,
                        2 * hidden_size,
                        hidden_size,
                        2 * hidden_size,
                        &dtype,
                        "gru_hr",
                    )?;
                    (hz, hr, None)
                };

                let z_pre = ctx.fresh_tmp("gru_zpre");
                let r_pre = ctx.fresh_tmp("gru_rpre");
                let z_g = ctx.fresh_tmp("gru_z");
                let r_g = ctx.fresh_tmp("gru_r");
                writeln!(
                    ctx.mlir,
                    "      %{z_pre} = stablehlo.add %{x_z}, %{h_z} : {bh_ty}\n\
                     %{r_pre} = stablehlo.add %{x_r}, %{h_r} : {bh_ty}\n\
                     %{z_g} = stablehlo.logistic %{z_pre} : {bh_ty}\n\
                     %{r_g} = stablehlo.logistic %{r_pre} : {bh_ty}"
                )?;

                let h_cand_term = if let Some(hh) = h_h_term {
                    let mul = ctx.fresh_tmp("gru_rhh");
                    writeln!(
                        ctx.mlir,
                        "      %{mul} = stablehlo.multiply %{r_g}, %{hh} : {bh_ty}"
                    )?;
                    mul
                } else {
                    let (_, _, ref r_h, ref r_h_ty) = *gru_r_parts
                        .as_ref()
                        .ok_or_else(|| anyhow!("GRU missing r_h"))?;
                    let rh_in = ctx.fresh_tmp("gru_rhin");
                    let rh_proj = ctx.fresh_tmp("gru_rhp");
                    writeln!(
                        ctx.mlir,
                        "      %{rh_in} = stablehlo.multiply %{r_g}, %{b_h} : {bh_ty}\n\
                         %{rh_proj} = stablehlo.dot_general %{rh_in}, %{r_h}, \
                         contracting_dims = [1] x [1] : ({bh_ty}, {r_h_ty}) -> {bh_ty}"
                    )?;
                    if let Some(ref rb_b) = rb_bgh_opt {
                        let rb_h = slice_2d_cols(
                            ctx,
                            rb_b,
                            batch_size,
                            gh,
                            2 * hidden_size,
                            3 * hidden_size,
                            &dtype,
                            "gru_rbh",
                        )?;
                        let tmp = ctx.fresh_tmp("gru_rhp_b");
                        writeln!(
                            ctx.mlir,
                            "      %{tmp} = stablehlo.add %{rh_proj}, %{rb_h} : {bh_ty}"
                        )?;
                        tmp
                    } else {
                        rh_proj
                    }
                };

                let one_c = one_bh
                    .as_deref()
                    .ok_or_else(|| anyhow!("GRU missing one const"))?;
                let h_pre = ctx.fresh_tmp("gru_hpre");
                let h_tilde = ctx.fresh_tmp("gru_htilde");
                let one_mz = ctx.fresh_tmp("gru_1mz");
                let term1 = ctx.fresh_tmp("gru_t1");
                let term2 = ctx.fresh_tmp("gru_t2");
                let h_out = ctx.fresh_tmp("gru_h");
                writeln!(
                    ctx.mlir,
                    "      %{h_pre} = stablehlo.add %{x_h}, %{h_cand_term} : {bh_ty}\n\
                     %{h_tilde} = stablehlo.tanh %{h_pre} : {bh_ty}\n\
                     %{one_mz} = stablehlo.subtract %{one_c}, %{z_g} : {bh_ty}\n\
                     %{term1} = stablehlo.multiply %{one_mz}, %{h_tilde} : {bh_ty}\n\
                     %{term2} = stablehlo.multiply %{z_g}, %{b_h} : {bh_ty}\n\
                     %{h_out} = stablehlo.add %{term1}, %{term2} : {bh_ty}"
                )?;
                (h_out, None)
            }
            RecurrentKind::Lstm => {
                let b_c = b_args[2].clone();
                let h_proj = ctx.fresh_tmp("lstm_hproj");
                writeln!(
                    ctx.mlir,
                    "      %{h_proj} = stablehlo.dot_general %{b_h}, %{r_d}, \
                     contracting_dims = [1] x [1] : ({bh_ty}, {r_d_ty}) -> {bgh_ty}"
                )?;
                let sum0 = ctx.fresh_tmp("lstm_sum0");
                writeln!(
                    ctx.mlir,
                    "      %{sum0} = stablehlo.add %{x_t}, %{h_proj} : {bgh_ty}"
                )?;
                let gates_pre = if let Some(ref rb_b) = rb_bgh_opt {
                    let s = ctx.fresh_tmp("lstm_gpre");
                    writeln!(
                        ctx.mlir,
                        "      %{s} = stablehlo.add %{sum0}, %{rb_b} : {bgh_ty}"
                    )?;
                    s
                } else {
                    sum0
                };
                // ONNX LSTM gate order: i, o, f, c.
                let mut i_pre = slice_2d_cols(
                    ctx,
                    &gates_pre,
                    batch_size,
                    gh,
                    0,
                    hidden_size,
                    &dtype,
                    "lstm_ip",
                )?;
                let mut o_pre = slice_2d_cols(
                    ctx,
                    &gates_pre,
                    batch_size,
                    gh,
                    hidden_size,
                    2 * hidden_size,
                    &dtype,
                    "lstm_op",
                )?;
                let mut f_pre = slice_2d_cols(
                    ctx,
                    &gates_pre,
                    batch_size,
                    gh,
                    2 * hidden_size,
                    3 * hidden_size,
                    &dtype,
                    "lstm_fp",
                )?;
                let c_pre = slice_2d_cols(
                    ctx,
                    &gates_pre,
                    batch_size,
                    gh,
                    3 * hidden_size,
                    4 * hidden_size,
                    &dtype,
                    "lstm_cp",
                )?;
                if let Some((ref pi_bc, _, ref pf_bc)) = peep_d_opt {
                    let pi_c = ctx.fresh_tmp("lstm_pic");
                    let i_p2 = ctx.fresh_tmp("lstm_ip2");
                    let pf_c = ctx.fresh_tmp("lstm_pfc");
                    let f_p2 = ctx.fresh_tmp("lstm_fp2");
                    writeln!(
                        ctx.mlir,
                        "      %{pi_c} = stablehlo.multiply %{pi_bc}, %{b_c} : {bh_ty}\n\
                         %{i_p2} = stablehlo.add %{i_pre}, %{pi_c} : {bh_ty}\n\
                         %{pf_c} = stablehlo.multiply %{pf_bc}, %{b_c} : {bh_ty}\n\
                         %{f_p2} = stablehlo.add %{f_pre}, %{pf_c} : {bh_ty}"
                    )?;
                    i_pre = i_p2;
                    f_pre = f_p2;
                }
                let i_g = ctx.fresh_tmp("lstm_i");
                let f_g = ctx.fresh_tmp("lstm_f");
                let c_cand = ctx.fresh_tmp("lstm_cc");
                let fc = ctx.fresh_tmp("lstm_fc");
                let ic = ctx.fresh_tmp("lstm_ic");
                let c_new = ctx.fresh_tmp("lstm_c");
                writeln!(
                    ctx.mlir,
                    "      %{i_g} = stablehlo.logistic %{i_pre} : {bh_ty}\n\
                     %{f_g} = stablehlo.logistic %{f_pre} : {bh_ty}\n\
                     %{c_cand} = stablehlo.tanh %{c_pre} : {bh_ty}\n\
                     %{fc} = stablehlo.multiply %{f_g}, %{b_c} : {bh_ty}\n\
                     %{ic} = stablehlo.multiply %{i_g}, %{c_cand} : {bh_ty}\n\
                     %{c_new} = stablehlo.add %{fc}, %{ic} : {bh_ty}"
                )?;
                if let Some((_, ref po_bc, _)) = peep_d_opt {
                    let po_c = ctx.fresh_tmp("lstm_poc");
                    let o_p2 = ctx.fresh_tmp("lstm_op2");
                    writeln!(
                        ctx.mlir,
                        "      %{po_c} = stablehlo.multiply %{po_bc}, %{c_new} : {bh_ty}\n\
                         %{o_p2} = stablehlo.add %{o_pre}, %{po_c} : {bh_ty}"
                    )?;
                    o_pre = o_p2;
                }
                let o_g = ctx.fresh_tmp("lstm_o");
                let tc = ctx.fresh_tmp("lstm_tc");
                let h_new = ctx.fresh_tmp("lstm_h");
                writeln!(
                    ctx.mlir,
                    "      %{o_g} = stablehlo.logistic %{o_pre} : {bh_ty}\n\
                     %{tc} = stablehlo.tanh %{c_new} : {bh_ty}\n\
                     %{h_new} = stablehlo.multiply %{o_g}, %{tc} : {bh_ty}"
                )?;
                (h_new, Some(c_new))
            }
        };

        let (h_next, c_next_opt, active_mask_opt) = if let Some(ref sl_bh) = seq_lens_bc {
            let t_bc = ctx.fresh_tmp("rnn_tbc");
            let active = ctx.fresh_tmp("rnn_act");
            let h_sel = ctx.fresh_tmp("rnn_hsel");
            writeln!(
                ctx.mlir,
                "      %{t_bc} = stablehlo.broadcast_in_dim %{t_i64}, dims = [] \
                 : ({i64_ty}) -> {bh_i64_ty}\n\
                 %{active} = stablehlo.compare %{t_bc}, %{sl_bh}, LT \
                 : ({bh_i64_ty}, {bh_i64_ty}) -> {bh_i1_ty}\n\
                 %{h_sel} = stablehlo.select %{active}, %{h_raw}, %{b_h} \
                 : ({bh_i1_ty}, {bh_ty}, {bh_ty}) -> {bh_ty}"
            )?;
            let c_sel_opt = if let Some(c_raw) = c_raw_opt {
                let b_c = &b_args[2];
                let c_sel = ctx.fresh_tmp("lstm_csel");
                writeln!(
                    ctx.mlir,
                    "      %{c_sel} = stablehlo.select %{active}, %{c_raw}, %{b_c} \
                     : ({bh_i1_ty}, {bh_ty}, {bh_ty}) -> {bh_ty}"
                )?;
                Some(c_sel)
            } else {
                None
            };
            (h_sel, c_sel_opt, Some(active))
        } else {
            (h_raw, c_raw_opt, None)
        };

        let next_iter = ctx.fresh_tmp("rnn_niter");
        writeln!(
            ctx.mlir,
            "      %{next_iter} = stablehlo.add %{b_iter}, %{one_i64} : {i64_ty}"
        )?;

        let mut ret_vals = vec![format!("%{next_iter}"), format!("%{h_next}")];
        if let Some(c_next) = c_next_opt {
            ret_vals.push(format!("%{c_next}"));
        }
        if want_y {
            let y_idx = n_st - 1;
            let b_y = &b_args[y_idx];
            // Per ONNX spec, padded timesteps (t >= sequence_lens[b]) output 0.0 in Y.
            let y_step = if let Some(ref active) = active_mask_opt {
                let zero_bh = ctx.fresh_tmp("rnn_yzero");
                let masked = ctx.fresh_tmp("rnn_ymask");
                writeln!(
                    ctx.mlir,
                    "      %{zero_bh} = stablehlo.constant dense<0.0> : {bh_ty}\n\
                     %{masked} = stablehlo.select %{active}, %{h_next}, %{zero_bh} \
                     : ({bh_i1_ty}, {bh_ty}, {bh_ty}) -> {bh_ty}"
                )?;
                masked
            } else {
                h_next.clone()
            };
            let h_3d = ctx.fresh_tmp("rnn_h3d");
            let y_next = ctx.fresh_tmp("rnn_ynext");
            writeln!(
                ctx.mlir,
                "      %{h_3d} = stablehlo.reshape %{y_step} : ({bh_ty}) -> {one_bh_ty}\n\
                 %{y_next} = \"stablehlo.dynamic_update_slice\"(\
                 %{b_y}, %{h_3d}, %{t_i32}, %{zero_i32}, %{zero_i32}) \
                 : ({tbh_ty}, {one_bh_ty}, {i32_ty}, {i32_ty}, {i32_ty}) -> {tbh_ty}"
            )?;
            ret_vals.push(format!("%{y_next}"));
        }

        writeln!(
            ctx.mlir,
            "      stablehlo.return {} : {state_tys_csv}\n\
             }}) : ({state_tys_csv}) -> ({state_tys_csv})",
            ret_vals.join(", ")
        )?;

        dir_yhs.push(w_res[1].clone());
        if kind == RecurrentKind::Lstm {
            dir_ycs.push(w_res[2].clone());
        }
        if want_y {
            dir_ys.push(w_res[n_st - 1].clone());
        }
    }

    // Emit Y: [T, D, B, H] (layout 0) or [B, T, D, H] (layout 1).
    if let Some(y_orig) = y_out_name {
        let y_ssa = ctx.bind_ssa(y_orig);
        let t1bh_ty = TensorType::new(
            vec![
                Dim::Static(seq_len),
                Dim::Static(1),
                Dim::Static(batch_size),
                Dim::Static(hidden_size),
            ],
            dtype.clone(),
        );
        let tdbh_ty = TensorType::new(
            vec![
                Dim::Static(seq_len),
                Dim::Static(num_dirs),
                Dim::Static(batch_size),
                Dim::Static(hidden_size),
            ],
            dtype.clone(),
        );
        let y_tdbh = if num_dirs == 1 {
            let dst = if layout == 0 {
                y_ssa.clone()
            } else {
                ctx.fresh_tmp("rnn_y4d")
            };
            writeln!(
                ctx.mlir,
                "    %{dst} = stablehlo.reshape %{} : ({tbh_ty}) -> {tdbh_ty}",
                dir_ys[0]
            )?;
            dst
        } else {
            let y0 = ctx.fresh_tmp("rnn_y0");
            let y1 = ctx.fresh_tmp("rnn_y1");
            let dst = if layout == 0 {
                y_ssa.clone()
            } else {
                ctx.fresh_tmp("rnn_ycat")
            };
            writeln!(
                ctx.mlir,
                "    %{y0} = stablehlo.reshape %{} : ({tbh_ty}) -> {t1bh_ty}\n\
                 %{y1} = stablehlo.reshape %{} : ({tbh_ty}) -> {t1bh_ty}\n\
                 %{dst} = stablehlo.concatenate %{y0}, %{y1}, dim = 1 \
                 : ({t1bh_ty}, {t1bh_ty}) -> {tdbh_ty}",
                dir_ys[0], dir_ys[1]
            )?;
            dst
        };
        let final_y_ty = if layout == 1 {
            let btdbh_ty = TensorType::new(
                vec![
                    Dim::Static(batch_size),
                    Dim::Static(seq_len),
                    Dim::Static(num_dirs),
                    Dim::Static(hidden_size),
                ],
                dtype.clone(),
            );
            writeln!(
                ctx.mlir,
                "    %{y_ssa} = stablehlo.transpose %{y_tdbh}, dims = [2, 0, 1, 3] \
                 : ({tdbh_ty}) -> {btdbh_ty}"
            )?;
            btdbh_ty
        } else {
            tdbh_ty
        };
        ctx.types.insert(y_orig.to_string(), final_y_ty);
    }

    let emit_final_state =
        |ctx: &mut LowerCtx, out_name: &str, dir_states: &[String], tag: &str| -> Result<()> {
            let out_ssa = ctx.bind_ssa(out_name);
            let dbh_ty = TensorType::new(
                vec![
                    Dim::Static(num_dirs),
                    Dim::Static(batch_size),
                    Dim::Static(hidden_size),
                ],
                dtype.clone(),
            );
            let st_dbh = if num_dirs == 1 {
                let dst = if layout == 0 {
                    out_ssa.clone()
                } else {
                    ctx.fresh_tmp(&format!("{tag}_3d"))
                };
                writeln!(
                    ctx.mlir,
                    "    %{dst} = stablehlo.reshape %{} : ({bh_ty}) -> {dbh_ty}",
                    dir_states[0]
                )?;
                dst
            } else {
                let s0 = ctx.fresh_tmp(&format!("{tag}_0"));
                let s1 = ctx.fresh_tmp(&format!("{tag}_1"));
                let dst = if layout == 0 {
                    out_ssa.clone()
                } else {
                    ctx.fresh_tmp(&format!("{tag}_cat"))
                };
                writeln!(
                    ctx.mlir,
                    "    %{s0} = stablehlo.reshape %{} : ({bh_ty}) -> {one_bh_ty}\n\
                 %{s1} = stablehlo.reshape %{} : ({bh_ty}) -> {one_bh_ty}\n\
                 %{dst} = stablehlo.concatenate %{s0}, %{s1}, dim = 0 \
                 : ({one_bh_ty}, {one_bh_ty}) -> {dbh_ty}",
                    dir_states[0], dir_states[1]
                )?;
                dst
            };
            let final_ty = if layout == 1 {
                let bdh_ty = TensorType::new(
                    vec![
                        Dim::Static(batch_size),
                        Dim::Static(num_dirs),
                        Dim::Static(hidden_size),
                    ],
                    dtype.clone(),
                );
                writeln!(
                    ctx.mlir,
                    "    %{out_ssa} = stablehlo.transpose %{st_dbh}, dims = [1, 0, 2] \
                 : ({dbh_ty}) -> {bdh_ty}"
                )?;
                bdh_ty
            } else {
                dbh_ty
            };
            ctx.types.insert(out_name.to_string(), final_ty);
            Ok(())
        };

    if let Some(yh_orig) = yh_out_name {
        emit_final_state(ctx, yh_orig, &dir_yhs, "rnn_yh")?;
    }
    if let Some(yc_orig) = yc_out_name {
        emit_final_state(ctx, yc_orig, &dir_ycs, "lstm_yc")?;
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

fn map_scatter_reduction(node: &OnnxNodeProto, idx: usize) -> Result<&'static str> {
    let raw = attr_str(node, "reduction");
    match raw.as_deref().unwrap_or("none") {
        "none" => Ok("overwrite"),
        "add" => Ok("stablehlo.add"),
        "mul" => Ok("stablehlo.multiply"),
        "max" => Ok("stablehlo.maximum"),
        "min" => Ok("stablehlo.minimum"),
        other => bail!(
            "ONNX {} node {idx} unsupported reduction=`{other}`",
            node.op_type
        ),
    }
}

fn lower_scatter(ctx: &mut LowerCtx, node: &OnnxNodeProto, idx: usize) -> Result<()> {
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

    match node.op_type.as_str() {
        "scatter" => {
            writeln!(
                ctx.mlir,
                "    %{out_ssa} = stablehlo.scatter %{data_ssa}, %{idx_ssa}, %{upd_ssa} \
                 : ({data_ty}, {idx_ty}, {upd_ty}) -> {data_ty}"
            )?;
        }
        "ScatterElements" => {
            let rank = data_ty.shape.len();
            if rank == 0 || idx_ty.shape.len() != rank || upd_ty.shape != idx_ty.shape {
                bail!(
                    "ONNX ScatterElements node {idx} requires matching non-zero ranks and \
                     indices/updates shapes (data={data_ty}, indices={idx_ty}, updates={upd_ty})"
                );
            }
            let axis = checked_axis(
                attr_i64(node, "axis").unwrap_or(0),
                rank,
                "ScatterElements",
                idx,
            )?;
            let reduction = map_scatter_reduction(node, idx)?;
            let (idx_norm, _) =
                normalize_indices_along_axis(ctx, &idx_ssa, &idx_ty, &data_ty.shape[axis], "se")?;
            let (coords_ssa, coords_ty) =
                build_element_coords(ctx, &idx_norm, &idx_ty.shape, axis, "se")?;
            let all_dims: Vec<i64> = (0..rank as i64).collect();
            let dims_str = fmt_i64_list(&all_dims);
            writeln!(
                ctx.mlir,
                "    %{out_ssa} = stablehlo.scatter %{data_ssa}, %{coords_ssa}, %{upd_ssa} \
                 {{axis = {axis}, index_vector_dim = {rank}, \
                 inserted_window_dims = [{dims_str}], \
                 scatter_dims_to_operand_dims = [{dims_str}], \
                 update_window_dims = [], reduction = \"{reduction}\"}} \
                 : ({data_ty}, {coords_ty}, {upd_ty}) -> {data_ty}"
            )?;
        }
        "ScatterND" => {
            let r = data_ty.shape.len();
            let q = idx_ty.shape.len();
            if r == 0 || q == 0 {
                bail!(
                    "ONNX ScatterND node {idx} requires rank >= 1 for data ({r}) and indices ({q})"
                );
            }
            let Some(Dim::Static(k_i64)) = idx_ty.shape.last() else {
                bail!("ONNX ScatterND node {idx} requires static last dimension on indices");
            };
            if *k_i64 <= 0 || (*k_i64 as usize) > r {
                bail!("ONNX ScatterND node {idx} indices last dim {k_i64} out of range 1..={r}");
            }
            let k = *k_i64 as usize;
            let mut expected_upd = idx_ty.shape[..q - 1].to_vec();
            expected_upd.extend_from_slice(&data_ty.shape[k..]);
            if upd_ty.shape != expected_upd {
                bail!(
                    "ONNX ScatterND node {idx} updates shape {upd_ty} != expected {expected_upd:?}"
                );
            }
            let reduction = map_scatter_reduction(node, idx)?;
            let (idx_norm, idx_norm_ty) =
                normalize_nd_indices(ctx, &idx_ssa, &idx_ty, &data_ty.shape[..k], "snd")?;
            let inserted: Vec<i64> = (0..k as i64).collect();
            let upd_win: Vec<i64> = ((q - 1) as i64..(q - 1 + r - k) as i64).collect();
            let ins_str = fmt_i64_list(&inserted);
            writeln!(
                ctx.mlir,
                "    %{out_ssa} = stablehlo.scatter %{data_ssa}, %{idx_norm}, %{upd_ssa} \
                 {{index_vector_dim = {}, inserted_window_dims = [{ins_str}], \
                 scatter_dims_to_operand_dims = [{ins_str}], \
                 update_window_dims = [{}], reduction = \"{reduction}\"}} \
                 : ({data_ty}, {idx_norm_ty}, {upd_ty}) -> {data_ty}",
                q - 1,
                fmt_i64_list(&upd_win)
            )?;
        }
        other => bail!("ONNX {other} node {idx} unsupported scatter op"),
    }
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
    ctx.register_initializers(
        &graph.initializer,
        "ONNX subgraph initializer exceeds TensorStore memory budget",
    )?;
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

#[expect(clippy::too_many_arguments)]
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

#[expect(clippy::too_many_arguments)]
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

#[expect(clippy::too_many_arguments)]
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

#[expect(clippy::too_many_arguments)]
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

    fn pb_f32(buf: &mut Vec<u8>, field: u32, v: f32) {
        pb_tag(buf, field, 5);
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn enc_attr_f32(name: &str, val: f32) -> Vec<u8> {
        let mut a = Vec::new();
        pb_str(&mut a, 1, name);
        pb_f32(&mut a, 2, val);
        pb_i64(&mut a, 20, 1); // FLOAT
        a
    }

    fn enc_attr_str(name: &str, val: &str) -> Vec<u8> {
        let mut a = Vec::new();
        pb_str(&mut a, 1, name);
        pb_str(&mut a, 4, val);
        pb_i64(&mut a, 20, 3); // STRING
        a
    }

    fn enc_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
        let mut a = Vec::new();
        pb_str(&mut a, 1, name);
        for &v in vals {
            pb_i64(&mut a, 8, v);
        }
        pb_i64(&mut a, 20, 7); // INTS
        a
    }

    fn enc_tensor_f32(name: &str, dims: &[i64], vals: &[f32]) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            pb_i64(&mut t, 1, d);
        }
        pb_i64(&mut t, 2, 1); // FLOAT
        pb_str(&mut t, 8, name);
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        pb_bytes(&mut t, 9, &raw);
        t
    }

    fn enc_tensor_i64(name: &str, dims: &[i64], vals: &[i64]) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            pb_i64(&mut t, 1, d);
        }
        pb_i64(&mut t, 2, 7); // INT64
        pb_str(&mut t, 8, name);
        let mut raw = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        pb_bytes(&mut t, 9, &raw);
        t
    }

    #[test]
    fn test_missing_normalization_operators() {
        // 1. RMSNormalization
        let rms_model = enc_model(
            "rms_norm",
            &[enc_value_info("x", 1, &[2, 4, 8])],
            &[enc_value_info("y", 1, &[2, 4, 8])],
            &[enc_tensor_f32("scale", &[8], &[1.0; 8])],
            &[enc_node(
                "RMSNormalization",
                "rms0",
                &["x", "scale"],
                &["y"],
                &[enc_attr_i64("axis", -1), enc_attr_f32("epsilon", 1e-6)],
            )],
        );
        let rms_mod = import_onnx_proto_bytes(&rms_model).expect("import RMSNormalization");
        assert!(rms_mod.verify_strict().is_ok());
        let rms_mlir = crate::print_mlir(&rms_mod);
        assert!(rms_mlir.contains("stablehlo.rsqrt"));

        // 2. InstanceNormalization (4D and 2D)
        let in4_model = enc_model(
            "inst_norm_4d",
            &[enc_value_info("x", 1, &[2, 4, 3, 3])],
            &[enc_value_info("y", 1, &[2, 4, 3, 3])],
            &[
                enc_tensor_f32("scale", &[4], &[1.0; 4]),
                enc_tensor_f32("bias", &[4], &[0.0; 4]),
            ],
            &[enc_node(
                "InstanceNormalization",
                "in0",
                &["x", "scale", "bias"],
                &["y"],
                &[enc_attr_f32("epsilon", 1e-5)],
            )],
        );
        let in4_mod = import_onnx_proto_bytes(&in4_model).expect("import InstanceNorm 4D");
        assert!(in4_mod.verify_strict().is_ok());

        let in2_model = enc_model(
            "inst_norm_2d",
            &[enc_value_info("x", 1, &[2, 4])],
            &[enc_value_info("y", 1, &[2, 4])],
            &[
                enc_tensor_f32("scale", &[4], &[1.0; 4]),
                enc_tensor_f32("bias", &[4], &[0.5; 4]),
            ],
            &[enc_node(
                "InstanceNormalization",
                "in1",
                &["x", "scale", "bias"],
                &["y"],
                &[],
            )],
        );
        let in2_mod = import_onnx_proto_bytes(&in2_model).expect("import InstanceNorm 2D");
        assert!(in2_mod.verify_strict().is_ok());

        // 3. GroupNormalization (opset 21 [C] and opset 18 [G])
        let gn21_model = enc_model(
            "group_norm_21",
            &[enc_value_info("x", 1, &[2, 8, 4, 4])],
            &[enc_value_info("y", 1, &[2, 8, 4, 4])],
            &[
                enc_tensor_f32("scale", &[8], &[1.0; 8]),
                enc_tensor_f32("bias", &[8], &[0.0; 8]),
            ],
            &[enc_node(
                "GroupNormalization",
                "gn0",
                &["x", "scale", "bias"],
                &["y"],
                &[enc_attr_i64("num_groups", 4), enc_attr_f32("epsilon", 1e-5)],
            )],
        );
        let gn21_mod = import_onnx_proto_bytes(&gn21_model).expect("import GroupNorm opset21");
        assert!(gn21_mod.verify_strict().is_ok());

        let gn18_model = enc_model(
            "group_norm_18",
            &[enc_value_info("x", 1, &[2, 8, 4, 4])],
            &[enc_value_info("y", 1, &[2, 8, 4, 4])],
            &[
                enc_tensor_f32("scale", &[4], &[1.0; 4]),
                enc_tensor_f32("bias", &[4], &[0.0; 4]),
            ],
            &[enc_node(
                "GroupNormalization",
                "gn1",
                &["x", "scale", "bias"],
                &["y"],
                &[enc_attr_i64("num_groups", 4)],
            )],
        );
        let gn18_mod = import_onnx_proto_bytes(&gn18_model).expect("import GroupNorm opset18");
        assert!(gn18_mod.verify_strict().is_ok());
    }

    #[test]
    fn test_missing_activations_math_and_boolean_operators() {
        let act_model = enc_model(
            "acts_math",
            &[enc_value_info("x", 1, &[2, 4])],
            &[enc_value_info("y", 1, &[2, 4])],
            &[],
            &[
                enc_node(
                    "LeakyRelu",
                    "n0",
                    &["x"],
                    &["h0"],
                    &[enc_attr_f32("alpha", 0.2)],
                ),
                enc_node("Elu", "n1", &["h0"], &["h1"], &[enc_attr_f32("alpha", 1.0)]),
                enc_node("HardSigmoid", "n2", &["h1"], &["h2"], &[]),
                enc_node("HardSwish", "n3", &["h2"], &["h3"], &[]),
                enc_node("Floor", "n4", &["h3"], &["h4"], &[]),
                enc_node("Ceil", "n5", &["h4"], &["h5"], &[]),
                enc_node(
                    "LogSoftmax",
                    "n6",
                    &["h5"],
                    &["y"],
                    &[enc_attr_i64("axis", -1)],
                ),
            ],
        );
        let act_mod = import_onnx_proto_bytes(&act_model).expect("import activations & math");
        assert!(act_mod.verify_strict().is_ok());
        let has_floor = act_mod.live_ops().into_iter().any(|id| {
            matches!(
                crate::stablehlo::StableHloOp::from_op(&act_mod.ops[id]),
                Some(crate::stablehlo::StableHloOp::Floor { .. })
            )
        });
        let has_ceil = act_mod.live_ops().into_iter().any(|id| {
            matches!(
                crate::stablehlo::StableHloOp::from_op(&act_mod.ops[id]),
                Some(crate::stablehlo::StableHloOp::Ceil { .. })
            )
        });
        assert!(has_floor && has_ceil);

        // Boolean logic: Not, And, Or, Xor (ONNX BOOL = 9)
        let bool_model = enc_model(
            "bool_ops",
            &[
                enc_value_info("a", 9, &[2, 4]),
                enc_value_info("b", 9, &[1, 4]),
            ],
            &[enc_value_info("y", 9, &[2, 4])],
            &[],
            &[
                enc_node("Not", "b0", &["a"], &["na"], &[]),
                enc_node("And", "b1", &["na", "b"], &["ab"], &[]),
                enc_node("Or", "b2", &["ab", "a"], &["oa"], &[]),
                enc_node("Xor", "b3", &["oa", "b"], &["y"], &[]),
            ],
        );
        let bool_mod = import_onnx_proto_bytes(&bool_model).expect("import boolean ops");
        assert!(bool_mod.verify_strict().is_ok());
        let mut saw = [false; 4];
        for id in bool_mod.live_ops() {
            match crate::stablehlo::StableHloOp::from_op(&bool_mod.ops[id]) {
                Some(crate::stablehlo::StableHloOp::Not { .. }) => saw[0] = true,
                Some(crate::stablehlo::StableHloOp::And { .. }) => saw[1] = true,
                Some(crate::stablehlo::StableHloOp::Or { .. }) => saw[2] = true,
                Some(crate::stablehlo::StableHloOp::Xor { .. }) => saw[3] = true,
                _ => {}
            }
        }
        assert!(saw.iter().all(|&b| b), "expected Not, And, Or, Xor ops");
    }

    #[test]
    fn test_masking_indexing_and_nonzero_diagnostic() {
        // 1. Trilu (upper with k=1, lower without k)
        let trilu_model = enc_model(
            "trilu_test",
            &[enc_value_info("x", 1, &[2, 4, 4])],
            &[
                enc_value_info("u", 1, &[2, 4, 4]),
                enc_value_info("l", 1, &[2, 4, 4]),
            ],
            &[enc_tensor_i64("k", &[], &[1])],
            &[
                enc_node(
                    "Trilu",
                    "t0",
                    &["x", "k"],
                    &["u"],
                    &[enc_attr_i64("upper", 1)],
                ),
                enc_node("Trilu", "t1", &["x"], &["l"], &[enc_attr_i64("upper", 0)]),
            ],
        );
        let trilu_mod = import_onnx_proto_bytes(&trilu_model).expect("import Trilu");
        assert!(trilu_mod.verify_strict().is_ok());

        // 2. ArgMax & ArgMin
        let arg_model = enc_model(
            "arg_test",
            &[enc_value_info("x", 1, &[2, 4, 8])],
            &[
                enc_value_info("imax", 7, &[2, 4, 1]),
                enc_value_info("imin", 7, &[2, 8]),
            ],
            &[],
            &[
                enc_node(
                    "ArgMax",
                    "a0",
                    &["x"],
                    &["imax"],
                    &[enc_attr_i64("axis", -1), enc_attr_i64("keepdims", 1)],
                ),
                enc_node(
                    "ArgMin",
                    "a1",
                    &["x"],
                    &["imin"],
                    &[
                        enc_attr_i64("axis", 1),
                        enc_attr_i64("keepdims", 0),
                        enc_attr_i64("select_last_index", 1),
                    ],
                ),
            ],
        );
        let arg_mod = import_onnx_proto_bytes(&arg_model).expect("import ArgMax/ArgMin");
        assert!(arg_mod.verify_strict().is_ok());

        // 3. GatherElements
        let ge_model = enc_model(
            "gather_elements",
            &[
                enc_value_info("data", 1, &[3, 4]),
                enc_value_info("idx", 7, &[3, 2]),
            ],
            &[enc_value_info("y", 1, &[3, 2])],
            &[],
            &[enc_node(
                "GatherElements",
                "ge0",
                &["data", "idx"],
                &["y"],
                &[enc_attr_i64("axis", 1)],
            )],
        );
        let ge_mod = import_onnx_proto_bytes(&ge_model).expect("import GatherElements");
        assert!(ge_mod.verify_strict().is_ok());

        // 4. GatherND (batch_dims=0 and batch_dims=1)
        let gnd0_model = enc_model(
            "gather_nd_0",
            &[
                enc_value_info("data", 1, &[2, 3, 4]),
                enc_value_info("idx", 7, &[5, 2]),
            ],
            &[enc_value_info("y", 1, &[5, 4])],
            &[],
            &[enc_node("GatherND", "gnd0", &["data", "idx"], &["y"], &[])],
        );
        let gnd0_mod = import_onnx_proto_bytes(&gnd0_model).expect("import GatherND b=0");
        assert!(gnd0_mod.verify_strict().is_ok());

        let gnd1_model = enc_model(
            "gather_nd_1",
            &[
                enc_value_info("data", 1, &[2, 3, 4]),
                enc_value_info("idx", 7, &[2, 5, 1]),
            ],
            &[enc_value_info("y", 1, &[2, 5, 4])],
            &[],
            &[enc_node(
                "GatherND",
                "gnd1",
                &["data", "idx"],
                &["y"],
                &[enc_attr_i64("batch_dims", 1)],
            )],
        );
        let gnd1_mod = import_onnx_proto_bytes(&gnd1_model).expect("import GatherND b=1");
        assert!(gnd1_mod.verify_strict().is_ok());

        // 5. OneHot
        let oh_model = enc_model(
            "one_hot",
            &[enc_value_info("idx", 7, &[2, 3])],
            &[enc_value_info("y", 1, &[2, 3, 5])],
            &[
                enc_tensor_i64("depth", &[], &[5]),
                enc_tensor_f32("vals", &[2], &[0.0, 1.0]),
            ],
            &[enc_node(
                "OneHot",
                "oh0",
                &["idx", "depth", "vals"],
                &["y"],
                &[enc_attr_i64("axis", -1)],
            )],
        );
        let oh_mod = import_onnx_proto_bytes(&oh_model).expect("import OneHot");
        assert!(oh_mod.verify_strict().is_ok());

        // 6. CumSum (forward + exclusive reverse)
        let cs_model = enc_model(
            "cumsum_test",
            &[enc_value_info("x", 1, &[2, 4])],
            &[
                enc_value_info("y0", 1, &[2, 4]),
                enc_value_info("y1", 1, &[2, 4]),
            ],
            &[enc_tensor_i64("ax", &[], &[1])],
            &[
                enc_node("CumSum", "cs0", &["x", "ax"], &["y0"], &[]),
                enc_node(
                    "CumSum",
                    "cs1",
                    &["x", "ax"],
                    &["y1"],
                    &[enc_attr_i64("exclusive", 1), enc_attr_i64("reverse", 1)],
                ),
            ],
        );
        let cs_mod = import_onnx_proto_bytes(&cs_model).expect("import CumSum");
        assert!(cs_mod.verify_strict().is_ok());

        // 7. NonZero fails with clear diagnostic
        let nz_model = enc_model(
            "nonzero_test",
            &[enc_value_info("x", 1, &[2, 4])],
            &[enc_value_info("y", 7, &[2, -1])],
            &[],
            &[enc_node("NonZero", "nz0", &["x"], &["y"], &[])],
        );
        let err = import_onnx_proto_bytes(&nz_model).expect_err("NonZero must fail cleanly");
        assert!(
            err.to_string().contains("NonZero") && err.to_string().contains("dynamic"),
            "unexpected NonZero error: {err}"
        );
    }

    #[test]
    fn test_scatter_elements_and_scatter_nd() {
        let se_model = enc_model(
            "scatter_elements",
            &[
                enc_value_info("data", 1, &[3, 4]),
                enc_value_info("idx", 7, &[3, 2]),
                enc_value_info("upd", 1, &[3, 2]),
            ],
            &[enc_value_info("y", 1, &[3, 4])],
            &[],
            &[enc_node(
                "ScatterElements",
                "se0",
                &["data", "idx", "upd"],
                &["y"],
                &[enc_attr_i64("axis", 1), enc_attr_str("reduction", "add")],
            )],
        );
        let se_mod = import_onnx_proto_bytes(&se_model).expect("import ScatterElements");
        assert!(se_mod.verify_strict().is_ok());
        assert!(crate::print_mlir(&se_mod).contains("stablehlo.scatter"));

        let snd_model = enc_model(
            "scatter_nd",
            &[
                enc_value_info("data", 1, &[2, 3, 4]),
                enc_value_info("idx", 7, &[5, 2]),
                enc_value_info("upd", 1, &[5, 4]),
            ],
            &[enc_value_info("y", 1, &[2, 3, 4])],
            &[],
            &[enc_node(
                "ScatterND",
                "snd0",
                &["data", "idx", "upd"],
                &["y"],
                &[enc_attr_str("reduction", "max")],
            )],
        );
        let snd_mod = import_onnx_proto_bytes(&snd_model).expect("import ScatterND");
        assert!(snd_mod.verify_strict().is_ok());
        assert!(crate::print_mlir(&snd_mod).contains("stablehlo.scatter"));
    }

    #[test]
    fn test_generalized_einsum_3d_4d_and_transposes() {
        // 4D batched attention: bhid,bhjd->bhij and bhij,bhjd->bhid
        let attn_model = enc_model(
            "einsum_attn",
            &[
                enc_value_info("q", 1, &[2, 4, 8, 16]),
                enc_value_info("k", 1, &[2, 4, 8, 16]),
                enc_value_info("v", 1, &[2, 4, 8, 16]),
            ],
            &[enc_value_info("out", 1, &[2, 4, 8, 16])],
            &[],
            &[
                enc_node(
                    "Einsum",
                    "e0",
                    &["q", "k"],
                    &["scores"],
                    &[enc_attr_str("equation", "bhid,bhjd->bhij")],
                ),
                enc_node(
                    "Einsum",
                    "e1",
                    &["scores", "v"],
                    &["out"],
                    &[enc_attr_str("equation", "bhij,bhjd->bhid")],
                ),
            ],
        );
        let attn_mod = import_onnx_proto_bytes(&attn_model).expect("import 4D Einsum attention");
        assert!(attn_mod.verify_strict().is_ok());

        // 3D batched contraction with output permutation + multi-axis transpose + ellipsis
        let misc_model = enc_model(
            "einsum_misc",
            &[
                enc_value_info("a", 1, &[2, 3, 4]),
                enc_value_info("b", 1, &[2, 4, 5]),
            ],
            &[
                enc_value_info("c", 1, &[3, 5, 2]),
                enc_value_info("t", 1, &[4, 2, 3]),
                enc_value_info("el", 1, &[2, 3, 5]),
            ],
            &[],
            &[
                enc_node(
                    "Einsum",
                    "e2",
                    &["a", "b"],
                    &["c"],
                    &[enc_attr_str("equation", "bij,bjk->ikb")],
                ),
                enc_node(
                    "Einsum",
                    "e3",
                    &["a"],
                    &["t"],
                    &[enc_attr_str("equation", "bij->jbi")],
                ),
                enc_node(
                    "Einsum",
                    "e4",
                    &["a", "b"],
                    &["el"],
                    &[enc_attr_str("equation", "...ij,...jk->...ik")],
                ),
            ],
        );
        let misc_mod = import_onnx_proto_bytes(&misc_model).expect("import 3D/transpose Einsum");
        assert!(misc_mod.verify_strict().is_ok());
    }

    #[test]
    fn test_resize_cubic_axes_antialias_and_aspect_ratio_policy() {
        // 1. Cubic interpolation with opset-18 axes=[2, 3]
        let cubic_axes_model = enc_model(
            "resize_cubic_axes",
            &[enc_value_info("x", 1, &[1, 3, 4, 4])],
            &[enc_value_info("y", 1, &[1, 3, 8, 8])],
            &[enc_tensor_f32("scales", &[2], &[2.0, 2.0])],
            &[enc_node(
                "Resize",
                "r0",
                &["x", "", "scales"],
                &["y"],
                &[
                    enc_attr_str("mode", "cubic"),
                    enc_attr_ints("axes", &[2, 3]),
                    enc_attr_f32("cubic_coeff_a", -0.5),
                ],
            )],
        );
        let m0 = import_onnx_proto_bytes(&cubic_axes_model).expect("import cubic Resize with axes");
        assert!(m0.verify_strict().is_ok());

        // 2. Antialias=1 downsampling with linear and cubic modes
        let aa_model = enc_model(
            "resize_aa",
            &[enc_value_info("x", 1, &[1, 2, 8, 8])],
            &[
                enc_value_info("y_lin", 1, &[1, 2, 4, 4]),
                enc_value_info("y_cub", 1, &[1, 2, 4, 4]),
            ],
            &[enc_tensor_f32("sc", &[2], &[0.5, 0.5])],
            &[
                enc_node(
                    "Resize",
                    "r1",
                    &["x", "", "sc"],
                    &["y_lin"],
                    &[
                        enc_attr_str("mode", "linear"),
                        enc_attr_ints("axes", &[-2, -1]),
                        enc_attr_i64("antialias", 1),
                    ],
                ),
                enc_node(
                    "Resize",
                    "r2",
                    &["x", "", "sc"],
                    &["y_cub"],
                    &[
                        enc_attr_str("mode", "cubic"),
                        enc_attr_ints("axes", &[2, 3]),
                        enc_attr_i64("antialias", 1),
                    ],
                ),
            ],
        );
        let m1 = import_onnx_proto_bytes(&aa_model).expect("import antialias Resize");
        assert!(m1.verify_strict().is_ok());

        // 3. keep_aspect_ratio_policy = "not_larger" and "not_smaller"
        // Input [1, 1, 4, 8], target sizes=[8, 8] on axes=[2, 3]:
        // - not_larger: scale=min(2.0, 1.0)=1.0 -> [1, 1, 4, 8]
        // - not_smaller: scale=max(2.0, 1.0)=2.0 -> [1, 1, 8, 16]
        let aspect_model = enc_model(
            "resize_aspect",
            &[enc_value_info("x", 1, &[1, 1, 4, 8])],
            &[
                enc_value_info("y_nl", 1, &[1, 1, 4, 8]),
                enc_value_info("y_ns", 1, &[1, 1, 8, 16]),
            ],
            &[enc_tensor_i64("sizes", &[2], &[8, 8])],
            &[
                enc_node(
                    "Resize",
                    "r3",
                    &["x", "", "", "sizes"],
                    &["y_nl"],
                    &[
                        enc_attr_str("mode", "linear"),
                        enc_attr_ints("axes", &[2, 3]),
                        enc_attr_str("keep_aspect_ratio_policy", "not_larger"),
                    ],
                ),
                enc_node(
                    "Resize",
                    "r4",
                    &["x", "", "", "sizes"],
                    &["y_ns"],
                    &[
                        enc_attr_str("mode", "linear"),
                        enc_attr_ints("axes", &[2, 3]),
                        enc_attr_str("keep_aspect_ratio_policy", "not_smaller"),
                    ],
                ),
            ],
        );
        let m2 = import_onnx_proto_bytes(&aspect_model).expect("import aspect-policy Resize");
        assert!(m2.verify_strict().is_ok());
    }

    #[test]
    fn test_recurrent_layers_lstm_gru_rnn() {
        // 1. Bidirectional LSTM with bias, initial_h, initial_c, peepholes
        let lstm_model = enc_model(
            "lstm_bidir",
            &[enc_value_info("x", 1, &[5, 2, 4])],
            &[
                enc_value_info("y", 1, &[5, 2, 2, 6]),
                enc_value_info("yh", 1, &[2, 2, 6]),
                enc_value_info("yc", 1, &[2, 2, 6]),
            ],
            &[
                enc_tensor_f32("w", &[2, 24, 4], &[0.1; 192]),
                enc_tensor_f32("r", &[2, 24, 6], &[0.1; 288]),
                enc_tensor_f32("b", &[2, 48], &[0.0; 96]),
                enc_tensor_f32("h0", &[2, 2, 6], &[0.0; 24]),
                enc_tensor_f32("c0", &[2, 2, 6], &[0.0; 24]),
                enc_tensor_f32("p", &[2, 18], &[0.01; 36]),
            ],
            &[enc_node(
                "LSTM",
                "lstm0",
                &["x", "w", "r", "b", "", "h0", "c0", "p"],
                &["y", "yh", "yc"],
                &[
                    enc_attr_i64("hidden_size", 6),
                    enc_attr_str("direction", "bidirectional"),
                ],
            )],
        );
        let lstm_mod = import_onnx_proto_bytes(&lstm_model).expect("import bidirectional LSTM");
        assert!(lstm_mod.verify_strict().is_ok());
        assert!(crate::print_mlir(&lstm_mod).contains("stablehlo.while"));

        // 2. GRU with linear_before_reset=0 and linear_before_reset=1
        for lbr in [0i64, 1i64] {
            let gru_model = enc_model(
                "gru_test",
                &[enc_value_info("x", 1, &[4, 2, 3])],
                &[
                    enc_value_info("y", 1, &[4, 1, 2, 5]),
                    enc_value_info("yh", 1, &[1, 2, 5]),
                ],
                &[
                    enc_tensor_f32("w", &[1, 15, 3], &[0.1; 45]),
                    enc_tensor_f32("r", &[1, 15, 5], &[0.1; 75]),
                    enc_tensor_f32("b", &[1, 30], &[0.0; 30]),
                ],
                &[enc_node(
                    "GRU",
                    "gru0",
                    &["x", "w", "r", "b"],
                    &["y", "yh"],
                    &[
                        enc_attr_i64("hidden_size", 5),
                        enc_attr_i64("linear_before_reset", lbr),
                        enc_attr_str("direction", "reverse"),
                    ],
                )],
            );
            let gru_mod = import_onnx_proto_bytes(&gru_model).expect("import GRU");
            assert!(gru_mod.verify_strict().is_ok());
        }

        // 3. RNN with layout=1 (batch-first) and sequence_lens
        let rnn_model = enc_model(
            "rnn_layout1",
            &[enc_value_info("x", 1, &[2, 4, 3])],
            &[
                enc_value_info("y", 1, &[2, 4, 1, 5]),
                enc_value_info("yh", 1, &[2, 1, 5]),
            ],
            &[
                enc_tensor_f32("w", &[1, 5, 3], &[0.1; 15]),
                enc_tensor_f32("r", &[1, 5, 5], &[0.1; 25]),
                enc_tensor_f32("b", &[1, 10], &[0.0; 10]),
                enc_tensor_i64("sl", &[2], &[4, 2]),
            ],
            &[enc_node(
                "RNN",
                "rnn0",
                &["x", "w", "r", "b", "sl"],
                &["y", "yh"],
                &[enc_attr_i64("hidden_size", 5), enc_attr_i64("layout", 1)],
            )],
        );
        let rnn_mod = import_onnx_proto_bytes(&rnn_model).expect("import RNN layout=1");
        assert!(rnn_mod.verify_strict().is_ok());
        // Padded timesteps (t >= sequence_lens[b]) must be zero-masked in Y.
        let rnn_mlir = crate::print_mlir(&rnn_mod);
        assert!(
            rnn_mlir.contains("rnn_ymask"),
            "expected Y zero-masking select for sequence_lens in RNN MLIR"
        );
    }

    #[test]
    fn test_pr289_hardening_guards() {
        // 1. Resize antialias tap cap
        let aa_huge = enc_model(
            "resize_aa_cap",
            &[enc_value_info("x", 1, &[1, 1, 256, 256])],
            &[enc_value_info("y", 1, &[1, 1, 2, 2])],
            &[enc_tensor_f32("scales", &[4], &[1.0, 1.0, 0.01, 0.01])],
            &[enc_node(
                "Resize",
                "rsz_huge",
                &["x", "", "scales"],
                &["y"],
                &[enc_attr_str("mode", "linear"), enc_attr_i64("antialias", 1)],
            )],
        );
        let aa_err = import_onnx_proto_bytes(&aa_huge)
            .expect_err("oversized antialias kernel must fail")
            .to_string();
        assert!(
            aa_err.contains("MAX_RESIZE_ANTIALIAS_TAPS"),
            "unexpected aa_err: {aa_err}"
        );

        // 2. Einsum >10 ellipsis dims and mismatched ellipsis ranks (right-aligned)
        let shape_a: Vec<i64> = vec![1; 11].into_iter().chain([2, 3]).collect();
        let shape_b: Vec<i64> = vec![1; 9].into_iter().chain([3, 4]).collect();
        let shape_y: Vec<i64> = vec![1; 11].into_iter().chain([2, 4]).collect();
        let ein_big = enc_model(
            "einsum_ellipsis_11",
            &[
                enc_value_info("a", 1, &shape_a),
                enc_value_info("b", 1, &shape_b),
            ],
            &[enc_value_info("y", 1, &shape_y)],
            &[],
            &[enc_node(
                "Einsum",
                "ein0",
                &["a", "b"],
                &["y"],
                &[enc_attr_str("equation", "...ij,...jk->...ik")],
            )],
        );
        let ein_mod = import_onnx_proto_bytes(&ein_big).expect("import >10-dim ellipsis Einsum");
        assert!(ein_mod.verify_strict().is_ok());

        // 3. Out-of-bounds axis rejection across new ops
        let bad_lsm = enc_model(
            "bad_lsm",
            &[enc_value_info("x", 1, &[2, 3])],
            &[enc_value_info("y", 1, &[2, 3])],
            &[],
            &[enc_node(
                "LogSoftmax",
                "lsm0",
                &["x"],
                &["y"],
                &[enc_attr_i64("axis", 5)],
            )],
        );
        assert!(
            import_onnx_proto_bytes(&bad_lsm)
                .unwrap_err()
                .to_string()
                .contains("out of bounds")
        );

        let bad_oh = enc_model(
            "bad_oh",
            &[enc_value_info("idx", 7, &[2])],
            &[enc_value_info("y", 1, &[2, 3])],
            &[
                enc_tensor_i64("depth", &[], &[3]),
                enc_tensor_f32("vals", &[2], &[0.0, 1.0]),
            ],
            &[enc_node(
                "OneHot",
                "oh0",
                &["idx", "depth", "vals"],
                &["y"],
                &[enc_attr_i64("axis", 3)],
            )],
        );
        assert!(
            import_onnx_proto_bytes(&bad_oh)
                .unwrap_err()
                .to_string()
                .contains("out of bounds")
        );

        // 4. Symbolic/dynamic normalized axis rejected in RMSNormalization
        let enc_sym_vi = |name: &str| {
            let mut dim_p = Vec::new();
            pb_str(&mut dim_p, 2, "N");
            let mut dim_s = Vec::new();
            pb_i64(&mut dim_s, 1, 4);
            let mut shape = Vec::new();
            pb_bytes(&mut shape, 1, &dim_s);
            pb_bytes(&mut shape, 1, &dim_p);
            let mut tt = Vec::new();
            pb_i64(&mut tt, 1, 1);
            pb_bytes(&mut tt, 2, &shape);
            let mut ty = Vec::new();
            pb_bytes(&mut ty, 1, &tt);
            let mut vi = Vec::new();
            pb_str(&mut vi, 1, name);
            pb_bytes(&mut vi, 2, &ty);
            vi
        };
        let bad_rms = enc_model(
            "bad_rms_sym",
            &[enc_sym_vi("x")],
            &[enc_sym_vi("y")],
            &[enc_tensor_f32("scale", &[4], &[1.0; 4])],
            &[enc_node(
                "RMSNormalization",
                "rms0",
                &["x", "scale"],
                &["y"],
                &[enc_attr_i64("axis", -1)],
            )],
        );
        assert!(
            import_onnx_proto_bytes(&bad_rms)
                .unwrap_err()
                .to_string()
                .contains("static positive normalized axis")
        );

        // 5. Unsupported RNN attribute rejected
        let bad_rnn = enc_model(
            "bad_rnn_clip",
            &[enc_value_info("x", 1, &[2, 1, 3])],
            &[enc_value_info("y", 1, &[2, 1, 1, 4])],
            &[
                enc_tensor_f32("w", &[1, 4, 3], &[0.1; 12]),
                enc_tensor_f32("r", &[1, 4, 4], &[0.1; 16]),
            ],
            &[enc_node(
                "RNN",
                "rnn_clip",
                &["x", "w", "r"],
                &["y"],
                &[
                    enc_attr_i64("hidden_size", 4),
                    enc_attr_i64("input_forget", 1),
                ],
            )],
        );
        assert!(
            import_onnx_proto_bytes(&bad_rnn)
                .unwrap_err()
                .to_string()
                .contains("input_forget")
        );

        // 6. GatherND batch dims mismatch rejected
        let bad_gnd = enc_model(
            "bad_gnd",
            &[
                enc_value_info("d", 1, &[2, 4, 3]),
                enc_value_info("i", 7, &[3, 1]),
            ],
            &[enc_value_info("y", 1, &[2, 3])],
            &[],
            &[enc_node(
                "GatherND",
                "gnd0",
                &["d", "i"],
                &["y"],
                &[enc_attr_i64("batch_dims", 1)],
            )],
        );
        assert!(
            import_onnx_proto_bytes(&bad_gnd)
                .unwrap_err()
                .to_string()
                .contains("batch dims mismatch")
        );
    }

    #[test]
    fn test_softmax_log_softmax_constants_and_initializers() {
        let vi = enc_value_info;
        let nd = enc_node;
        let sm = enc_model(
            "sm_and_lsm",
            &[vi("x", 1, &[2, 3])],
            &[vi("y_sm", 1, &[2, 3]), vi("y_lsm", 1, &[2, 3])],
            &[],
            &[
                nd(
                    "Softmax",
                    "s0",
                    &["x"],
                    &["y_sm"],
                    &[enc_attr_i64("axis", -1)],
                ),
                nd(
                    "LogSoftmax",
                    "ls0",
                    &["x"],
                    &["y_lsm"],
                    &[enc_attr_i64("axis", -1)],
                ),
            ],
        );
        let sm_mod = import_onnx_proto_bytes(&sm).expect("Softmax/LogSoftmax import");
        assert!(sm_mod.verify_strict().is_ok());
        let sm_mlir = crate::print_mlir(&sm_mod);
        assert!(sm_mlir.contains("%sm_max_") && sm_mlir.contains("stablehlo.divide"));
        assert!(sm_mlir.contains("%lsm_log_") && sm_mlir.contains("%lsm_bc_"));
        for op in ["Softmax", "LogSoftmax"] {
            let bad = enc_model(
                "r0",
                &[vi("x", 1, &[])],
                &[vi("y", 1, &[])],
                &[],
                &[nd(op, "n0", &["x"], &["y"], &[])],
            );
            let msg = import_onnx_proto_bytes(&bad).unwrap_err().to_string();
            assert!(msg.contains(&format!("ONNX {op} node 0 requires rank >= 1")));
        }

        let (mut fs_a, mut sub_g) = (Vec::new(), Vec::new());
        pb_str(&mut fs_a, 1, "value_floats");
        pb_f32(&mut fs_a, 7, 1.5);
        pb_f32(&mut fs_a, 7, 2.5);
        pb_i64(&mut fs_a, 20, 6);
        pb_str(&mut sub_g, 2, "sub");
        pb_bytes(&mut sub_g, 5, &enc_tensor_f32("sub_w", &[2], &[3.0, 4.0]));
        pb_bytes(&mut sub_g, 12, &vi("sub_w", 1, &[2]));
        let enc_g = |n: &str| {
            let mut a = Vec::new();
            pb_str(&mut a, 1, n);
            pb_bytes(&mut a, 6, &sub_g);
            a
        };
        let outs = [
            vi("c_t", 1, &[2]),
            vi("c_f", 1, &[]),
            vi("c_i", 7, &[]),
            vi("c_is", 7, &[2]),
            vi("c_fs", 1, &[2]),
            vi("top_w", 1, &[2]),
            vi("if_out", 1, &[2]),
        ];
        let nodes = [
            nd(
                "Constant",
                "k0",
                &[],
                &["c_t"],
                &[enc_attr_tensor(
                    "value",
                    &enc_tensor_f32("", &[2], &[1.0, 2.0]),
                )],
            ),
            nd(
                "Constant",
                "k1",
                &[],
                &["c_f"],
                &[enc_attr_f32("value_float", 2.0)],
            ),
            nd(
                "Constant",
                "k2",
                &[],
                &["c_i"],
                &[enc_attr_i64("value_int", 7)],
            ),
            nd(
                "Constant",
                "k3",
                &[],
                &["c_is"],
                &[enc_attr_ints("value_ints", &[3, 4])],
            ),
            nd("Constant", "k4", &[], &["c_fs"], &[fs_a]),
            nd(
                "If",
                "if0",
                &["cond"],
                &["if_out"],
                &[enc_g("then_branch"), enc_g("else_branch")],
            ),
        ];
        let bytes = enc_model(
            "ci",
            &[vi("cond", 9, &[])],
            &outs,
            &[enc_tensor_f32("top_w", &[2], &[0.5, 1.5])],
            &nodes,
        );
        let module = import_onnx_proto_bytes(&bytes).expect("Constant & init import");
        assert!(module.verify_strict().is_ok());
        for key in ["c_t", "c_f", "c_i", "c_is", "c_fs", "top_w", "sub_w"] {
            assert!(module.tensor_store.get(key).is_some(), "missing `{key}`");
        }
    }
}
