//! Typed Tensor-to-Loop IR Lowering (`lower_to_loop_ir`, `try_lower_to_loop_ir`,
//! `TensorToLoopTranslator`).

use crate::codegen::{
    MAX_INLINE_CONST_ELEMS, STACK_ARENA_MAX_ELEMS, TargetConfig, build_memory_plan,
    compute_strides, conv2d_params, matmul_dims_ex, sanitize_comment, sanitize_ident,
    sanitize_label, scatter_update_kind, splat_f32_attr, tensor_len, tensor_shape_dims,
    value_ident,
};
use crate::ir::{
    Attribute, BinaryLoopOp, CmpLoopOp, ConstFillValues, DType, IndexExpr, LoopCond, LoopDType,
    LoopExpr, LoopKernel, LoopModule, LoopStmt, Module, Operation, ParsedDenseF32, Payload,
    TensorBacking, Translator, UnaryLoopOp, ValueId, parse_dense_f32_literal_lazy,
};
use anyhow::{Result, bail};
use indexmap::IndexMap;
use std::collections::HashMap;
use std::sync::Arc;

/// Lowers a tensor-level CastForge [`Module`] into a typed progressive [`LoopModule`], falling
/// back gracefully on opaque or external placeholder operations for non-strict inspection.
pub fn lower_to_loop_ir(module: &Module, base_config: &TargetConfig) -> LoopModule {
    lower_to_loop_ir_inner(module, base_config, false).unwrap_or_else(|_| LoopModule {
        name: module
            .name
            .clone()
            .unwrap_or_else(|| "castforge_module".to_string()),
        kernels: Vec::new(),
    })
}

/// Strictly lowers a tensor-level CastForge [`Module`] into a typed progressive [`LoopModule`],
/// returning an explicit error on any unsupported op, unresolved external weight resource, or
/// oversized non-splat inline constant.
pub fn try_lower_to_loop_ir(module: &Module, base_config: &TargetConfig) -> Result<LoopModule> {
    crate::codegen::ensure_static_tensor_shapes(module, "Loop IR")?;
    lower_to_loop_ir_inner(module, base_config, true)
}

/// Non-strictly lowers a tensor-level CastForge [`Module`] into a [`LoopModule`], preserving
/// graceful fallbacks for opaque ops and symbolic placeholders while surfacing weight resolution
/// and I/O errors.
#[cfg(any(feature = "cli", test))]
pub(crate) fn try_lower_to_loop_ir_nonstrict(
    module: &Module,
    base_config: &TargetConfig,
) -> Result<LoopModule> {
    lower_to_loop_ir_inner(module, base_config, false)
}

fn lower_to_loop_ir_inner(
    module: &Module,
    base_config: &TargetConfig,
    strict: bool,
) -> Result<LoopModule> {
    let mem_plan = build_memory_plan(module);
    let mod_name = module
        .name
        .clone()
        .unwrap_or_else(|| "castforge_module".to_string());
    let mut kernels = Vec::new();
    let mut scalar_id = 0usize;

    for fn_op_id in module.functions() {
        let fn_op = &module.ops[fn_op_id];
        let fn_config = base_config.with_op_attributes(fn_op);
        let fn_name = sanitize_ident(
            fn_op
                .attributes
                .get("sym_name")
                .and_then(|a| a.as_str())
                .unwrap_or("forward"),
        );
        let is_private = fn_op
            .attributes
            .get("sym_visibility")
            .and_then(|a| a.as_str())
            .is_some_and(|v| v == "private");
        let Some(&reg_id) = fn_op.regions.first() else {
            continue;
        };
        let Some(&blk_id) = module.regions[reg_id].blocks.first() else {
            continue;
        };
        let block = &module.blocks[blk_id];

        let mut names: HashMap<ValueId, String> = HashMap::new();
        let mut buffer_dtypes: IndexMap<String, LoopDType> = IndexMap::new();
        let mut counter = 0usize;
        let mut params = Vec::new();
        for &arg_id in &block.arguments {
            let name = value_ident(module, arg_id, &mut names, &mut counter);
            let len = tensor_len(module, arg_id);
            let dt = module.values[arg_id]
                .ty
                .as_tensor()
                .map(|t| LoopDType::from_ir_dtype(&t.dtype))
                .unwrap_or(LoopDType::F32);
            if dt != LoopDType::F32 {
                buffer_dtypes.insert(name.clone(), dt);
            }
            params.push((name, len));
        }

        let mut body = Vec::new();
        let mut arena_offsets: IndexMap<String, usize> = IndexMap::new();
        let mut max_arena_end = 0usize;
        body.push(LoopStmt::Comment(format!(
            "MemoryPlan: arena_workspace_bytes={} (f32_len={}, slots={}, saved_bytes={})",
            mem_plan.arena_workspace_bytes,
            mem_plan.arena_f32_len(),
            mem_plan.reusable_slot_count,
            mem_plan.saved_activation_bytes()
        )));
        let mut outputs: Vec<(String, usize)> = Vec::new();

        for &op_id in &block.ops {
            let op = &module.ops[op_id];
            if op.is_op("func", "return") || op.is_op("stablehlo", "return") {
                for &ret_val in &op.operands {
                    let r_name = value_ident(module, ret_val, &mut names, &mut counter);
                    let r_len = tensor_len(module, ret_val);
                    let r_dt = module.values[ret_val]
                        .ty
                        .as_tensor()
                        .map(|t| LoopDType::from_ir_dtype(&t.dtype))
                        .unwrap_or(LoopDType::F32);
                    let aliases_param_or_output = params.iter().any(|(p, _)| p == &r_name)
                        || outputs.iter().any(|(o, _)| o == &r_name);
                    if aliases_param_or_output {
                        let mut out_buf = "out".to_string();
                        let mut suffix = 0usize;
                        while params.iter().any(|(p, _)| p == &out_buf)
                            || outputs.iter().any(|(o, _)| o == &out_buf)
                            || names.values().any(|n| n == &out_buf)
                        {
                            suffix += 1;
                            out_buf = format!("out_{suffix}");
                        }
                        if r_dt != LoopDType::F32 {
                            buffer_dtypes.insert(out_buf.clone(), r_dt);
                        }
                        body.push(par_vec_for(
                            "idx",
                            r_len,
                            &fn_config,
                            vec![LoopStmt::Assign {
                                dst: out_buf.clone(),
                                index: IndexExpr::var("idx"),
                                expr: LoopExpr::load(r_name, IndexExpr::var("idx")),
                            }],
                        ));
                        outputs.push((out_buf, r_len));
                    } else {
                        if r_dt != LoopDType::F32 {
                            buffer_dtypes.insert(r_name.clone(), r_dt);
                        }
                        outputs.push((r_name, r_len));
                    }
                }
                continue;
            }
            let Some(&res_val) = op.results.first() else {
                continue;
            };
            let dst = value_ident(module, res_val, &mut names, &mut counter);
            let len = tensor_len(module, res_val);
            let dst_dtype = module.values[res_val]
                .ty
                .as_tensor()
                .map(|t| LoopDType::from_ir_dtype(&t.dtype))
                .unwrap_or(LoopDType::F32);
            if dst_dtype != LoopDType::F32 {
                buffer_dtypes.insert(dst.clone(), dst_dtype);
            }
            let res_dims = module.values[res_val]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![len]);
            let cfg = fn_config.with_op_attributes(op);

            if let Some(alloc) = mem_plan.allocation_for(res_val) {
                if let (Some(slot), Some(off)) = (alloc.arena_slot, alloc.arena_offset) {
                    let f32_off = off / 4;
                    body.push(LoopStmt::Comment(format!(
                        "Arena bind {dst} -> slot #{slot} (byte_offset={off}, f32_offset={f32_off})"
                    )));
                    if dst_dtype == LoopDType::F32 {
                        arena_offsets.insert(dst.clone(), f32_off);
                        max_arena_end = max_arena_end.max(f32_off + len.max(1));
                    }
                } else if let Some(inpl) = alloc.inplace_from {
                    let inpl_name = value_ident(module, inpl, &mut names, &mut counter);
                    body.push(LoopStmt::Comment(format!(
                        "In-place buffer alias {dst} -> {inpl_name}"
                    )));
                }
            }

            body.push(LoopStmt::Alloc {
                name: dst.clone(),
                len,
            });
            push_op_metadata_comments(&mut body, op);

            let is_profiled = op
                .attributes
                .get("castforge.profiled")
                .is_some_and(|a| matches!(a, Attribute::Bool(true)));
            if is_profiled {
                let name = sanitize_comment(&op.name.to_string());
                body.push(LoopStmt::Comment(format!("PROF_PUSH:{name}")));
            }

            let (dialect, op_name) = effective_op_name(op);
            let mut ctx = LowerCtx {
                module,
                op,
                dst: &dst,
                dst_dtype,
                len,
                res_dims: &res_dims,
                cfg: &cfg,
                names: &mut names,
                buffer_dtypes: &mut buffer_dtypes,
                counter: &mut counter,
                scalar_id: &mut scalar_id,
                strict,
            };
            lower_single_op(&mut ctx, dialect, op_name, &mut body)?;

            if is_profiled {
                let name = sanitize_comment(&op.name.to_string());
                body.push(LoopStmt::Comment(format!("PROF_POP:{name}")));
            }
        }

        if outputs.is_empty() {
            outputs.push(("out".to_string(), 1usize));
        }
        for (out_name, _) in &outputs {
            arena_offsets.shift_remove(out_name);
        }
        for stmt in &body {
            if let LoopStmt::Call { args, dst, .. } = stmt {
                arena_offsets.shift_remove(dst);
                for a in args {
                    arena_offsets.shift_remove(a);
                }
            }
        }
        let arena_len = if arena_offsets.is_empty() {
            0
        } else {
            max_arena_end.max(mem_plan.total_activation_bytes / 4)
        };
        kernels.push(LoopKernel {
            name: fn_name,
            params,
            outputs,
            is_private,
            buffer_dtypes,
            arena_len,
            arena_offsets,
            body,
        });
    }

    Ok(LoopModule {
        name: mod_name,
        kernels,
    })
}

struct LowerCtx<'a> {
    module: &'a Module,
    op: &'a Operation,
    dst: &'a str,
    dst_dtype: LoopDType,
    len: usize,
    res_dims: &'a [usize],
    cfg: &'a TargetConfig,
    names: &'a mut HashMap<ValueId, String>,
    buffer_dtypes: &'a mut IndexMap<String, LoopDType>,
    counter: &'a mut usize,
    scalar_id: &'a mut usize,
    strict: bool,
}

impl<'a> LowerCtx<'a> {
    fn ident(&mut self, val: ValueId) -> String {
        value_ident(self.module, val, self.names, self.counter)
    }

    fn fresh_scalar(&mut self, prefix: &str) -> String {
        let id = *self.scalar_id;
        *self.scalar_id += 1;
        format!("{prefix}_{id}")
    }

    fn dims_of(&self, val: ValueId) -> Vec<usize> {
        self.module.values[val]
            .ty
            .as_tensor()
            .map(tensor_shape_dims)
            .unwrap_or_else(|| vec![tensor_len(self.module, val)])
    }
}

fn effective_op_name(op: &Operation) -> (&str, &str) {
    if op.is_op("stablehlo", "composite")
        && let Some((d, n)) = op
            .attributes
            .get("name")
            .and_then(|a| a.as_str())
            .and_then(|s| s.split_once('.'))
    {
        return (d, n);
    }
    (op.name.dialect.as_str(), op.name.name.as_str())
}

fn push_op_metadata_comments(body: &mut Vec<LoopStmt>, op: &Operation) {
    if op
        .attributes
        .get("castforge.paged_attention")
        .is_some_and(|a| matches!(a, Attribute::Bool(true)))
    {
        let blk_sz = match op.attributes.get("castforge.page_block_size") {
            Some(Attribute::Int(b)) => *b,
            _ => 16,
        };
        body.push(LoopStmt::Comment(format!(
            "PagedAttention KV block-table addressing (page_block_size={blk_sz})"
        )));
    }
    if op
        .attributes
        .get("castforge.zero_copy_concat")
        .is_some_and(|a| matches!(a, Attribute::Bool(true)))
    {
        body.push(LoopStmt::Comment(
            "Zero-copy destination-passing concatenate".to_string(),
        ));
    }
    if let Some(scheme) = op
        .attributes
        .get("castforge.quant_scheme")
        .and_then(|a| a.as_str())
    {
        let scheme = sanitize_comment(scheme);
        body.push(LoopStmt::Comment(format!(
            "Groupwise quantized weight ({scheme})"
        )));
    }
    if let Some(prov) = op
        .attributes
        .get("castforge.provenance")
        .and_then(|a| a.as_str())
    {
        let prov = sanitize_comment(prov);
        body.push(LoopStmt::Comment(format!("Provenance: {prov}")));
    }
    if let Some(acc_dt) = op
        .attributes
        .get("castforge.accumulator_dtype")
        .and_then(|a| a.as_str())
    {
        let acc_dt = sanitize_comment(acc_dt);
        let down = sanitize_comment(
            op.attributes
                .get("castforge.epilogue_downcast")
                .and_then(|a| a.as_str())
                .unwrap_or("none"),
        );
        body.push(LoopStmt::Comment(format!(
            "Mixed-precision accumulator ({acc_dt}, epilogue downcast -> {down})"
        )));
    }
}

fn apply_prologue_op(op: &Operation, expr: LoopExpr) -> LoopExpr {
    match op
        .attributes
        .get("castforge.prologue_op")
        .and_then(|a| a.as_str())
    {
        Some("negate") => LoopExpr::unary(UnaryLoopOp::Neg, expr),
        Some("abs") => LoopExpr::unary(UnaryLoopOp::Abs, expr),
        Some("tanh") => LoopExpr::unary(UnaryLoopOp::Tanh, expr),
        Some("exponential") => LoopExpr::unary(UnaryLoopOp::Exp, expr),
        Some("log") => LoopExpr::unary(UnaryLoopOp::Log, expr),
        Some("sqrt") => LoopExpr::unary(UnaryLoopOp::Sqrt, expr),
        Some("rsqrt") => LoopExpr::unary(UnaryLoopOp::Rsqrt, expr),
        Some("logistic") => LoopExpr::unary(UnaryLoopOp::Logistic, expr),
        Some("round_nearest_even") => LoopExpr::unary(UnaryLoopOp::RoundNearestEven, expr),
        _ => expr,
    }
}

fn seq_for(var: &str, upper: usize, body: Vec<LoopStmt>) -> LoopStmt {
    par_for(var, upper, false, body)
}

fn par_for(var: &str, upper: usize, parallel: bool, body: Vec<LoopStmt>) -> LoopStmt {
    LoopStmt::For {
        var: var.to_string(),
        lower: 0,
        upper,
        step: 1,
        parallel,
        vectorized: false,
        unroll: 1,
        body,
    }
}

fn vec_for(var: &str, upper: usize, cfg: &TargetConfig, body: Vec<LoopStmt>) -> LoopStmt {
    LoopStmt::For {
        var: var.to_string(),
        lower: 0,
        upper,
        step: 1,
        parallel: false,
        vectorized: cfg.vectorize,
        unroll: cfg.unroll_factor,
        body,
    }
}

fn par_vec_for(var: &str, upper: usize, cfg: &TargetConfig, body: Vec<LoopStmt>) -> LoopStmt {
    LoopStmt::For {
        var: var.to_string(),
        lower: 0,
        upper,
        step: 1,
        parallel: cfg.parallel,
        vectorized: cfg.vectorize,
        unroll: cfg.unroll_factor,
        body,
    }
}

fn vec_col_assign_for(
    ctx: &LowerCtx<'_>,
    cols: usize,
    index: IndexExpr,
    expr: LoopExpr,
) -> LoopStmt {
    vec_for(
        "col",
        cols,
        ctx.cfg,
        vec![LoopStmt::Assign {
            dst: ctx.dst.to_string(),
            index,
            expr,
        }],
    )
}

fn pointwise_for(ctx: &LowerCtx<'_>, index: IndexExpr, expr: LoopExpr) -> LoopStmt {
    par_vec_for(
        "idx",
        ctx.len,
        ctx.cfg,
        vec![LoopStmt::Assign {
            dst: ctx.dst.to_string(),
            index,
            expr,
        }],
    )
}

fn linear_coord_expr(strides: &[usize], idx_var: &str, dim: usize) -> IndexExpr {
    let s = *strides.get(dim).unwrap_or(&1);
    let q = if s <= 1 {
        IndexExpr::var(idx_var)
    } else {
        IndexExpr::var(idx_var) / IndexExpr::u(s)
    };
    if dim == 0 {
        q
    } else {
        let prev = *strides.get(dim - 1).unwrap_or(&1);
        let d_size = (prev / s.max(1)).max(1);
        q % IndexExpr::u(d_size)
    }
}

fn lower_single_op(
    ctx: &mut LowerCtx<'_>,
    dialect: &str,
    op_name: &str,
    body: &mut Vec<LoopStmt>,
) -> Result<()> {
    match (dialect, op_name) {
        ("func", "call") => {
            let callee = sanitize_ident(
                ctx.op
                    .attributes
                    .get("callee")
                    .and_then(|a| a.as_str())
                    .unwrap_or("callee"),
            );
            let args: Vec<String> = ctx
                .op
                .operands
                .iter()
                .copied()
                .map(|v| ctx.ident(v))
                .collect();
            body.push(LoopStmt::Call {
                callee,
                args,
                dst: ctx.dst.to_string(),
                dst_len: ctx.len,
            });
            return Ok(());
        }
        ("stablehlo", "constant") => return lower_constant(ctx, body),
        ("stablehlo", "iota") => {
            lower_iota(ctx, body);
            return Ok(());
        }
        ("stablehlo", "reshape" | "copy") if !ctx.op.operands.is_empty() => {
            let x = ctx.ident(ctx.op.operands[0]);
            body.push(pointwise_for(
                ctx,
                IndexExpr::var("idx"),
                LoopExpr::load(x, IndexExpr::var("idx")),
            ));
            return Ok(());
        }
        ("stablehlo", "convert") if !ctx.op.operands.is_empty() => {
            let x = ctx.ident(ctx.op.operands[0]);
            let src = LoopExpr::load(x, IndexExpr::var("idx"));
            let src_is_float = ctx.module.values[ctx.op.operands[0]]
                .ty
                .as_tensor()
                .is_some_and(|t| t.dtype.is_float());
            let dst_dtype = ctx.module.values[ctx.op.results[0]]
                .ty
                .as_tensor()
                .map(|t| &t.dtype);
            let expr = if src_is_float {
                let clamp_trunc = |lo: f32, hi: f32| {
                    let t = LoopExpr::unary(UnaryLoopOp::Trunc, src.clone());
                    LoopExpr::binary(
                        BinaryLoopOp::Min,
                        LoopExpr::binary(BinaryLoopOp::Max, t, LoopExpr::ConstF32(lo)),
                        LoopExpr::ConstF32(hi),
                    )
                };
                match dst_dtype {
                    Some(DType::I1) => LoopExpr::select(
                        LoopExpr::cmp(CmpLoopOp::Ne, src, LoopExpr::ConstF32(0.0)),
                        LoopExpr::ConstF32(1.0),
                        LoopExpr::ConstF32(0.0),
                    ),
                    Some(DType::I4) => clamp_trunc(-8.0, 7.0),
                    Some(DType::U4) => clamp_trunc(0.0, 15.0),
                    Some(DType::I8) => clamp_trunc(-128.0, 127.0),
                    Some(DType::U8) => clamp_trunc(0.0, 255.0),
                    Some(DType::I16) => clamp_trunc(-32768.0, 32767.0),
                    Some(DType::U16) => clamp_trunc(0.0, 65535.0),
                    Some(DType::I32) => clamp_trunc(i32::MIN as f32, 2147483520.0_f32),
                    Some(DType::U32) => clamp_trunc(0.0, 4294967040.0_f32),
                    Some(DType::I64) => {
                        clamp_trunc(-9223372036854775808.0_f32, 9223371487098961920.0_f32)
                    }
                    Some(DType::U64) => clamp_trunc(0.0, 18446742974197923840.0_f32),
                    _ => src,
                }
            } else {
                let clamp_int = |lo: f32, hi: f32| {
                    LoopExpr::binary(
                        BinaryLoopOp::Min,
                        LoopExpr::binary(BinaryLoopOp::Max, src.clone(), LoopExpr::ConstF32(lo)),
                        LoopExpr::ConstF32(hi),
                    )
                };
                match dst_dtype {
                    Some(DType::I4) => clamp_int(-8.0, 7.0),
                    Some(DType::U4) => clamp_int(0.0, 15.0),
                    _ => src,
                }
            };
            body.push(pointwise_for(ctx, IndexExpr::var("idx"), expr));
            return Ok(());
        }
        ("stablehlo", "transpose") if !ctx.op.operands.is_empty() => {
            lower_transpose(ctx, body);
            return Ok(());
        }
        ("stablehlo", "broadcast_in_dim") if !ctx.op.operands.is_empty() => {
            lower_broadcast_in_dim(ctx, body);
            return Ok(());
        }
        ("stablehlo", "slice") if !ctx.op.operands.is_empty() => {
            lower_slice(ctx, body);
            return Ok(());
        }
        ("stablehlo", "concatenate") if !ctx.op.operands.is_empty() => {
            lower_concatenate(ctx, body);
            return Ok(());
        }
        ("stablehlo", "pad") if ctx.op.operands.len() >= 2 => {
            lower_pad(ctx, body);
            return Ok(());
        }
        ("stablehlo", "reverse") if !ctx.op.operands.is_empty() => {
            lower_reverse(ctx, body);
            return Ok(());
        }
        ("stablehlo", "dot_general")
        | ("castforge", "fused_matmul_epilogue" | "fused_dequant_matmul" | "fused_qmatmul")
            if ctx.op.operands.len() >= 2 =>
        {
            return lower_gemm(ctx, op_name, body);
        }
        ("stablehlo", "convolution") if ctx.op.operands.len() >= 2 => {
            return lower_convolution(ctx, body);
        }
        (
            "castforge",
            "fused_rmsnorm"
            | "fused_layernorm"
            | "fused_residual_rmsnorm"
            | "fused_softmax"
            | "fused_log_softmax",
        ) if !ctx.op.operands.is_empty() => {
            lower_rowwise_norm_or_softmax(ctx, op_name, body);
            return Ok(());
        }
        ("castforge", "fused_attention" | "flash_attention") if ctx.op.operands.len() >= 3 => {
            lower_fused_attention(ctx, op_name, body);
            return Ok(());
        }
        ("castforge", "fused_gated_mlp") if ctx.op.operands.len() >= 2 => {
            lower_fused_gated_mlp(ctx, body);
            return Ok(());
        }
        ("castforge", "fused_moe") if ctx.op.operands.len() >= 5 => {
            lower_fused_moe(ctx, body);
            return Ok(());
        }
        ("castforge", "fused_rope") if ctx.op.operands.len() >= 3 => {
            lower_fused_rope(ctx, body);
            return Ok(());
        }
        ("castforge", "im2col") if !ctx.op.operands.is_empty() => {
            lower_im2col(ctx, body);
            return Ok(());
        }
        ("castforge", "fused_loop_chain") if !ctx.op.operands.is_empty() => {
            return lower_fused_loop_chain(ctx, body);
        }
        ("stablehlo", "reduce") if !ctx.op.operands.is_empty() => {
            lower_reduce(ctx, body);
            return Ok(());
        }
        ("stablehlo", "reduce_window") if ctx.op.operands.len() == 2 => {
            return lower_reduce_window(ctx, body);
        }
        ("stablehlo", "gather") if ctx.op.operands.len() >= 2 => {
            return lower_gather(ctx, body);
        }
        ("stablehlo", "scatter") if ctx.op.operands.len() >= 3 => {
            lower_scatter(ctx, body);
            return Ok(());
        }
        _ => {}
    }

    if let Some(expr) = lower_elementwise_expr(ctx, op_name, body) {
        body.push(pointwise_for(ctx, IndexExpr::var("idx"), expr));
        return Ok(());
    }

    if ctx.strict {
        bail!(
            "Unsupported operation `{}` for LoopIR lowering",
            ctx.op.name
        );
    }

    // Non-strict fallback preserves legacy structural inspection output.
    let op_str = ctx.op.name.to_string();
    let args: Vec<String> = ctx
        .op
        .operands
        .iter()
        .map(|&v| format!("{}[idx]", ctx.ident(v)))
        .collect();
    body.push(LoopStmt::Comment(format!(
        "Opaque op {op_str}({})",
        args.join(", ")
    )));
    body.push(pointwise_for(
        ctx,
        IndexExpr::var("idx"),
        LoopExpr::f32(0.0),
    ));
    Ok(())
}

fn parse_dense_f64_literal(raw_literal: &str, expected_len: usize) -> Option<Vec<f64>> {
    if expected_len > MAX_INLINE_CONST_ELEMS {
        return None;
    }
    let trimmed = raw_literal.trim();
    if !trimmed.starts_with('[') {
        let val = trimmed.parse::<f64>().ok()?;
        return Some(vec![val; expected_len.max(1)]);
    }
    let cleaned: String = trimmed
        .chars()
        .map(|c| if c == '[' || c == ']' { ' ' } else { c })
        .collect();
    let mut vals = Vec::new();
    for tok in cleaned.split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            vals.push(t.parse::<f64>().ok()?);
        }
    }
    if vals.len() == 1 && expected_len > 1 {
        return Some(vec![vals[0]; expected_len]);
    }
    Some(vals)
}

fn parse_int_or_bool_tok(tok: &str) -> Option<i64> {
    match tok.trim() {
        "true" => Some(1),
        "false" => Some(0),
        other => other
            .parse::<i64>()
            .ok()
            .or_else(|| other.parse::<f64>().ok().map(|f| f as i64)),
    }
}

fn parse_dense_int_literal(raw_literal: &str, expected_len: usize) -> Option<Vec<i64>> {
    if expected_len > MAX_INLINE_CONST_ELEMS {
        return None;
    }
    let trimmed = raw_literal.trim();
    if !trimmed.starts_with('[') {
        let val = parse_int_or_bool_tok(trimmed)?;
        return Some(vec![val; expected_len.max(1)]);
    }
    let cleaned: String = trimmed
        .chars()
        .map(|c| if c == '[' || c == ']' { ' ' } else { c })
        .collect();
    let mut vals = Vec::new();
    for tok in cleaned.split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            vals.push(parse_int_or_bool_tok(t)?);
        }
    }
    if vals.len() == 1 && expected_len > 1 {
        return Some(vec![vals[0]; expected_len]);
    }
    Some(vals)
}

fn lower_constant(ctx: &LowerCtx<'_>, body: &mut Vec<LoopStmt>) -> Result<()> {
    if ctx.dst_dtype == LoopDType::F64
        && let Some(val_attr) = ctx.op.attributes.get("value")
    {
        match val_attr {
            Attribute::Float(f) => {
                body.push(LoopStmt::ConstFill {
                    dst: ctx.dst.to_string(),
                    values: ConstFillValues::SplatF64 {
                        value: *f,
                        len: ctx.len,
                    },
                });
                return Ok(());
            }
            Attribute::Int(i) => {
                body.push(LoopStmt::ConstFill {
                    dst: ctx.dst.to_string(),
                    values: ConstFillValues::SplatF64 {
                        value: *i as f64,
                        len: ctx.len,
                    },
                });
                return Ok(());
            }
            Attribute::DenseElements { raw_literal, .. } => {
                let trimmed = raw_literal.trim();
                if !trimmed.contains('[')
                    && let Ok(v) = trimmed.parse::<f64>()
                {
                    body.push(LoopStmt::ConstFill {
                        dst: ctx.dst.to_string(),
                        values: ConstFillValues::SplatF64 {
                            value: v,
                            len: ctx.len,
                        },
                    });
                    return Ok(());
                }
                if ctx.len > MAX_INLINE_CONST_ELEMS && ctx.strict {
                    bail!(
                        "Dense f64 constant `{}` has {} elements, exceeding \
                         MAX_INLINE_CONST_ELEMS ({})",
                        ctx.dst,
                        ctx.len,
                        MAX_INLINE_CONST_ELEMS
                    );
                }
                if let Some(vals) = parse_dense_f64_literal(raw_literal, ctx.len) {
                    body.push(LoopStmt::ConstFill {
                        dst: ctx.dst.to_string(),
                        values: ConstFillValues::DenseF64(vals),
                    });
                    return Ok(());
                }
            }
            _ => {}
        }
    }

    if (ctx.dst_dtype.is_int() || ctx.dst_dtype == LoopDType::Bool)
        && let Some(val_attr) = ctx.op.attributes.get("value")
    {
        match val_attr {
            Attribute::Int(i) => {
                body.push(LoopStmt::ConstFill {
                    dst: ctx.dst.to_string(),
                    values: ConstFillValues::SplatInt {
                        value: *i,
                        len: ctx.len,
                    },
                });
                return Ok(());
            }
            Attribute::Bool(b) => {
                body.push(LoopStmt::ConstFill {
                    dst: ctx.dst.to_string(),
                    values: ConstFillValues::SplatInt {
                        value: i64::from(*b),
                        len: ctx.len,
                    },
                });
                return Ok(());
            }
            Attribute::DenseElements { raw_literal, .. } => {
                let trimmed = raw_literal.trim();
                if !trimmed.contains('[')
                    && let Some(v) = parse_int_or_bool_tok(trimmed)
                {
                    body.push(LoopStmt::ConstFill {
                        dst: ctx.dst.to_string(),
                        values: ConstFillValues::SplatInt {
                            value: v,
                            len: ctx.len,
                        },
                    });
                    return Ok(());
                }
                if ctx.len > MAX_INLINE_CONST_ELEMS && ctx.strict {
                    bail!(
                        "Dense int constant `{}` has {} elements, exceeding \
                         MAX_INLINE_CONST_ELEMS ({})",
                        ctx.dst,
                        ctx.len,
                        MAX_INLINE_CONST_ELEMS
                    );
                }
                if let Some(vals) = parse_dense_int_literal(raw_literal, ctx.len) {
                    body.push(LoopStmt::ConstFill {
                        dst: ctx.dst.to_string(),
                        values: ConstFillValues::DenseInt(vals),
                    });
                    return Ok(());
                }
            }
            _ => {}
        }
    }

    if let Some(val_attr @ Attribute::TensorRef { key, .. }) = ctx.op.attributes.get("value") {
        if let Some(splat) = ctx.module.tensor_store.resolve_f32_splat(val_attr) {
            body.push(LoopStmt::ConstFill {
                dst: ctx.dst.to_string(),
                values: ConstFillValues::Splat {
                    value: splat,
                    len: ctx.len,
                },
            });
            return Ok(());
        }
        if let Some(vals) = ctx
            .module
            .tensor_store
            .try_resolve_f32_attr_cow(val_attr, ctx.len)?
        {
            body.push(LoopStmt::ConstFill {
                dst: ctx.dst.to_string(),
                values: ConstFillValues::Dense(Arc::from(vals.as_ref())),
            });
            return Ok(());
        }
        if ctx.strict {
            bail!("Unresolved external constant resource `{key}` in LoopIR lowering");
        }
        body.push(LoopStmt::ConstFill {
            dst: ctx.dst.to_string(),
            values: ConstFillValues::Splat {
                value: 0.0,
                len: ctx.len,
            },
        });
        return Ok(());
    }

    if let Some(val_attr) = ctx.op.attributes.get("value")
        && let Some(splat) = splat_f32_attr(val_attr)
    {
        body.push(LoopStmt::ConstFill {
            dst: ctx.dst.to_string(),
            values: ConstFillValues::Splat {
                value: splat,
                len: ctx.len,
            },
        });
        return Ok(());
    }

    if let Some(Attribute::DenseElements { raw_literal, .. }) = ctx.op.attributes.get("value") {
        if ctx.len > MAX_INLINE_CONST_ELEMS && ctx.strict {
            bail!(
                "Dense constant `{}` has {} elements, exceeding MAX_INLINE_CONST_ELEMS ({})",
                ctx.dst,
                ctx.len,
                MAX_INLINE_CONST_ELEMS
            );
        }
        match parse_dense_f32_literal_lazy(raw_literal, ctx.len) {
            Some(ParsedDenseF32::Splat(value)) => {
                body.push(LoopStmt::ConstFill {
                    dst: ctx.dst.to_string(),
                    values: ConstFillValues::Splat {
                        value,
                        len: ctx.len,
                    },
                });
                return Ok(());
            }
            Some(ParsedDenseF32::Dense(vals)) => {
                body.push(LoopStmt::ConstFill {
                    dst: ctx.dst.to_string(),
                    values: ConstFillValues::Dense(Arc::from(vals)),
                });
                return Ok(());
            }
            None => {}
        }
    }

    let ts_entry = ctx.op.results.first().and_then(|&vid| {
        let base = ctx.module.values[vid]
            .ssa_name
            .as_deref()
            .unwrap_or(ctx.dst);
        ctx.module.tensor_store.get(base)
    });
    if let Some(entry) = ts_entry {
        if let Some(value) = entry.as_f32_splat() {
            body.push(LoopStmt::ConstFill {
                dst: ctx.dst.to_string(),
                values: ConstFillValues::Splat {
                    value,
                    len: ctx.len,
                },
            });
            return Ok(());
        }
        if let Some(vals) = entry.as_f32_slice() {
            body.push(LoopStmt::ConstFill {
                dst: ctx.dst.to_string(),
                values: ConstFillValues::Dense(Arc::from(vals)),
            });
            return Ok(());
        }
        if !matches!(entry.backing, TensorBacking::Symbolic) {
            let vals = entry.to_f32_vec()?;
            body.push(LoopStmt::ConstFill {
                dst: ctx.dst.to_string(),
                values: ConstFillValues::Dense(Arc::from(vals)),
            });
            return Ok(());
        }
    }
    if ctx.strict {
        bail!("Unable to materialize constant `{}`", ctx.dst);
    } else {
        body.push(LoopStmt::ConstFill {
            dst: ctx.dst.to_string(),
            values: ConstFillValues::Splat {
                value: 0.0,
                len: ctx.len,
            },
        });
    }
    Ok(())
}

fn lower_iota(ctx: &LowerCtx<'_>, body: &mut Vec<LoopStmt>) {
    let dim = match ctx.op.attributes.get("iota_dimension") {
        Some(Attribute::Int(d)) if *d >= 0 => {
            (*d as usize).min(ctx.res_dims.len().saturating_sub(1))
        }
        _ => 0,
    };
    let strides = compute_strides(ctx.res_dims);
    let coord = linear_coord_expr(&strides, "idx", dim);
    body.push(pointwise_for(
        ctx,
        IndexExpr::var("idx"),
        LoopExpr::index_as_f32(coord),
    ));
}

fn lower_transpose(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) {
    let x = ctx.ident(ctx.op.operands[0]);
    let in_dims = ctx.dims_of(ctx.op.operands[0]);
    let rank = ctx.res_dims.len();
    let perm: Vec<usize> = match ctx
        .op
        .attributes
        .get("permutation")
        .and_then(|a| a.as_int_slice())
    {
        Some(p) if p.len() == rank => p
            .iter()
            .map(|&d| (d.max(0) as usize).min(rank.saturating_sub(1)))
            .collect(),
        _ => (0..rank).rev().collect(),
    };
    let out_strides = compute_strides(ctx.res_dims);
    let in_strides = compute_strides(&in_dims);
    let mut inv_perm = vec![0usize; rank];
    for (out_d, &in_d) in perm.iter().enumerate() {
        inv_perm[in_d] = out_d;
    }

    let mut src_idx: Option<IndexExpr> = None;
    for (in_d, &in_stride) in in_strides.iter().enumerate() {
        let out_d = inv_perm[in_d];
        let coord = linear_coord_expr(&out_strides, "idx", out_d);
        let term = if in_stride <= 1 {
            coord
        } else {
            coord * IndexExpr::u(in_stride)
        };
        src_idx = Some(match src_idx {
            None => term,
            Some(acc) => acc + term,
        });
    }
    let idx_expr = src_idx.unwrap_or_else(|| IndexExpr::var("idx"));
    body.push(pointwise_for(
        ctx,
        IndexExpr::var("idx"),
        LoopExpr::load(x, idx_expr),
    ));
}

fn lower_broadcast_in_dim(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) {
    let x = ctx.ident(ctx.op.operands[0]);
    let in_dims = ctx.dims_of(ctx.op.operands[0]);
    let in_len = tensor_len(ctx.module, ctx.op.operands[0]);
    if in_len <= 1 || in_dims.is_empty() {
        body.push(pointwise_for(
            ctx,
            IndexExpr::var("idx"),
            LoopExpr::load(x, IndexExpr::c(0)),
        ));
        return;
    }
    let bcast_dims: Vec<usize> = match ctx
        .op
        .attributes
        .get("broadcast_dimensions")
        .and_then(|a| a.as_int_slice())
    {
        Some(v) => v.iter().map(|&d| d.max(0) as usize).collect(),
        None => {
            let offset = ctx.res_dims.len().saturating_sub(in_dims.len());
            (offset..offset + in_dims.len()).collect()
        }
    };
    let out_strides = compute_strides(ctx.res_dims);
    let in_strides = compute_strides(&in_dims);
    let mut src_idx: Option<IndexExpr> = None;
    for (in_d, &out_d) in bcast_dims.iter().enumerate() {
        if *in_dims.get(in_d).unwrap_or(&1) <= 1 {
            continue;
        }
        let coord = linear_coord_expr(&out_strides, "idx", out_d);
        let s = *in_strides.get(in_d).unwrap_or(&1);
        let term = if s <= 1 {
            coord
        } else {
            coord * IndexExpr::u(s)
        };
        src_idx = Some(match src_idx {
            None => term,
            Some(acc) => acc + term,
        });
    }
    let idx_expr = src_idx.unwrap_or_else(|| IndexExpr::c(0));
    body.push(pointwise_for(
        ctx,
        IndexExpr::var("idx"),
        LoopExpr::load(x, idx_expr),
    ));
}

fn lower_slice(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) {
    let x = ctx.ident(ctx.op.operands[0]);
    let in_dims = ctx.dims_of(ctx.op.operands[0]);
    let starts: Vec<usize> = ctx
        .op
        .attributes
        .get("start_indices")
        .and_then(|a| a.as_int_slice())
        .map(|s| s.iter().map(|&v| v.max(0) as usize).collect())
        .unwrap_or_else(|| vec![0; ctx.res_dims.len()]);
    let strides: Vec<usize> = ctx
        .op
        .attributes
        .get("strides")
        .and_then(|a| a.as_int_slice())
        .map(|s| s.iter().map(|&v| v.max(1) as usize).collect())
        .unwrap_or_else(|| vec![1; ctx.res_dims.len()]);
    let out_strides = compute_strides(ctx.res_dims);
    let in_strides = compute_strides(&in_dims);
    let mut src_idx: Option<IndexExpr> = None;
    for d in 0..ctx.res_dims.len() {
        let out_c = linear_coord_expr(&out_strides, "idx", d);
        let st = *strides.get(d).unwrap_or(&1);
        let sb = *starts.get(d).unwrap_or(&0);
        let scaled = if st <= 1 {
            out_c
        } else {
            out_c * IndexExpr::u(st)
        };
        let in_c = if sb == 0 {
            scaled
        } else {
            IndexExpr::u(sb) + scaled
        };
        let in_s = *in_strides.get(d).unwrap_or(&1);
        let term = if in_s <= 1 {
            in_c
        } else {
            in_c * IndexExpr::u(in_s)
        };
        src_idx = Some(match src_idx {
            None => term,
            Some(acc) => acc + term,
        });
    }
    let idx_expr = src_idx.unwrap_or_else(|| IndexExpr::var("idx"));
    body.push(pointwise_for(
        ctx,
        IndexExpr::var("idx"),
        LoopExpr::load(x, idx_expr),
    ));
}

fn lower_concatenate(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) {
    let operands = ctx.op.operands.clone();
    let concat_dim = match ctx.op.attributes.get("dimension") {
        Some(Attribute::Int(d)) if *d >= 0 => {
            (*d as usize).min(ctx.res_dims.len().saturating_sub(1))
        }
        _ => 0,
    };
    let out_strides = compute_strides(ctx.res_dims);
    let mut dim_offset = 0usize;
    for opnd in operands {
        let op_name = ctx.ident(opnd);
        let op_dims = ctx.dims_of(opnd);
        let op_len = tensor_len(ctx.module, opnd);
        let in_strides = compute_strides(&op_dims);
        let op_dim_extent = *op_dims.get(concat_dim).unwrap_or(&1);
        let mut out_idx: Option<IndexExpr> = None;
        for d in 0..ctx.res_dims.len() {
            let in_c = linear_coord_expr(&in_strides, "idx", d);
            let out_c = if d == concat_dim && dim_offset > 0 {
                in_c + IndexExpr::u(dim_offset)
            } else {
                in_c
            };
            let s = *out_strides.get(d).unwrap_or(&1);
            let term = if s <= 1 {
                out_c
            } else {
                out_c * IndexExpr::u(s)
            };
            out_idx = Some(match out_idx {
                None => term,
                Some(acc) => acc + term,
            });
        }
        body.push(par_vec_for(
            "idx",
            op_len,
            ctx.cfg,
            vec![LoopStmt::Assign {
                dst: ctx.dst.to_string(),
                index: out_idx.unwrap_or_else(|| IndexExpr::var("idx")),
                expr: LoopExpr::load(op_name, IndexExpr::var("idx")),
            }],
        ));
        dim_offset += op_dim_extent;
    }
}

fn lower_pad(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) {
    let x = ctx.ident(ctx.op.operands[0]);
    let pv = ctx.ident(ctx.op.operands[1]);
    let in_dims = ctx.dims_of(ctx.op.operands[0]);
    let lows: Vec<i64> = ctx
        .op
        .attributes
        .get("edge_padding_low")
        .and_then(|a| a.as_int_slice())
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0; ctx.res_dims.len()]);
    let ints: Vec<i64> = ctx
        .op
        .attributes
        .get("interior_padding")
        .and_then(|a| a.as_int_slice())
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0; ctx.res_dims.len()]);
    let out_strides = compute_strides(ctx.res_dims);
    let in_strides = compute_strides(&in_dims);

    // Initialize output with pad scalar pv[0]
    body.push(pointwise_for(
        ctx,
        IndexExpr::var("idx"),
        LoopExpr::load(pv, IndexExpr::c(0)),
    ));

    let in_len = tensor_len(ctx.module, ctx.op.operands[0]);
    let mut cond_opt: Option<LoopCond> = None;
    let mut out_idx_opt: Option<IndexExpr> = None;
    for d in 0..in_dims.len() {
        let c = linear_coord_expr(&in_strides, "idx", d);
        let lo = lows.get(d).copied().unwrap_or(0);
        let interior = ints.get(d).copied().unwrap_or(0).max(0) + 1;
        let scaled = if interior == 1 {
            c
        } else {
            c * IndexExpr::c(interior)
        };
        let oc = if lo == 0 {
            scaled
        } else {
            IndexExpr::c(lo) + scaled
        };
        let bound = *ctx.res_dims.get(d).unwrap_or(&1) as i64;
        let in_b = LoopCond::in_bounds(oc.clone(), 0, bound);
        cond_opt = Some(match cond_opt {
            None => in_b,
            Some(prev) => LoopCond::and(prev, in_b),
        });
        let s = *out_strides.get(d).unwrap_or(&1);
        let term = if s <= 1 { oc } else { oc * IndexExpr::u(s) };
        out_idx_opt = Some(match out_idx_opt {
            None => term,
            Some(acc) => acc + term,
        });
    }
    let assign = LoopStmt::Assign {
        dst: ctx.dst.to_string(),
        index: out_idx_opt.unwrap_or_else(|| IndexExpr::var("idx")),
        expr: LoopExpr::load(x, IndexExpr::var("idx")),
    };
    let loop_body = match cond_opt {
        Some(cond) => vec![LoopStmt::If {
            cond,
            then_body: vec![assign],
            else_body: Vec::new(),
        }],
        None => vec![assign],
    };
    body.push(par_vec_for("idx", in_len, ctx.cfg, loop_body));
}

fn lower_reverse(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) {
    let x = ctx.ident(ctx.op.operands[0]);
    let rev_dims: Vec<usize> = ctx
        .op
        .attributes
        .get("dimensions")
        .and_then(|a| a.as_int_slice())
        .map(|s| s.iter().map(|&v| v.max(0) as usize).collect())
        .unwrap_or_default();
    let strides = compute_strides(ctx.res_dims);
    let mut src_idx: Option<IndexExpr> = None;
    for (d, &d_size) in ctx.res_dims.iter().enumerate() {
        let coord = linear_coord_expr(&strides, "idx", d);
        let mapped = if rev_dims.contains(&d) {
            IndexExpr::u(d_size.saturating_sub(1)) - coord
        } else {
            coord
        };
        let s = *strides.get(d).unwrap_or(&1);
        let term = if s <= 1 {
            mapped
        } else {
            mapped * IndexExpr::u(s)
        };
        src_idx = Some(match src_idx {
            None => term,
            Some(acc) => acc + term,
        });
    }
    body.push(pointwise_for(
        ctx,
        IndexExpr::var("idx"),
        LoopExpr::load(x, src_idx.unwrap_or_else(|| IndexExpr::var("idx"))),
    ));
}

fn checked_collapsed_extent(op_label: &str, dims: &[usize]) -> Result<usize> {
    let mut total = 1usize;
    for &dim in dims {
        total = total.checked_mul(dim).ok_or_else(|| {
            anyhow::anyhow!("{op_label} collapsed loop extent overflows usize: dims={dims:?}")
        })?;
    }
    if u32::try_from(total).is_err() {
        bail!("{op_label} collapsed loop extent {total} overflows u32: dims={dims:?}");
    }
    Ok(total)
}

fn lower_gemm(ctx: &mut LowerCtx<'_>, op_name: &str, body: &mut Vec<LoopStmt>) -> Result<()> {
    let lhs = ctx.ident(ctx.op.operands[0]);
    let rhs = ctx.ident(ctx.op.operands[1]);
    let lhs_dims = ctx.dims_of(ctx.op.operands[0]);
    let rhs_dims = ctx.dims_of(ctx.op.operands[1]);
    let lhs_batch_axes = ctx
        .op
        .attributes
        .get("lhs_batching_dimensions")
        .and_then(|a| a.as_int_slice())
        .unwrap_or(&[]);
    let lhs_contract_axes = ctx
        .op
        .attributes
        .get("lhs_contracting_dimensions")
        .and_then(|a| a.as_int_slice())
        .unwrap_or(&[]);
    let rhs_contract_axes = ctx
        .op
        .attributes
        .get("rhs_contracting_dimensions")
        .and_then(|a| a.as_int_slice())
        .unwrap_or(&[]);
    let batched = !lhs_batch_axes.is_empty();
    let (batch, m, k, n, lhs_transposed, packed_rhs) = if batched {
        let b_cnt: usize = lhs_batch_axes
            .iter()
            .filter_map(|&ax| lhs_dims.get(ax as usize).copied())
            .product::<usize>()
            .max(1);
        let k_len: usize = if lhs_contract_axes.is_empty() {
            *lhs_dims.last().unwrap_or(&1)
        } else {
            lhs_contract_axes
                .iter()
                .filter_map(|&ax| lhs_dims.get(ax as usize).copied())
                .product::<usize>()
                .max(1)
        };
        let lhs_tot: usize = lhs_dims.iter().product::<usize>().max(1);
        let rhs_tot: usize = rhs_dims.iter().product::<usize>().max(1);
        let m_len = (lhs_tot / (b_cnt * k_len).max(1)).max(1);
        let n_len = (rhs_tot / (b_cnt * k_len).max(1)).max(1);
        let l_trans = lhs_contract_axes
            .last()
            .copied()
            .is_some_and(|d| !lhs_dims.is_empty() && (d as usize) + 2 == lhs_dims.len());
        let r_packed = rhs_contract_axes
            .last()
            .copied()
            .is_some_and(|d| (d as usize) + 1 == rhs_dims.len());
        (b_cnt, m_len, k_len, n_len, l_trans, r_packed)
    } else if lhs_contract_axes == [0] {
        let packed = rhs_contract_axes == [1];
        let k_len = *lhs_dims.first().unwrap_or(&1).max(&1);
        let m_len = *lhs_dims.get(1).unwrap_or(&1).max(&1);
        let n_len = if packed {
            *rhs_dims.first().unwrap_or(&1)
        } else {
            *rhs_dims.get(1).unwrap_or(&1)
        }
        .max(1);
        (1, m_len, k_len, n_len, true, packed)
    } else {
        let packed = ctx
            .op
            .attributes
            .get("packed_rhs")
            .is_some_and(|a| matches!(a, Attribute::Bool(true)))
            || rhs_contract_axes == [1];
        let (m_len, k_len, n_len) =
            matmul_dims_ex(ctx.module, ctx.op.operands[0], ctx.op.operands[1], packed);
        (1, m_len.max(1), k_len.max(1), n_len.max(1), false, packed)
    };
    let tm = ctx.cfg.tile_m.max(1).min(m);
    let tn = ctx.cfg.tile_n.max(1).min(n);
    let tk = ctx.cfg.tile_k.max(1).min(k);

    body.push(LoopStmt::Comment(format!(
        "GEMM {m}x{k}x{n} ({op_name}) tiles=({tm},{tn},{tk}) order={}",
        ctx.cfg.loop_order.as_str()
    )));

    let mn = checked_collapsed_extent("matmul", &[m, n])?;
    let total_out = if batched {
        checked_collapsed_extent("batched matmul", &[batch, m, n])?
    } else {
        mn
    };
    let (batch_off_lhs, batch_off_rhs) = if batched && batch > 1 {
        let mk = m.checked_mul(k).ok_or_else(|| {
            anyhow::anyhow!("batched matmul lhs stride ({m} * {k}) overflows usize")
        })?;
        let kn = k.checked_mul(n).ok_or_else(|| {
            anyhow::anyhow!("batched matmul rhs stride ({k} * {n}) overflows usize")
        })?;
        let b_expr = IndexExpr::var("out_idx") / IndexExpr::u(mn);
        (
            Some(b_expr.clone() * IndexExpr::u(mk)),
            Some(b_expr * IndexExpr::u(kn)),
        )
    } else {
        (None, None)
    };

    let flat = IndexExpr::var("out_idx");
    let i_expr = if m == 1 {
        IndexExpr::u(0)
    } else if batched {
        (flat.clone() / IndexExpr::u(n)) % IndexExpr::u(m)
    } else {
        flat.clone() / IndexExpr::u(n)
    };
    let j_expr = if n == 1 {
        IndexExpr::u(0)
    } else {
        flat.clone() % IndexExpr::u(n)
    };
    let out_idx = flat;

    let lhs_coord = if lhs_transposed {
        IndexExpr::var("p") * IndexExpr::u(m) + i_expr
    } else {
        i_expr * IndexExpr::u(k) + IndexExpr::var("p")
    };
    let lhs_idx = match &batch_off_lhs {
        Some(bo) => bo.clone() + lhs_coord,
        None => lhs_coord,
    };

    let rhs_coord = if packed_rhs {
        j_expr.clone() * IndexExpr::u(k) + IndexExpr::var("p")
    } else {
        IndexExpr::var("p") * IndexExpr::u(n) + j_expr.clone()
    };
    let rhs_idx = match &batch_off_rhs {
        Some(bo) => bo.clone() + rhs_coord,
        None => rhs_coord,
    };

    let raw_rhs = LoopExpr::load(rhs, rhs_idx);
    let rhs_term = if op_name == "fused_dequant_matmul" && ctx.op.operands.len() >= 3 {
        let sc = ctx.ident(ctx.op.operands[2]);
        LoopExpr::binary(
            BinaryLoopOp::Mul,
            raw_rhs,
            LoopExpr::load(sc, j_expr.clone()),
        )
    } else if op_name == "fused_qmatmul" {
        let q_sc: f32 = ctx
            .op
            .attributes
            .get("scale")
            .and_then(|a| a.as_float())
            .unwrap_or(1.0) as f32;
        let q_zp: i64 = match ctx.op.attributes.get("zero_point") {
            Some(Attribute::Int(i)) => *i,
            _ => 0,
        };
        if (q_sc - 1.0_f32).abs() > 1e-7 || q_zp != 0 {
            LoopExpr::dequant_i8(raw_rhs, q_sc, q_zp)
        } else {
            raw_rhs
        }
    } else {
        raw_rhs
    };

    let lhs_term = apply_prologue_op(ctx.op, LoopExpr::load(lhs, lhs_idx));
    let use_f32_acc = ctx
        .op
        .attributes
        .get("castforge.accumulator_dtype")
        .and_then(|a| a.as_str())
        == Some("f32");
    let acc_s = ctx.fresh_scalar("gemm_acc");
    if !use_f32_acc && (ctx.dst_dtype == LoopDType::F64 || ctx.dst_dtype.is_int()) {
        ctx.buffer_dtypes.insert(acc_s.clone(), ctx.dst_dtype);
    }
    let p_acc_loop = LoopStmt::For {
        var: "p".to_string(),
        lower: 0,
        upper: k,
        step: 1,
        parallel: false,
        vectorized: false,
        unroll: ctx.cfg.unroll_factor,
        body: vec![LoopStmt::SetScalar {
            name: acc_s.clone(),
            expr: LoopExpr::binary(
                BinaryLoopOp::Add,
                LoopExpr::var(&acc_s),
                LoopExpr::binary(BinaryLoopOp::Mul, lhs_term, rhs_term),
            ),
        }],
    };

    let mut final_expr = LoopExpr::var(&acc_s);
    if matches!(op_name, "fused_matmul_epilogue" | "fused_qmatmul") && ctx.op.operands.len() >= 3 {
        let bias = ctx.ident(ctx.op.operands[2]);
        let bias_len = tensor_len(ctx.module, ctx.op.operands[2]).max(1);
        let bias_idx = if bias_len <= n {
            j_expr.clone()
        } else {
            out_idx.clone()
        };
        let act = ctx
            .op
            .attributes
            .get("epilogue")
            .or_else(|| ctx.op.attributes.get("activation"))
            .and_then(|a| a.as_str())
            .unwrap_or("none");
        let (base_act, has_res) = match act.strip_suffix("_residual") {
            Some(stripped) => (stripped, true),
            None => (act, false),
        };
        let base = LoopExpr::binary(
            BinaryLoopOp::Add,
            final_expr,
            LoopExpr::load(bias, bias_idx),
        );
        let act_expr = match base_act {
            "relu" | "bias_relu" => LoopExpr::binary(BinaryLoopOp::Max, base, LoopExpr::f32(0.0)),
            "silu" | "bias_silu" => {
                let sig = LoopExpr::unary(UnaryLoopOp::Logistic, base.clone());
                LoopExpr::binary(BinaryLoopOp::Mul, base, sig)
            }
            "gelu" | "bias_gelu" => gelu_expr(base),
            "tanh" | "bias_tanh" => LoopExpr::unary(UnaryLoopOp::Tanh, base),
            "bias_scale" if ctx.op.operands.len() >= 4 => {
                let sc = ctx.ident(ctx.op.operands[3]);
                LoopExpr::binary(BinaryLoopOp::Mul, base, LoopExpr::load(sc, j_expr))
            }
            _ => base,
        };
        final_expr = if has_res && let Some(&res_id) = ctx.op.operands.last() {
            let res = ctx.ident(res_id);
            LoopExpr::binary(
                BinaryLoopOp::Add,
                act_expr,
                LoopExpr::load(res, out_idx.clone()),
            )
        } else {
            act_expr
        };
    }

    body.push(par_for(
        "out_idx",
        total_out,
        ctx.cfg.parallel,
        vec![
            LoopStmt::LetScalar {
                name: acc_s,
                init: LoopExpr::f32(0.0),
            },
            p_acc_loop,
            LoopStmt::Assign {
                dst: ctx.dst.to_string(),
                index: out_idx,
                expr: final_expr,
            },
        ],
    ));
    Ok(())
}

fn lower_convolution(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) -> Result<()> {
    let x = ctx.ident(ctx.op.operands[0]);
    let w = ctx.ident(ctx.op.operands[1]);
    let x_dims = ctx.dims_of(ctx.op.operands[0]);
    let w_dims = ctx.dims_of(ctx.op.operands[1]);
    let (sh, sw, ph_low, pw_low, dh, dw, raw_groups) = conv2d_params(ctx.op);
    let is_1d = x_dims.len() == 1 || w_dims.len() == 1;

    if is_1d {
        let l_in = *x_dims.first().unwrap_or(&1).max(&1);
        let l_out = *ctx.res_dims.first().unwrap_or(&1).max(&1);
        let kw = *w_dims.first().unwrap_or(&1).max(&1);
        let init_loop = seq_for(
            "ow",
            l_out,
            vec![LoopStmt::Assign {
                dst: ctx.dst.to_string(),
                index: IndexExpr::var("ow"),
                expr: LoopExpr::f32(0.0),
            }],
        );
        let iw = IndexExpr::var("ow") * IndexExpr::u(sw) + IndexExpr::var("k") * IndexExpr::u(dw)
            - IndexExpr::c(pw_low as i64);
        let cond = LoopCond::in_bounds(iw.clone(), 0, l_in as i64);
        let prod = LoopExpr::binary(
            BinaryLoopOp::Mul,
            LoopExpr::load(x, iw),
            LoopExpr::load(w, IndexExpr::var("k")),
        );
        let acc_expr = LoopExpr::binary(
            BinaryLoopOp::Add,
            LoopExpr::load(ctx.dst, IndexExpr::var("ow")),
            prod,
        );
        let conv_loop = par_for(
            "ow",
            l_out,
            ctx.cfg.parallel,
            vec![seq_for(
                "k",
                kw,
                vec![LoopStmt::If {
                    cond,
                    then_body: vec![LoopStmt::Assign {
                        dst: ctx.dst.to_string(),
                        index: IndexExpr::var("ow"),
                        expr: acc_expr,
                    }],
                    else_body: Vec::new(),
                }],
            )],
        );
        body.push(init_loop);
        body.push(conv_loop);
        return Ok(());
    }

    // 4D NHWC convolution
    let batch = *x_dims.first().unwrap_or(&1).max(&1);
    let h_in = *x_dims.get(1).unwrap_or(&1).max(&1);
    let w_in = *x_dims.get(2).unwrap_or(&1).max(&1);
    let c_in = *x_dims.get(3).unwrap_or(&1).max(&1);
    let h_out = *ctx.res_dims.get(1).unwrap_or(&1).max(&1);
    let w_out = *ctx.res_dims.get(2).unwrap_or(&1).max(&1);
    let c_out = *ctx.res_dims.get(3).unwrap_or(&1).max(&1);
    let kh = *w_dims.first().unwrap_or(&1).max(&1);
    let kw = *w_dims.get(1).unwrap_or(&1).max(&1);
    let w_ic = *w_dims.get(2).unwrap_or(&1).max(&1);
    let groups = raw_groups.min(c_in).min(c_out).max(1);
    let c_in_group = w_ic.min((c_in / groups).max(1)).max(1);
    let c_out_group = (c_out / groups).max(1);

    let w_c = checked_collapsed_extent("conv2d", &[w_out, c_out])?;
    let hw_c = checked_collapsed_extent("conv2d", &[h_out, w_out, c_out])?;
    let total_out = checked_collapsed_extent("conv2d", &[batch, h_out, w_out, c_out])?;

    let flat = IndexExpr::var("out_idx");
    let oc_expr = if c_out == 1 {
        IndexExpr::u(0)
    } else {
        flat.clone() % IndexExpr::u(c_out)
    };
    let ow_expr = if w_out == 1 {
        IndexExpr::u(0)
    } else {
        (flat.clone() / IndexExpr::u(c_out)) % IndexExpr::u(w_out)
    };
    let oh_expr = if h_out == 1 {
        IndexExpr::u(0)
    } else {
        (flat.clone() / IndexExpr::u(w_c)) % IndexExpr::u(h_out)
    };

    let acc_var = ctx.fresh_scalar("conv_acc");
    if ctx.dst_dtype == LoopDType::F64 || ctx.dst_dtype.is_int() {
        ctx.buffer_dtypes.insert(acc_var.clone(), ctx.dst_dtype);
    }
    let ih = oh_expr * IndexExpr::u(sh) + IndexExpr::var("kh") * IndexExpr::u(dh)
        - IndexExpr::c(ph_low as i64);
    let iw = ow_expr * IndexExpr::u(sw) + IndexExpr::var("kw") * IndexExpr::u(dw)
        - IndexExpr::c(pw_low as i64);
    let bounds = LoopCond::and(
        LoopCond::in_bounds(ih.clone(), 0, h_in as i64),
        LoopCond::in_bounds(iw.clone(), 0, w_in as i64),
    );

    let g = oc_expr.clone() / IndexExpr::u(c_out_group);
    let ic_abs = if groups > 1 {
        g * IndexExpr::u(c_in_group) + IndexExpr::var("ic")
    } else {
        IndexExpr::var("ic")
    };
    let nh_idx = if batch == 1 {
        ih
    } else {
        (flat.clone() / IndexExpr::u(hw_c)) * IndexExpr::u(h_in) + ih
    };
    let x_idx = (nh_idx * IndexExpr::u(w_in) + iw) * IndexExpr::u(c_in) + ic_abs;
    let w_idx = ((IndexExpr::var("kh") * IndexExpr::u(kw) + IndexExpr::var("kw"))
        * IndexExpr::u(c_in_group)
        + IndexExpr::var("ic"))
        * IndexExpr::u(c_out)
        + oc_expr;
    let out_idx = flat;

    let inner_ic = seq_for(
        "ic",
        c_in_group,
        vec![LoopStmt::SetScalar {
            name: acc_var.clone(),
            expr: LoopExpr::binary(
                BinaryLoopOp::Add,
                LoopExpr::var(&acc_var),
                LoopExpr::binary(
                    BinaryLoopOp::Mul,
                    LoopExpr::load(x, x_idx),
                    LoopExpr::load(w, w_idx),
                ),
            ),
        }],
    );
    let guarded_ic = LoopStmt::If {
        cond: bounds,
        then_body: vec![inner_ic],
        else_body: Vec::new(),
    };
    let kw_loop = seq_for("kw", kw, vec![guarded_ic]);
    let kh_loop = seq_for("kh", kh, vec![kw_loop]);
    body.push(par_for(
        "out_idx",
        total_out,
        ctx.cfg.parallel,
        vec![
            LoopStmt::LetScalar {
                name: acc_var.clone(),
                init: LoopExpr::f32(0.0),
            },
            kh_loop,
            LoopStmt::Assign {
                dst: ctx.dst.to_string(),
                index: out_idx,
                expr: LoopExpr::var(acc_var),
            },
        ],
    ));
    Ok(())
}

fn lower_rowwise_norm_or_softmax(ctx: &mut LowerCtx<'_>, op_name: &str, body: &mut Vec<LoopStmt>) {
    let x = ctx.ident(ctx.op.operands[0]);
    let cols = (*ctx.res_dims.last().unwrap_or(&ctx.len)).max(1);
    let rows = (ctx.len / cols).max(1);
    body.push(LoopStmt::Comment(format!(
        "Row-wise reduction + normalization ({op_name}) rows={rows} cols={cols}"
    )));
    let rc_idx = IndexExpr::var("row") * IndexExpr::u(cols) + IndexExpr::var("col");

    if matches!(op_name, "fused_softmax" | "fused_log_softmax") {
        let max_s = ctx.fresh_scalar("row_max");
        let sum_s = ctx.fresh_scalar("row_sum");
        let lse_s = ctx.fresh_scalar("row_lse");
        let max_loop = seq_for(
            "col",
            cols,
            vec![LoopStmt::SetScalar {
                name: max_s.clone(),
                expr: LoopExpr::binary(
                    BinaryLoopOp::Max,
                    LoopExpr::var(&max_s),
                    LoopExpr::load(&x, rc_idx.clone()),
                ),
            }],
        );
        let exp_val = LoopExpr::unary(
            UnaryLoopOp::Exp,
            LoopExpr::binary(
                BinaryLoopOp::Sub,
                LoopExpr::load(&x, rc_idx.clone()),
                LoopExpr::var(&max_s),
            ),
        );
        let sum_loop = seq_for(
            "col",
            cols,
            vec![
                LoopStmt::Assign {
                    dst: ctx.dst.to_string(),
                    index: rc_idx.clone(),
                    expr: exp_val,
                },
                LoopStmt::SetScalar {
                    name: sum_s.clone(),
                    expr: LoopExpr::binary(
                        BinaryLoopOp::Add,
                        LoopExpr::var(&sum_s),
                        LoopExpr::load(ctx.dst, rc_idx.clone()),
                    ),
                },
            ],
        );
        let mut row_stmts = vec![
            LoopStmt::LetScalar {
                name: max_s.clone(),
                init: LoopExpr::f32(-3.402_823_5e38),
            },
            max_loop,
            LoopStmt::LetScalar {
                name: sum_s.clone(),
                init: LoopExpr::f32(0.0),
            },
            sum_loop,
        ];
        if op_name == "fused_log_softmax" {
            row_stmts.push(LoopStmt::LetScalar {
                name: lse_s.clone(),
                init: LoopExpr::binary(
                    BinaryLoopOp::Add,
                    LoopExpr::var(&max_s),
                    LoopExpr::unary(UnaryLoopOp::Log, LoopExpr::var(&sum_s)),
                ),
            });
            row_stmts.push(vec_col_assign_for(
                ctx,
                cols,
                rc_idx.clone(),
                LoopExpr::binary(
                    BinaryLoopOp::Sub,
                    LoopExpr::load(x, rc_idx),
                    LoopExpr::var(lse_s),
                ),
            ));
        } else {
            row_stmts.push(vec_col_assign_for(
                ctx,
                cols,
                rc_idx.clone(),
                LoopExpr::binary(
                    BinaryLoopOp::Div,
                    LoopExpr::load(ctx.dst, rc_idx),
                    LoopExpr::var(sum_s),
                ),
            ));
        }
        body.push(par_for("row", rows, ctx.cfg.parallel, row_stmts));
        return;
    }

    let eps = ctx
        .op
        .attributes
        .get("eps")
        .and_then(|a| a.as_float())
        .unwrap_or(1e-5) as f32;

    if op_name == "fused_layernorm" {
        let sum_s = ctx.fresh_scalar("ln_sum");
        let mean_s = ctx.fresh_scalar("ln_mean");
        let var_s = ctx.fresh_scalar("ln_var");
        let inv_s = ctx.fresh_scalar("ln_inv");
        let mean_loop = seq_for(
            "col",
            cols,
            vec![LoopStmt::SetScalar {
                name: sum_s.clone(),
                expr: LoopExpr::binary(
                    BinaryLoopOp::Add,
                    LoopExpr::var(&sum_s),
                    LoopExpr::load(&x, rc_idx.clone()),
                ),
            }],
        );
        let diff = LoopExpr::binary(
            BinaryLoopOp::Sub,
            LoopExpr::load(&x, rc_idx.clone()),
            LoopExpr::var(&mean_s),
        );
        let var_loop = seq_for(
            "col",
            cols,
            vec![LoopStmt::SetScalar {
                name: var_s.clone(),
                expr: LoopExpr::binary(
                    BinaryLoopOp::Add,
                    LoopExpr::var(&var_s),
                    LoopExpr::binary(BinaryLoopOp::Mul, diff.clone(), diff.clone()),
                ),
            }],
        );
        let mut norm_val = LoopExpr::binary(BinaryLoopOp::Mul, diff, LoopExpr::var(&inv_s));
        if let Some(&g_id) = ctx.op.operands.get(1) {
            let g_name = ctx.ident(g_id);
            let g_len = tensor_len(ctx.module, g_id);
            let g_idx = if g_len <= cols {
                IndexExpr::var("col")
            } else {
                rc_idx.clone()
            };
            norm_val = LoopExpr::binary(BinaryLoopOp::Mul, norm_val, LoopExpr::load(g_name, g_idx));
        }
        if let Some(&b_id) = ctx.op.operands.get(2) {
            let b_name = ctx.ident(b_id);
            let b_len = tensor_len(ctx.module, b_id);
            let b_idx = if b_len <= cols {
                IndexExpr::var("col")
            } else {
                rc_idx.clone()
            };
            norm_val = LoopExpr::binary(BinaryLoopOp::Add, norm_val, LoopExpr::load(b_name, b_idx));
        }
        let apply_loop = vec_col_assign_for(ctx, cols, rc_idx, norm_val);
        body.push(par_for(
            "row",
            rows,
            ctx.cfg.parallel,
            vec![
                LoopStmt::LetScalar {
                    name: sum_s.clone(),
                    init: LoopExpr::f32(0.0),
                },
                mean_loop,
                LoopStmt::LetScalar {
                    name: mean_s,
                    init: LoopExpr::binary(
                        BinaryLoopOp::Div,
                        LoopExpr::var(&sum_s),
                        LoopExpr::f32(cols as f32),
                    ),
                },
                LoopStmt::LetScalar {
                    name: var_s.clone(),
                    init: LoopExpr::f32(0.0),
                },
                var_loop,
                LoopStmt::LetScalar {
                    name: inv_s,
                    init: LoopExpr::unary(
                        UnaryLoopOp::Rsqrt,
                        LoopExpr::binary(
                            BinaryLoopOp::Add,
                            LoopExpr::binary(
                                BinaryLoopOp::Div,
                                LoopExpr::var(&var_s),
                                LoopExpr::f32(cols as f32),
                            ),
                            LoopExpr::f32(eps),
                        ),
                    ),
                },
                apply_loop,
            ],
        ));
        return;
    }

    // RMSNorm / ResidualRMSNorm
    let res_opt = (op_name == "fused_residual_rmsnorm" && ctx.op.operands.len() >= 2)
        .then(|| ctx.ident(ctx.op.operands[1]));
    let w_operand_idx = if res_opt.is_some() { 2 } else { 1 };
    let w_opt = ctx.op.operands.get(w_operand_idx).map(|&wid| {
        let len = tensor_len(ctx.module, wid);
        (ctx.ident(wid), len)
    });

    let elem_h = match &res_opt {
        Some(r) => LoopExpr::binary(
            BinaryLoopOp::Add,
            LoopExpr::load(&x, rc_idx.clone()),
            LoopExpr::load(r, rc_idx.clone()),
        ),
        None => LoopExpr::load(&x, rc_idx.clone()),
    };
    let sq_s = ctx.fresh_scalar("rms_sq");
    let inv_s = ctx.fresh_scalar("rms_inv");
    let sq_loop = seq_for(
        "col",
        cols,
        vec![LoopStmt::SetScalar {
            name: sq_s.clone(),
            expr: LoopExpr::binary(
                BinaryLoopOp::Add,
                LoopExpr::var(&sq_s),
                LoopExpr::binary(BinaryLoopOp::Mul, elem_h.clone(), elem_h.clone()),
            ),
        }],
    );
    let mut scaled_h = LoopExpr::binary(BinaryLoopOp::Mul, elem_h, LoopExpr::var(&inv_s));
    if let Some((w_name, w_len)) = w_opt {
        let w_idx = if w_len <= cols {
            IndexExpr::var("col")
        } else {
            rc_idx.clone()
        };
        scaled_h = LoopExpr::binary(BinaryLoopOp::Mul, scaled_h, LoopExpr::load(w_name, w_idx));
    }
    let apply_loop = vec_col_assign_for(ctx, cols, rc_idx, scaled_h);
    body.push(par_for(
        "row",
        rows,
        ctx.cfg.parallel,
        vec![
            LoopStmt::LetScalar {
                name: sq_s.clone(),
                init: LoopExpr::f32(0.0),
            },
            sq_loop,
            LoopStmt::LetScalar {
                name: inv_s,
                init: LoopExpr::unary(
                    UnaryLoopOp::Rsqrt,
                    LoopExpr::binary(
                        BinaryLoopOp::Add,
                        LoopExpr::binary(
                            BinaryLoopOp::Div,
                            LoopExpr::var(sq_s),
                            LoopExpr::f32(cols as f32),
                        ),
                        LoopExpr::f32(eps),
                    ),
                ),
            },
            apply_loop,
        ],
    ));
}

const ATTN_KV_TILE: usize = 64;
const ATTN_SPLIT_KV_MAX_SEQ_Q: usize = 4;
const ATTN_MAX_KV_SPLITS: usize = 64;
const ATTN_NEG_INF_INIT: f32 = -1.0e30;

struct FusedAttentionSpec {
    q: String,
    k: String,
    v: String,
    mask: Option<(String, usize)>,
    seq_q: usize,
    d_head: usize,
    seq_kv: usize,
    d_v: usize,
    k_transposed: bool,
    scale: f32,
}

fn attn_acc_idx(o_acc_base: Option<&IndexExpr>) -> IndexExpr {
    match o_acc_base {
        Some(base) => base.clone() + IndexExpr::var("dv"),
        None => IndexExpr::var("dv"),
    }
}

fn build_inv_sum_stmts(l_var: &str, inv_var: &str) -> Vec<LoopStmt> {
    vec![
        LoopStmt::LetScalar {
            name: inv_var.to_string(),
            init: LoopExpr::f32(0.0),
        },
        LoopStmt::If {
            cond: LoopCond::non_zero(LoopExpr::cmp(
                CmpLoopOp::Gt,
                LoopExpr::var(l_var),
                LoopExpr::f32(0.0),
            )),
            then_body: vec![LoopStmt::SetScalar {
                name: inv_var.to_string(),
                expr: LoopExpr::binary(BinaryLoopOp::Div, LoopExpr::f32(1.0), LoopExpr::var(l_var)),
            }],
            else_body: Vec::new(),
        },
    ]
}

#[allow(clippy::too_many_arguments)]
fn build_attn_tile_stmts(
    ctx: &mut LowerCtx<'_>,
    spec: &FusedAttentionSpec,
    qi_expr: &IndexExpr,
    kj_var: &str,
    kj_expr: &IndexExpr,
    tile_len: usize,
    needs_bounds_guard: bool,
    s_tile_buf: &str,
    o_acc_buf: &str,
    o_acc_base: Option<&IndexExpr>,
    m_prev: &str,
    l_prev: &str,
    rescale_cond: Option<LoopCond>,
) -> Vec<LoopStmt> {
    let dot_s = ctx.fresh_scalar("attn_dot");
    let score_s = ctx.fresh_scalar("attn_score");
    let w_s = ctx.fresh_scalar("attn_w");

    let q_idx = if spec.seq_q == 1 {
        IndexExpr::var("dh")
    } else {
        qi_expr.clone() * IndexExpr::u(spec.d_head) + IndexExpr::var("dh")
    };
    let k_idx = if spec.k_transposed {
        kj_expr.clone() * IndexExpr::u(spec.d_head) + IndexExpr::var("dh")
    } else {
        IndexExpr::var("dh") * IndexExpr::u(spec.seq_kv) + kj_expr.clone()
    };

    let dot_loop = seq_for(
        "dh",
        spec.d_head,
        vec![LoopStmt::SetScalar {
            name: dot_s.clone(),
            expr: LoopExpr::binary(
                BinaryLoopOp::Add,
                LoopExpr::var(&dot_s),
                LoopExpr::binary(
                    BinaryLoopOp::Mul,
                    LoopExpr::load(&spec.q, q_idx),
                    LoopExpr::load(&spec.k, k_idx),
                ),
            ),
        }],
    );

    let mut scaled_score = LoopExpr::binary(
        BinaryLoopOp::Mul,
        LoopExpr::var(&dot_s),
        LoopExpr::f32(spec.scale),
    );
    if let Some((ref mask_name, mask_len)) = spec.mask {
        let flat_pos = if spec.seq_q == 1 {
            kj_expr.clone()
        } else {
            qi_expr.clone() * IndexExpr::u(spec.seq_kv) + kj_expr.clone()
        };
        let mask_idx = if mask_len >= spec.seq_q * spec.seq_kv {
            flat_pos
        } else {
            flat_pos % IndexExpr::u(mask_len)
        };
        scaled_score = LoopExpr::binary(
            BinaryLoopOp::Add,
            scaled_score,
            LoopExpr::load(mask_name, mask_idx),
        );
    }

    let mut stmts = Vec::new();
    let (m_score_target, m_exp_var, m_new_opt) = if rescale_cond.is_some() {
        let m_tile = ctx.fresh_scalar("attn_mtile");
        let m_new = ctx.fresh_scalar("attn_mnew");
        stmts.push(LoopStmt::LetScalar {
            name: m_tile.clone(),
            init: LoopExpr::f32(ATTN_NEG_INF_INIT),
        });
        (m_tile, m_new.clone(), Some(m_new))
    } else {
        (m_prev.to_string(), m_prev.to_string(), None)
    };

    let score_inner = vec![
        LoopStmt::LetScalar {
            name: dot_s,
            init: LoopExpr::f32(0.0),
        },
        dot_loop,
        LoopStmt::LetScalar {
            name: score_s.clone(),
            init: scaled_score,
        },
        LoopStmt::Assign {
            dst: s_tile_buf.to_string(),
            index: IndexExpr::var(kj_var),
            expr: LoopExpr::var(&score_s),
        },
        LoopStmt::SetScalar {
            name: m_score_target.clone(),
            expr: LoopExpr::binary(
                BinaryLoopOp::Max,
                LoopExpr::var(&m_score_target),
                LoopExpr::var(&score_s),
            ),
        },
    ];
    let score_body = if needs_bounds_guard {
        vec![LoopStmt::If {
            cond: LoopCond::in_bounds(kj_expr.clone(), 0, spec.seq_kv as i64),
            then_body: score_inner,
            else_body: Vec::new(),
        }]
    } else {
        score_inner
    };
    stmts.push(seq_for(kj_var, tile_len, score_body));

    if let (Some(cond), Some(m_new)) = (rescale_cond, &m_new_opt) {
        let alpha_s = ctx.fresh_scalar("attn_alpha");
        let acc_idx = attn_acc_idx(o_acc_base);
        stmts.push(LoopStmt::LetScalar {
            name: m_new.clone(),
            init: LoopExpr::binary(
                BinaryLoopOp::Max,
                LoopExpr::var(m_prev),
                LoopExpr::var(&m_score_target),
            ),
        });
        stmts.push(LoopStmt::If {
            cond,
            then_body: vec![
                LoopStmt::LetScalar {
                    name: alpha_s.clone(),
                    init: LoopExpr::unary(
                        UnaryLoopOp::Exp,
                        LoopExpr::binary(
                            BinaryLoopOp::Sub,
                            LoopExpr::var(m_prev),
                            LoopExpr::var(m_new),
                        ),
                    ),
                },
                LoopStmt::SetScalar {
                    name: l_prev.to_string(),
                    expr: LoopExpr::binary(
                        BinaryLoopOp::Mul,
                        LoopExpr::var(l_prev),
                        LoopExpr::var(&alpha_s),
                    ),
                },
                vec_for(
                    "dv",
                    spec.d_v,
                    ctx.cfg,
                    vec![LoopStmt::Assign {
                        dst: o_acc_buf.to_string(),
                        index: acc_idx.clone(),
                        expr: LoopExpr::binary(
                            BinaryLoopOp::Mul,
                            LoopExpr::load(o_acc_buf, acc_idx),
                            LoopExpr::var(&alpha_s),
                        ),
                    }],
                ),
            ],
            else_body: Vec::new(),
        });
    }

    let v_idx = kj_expr.clone() * IndexExpr::u(spec.d_v) + IndexExpr::var("dv");
    let acc_idx = attn_acc_idx(o_acc_base);
    let pv_inner = vec![
        LoopStmt::LetScalar {
            name: w_s.clone(),
            init: LoopExpr::unary(
                UnaryLoopOp::Exp,
                LoopExpr::binary(
                    BinaryLoopOp::Sub,
                    LoopExpr::load(s_tile_buf, IndexExpr::var(kj_var)),
                    LoopExpr::var(&m_exp_var),
                ),
            ),
        },
        LoopStmt::SetScalar {
            name: l_prev.to_string(),
            expr: LoopExpr::binary(
                BinaryLoopOp::Add,
                LoopExpr::var(l_prev),
                LoopExpr::var(&w_s),
            ),
        },
        vec_for(
            "dv",
            spec.d_v,
            ctx.cfg,
            vec![LoopStmt::Assign {
                dst: o_acc_buf.to_string(),
                index: acc_idx.clone(),
                expr: LoopExpr::binary(
                    BinaryLoopOp::Add,
                    LoopExpr::load(o_acc_buf, acc_idx),
                    LoopExpr::binary(
                        BinaryLoopOp::Mul,
                        LoopExpr::var(&w_s),
                        LoopExpr::load(&spec.v, v_idx),
                    ),
                ),
            }],
        ),
    ];
    let pv_body = if needs_bounds_guard {
        vec![LoopStmt::If {
            cond: LoopCond::in_bounds(kj_expr.clone(), 0, spec.seq_kv as i64),
            then_body: pv_inner,
            else_body: Vec::new(),
        }]
    } else {
        pv_inner
    };
    stmts.push(seq_for(kj_var, tile_len, pv_body));

    if let Some(m_new) = m_new_opt {
        stmts.push(LoopStmt::SetScalar {
            name: m_prev.to_string(),
            expr: LoopExpr::var(m_new),
        });
    }
    stmts
}

fn lower_fused_attention_tiled(
    ctx: &mut LowerCtx<'_>,
    spec: &FusedAttentionSpec,
    kv_tile: usize,
    body: &mut Vec<LoopStmt>,
) {
    let num_tiles = spec.seq_kv.div_ceil(kv_tile);
    let o_acc_buf = ctx.fresh_scalar("attn_oacc");
    let s_tile_buf = ctx.fresh_scalar("attn_stile");
    let m_prev = ctx.fresh_scalar("attn_max");
    let l_prev = ctx.fresh_scalar("attn_sum");
    let inv_sum = ctx.fresh_scalar("attn_inv");
    let local_o_acc = spec.d_v <= STACK_ARENA_MAX_ELEMS;

    if !local_o_acc {
        body.push(LoopStmt::Alloc {
            name: o_acc_buf.clone(),
            len: spec.seq_q * spec.d_v,
        });
    }

    let qi_expr = IndexExpr::var("qi");
    let o_acc_base = if local_o_acc {
        None
    } else {
        Some(qi_expr.clone() * IndexExpr::u(spec.d_v))
    };

    let mut row_body = Vec::new();
    if local_o_acc {
        row_body.push(LoopStmt::Alloc {
            name: o_acc_buf.clone(),
            len: spec.d_v,
        });
    } else {
        let init_idx = attn_acc_idx(o_acc_base.as_ref());
        row_body.push(vec_for(
            "dv",
            spec.d_v,
            ctx.cfg,
            vec![LoopStmt::Assign {
                dst: o_acc_buf.clone(),
                index: init_idx,
                expr: LoopExpr::f32(0.0),
            }],
        ));
    }
    row_body.push(LoopStmt::Alloc {
        name: s_tile_buf.clone(),
        len: kv_tile,
    });
    row_body.push(LoopStmt::LetScalar {
        name: m_prev.clone(),
        init: LoopExpr::f32(ATTN_NEG_INF_INIT),
    });
    row_body.push(LoopStmt::LetScalar {
        name: l_prev.clone(),
        init: LoopExpr::f32(0.0),
    });

    if num_tiles == 1 {
        let kj_expr = IndexExpr::var("kj");
        let tile_stmts = build_attn_tile_stmts(
            ctx,
            spec,
            &qi_expr,
            "kj",
            &kj_expr,
            spec.seq_kv,
            false,
            &s_tile_buf,
            &o_acc_buf,
            o_acc_base.as_ref(),
            &m_prev,
            &l_prev,
            None,
        );
        row_body.extend(tile_stmts);
    } else {
        let kj_expr = IndexExpr::var("kt") * IndexExpr::u(kv_tile) + IndexExpr::var("ti");
        let needs_guard = !spec.seq_kv.is_multiple_of(kv_tile);
        let tile_stmts = build_attn_tile_stmts(
            ctx,
            spec,
            &qi_expr,
            "ti",
            &kj_expr,
            kv_tile,
            needs_guard,
            &s_tile_buf,
            &o_acc_buf,
            o_acc_base.as_ref(),
            &m_prev,
            &l_prev,
            Some(LoopCond::in_bounds(
                IndexExpr::var("kt"),
                1,
                num_tiles as i64,
            )),
        );
        row_body.push(seq_for("kt", num_tiles, tile_stmts));
    }

    row_body.extend(build_inv_sum_stmts(&l_prev, &inv_sum));
    let acc_idx = attn_acc_idx(o_acc_base.as_ref());
    let out_idx = qi_expr * IndexExpr::u(spec.d_v) + IndexExpr::var("dv");
    row_body.push(vec_for(
        "dv",
        spec.d_v,
        ctx.cfg,
        vec![LoopStmt::Assign {
            dst: ctx.dst.to_string(),
            index: out_idx,
            expr: LoopExpr::binary(
                BinaryLoopOp::Mul,
                LoopExpr::load(&o_acc_buf, acc_idx),
                LoopExpr::var(&inv_sum),
            ),
        }],
    ));

    body.push(par_for("qi", spec.seq_q, ctx.cfg.parallel, row_body));
}

fn lower_fused_attention_split_kv(
    ctx: &mut LowerCtx<'_>,
    spec: &FusedAttentionSpec,
    kv_tile: usize,
    body: &mut Vec<LoopStmt>,
) {
    let total_tiles = spec.seq_kv.div_ceil(kv_tile);
    let num_splits = total_tiles.clamp(2, ATTN_MAX_KV_SPLITS);
    let tiles_per_split = total_tiles.div_ceil(num_splits);
    let total_split_slots = spec.seq_q * num_splits;

    let partial_max = ctx.fresh_scalar("attn_pmax");
    let partial_sum = ctx.fresh_scalar("attn_psum");
    let partial_acc = ctx.fresh_scalar("attn_pacc");
    let s_tile_buf = ctx.fresh_scalar("attn_stile");
    let m_prev = ctx.fresh_scalar("attn_max");
    let l_prev = ctx.fresh_scalar("attn_sum");

    body.push(LoopStmt::Alloc {
        name: partial_max.clone(),
        len: total_split_slots,
    });
    body.push(LoopStmt::Alloc {
        name: partial_sum.clone(),
        len: total_split_slots,
    });
    body.push(LoopStmt::Alloc {
        name: partial_acc.clone(),
        len: total_split_slots * spec.d_v,
    });

    // Stage 1: parallel online softmax across KV splits.
    let (stage1_var, qi_expr, sp_expr, split_slot_expr) = if spec.seq_q == 1 {
        (
            "sp",
            IndexExpr::u(0),
            IndexExpr::var("sp"),
            IndexExpr::var("sp"),
        )
    } else {
        (
            "qs",
            IndexExpr::var("qs") / IndexExpr::u(num_splits),
            IndexExpr::var("qs") % IndexExpr::u(num_splits),
            IndexExpr::var("qs"),
        )
    };
    let acc_base = split_slot_expr.clone() * IndexExpr::u(spec.d_v);

    let mut stage1_body = vec![
        LoopStmt::Alloc {
            name: s_tile_buf.clone(),
            len: kv_tile,
        },
        LoopStmt::LetScalar {
            name: m_prev.clone(),
            init: LoopExpr::f32(ATTN_NEG_INF_INIT),
        },
        LoopStmt::LetScalar {
            name: l_prev.clone(),
            init: LoopExpr::f32(0.0),
        },
        vec_for(
            "dv",
            spec.d_v,
            ctx.cfg,
            vec![LoopStmt::Assign {
                dst: partial_acc.clone(),
                index: acc_base.clone() + IndexExpr::var("dv"),
                expr: LoopExpr::f32(0.0),
            }],
        ),
    ];

    let covered_kv = num_splits * tiles_per_split * kv_tile;
    let needs_guard = covered_kv != spec.seq_kv;
    if tiles_per_split == 1 {
        let kj_expr = sp_expr * IndexExpr::u(kv_tile) + IndexExpr::var("ti");
        let tile_stmts = build_attn_tile_stmts(
            ctx,
            spec,
            &qi_expr,
            "ti",
            &kj_expr,
            kv_tile,
            needs_guard,
            &s_tile_buf,
            &partial_acc,
            Some(&acc_base),
            &m_prev,
            &l_prev,
            None,
        );
        stage1_body.extend(tile_stmts);
    } else {
        let tile_idx = sp_expr * IndexExpr::u(tiles_per_split) + IndexExpr::var("lt");
        let kj_expr = tile_idx * IndexExpr::u(kv_tile) + IndexExpr::var("ti");
        let tile_stmts = build_attn_tile_stmts(
            ctx,
            spec,
            &qi_expr,
            "ti",
            &kj_expr,
            kv_tile,
            needs_guard,
            &s_tile_buf,
            &partial_acc,
            Some(&acc_base),
            &m_prev,
            &l_prev,
            Some(LoopCond::in_bounds(
                IndexExpr::var("lt"),
                1,
                tiles_per_split as i64,
            )),
        );
        stage1_body.push(seq_for("lt", tiles_per_split, tile_stmts));
    }

    stage1_body.push(LoopStmt::Assign {
        dst: partial_max.clone(),
        index: split_slot_expr.clone(),
        expr: LoopExpr::var(&m_prev),
    });
    stage1_body.push(LoopStmt::Assign {
        dst: partial_sum.clone(),
        index: split_slot_expr,
        expr: LoopExpr::var(&l_prev),
    });

    body.push(par_for(
        stage1_var,
        total_split_slots,
        ctx.cfg.parallel,
        stage1_body,
    ));

    // Stage 2: parallel merge of partial (max, sum, acc) states into dst.
    let g_max = ctx.fresh_scalar("attn_gmax");
    let g_sum = ctx.fresh_scalar("attn_gsum");
    let g_acc = ctx.fresh_scalar("attn_gacc");
    let alpha_s = ctx.fresh_scalar("attn_alpha");
    let inv_sum = ctx.fresh_scalar("attn_inv");

    let (stage2_var, stage2_upper, s2_base, s2_dv, out_idx) = if spec.seq_q == 1 {
        (
            "dv",
            spec.d_v,
            None,
            IndexExpr::var("dv"),
            IndexExpr::var("dv"),
        )
    } else {
        (
            "qd",
            spec.seq_q * spec.d_v,
            Some((IndexExpr::var("qd") / IndexExpr::u(spec.d_v)) * IndexExpr::u(num_splits)),
            IndexExpr::var("qd") % IndexExpr::u(spec.d_v),
            IndexExpr::var("qd"),
        )
    };
    let s2_slot = match s2_base {
        Some(base) => base + IndexExpr::var("sp"),
        None => IndexExpr::var("sp"),
    };
    let pacc_idx = s2_slot.clone() * IndexExpr::u(spec.d_v) + s2_dv;

    let mut stage2_body = vec![
        LoopStmt::LetScalar {
            name: g_max.clone(),
            init: LoopExpr::f32(ATTN_NEG_INF_INIT),
        },
        seq_for(
            "sp",
            num_splits,
            vec![LoopStmt::SetScalar {
                name: g_max.clone(),
                expr: LoopExpr::binary(
                    BinaryLoopOp::Max,
                    LoopExpr::var(&g_max),
                    LoopExpr::load(&partial_max, s2_slot.clone()),
                ),
            }],
        ),
        LoopStmt::LetScalar {
            name: g_sum.clone(),
            init: LoopExpr::f32(0.0),
        },
        LoopStmt::LetScalar {
            name: g_acc.clone(),
            init: LoopExpr::f32(0.0),
        },
        seq_for(
            "sp",
            num_splits,
            vec![
                LoopStmt::LetScalar {
                    name: alpha_s.clone(),
                    init: LoopExpr::unary(
                        UnaryLoopOp::Exp,
                        LoopExpr::binary(
                            BinaryLoopOp::Sub,
                            LoopExpr::load(&partial_max, s2_slot.clone()),
                            LoopExpr::var(&g_max),
                        ),
                    ),
                },
                LoopStmt::SetScalar {
                    name: g_sum.clone(),
                    expr: LoopExpr::binary(
                        BinaryLoopOp::Add,
                        LoopExpr::var(&g_sum),
                        LoopExpr::binary(
                            BinaryLoopOp::Mul,
                            LoopExpr::load(&partial_sum, s2_slot),
                            LoopExpr::var(&alpha_s),
                        ),
                    ),
                },
                LoopStmt::SetScalar {
                    name: g_acc.clone(),
                    expr: LoopExpr::binary(
                        BinaryLoopOp::Add,
                        LoopExpr::var(&g_acc),
                        LoopExpr::binary(
                            BinaryLoopOp::Mul,
                            LoopExpr::load(&partial_acc, pacc_idx),
                            LoopExpr::var(&alpha_s),
                        ),
                    ),
                },
            ],
        ),
    ];
    stage2_body.extend(build_inv_sum_stmts(&g_sum, &inv_sum));
    stage2_body.push(LoopStmt::Assign {
        dst: ctx.dst.to_string(),
        index: out_idx,
        expr: LoopExpr::binary(
            BinaryLoopOp::Mul,
            LoopExpr::var(&g_acc),
            LoopExpr::var(&inv_sum),
        ),
    });

    body.push(par_for(
        stage2_var,
        stage2_upper,
        ctx.cfg.parallel,
        stage2_body,
    ));
}

fn lower_fused_attention(ctx: &mut LowerCtx<'_>, op_name: &str, body: &mut Vec<LoopStmt>) {
    let q = ctx.ident(ctx.op.operands[0]);
    let k = ctx.ident(ctx.op.operands[1]);
    let v = ctx.ident(ctx.op.operands[2]);
    let mask = ctx.op.operands.get(3).map(|&m| {
        let name = ctx.ident(m);
        let len = tensor_len(ctx.module, m).max(1);
        (name, len)
    });
    let q_dims = ctx.dims_of(ctx.op.operands[0]);
    let v_dims = ctx.dims_of(ctx.op.operands[2]);
    let seq_q = (*q_dims.first().unwrap_or(&1)).max(1);
    let d_head = (*q_dims.get(1).unwrap_or(&1)).max(1);
    let seq_kv = (*v_dims.first().unwrap_or(&seq_q)).max(1);
    let d_v = (*v_dims.get(1).unwrap_or(&d_head)).max(1);
    let k_transposed = ctx
        .op
        .attributes
        .get("k_transposed")
        .is_some_and(|a| matches!(a, Attribute::Bool(true)));
    let scale = ctx
        .op
        .attributes
        .get("scale")
        .and_then(|a| a.as_float())
        .map(|s| s as f32)
        .unwrap_or(1.0);

    let kv_tile = ATTN_KV_TILE.min(seq_kv).max(1);
    let use_split_kv = seq_q <= ATTN_SPLIT_KV_MAX_SEQ_Q && seq_kv > kv_tile;
    let spec = FusedAttentionSpec {
        q,
        k,
        v,
        mask,
        seq_q,
        d_head,
        seq_kv,
        d_v,
        k_transposed,
        scale,
    };

    if use_split_kv {
        let num_splits = spec.seq_kv.div_ceil(kv_tile).clamp(2, ATTN_MAX_KV_SPLITS);
        body.push(LoopStmt::Comment(format!(
            "Fused scaled dot-product attention (split-KV, {op_name}) seq_q={seq_q} \
             seq_kv={seq_kv} d_v={d_v} kv_tile={kv_tile} splits={num_splits}"
        )));
        lower_fused_attention_split_kv(ctx, &spec, kv_tile, body);
    } else {
        body.push(LoopStmt::Comment(format!(
            "Fused scaled dot-product attention (tiled online softmax, {op_name}) \
             seq_q={seq_q} seq_kv={seq_kv} d_v={d_v} kv_tile={kv_tile}"
        )));
        lower_fused_attention_tiled(ctx, &spec, kv_tile, body);
    }
}

fn lower_fused_gated_mlp(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) {
    let x = ctx.ident(ctx.op.operands[0]);
    let x_dims = ctx.dims_of(ctx.op.operands[0]);
    let out_dims = &ctx.res_dims;
    let n = (*out_dims.last().unwrap_or(&ctx.len)).max(1);
    let m = (ctx.len / n).max(1);
    let k = (*x_dims.last().unwrap_or(&1)).max(1);
    let packed = ctx
        .op
        .attributes
        .get("packed_rhs")
        .is_some_and(|a| matches!(a, Attribute::Bool(true)));
    let is_geglu = ctx.op.attributes.get("activation").and_then(|a| a.as_str()) == Some("geglu");
    let gate_s = ctx.fresh_scalar("mlp_gate");
    let up_s = ctx.fresh_scalar("mlp_up");
    let x_idx = IndexExpr::var("row") * IndexExpr::u(k) + IndexExpr::var("kk");
    let (w_gate_expr, w_up_expr) = if ctx.op.operands.len() >= 3 {
        let wg = ctx.ident(ctx.op.operands[1]);
        let wu = ctx.ident(ctx.op.operands[2]);
        let w_idx = if packed {
            IndexExpr::var("col") * IndexExpr::u(k) + IndexExpr::var("kk")
        } else {
            IndexExpr::var("kk") * IndexExpr::u(n) + IndexExpr::var("col")
        };
        (LoopExpr::load(wg, w_idx.clone()), LoopExpr::load(wu, w_idx))
    } else {
        let w = ctx.ident(ctx.op.operands[1]);
        let (g_idx, u_idx) = if packed {
            (
                IndexExpr::var("col") * IndexExpr::u(k) + IndexExpr::var("kk"),
                (IndexExpr::var("col") + IndexExpr::u(n)) * IndexExpr::u(k) + IndexExpr::var("kk"),
            )
        } else {
            (
                IndexExpr::var("kk") * IndexExpr::u(2 * n) + IndexExpr::var("col"),
                IndexExpr::var("kk") * IndexExpr::u(2 * n)
                    + (IndexExpr::var("col") + IndexExpr::u(n)),
            )
        };
        (LoopExpr::load(&w, g_idx), LoopExpr::load(w, u_idx))
    };
    let gate_act = if is_geglu {
        gelu_expr(LoopExpr::var(&gate_s))
    } else {
        LoopExpr::binary(
            BinaryLoopOp::Mul,
            LoopExpr::var(&gate_s),
            LoopExpr::unary(UnaryLoopOp::Logistic, LoopExpr::var(&gate_s)),
        )
    };
    let out_idx = IndexExpr::var("row") * IndexExpr::u(n) + IndexExpr::var("col");
    let k_loop = seq_for(
        "kk",
        k,
        vec![
            LoopStmt::SetScalar {
                name: gate_s.clone(),
                expr: LoopExpr::binary(
                    BinaryLoopOp::Add,
                    LoopExpr::var(&gate_s),
                    LoopExpr::binary(
                        BinaryLoopOp::Mul,
                        LoopExpr::load(&x, x_idx.clone()),
                        w_gate_expr,
                    ),
                ),
            },
            LoopStmt::SetScalar {
                name: up_s.clone(),
                expr: LoopExpr::binary(
                    BinaryLoopOp::Add,
                    LoopExpr::var(&up_s),
                    LoopExpr::binary(BinaryLoopOp::Mul, LoopExpr::load(x, x_idx), w_up_expr),
                ),
            },
        ],
    );
    let col_loop = seq_for(
        "col",
        n,
        vec![
            LoopStmt::LetScalar {
                name: gate_s,
                init: LoopExpr::f32(0.0),
            },
            LoopStmt::LetScalar {
                name: up_s.clone(),
                init: LoopExpr::f32(0.0),
            },
            k_loop,
            LoopStmt::Assign {
                dst: ctx.dst.to_string(),
                index: out_idx,
                expr: LoopExpr::binary(BinaryLoopOp::Mul, gate_act, LoopExpr::var(up_s)),
            },
        ],
    );
    body.push(LoopStmt::Comment(format!(
        "Fused gated MLP (fused_gated_mlp) {m}x{k}x{n}"
    )));
    body.push(par_for("row", m, ctx.cfg.parallel, vec![col_loop]));
}

fn lower_fused_moe(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) {
    let x = ctx.ident(ctx.op.operands[0]);
    let w0 = ctx.ident(ctx.op.operands[1]);
    let w1 = ctx.ident(ctx.op.operands[2]);
    let g0 = ctx.ident(ctx.op.operands[3]);
    let g1 = ctx.ident(ctx.op.operands[4]);
    let g0_len = tensor_len(ctx.module, ctx.op.operands[3]).max(1);
    let g1_len = tensor_len(ctx.module, ctx.op.operands[4]).max(1);
    let x_dims = ctx.dims_of(ctx.op.operands[0]);
    let n = (*ctx.res_dims.last().unwrap_or(&ctx.len)).max(1);
    let m = (ctx.len / n).max(1);
    let k = (*x_dims.last().unwrap_or(&1)).max(1);
    let e0_s = ctx.fresh_scalar("moe_e0");
    let e1_s = ctx.fresh_scalar("moe_e1");
    let x_idx = IndexExpr::var("row") * IndexExpr::u(k) + IndexExpr::var("kk");
    let w_idx = IndexExpr::var("kk") * IndexExpr::u(n) + IndexExpr::var("col");
    let out_idx = IndexExpr::var("row") * IndexExpr::u(n) + IndexExpr::var("col");
    let g0_idx = if g0_len == 1 {
        IndexExpr::u(0)
    } else {
        out_idx.clone() % IndexExpr::u(g0_len)
    };
    let g1_idx = if g1_len == 1 {
        IndexExpr::u(0)
    } else {
        out_idx.clone() % IndexExpr::u(g1_len)
    };
    let k_loop = seq_for(
        "kk",
        k,
        vec![
            LoopStmt::SetScalar {
                name: e0_s.clone(),
                expr: LoopExpr::binary(
                    BinaryLoopOp::Add,
                    LoopExpr::var(&e0_s),
                    LoopExpr::binary(
                        BinaryLoopOp::Mul,
                        LoopExpr::load(&x, x_idx.clone()),
                        LoopExpr::load(w0, w_idx.clone()),
                    ),
                ),
            },
            LoopStmt::SetScalar {
                name: e1_s.clone(),
                expr: LoopExpr::binary(
                    BinaryLoopOp::Add,
                    LoopExpr::var(&e1_s),
                    LoopExpr::binary(
                        BinaryLoopOp::Mul,
                        LoopExpr::load(x, x_idx),
                        LoopExpr::load(w1, w_idx),
                    ),
                ),
            },
        ],
    );
    let col_loop = seq_for(
        "col",
        n,
        vec![
            LoopStmt::LetScalar {
                name: e0_s.clone(),
                init: LoopExpr::f32(0.0),
            },
            LoopStmt::LetScalar {
                name: e1_s.clone(),
                init: LoopExpr::f32(0.0),
            },
            k_loop,
            LoopStmt::Assign {
                dst: ctx.dst.to_string(),
                index: out_idx,
                expr: LoopExpr::binary(
                    BinaryLoopOp::Add,
                    LoopExpr::binary(
                        BinaryLoopOp::Mul,
                        LoopExpr::var(e0_s),
                        LoopExpr::load(g0, g0_idx),
                    ),
                    LoopExpr::binary(
                        BinaryLoopOp::Mul,
                        LoopExpr::var(e1_s),
                        LoopExpr::load(g1, g1_idx),
                    ),
                ),
            },
        ],
    );
    body.push(LoopStmt::Comment(format!(
        "Fused MoE (fused_moe) {m}x{k}x{n}"
    )));
    body.push(par_for("row", m, ctx.cfg.parallel, vec![col_loop]));
}

fn lower_fused_rope(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) {
    let x = ctx.ident(ctx.op.operands[0]);
    let cos = ctx.ident(ctx.op.operands[1]);
    let sin = ctx.ident(ctx.op.operands[2]);
    let cols = (*ctx.res_dims.last().unwrap_or(&ctx.len)).max(2);
    let rows = (ctx.len / cols).max(1);
    let half = cols / 2;

    let idx_lo = IndexExpr::var("row") * IndexExpr::u(cols) + IndexExpr::var("col");
    let idx_hi =
        IndexExpr::var("row") * IndexExpr::u(cols) + (IndexExpr::var("col") + IndexExpr::u(half));
    let lo_expr = LoopExpr::binary(
        BinaryLoopOp::Sub,
        LoopExpr::binary(
            BinaryLoopOp::Mul,
            LoopExpr::load(&x, idx_lo.clone()),
            LoopExpr::load(&cos, idx_lo.clone()),
        ),
        LoopExpr::binary(
            BinaryLoopOp::Mul,
            LoopExpr::load(&x, idx_hi.clone()),
            LoopExpr::load(&sin, idx_lo.clone()),
        ),
    );
    let hi_expr = LoopExpr::binary(
        BinaryLoopOp::Add,
        LoopExpr::binary(
            BinaryLoopOp::Mul,
            LoopExpr::load(&x, idx_hi.clone()),
            LoopExpr::load(&cos, idx_hi.clone()),
        ),
        LoopExpr::binary(
            BinaryLoopOp::Mul,
            LoopExpr::load(&x, idx_lo),
            LoopExpr::load(&sin, idx_hi.clone()),
        ),
    );
    let col_loop = vec_for(
        "col",
        half,
        ctx.cfg,
        vec![
            LoopStmt::Assign {
                dst: ctx.dst.to_string(),
                index: IndexExpr::var("row") * IndexExpr::u(cols) + IndexExpr::var("col"),
                expr: lo_expr,
            },
            LoopStmt::Assign {
                dst: ctx.dst.to_string(),
                index: idx_hi,
                expr: hi_expr,
            },
        ],
    );
    body.push(par_for("row", rows, ctx.cfg.parallel, vec![col_loop]));
}

fn lower_im2col(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) {
    let x = ctx.ident(ctx.op.operands[0]);
    let x_dims = ctx.dims_of(ctx.op.operands[0]);
    let attr_usize = |k: &str, default: usize| -> usize {
        match ctx.op.attributes.get(k) {
            Some(Attribute::Int(v)) => (*v).max(0) as usize,
            _ => default,
        }
    };
    let h_in = attr_usize("h_in", *x_dims.get(1).unwrap_or(&1));
    let w_in = attr_usize("w_in", *x_dims.get(2).unwrap_or(&1));
    let c_in = attr_usize("c_in", *x_dims.get(3).unwrap_or(&1)).max(1);
    let h_out = attr_usize("h_out", 1).max(1);
    let w_out = attr_usize("w_out", 1).max(1);
    let kh = attr_usize("kh", 1).max(1);
    let kw = attr_usize("kw", 1).max(1);
    let sh = attr_usize("stride_h", 1).max(1);
    let sw = attr_usize("stride_w", 1).max(1);
    let pad_h = attr_usize("pad_h", 0) as i64;
    let pad_w = attr_usize("pad_w", 0) as i64;
    let patch_cols = kh * kw * c_in;

    let ih = IndexExpr::var("oy") * IndexExpr::u(sh) + IndexExpr::var("r") - IndexExpr::c(pad_h);
    let iw = IndexExpr::var("ox") * IndexExpr::u(sw) + IndexExpr::var("s") - IndexExpr::c(pad_w);
    let row = IndexExpr::var("oy") * IndexExpr::u(w_out) + IndexExpr::var("ox");
    let col = (IndexExpr::var("r") * IndexExpr::u(kw) + IndexExpr::var("s")) * IndexExpr::u(c_in)
        + IndexExpr::var("c");
    let out_idx = row * IndexExpr::u(patch_cols) + col;
    let in_idx =
        (ih.clone() * IndexExpr::u(w_in) + iw.clone()) * IndexExpr::u(c_in) + IndexExpr::var("c");
    let cond = LoopCond::and(
        LoopCond::in_bounds(ih, 0, h_in as i64),
        LoopCond::in_bounds(iw, 0, w_in as i64),
    );
    let c_loop = vec_for(
        "c",
        c_in,
        ctx.cfg,
        vec![LoopStmt::If {
            cond,
            then_body: vec![LoopStmt::Assign {
                dst: ctx.dst.to_string(),
                index: out_idx.clone(),
                expr: LoopExpr::load(x, in_idx),
            }],
            else_body: vec![LoopStmt::Assign {
                dst: ctx.dst.to_string(),
                index: out_idx,
                expr: LoopExpr::f32(0.0),
            }],
        }],
    );
    let s_loop = seq_for("s", kw, vec![c_loop]);
    let r_loop = seq_for("r", kh, vec![s_loop]);
    let ox_loop = seq_for("ox", w_out, vec![r_loop]);
    body.push(par_for("oy", h_out, ctx.cfg.parallel, vec![ox_loop]));
}

fn lower_fused_loop_chain(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) -> Result<()> {
    let steps_str = ctx
        .op
        .attributes
        .get("steps")
        .and_then(|a| a.as_str())
        .unwrap_or("");
    let ext_names: Vec<String> = ctx
        .op
        .operands
        .iter()
        .copied()
        .map(|v| ctx.ident(v))
        .collect();
    let specs: Vec<&str> = steps_str.split(';').filter(|s| !s.is_empty()).collect();
    let mut step_exprs: Vec<LoopExpr> = Vec::with_capacity(specs.len());

    let resolve_tok = |tok: &str, prev: &[LoopExpr]| -> Result<LoopExpr> {
        let tok = tok.trim();
        if let Some(rest) = tok.strip_prefix('p')
            && !rest.is_empty()
            && rest.chars().all(|c| c.is_ascii_digit())
            && let Ok(p_idx) = rest.parse::<usize>()
        {
            if let Some(name) = ext_names.get(p_idx) {
                return Ok(LoopExpr::load(name, IndexExpr::var("idx")));
            }
            bail!("fused_loop_chain: external operand index `p{p_idx}` out of bounds");
        }
        if let Some(rest) = tok.strip_prefix('s')
            && !rest.is_empty()
            && rest.chars().all(|c| c.is_ascii_digit())
            && let Ok(s_idx) = rest.parse::<usize>()
            && let Some(e) = prev.get(s_idx)
        {
            return Ok(e.clone());
        }
        bail!("fused_loop_chain: invalid step token `{tok}`")
    };

    for spec in &specs {
        let Some((step_op, rest)) = spec.split_once('(') else {
            bail!("fused_loop_chain: malformed step `{spec}`");
        };
        let args: Vec<&str> = rest
            .trim_end_matches(')')
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .collect();
        let e = match (step_op.trim(), args.as_slice()) {
            ("neg", [a]) => LoopExpr::unary(UnaryLoopOp::Neg, resolve_tok(a, &step_exprs)?),
            ("abs", [a]) => LoopExpr::unary(UnaryLoopOp::Abs, resolve_tok(a, &step_exprs)?),
            ("exp", [a]) => LoopExpr::unary(UnaryLoopOp::Exp, resolve_tok(a, &step_exprs)?),
            ("log", [a]) => LoopExpr::unary(UnaryLoopOp::Log, resolve_tok(a, &step_exprs)?),
            ("tanh", [a]) => LoopExpr::unary(UnaryLoopOp::Tanh, resolve_tok(a, &step_exprs)?),
            ("sqrt", [a]) => LoopExpr::unary(UnaryLoopOp::Sqrt, resolve_tok(a, &step_exprs)?),
            ("rsqrt", [a]) => LoopExpr::unary(UnaryLoopOp::Rsqrt, resolve_tok(a, &step_exprs)?),
            ("sin", [a]) => LoopExpr::unary(UnaryLoopOp::Sin, resolve_tok(a, &step_exprs)?),
            ("cos", [a]) => LoopExpr::unary(UnaryLoopOp::Cos, resolve_tok(a, &step_exprs)?),
            ("sigmoid", [a]) => {
                LoopExpr::unary(UnaryLoopOp::Logistic, resolve_tok(a, &step_exprs)?)
            }
            ("round_nearest_even", [a]) => {
                LoopExpr::unary(UnaryLoopOp::RoundNearestEven, resolve_tok(a, &step_exprs)?)
            }
            ("gelu", [a]) => gelu_expr(resolve_tok(a, &step_exprs)?),
            ("add", [a, b]) => LoopExpr::binary(
                BinaryLoopOp::Add,
                resolve_tok(a, &step_exprs)?,
                resolve_tok(b, &step_exprs)?,
            ),
            ("sub", [a, b]) => LoopExpr::binary(
                BinaryLoopOp::Sub,
                resolve_tok(a, &step_exprs)?,
                resolve_tok(b, &step_exprs)?,
            ),
            ("mul", [a, b]) => LoopExpr::binary(
                BinaryLoopOp::Mul,
                resolve_tok(a, &step_exprs)?,
                resolve_tok(b, &step_exprs)?,
            ),
            ("div", [a, b]) => LoopExpr::binary(
                BinaryLoopOp::Div,
                resolve_tok(a, &step_exprs)?,
                resolve_tok(b, &step_exprs)?,
            ),
            ("max", [a, b]) => LoopExpr::binary(
                BinaryLoopOp::Max,
                resolve_tok(a, &step_exprs)?,
                resolve_tok(b, &step_exprs)?,
            ),
            ("min", [a, b]) => LoopExpr::binary(
                BinaryLoopOp::Min,
                resolve_tok(a, &step_exprs)?,
                resolve_tok(b, &step_exprs)?,
            ),
            _ => bail!("fused_loop_chain: unsupported op `{spec}`"),
        };
        step_exprs.push(e);
    }

    let final_expr = step_exprs
        .pop()
        .unwrap_or_else(|| LoopExpr::load(&ext_names[0], IndexExpr::var("idx")));
    body.push(pointwise_for(ctx, IndexExpr::var("idx"), final_expr));
    Ok(())
}

fn lower_reduce(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) {
    let src = ctx.ident(ctx.op.operands[0]);
    let src_dims = ctx.dims_of(ctx.op.operands[0]);
    let red_dims: Vec<usize> = ctx
        .op
        .attributes
        .get("dimensions")
        .and_then(|a| a.as_int_slice())
        .map(|s| {
            s.iter()
                .map(|&d| (d.max(0) as usize).min(src_dims.len().saturating_sub(1)))
                .collect()
        })
        .unwrap_or_else(|| vec![src_dims.len().saturating_sub(1)]);

    let kept_dims: Vec<usize> = (0..src_dims.len())
        .filter(|d| !red_dims.contains(d))
        .collect();
    let kept_shapes: Vec<usize> = kept_dims.iter().map(|&d| src_dims[d]).collect();
    let kept_strides = compute_strides(&kept_shapes);
    let src_strides = compute_strides(&src_dims);
    let red_shapes: Vec<usize> = red_dims.iter().map(|&d| src_dims[d]).collect();
    let red_strides = compute_strides(&red_shapes);
    let red_extent: usize = red_shapes.iter().copied().product::<usize>().max(1);

    let mut src_idx: Option<IndexExpr> = None;
    for (k_i, &src_d) in kept_dims.iter().enumerate() {
        let coord = linear_coord_expr(&kept_strides, "row", k_i);
        let term = if src_strides[src_d] <= 1 {
            coord
        } else {
            coord * IndexExpr::u(src_strides[src_d])
        };
        src_idx = Some(match src_idx {
            None => term,
            Some(acc) => acc + term,
        });
    }
    for (r_i, &src_d) in red_dims.iter().enumerate() {
        let coord = linear_coord_expr(&red_strides, "r", r_i);
        let term = if src_strides[src_d] <= 1 {
            coord
        } else {
            coord * IndexExpr::u(src_strides[src_d])
        };
        src_idx = Some(match src_idx {
            None => term,
            Some(acc) => acc + term,
        });
    }
    let src_idx_expr = src_idx.unwrap_or_else(|| IndexExpr::var("r"));

    let reducer = ctx
        .op
        .attributes
        .get("reducer")
        .and_then(|a| a.as_str())
        .unwrap_or("stablehlo.add");
    let src_load = LoopExpr::load(src, src_idx_expr);
    let dst_cur = LoopExpr::load(ctx.dst, IndexExpr::var("row"));
    let (init_val, accum_expr) = if reducer.contains("max") {
        (
            LoopExpr::f32(-3.402_823_5e38),
            LoopExpr::binary(BinaryLoopOp::Max, dst_cur, src_load),
        )
    } else if reducer.contains("min") {
        (
            LoopExpr::f32(3.402_823_5e38),
            LoopExpr::binary(BinaryLoopOp::Min, dst_cur, src_load),
        )
    } else if reducer.contains("mul") {
        (
            LoopExpr::f32(1.0),
            LoopExpr::binary(BinaryLoopOp::Mul, dst_cur, src_load),
        )
    } else {
        (
            LoopExpr::f32(0.0),
            LoopExpr::binary(BinaryLoopOp::Add, dst_cur, src_load),
        )
    };

    let init_assign = LoopStmt::Assign {
        dst: ctx.dst.to_string(),
        index: IndexExpr::var("row"),
        expr: init_val,
    };
    let r_loop = vec_for(
        "r",
        red_extent,
        ctx.cfg,
        vec![LoopStmt::Assign {
            dst: ctx.dst.to_string(),
            index: IndexExpr::var("row"),
            expr: accum_expr,
        }],
    );
    body.push(par_for(
        "row",
        ctx.len,
        ctx.cfg.parallel,
        vec![init_assign, r_loop],
    ));
}

fn lower_reduce_window(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) -> Result<()> {
    let src = ctx.ident(ctx.op.operands[0]);
    let init_buf = ctx.ident(ctx.op.operands[1]);
    let in_dims = ctx.dims_of(ctx.op.operands[0]);
    let out_dims = ctx.res_dims;
    let rank = in_dims.len();
    if rank == 0 || out_dims.len() != rank {
        if ctx.strict {
            bail!(
                "stablehlo.reduce_window: invalid input/output ranks ({rank}, {})",
                out_dims.len()
            );
        }
        return Ok(());
    }
    let get_ints = |key: &str, default: i64, len: usize| -> Vec<i64> {
        ctx.op
            .attributes
            .get(key)
            .and_then(|a| a.as_int_slice())
            .map(<[i64]>::to_vec)
            .unwrap_or_else(|| vec![default; len])
    };
    let win_dims_i = get_ints("window_dimensions", 1, rank);
    let strides_i = get_ints("window_strides", 1, rank);
    let base_dils_i = get_ints("base_dilations", 1, rank);
    let win_dils_i = get_ints("window_dilations", 1, rank);
    let pads_i = get_ints("padding", 0, rank * 2);
    if base_dils_i.iter().any(|&b| b != 1) {
        if ctx.strict {
            bail!(
                "stablehlo.reduce_window with base_dilations != 1 is not supported in LoopIR \
                 lowering"
            );
        }
        return Ok(());
    }
    let win_dims: Vec<usize> = (0..rank)
        .map(|d| win_dims_i.get(d).copied().unwrap_or(1).max(1) as usize)
        .collect();
    let strides: Vec<usize> = (0..rank)
        .map(|d| strides_i.get(d).copied().unwrap_or(1).max(1) as usize)
        .collect();
    let win_dils: Vec<usize> = (0..rank)
        .map(|d| win_dils_i.get(d).copied().unwrap_or(1).max(1) as usize)
        .collect();
    let pad_low: Vec<i64> = (0..rank)
        .map(|d| pads_i.get(2 * d).copied().unwrap_or(0))
        .collect();
    let in_strides = compute_strides(&in_dims);
    let out_strides = compute_strides(out_dims);
    let win_strides_flat = compute_strides(&win_dims);
    let win_total: usize = win_dims
        .iter()
        .try_fold(1usize, |acc, &w| acc.checked_mul(w))
        .ok_or_else(|| anyhow::anyhow!("stablehlo.reduce_window: window size overflow"))?
        .max(1);

    let reducer = ctx
        .op
        .attributes
        .get("reducer")
        .and_then(|a| a.as_str())
        .unwrap_or("stablehlo.add");
    let bin_op = if reducer.contains("max") {
        BinaryLoopOp::Max
    } else if reducer.contains("min") {
        BinaryLoopOp::Min
    } else if reducer.contains("mul") {
        BinaryLoopOp::Mul
    } else {
        BinaryLoopOp::Add
    };

    let mut cond_opt: Option<LoopCond> = None;
    let mut in_idx_opt: Option<IndexExpr> = None;
    for d in 0..rank {
        let oc = linear_coord_expr(&out_strides, "o", d);
        let wc = linear_coord_expr(&win_strides_flat, "wk", d);
        let mut pos = oc * IndexExpr::u(strides[d]) + wc * IndexExpr::u(win_dils[d]);
        if pad_low[d] != 0 {
            pos = pos - IndexExpr::c(pad_low[d]);
        }
        let in_b = LoopCond::in_bounds(pos.clone(), 0, in_dims[d] as i64);
        cond_opt = Some(match cond_opt {
            None => in_b,
            Some(prev) => LoopCond::and(prev, in_b),
        });
        let term = if in_strides[d] <= 1 {
            pos
        } else {
            pos * IndexExpr::u(in_strides[d])
        };
        in_idx_opt = Some(match in_idx_opt {
            None => term,
            Some(acc) => acc + term,
        });
    }
    let dst_cur = LoopExpr::load(ctx.dst, IndexExpr::var("o"));
    let src_val = LoopExpr::load(src, in_idx_opt.unwrap_or_else(|| IndexExpr::u(0)));
    let init_val = LoopExpr::load(init_buf, IndexExpr::u(0));
    let then_stmt = LoopStmt::Assign {
        dst: ctx.dst.to_string(),
        index: IndexExpr::var("o"),
        expr: LoopExpr::binary(bin_op, dst_cur.clone(), src_val),
    };
    let else_stmt = LoopStmt::Assign {
        dst: ctx.dst.to_string(),
        index: IndexExpr::var("o"),
        expr: LoopExpr::binary(bin_op, dst_cur, init_val.clone()),
    };
    let step_stmt = match cond_opt {
        Some(cond) => LoopStmt::If {
            cond,
            then_body: vec![then_stmt],
            else_body: vec![else_stmt],
        },
        None => then_stmt,
    };
    let init_assign = LoopStmt::Assign {
        dst: ctx.dst.to_string(),
        index: IndexExpr::var("o"),
        expr: init_val,
    };
    let w_loop = LoopStmt::For {
        var: "wk".to_string(),
        lower: 0,
        upper: win_total,
        step: 1,
        parallel: false,
        vectorized: false,
        unroll: 1,
        body: vec![step_stmt],
    };
    body.push(par_for(
        "o",
        ctx.len,
        ctx.cfg.parallel,
        vec![init_assign, w_loop],
    ));
    Ok(())
}

fn lower_gather(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) -> Result<()> {
    let tbl = ctx.ident(ctx.op.operands[0]);
    let idx_buf = ctx.ident(ctx.op.operands[1]);
    let spec = crate::stablehlo::ResolvedGatherSpec::from_module_op(ctx.module, ctx.op)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if ctx.len == 0 {
        return Ok(());
    }

    if let Some((rows, cols, n_idx)) = spec.is_contiguous_axis0_row_lookup() {
        let clamped_row = IndexExpr::clamp(
            IndexExpr::load_int(idx_buf, IndexExpr::var("row")),
            0,
            (rows.saturating_sub(1)) as i64,
        );
        let tbl_idx = clamped_row * IndexExpr::u(cols) + IndexExpr::var("col");
        let out_idx = IndexExpr::var("row") * IndexExpr::u(cols) + IndexExpr::var("col");
        let col_loop = vec_col_assign_for(
            ctx,
            cols,
            out_idx,
            apply_prologue_op(ctx.op, LoopExpr::load(tbl, tbl_idx)),
        );
        body.push(par_for("row", n_idx, ctx.cfg.parallel, vec![col_loop]));
        return Ok(());
    }

    let tbl_len = tensor_len(ctx.module, ctx.op.operands[0]);
    let idx_len = tensor_len(ctx.module, ctx.op.operands[1]);
    if tbl_len == 0 {
        anyhow::bail!("stablehlo.gather: operand table cannot be empty for non-empty result");
    }
    if !spec.start_index_map.is_empty() && idx_len == 0 {
        anyhow::bail!("stablehlo.gather: start_indices cannot be empty");
    }

    let out_coord = |r: usize| -> IndexExpr {
        let stride = spec.result_strides[r];
        let dim = spec.result_shape[r];
        let base = if stride == 1 {
            IndexExpr::var("idx")
        } else {
            IndexExpr::var("idx") / IndexExpr::u(stride)
        };
        if r == 0 {
            base
        } else {
            base % IndexExpr::u(dim)
        }
    };
    let add_term = |acc: &mut Option<IndexExpr>, term: IndexExpr, stride: usize| {
        let scaled = if stride == 1 {
            term
        } else {
            term * IndexExpr::u(stride)
        };
        *acc = Some(match acc.take() {
            None => scaled,
            Some(prev) => prev + scaled,
        });
    };

    let mut si_base: Option<IndexExpr> = None;
    for (&rd, &sd) in spec.result_batch_dims.iter().zip(spec.si_batch_dims.iter()) {
        add_term(&mut si_base, out_coord(rd), spec.start_indices_strides[sd]);
    }
    let si_base_expr = si_base.unwrap_or_else(|| IndexExpr::c(0));
    let ivd_stride = if spec.index_vector_dim == spec.start_indices_shape.len() {
        0
    } else {
        spec.start_indices_strides[spec.index_vector_dim]
    };

    let mut op_flat: Option<IndexExpr> = None;
    for (d, plan) in spec.operand_dim_plans.iter().enumerate() {
        let mut dim_expr: Option<IndexExpr> = None;
        if let Some(rd) = plan.batch_result_dim {
            add_term(&mut dim_expr, out_coord(rd), 1);
        }
        if let Some((j, max_start)) = plan.start_index_pos {
            let off = j * ivd_stride;
            let si_idx = if off == 0 {
                si_base_expr.clone()
            } else {
                si_base_expr.clone() + IndexExpr::u(off)
            };
            let clamped = IndexExpr::clamp(
                IndexExpr::load_int(idx_buf.clone(), si_idx),
                0,
                max_start as i64,
            );
            add_term(&mut dim_expr, clamped, 1);
        }
        if let Some(rd) = plan.offset_result_dim {
            add_term(&mut dim_expr, out_coord(rd), 1);
        }
        if let Some(coord) = dim_expr {
            add_term(&mut op_flat, coord, spec.operand_strides[d]);
        }
    }
    let tbl_idx = op_flat.unwrap_or_else(|| IndexExpr::c(0));
    body.push(pointwise_for(
        ctx,
        IndexExpr::var("idx"),
        apply_prologue_op(ctx.op, LoopExpr::load(tbl, tbl_idx)),
    ));
    Ok(())
}

fn lower_scatter(ctx: &mut LowerCtx<'_>, body: &mut Vec<LoopStmt>) {
    let input_buf = ctx.ident(ctx.op.operands[0]);
    let idx_buf = ctx.ident(ctx.op.operands[1]);
    let upd_buf = ctx.ident(ctx.op.operands[2]);
    let out_dims = ctx.dims_of(ctx.op.operands[0]);
    let rows = (*out_dims.first().unwrap_or(&1)).max(1);
    let n_idx = tensor_len(ctx.module, ctx.op.operands[1]).max(1);
    let upd_len = tensor_len(ctx.module, ctx.op.operands[2]);
    let cols = (upd_len / n_idx).max(1);
    let update_kind = scatter_update_kind(ctx.module, ctx.op);

    body.push(pointwise_for(
        ctx,
        IndexExpr::var("idx"),
        LoopExpr::load(input_buf, IndexExpr::var("idx")),
    ));
    let clamped_row = IndexExpr::clamp(
        IndexExpr::load_int(idx_buf, IndexExpr::var("row")),
        0,
        (rows.saturating_sub(1)) as i64,
    );
    let dst_idx = clamped_row * IndexExpr::u(cols) + IndexExpr::var("col");
    let upd_idx = IndexExpr::var("row") * IndexExpr::u(cols) + IndexExpr::var("col");
    let upd_val = LoopExpr::load(upd_buf, upd_idx);
    let dst_cur = LoopExpr::load(ctx.dst, dst_idx.clone());
    let expr = match update_kind {
        "add" => LoopExpr::binary(BinaryLoopOp::Add, dst_cur, upd_val),
        "mul" => LoopExpr::binary(BinaryLoopOp::Mul, dst_cur, upd_val),
        "max" => LoopExpr::binary(BinaryLoopOp::Max, dst_cur, upd_val),
        "min" => LoopExpr::binary(BinaryLoopOp::Min, dst_cur, upd_val),
        _ => upd_val,
    };
    let col_loop = vec_col_assign_for(ctx, cols, dst_idx, expr);
    body.push(seq_for("row", n_idx, vec![col_loop]));
}

fn gelu_expr(x: LoopExpr) -> LoopExpr {
    let x2 = LoopExpr::binary(BinaryLoopOp::Mul, x.clone(), x.clone());
    let x3 = LoopExpr::binary(BinaryLoopOp::Mul, x2, x.clone());
    let inner = LoopExpr::binary(
        BinaryLoopOp::Mul,
        LoopExpr::f32(0.797_884_6),
        LoopExpr::binary(
            BinaryLoopOp::Add,
            x.clone(),
            LoopExpr::binary(BinaryLoopOp::Mul, LoopExpr::f32(0.044_715), x3),
        ),
    );
    LoopExpr::binary(
        BinaryLoopOp::Mul,
        LoopExpr::binary(BinaryLoopOp::Mul, LoopExpr::f32(0.5), x),
        LoopExpr::binary(
            BinaryLoopOp::Add,
            LoopExpr::f32(1.0),
            LoopExpr::unary(UnaryLoopOp::Tanh, inner),
        ),
    )
}

fn lower_elementwise_expr(
    ctx: &mut LowerCtx<'_>,
    op_name: &str,
    body: &mut Vec<LoopStmt>,
) -> Option<LoopExpr> {
    let opnds: Vec<LoopExpr> = ctx
        .op
        .operands
        .iter()
        .copied()
        .map(|v| LoopExpr::load(ctx.ident(v), IndexExpr::var("idx")))
        .collect();

    let expr = match (op_name, opnds.as_slice()) {
        ("add", [a, b]) => LoopExpr::binary(BinaryLoopOp::Add, a.clone(), b.clone()),
        ("subtract", [a, b]) => LoopExpr::binary(BinaryLoopOp::Sub, a.clone(), b.clone()),
        ("multiply", [a, b]) => LoopExpr::binary(BinaryLoopOp::Mul, a.clone(), b.clone()),
        ("divide", [a, b]) => LoopExpr::binary(BinaryLoopOp::Div, a.clone(), b.clone()),
        ("maximum", [a, b]) => LoopExpr::binary(BinaryLoopOp::Max, a.clone(), b.clone()),
        ("minimum", [a, b]) => LoopExpr::binary(BinaryLoopOp::Min, a.clone(), b.clone()),
        ("power", [a, b]) => LoopExpr::binary(BinaryLoopOp::Pow, a.clone(), b.clone()),
        ("and", [a, b]) => LoopExpr::binary(BinaryLoopOp::BitAnd, a.clone(), b.clone()),
        ("or", [a, b]) => LoopExpr::binary(BinaryLoopOp::BitOr, a.clone(), b.clone()),
        ("xor", [a, b]) => LoopExpr::binary(BinaryLoopOp::BitXor, a.clone(), b.clone()),
        ("clamp", [lo, x, hi]) => LoopExpr::binary(
            BinaryLoopOp::Min,
            LoopExpr::binary(BinaryLoopOp::Max, x.clone(), lo.clone()),
            hi.clone(),
        ),
        ("compare", [a, b]) => {
            let dir = ctx
                .op
                .attributes
                .get("comparison_direction")
                .and_then(|v| v.as_str())
                .unwrap_or("EQ");
            LoopExpr::cmp(CmpLoopOp::from_dir(dir), a.clone(), b.clone())
        }
        ("select", [c, t, f]) => LoopExpr::select(c.clone(), t.clone(), f.clone()),
        ("exponential", [a]) => LoopExpr::unary(UnaryLoopOp::Exp, a.clone()),
        ("log", [a]) => LoopExpr::unary(UnaryLoopOp::Log, a.clone()),
        ("tanh", [a]) => LoopExpr::unary(UnaryLoopOp::Tanh, a.clone()),
        ("sqrt", [a]) => LoopExpr::unary(UnaryLoopOp::Sqrt, a.clone()),
        ("rsqrt", [a]) => LoopExpr::unary(UnaryLoopOp::Rsqrt, a.clone()),
        ("sine", [a]) => LoopExpr::unary(UnaryLoopOp::Sin, a.clone()),
        ("cosine", [a]) => LoopExpr::unary(UnaryLoopOp::Cos, a.clone()),
        ("abs", [a]) => LoopExpr::unary(UnaryLoopOp::Abs, a.clone()),
        ("negate", [a]) => LoopExpr::unary(UnaryLoopOp::Neg, a.clone()),
        ("logistic", [a]) => LoopExpr::unary(UnaryLoopOp::Logistic, a.clone()),
        ("floor", [a]) => LoopExpr::unary(UnaryLoopOp::Floor, a.clone()),
        ("ceil", [a]) => LoopExpr::unary(UnaryLoopOp::Ceil, a.clone()),
        ("round_nearest_even", [a]) => LoopExpr::unary(UnaryLoopOp::RoundNearestEven, a.clone()),
        ("sign", [a]) => LoopExpr::unary(UnaryLoopOp::Sign, a.clone()),
        ("not", [a]) => LoopExpr::unary(UnaryLoopOp::BitNot, a.clone()),
        ("fused_gelu", [a]) => gelu_expr(a.clone()),
        ("fma" | "fused_fma", [a, b, c]) => LoopExpr::binary(
            BinaryLoopOp::Add,
            LoopExpr::binary(BinaryLoopOp::Mul, a.clone(), b.clone()),
            c.clone(),
        ),
        ("fused_add_max", [a, b, c]) => LoopExpr::binary(
            BinaryLoopOp::Max,
            LoopExpr::binary(BinaryLoopOp::Add, a.clone(), b.clone()),
            c.clone(),
        ),
        ("fused_swiglu", [g, u]) => LoopExpr::binary(
            BinaryLoopOp::Mul,
            LoopExpr::binary(
                BinaryLoopOp::Mul,
                g.clone(),
                LoopExpr::unary(UnaryLoopOp::Logistic, g.clone()),
            ),
            u.clone(),
        ),
        ("profile_region", [a]) => {
            let pid = match ctx.op.attributes.get("profile_id") {
                Some(Attribute::Int(v)) => *v,
                _ => 0,
            };
            let label = sanitize_label(
                ctx.op
                    .attributes
                    .get("profile_label")
                    .and_then(|v| v.as_str())
                    .unwrap_or("op"),
            );
            body.push(LoopStmt::Comment(format!("PROF_MARK:{pid}:{label}")));
            a.clone()
        }
        ("nan_guard", [a]) => {
            let cmax = ctx
                .op
                .attributes
                .get("clamp_max")
                .and_then(|v| v.as_float())
                .unwrap_or(65504.0) as f32;
            let clamped = LoopExpr::binary(
                BinaryLoopOp::Min,
                LoopExpr::binary(BinaryLoopOp::Max, a.clone(), LoopExpr::f32(-cmax)),
                LoopExpr::f32(cmax),
            );
            LoopExpr::select(LoopExpr::is_nan(a.clone()), LoopExpr::f32(0.0), clamped)
        }
        _ => return None,
    };
    Some(expr)
}

/// Progressive Lowering Translator (`Ir(Module) -> Text(LoopIR)`).
#[derive(Default)]
pub struct TensorToLoopTranslator {
    pub config: TargetConfig,
}

impl Translator for TensorToLoopTranslator {
    fn name(&self) -> &str {
        "lower-to-loops"
    }

    fn input_kind(&self) -> &'static str {
        "ir"
    }

    fn output_kind(&self) -> &'static str {
        "text"
    }

    fn translate(&mut self, input: Payload) -> Result<Payload> {
        let module = input.into_ir()?;
        let loop_mod = lower_to_loop_ir_inner(&module, &self.config, false)?;
        Ok(Payload::Text(loop_mod.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Dim, GgmlBlockStorage, GgmlType, TensorEntry, TensorType, parse_mlir};

    fn assert_no_zero_splat(loop_mod: &LoopModule) {
        for kernel in &loop_mod.kernels {
            for stmt in &kernel.body {
                if let LoopStmt::ConstFill {
                    values: ConstFillValues::Splat { value, .. },
                    ..
                } = stmt
                {
                    assert!(
                        *value != 0.0,
                        "LoopIR lowering must never silently emit a 0.0 splat on weight errors"
                    );
                }
            }
        }
    }

    #[test]
    fn loop_ir_lowering_propagates_iq_and_external_io_errors() {
        let dir =
            std::env::temp_dir().join(format!("castforge_loop_lower_errs_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let missing_path = dir.join("missing_loop.bin");
        let trunc_path = dir.join("trunc_loop.bin");
        std::fs::write(&trunc_path, [0u8; 2]).expect("write truncated file");

        let mlir = r#"
module @loop_err_test {
  func.func @forward(%x: tensor<256xf32>) -> tensor<256xf32> {
    %w = stablehlo.constant dense_resource<w> : tensor<256xf32>
    %y = stablehlo.add %x, %w : tensor<256xf32>
    func.return %y : tensor<256xf32>
  }
}
"#;
        let ty = TensorType::new(vec![Dim::Static(256)], DType::F32);
        let cfg = TargetConfig::default();

        // 1. Valid IQ4_XS/TQ1_0 lower cleanly; truncated payloads propagate GgmlDecode errors.
        for (ggml_type, name, bytes) in [
            (GgmlType::IQ4_XS, "IQ4_XS", 136usize),
            (GgmlType::TQ1_0, "TQ1_0", 54usize),
        ] {
            let mut m_ok = parse_mlir(mlir).expect("parse mlir");
            m_ok.tensor_store.insert(TensorEntry {
                name: "w".to_string(),
                ty: ty.clone(),
                backing: TensorBacking::QuantizedBlocks {
                    ggml_type,
                    storage: GgmlBlockStorage::InMemory(vec![0u8; bytes]),
                },
            });
            try_lower_to_loop_ir(&m_ok, &cfg).expect("valid IQ/TQ must lower cleanly");

            let mut m = parse_mlir(mlir).expect("parse mlir");
            m.tensor_store.insert(TensorEntry {
                name: "w".to_string(),
                ty: ty.clone(),
                backing: TensorBacking::QuantizedBlocks {
                    ggml_type,
                    storage: GgmlBlockStorage::InMemory(vec![0u8; bytes - 1]),
                },
            });

            let strict_err = try_lower_to_loop_ir(&m, &cfg)
                .expect_err("strict lowering must fail on truncated IQ/TQ")
                .to_string();
            assert!(strict_err.contains(name), "got: {strict_err}");

            let nonstrict_err = try_lower_to_loop_ir_nonstrict(&m, &cfg)
                .expect_err("non-strict lowering must fail on truncated IQ/TQ")
                .to_string();
            assert!(nonstrict_err.contains(name), "got: {nonstrict_err}");

            let mut translator = TensorToLoopTranslator::default();
            let tr_err = translator
                .translate(Payload::Ir(Box::new(m.clone())))
                .expect_err("TensorToLoopTranslator must fail on truncated IQ/TQ")
                .to_string();
            assert!(tr_err.contains(name), "got: {tr_err}");

            assert_no_zero_splat(&lower_to_loop_ir(&m, &cfg));
        }

        // 2. Missing and truncated external files propagate path and I/O error.
        for path in [&missing_path, &trunc_path] {
            let mut m = parse_mlir(mlir).expect("parse mlir");
            m.tensor_store.insert(TensorEntry {
                name: "w".to_string(),
                ty: ty.clone(),
                backing: TensorBacking::ExternalFile {
                    path: path.clone(),
                    offset: 0,
                    length: 1024,
                },
            });
            let path_s = path.display().to_string();

            let strict_err = try_lower_to_loop_ir(&m, &cfg)
                .expect_err("strict lowering must fail on broken file")
                .to_string();
            assert!(strict_err.contains(&path_s), "got: {strict_err}");

            let nonstrict_err = try_lower_to_loop_ir_nonstrict(&m, &cfg)
                .expect_err("non-strict lowering must fail on broken file")
                .to_string();
            assert!(nonstrict_err.contains(&path_s), "got: {nonstrict_err}");

            let mut translator = TensorToLoopTranslator::default();
            let tr_err = translator
                .translate(Payload::Ir(Box::new(m.clone())))
                .expect_err("TensorToLoopTranslator must fail on broken file")
                .to_string();
            assert!(tr_err.contains(&path_s), "got: {tr_err}");

            assert_no_zero_splat(&lower_to_loop_ir(&m, &cfg));
        }

        // 3. Fallback ts_entry path (constant without value attr) propagates to_f32_vec errors.
        let mut fb_mod = parse_mlir(mlir).expect("parse fallback mlir");
        for op in fb_mod.ops.values_mut() {
            if op.is_op("stablehlo", "constant") {
                op.attributes.shift_remove("value");
            }
        }
        fb_mod.tensor_store.insert(TensorEntry {
            name: "w".to_string(),
            ty,
            backing: TensorBacking::ExternalFile {
                path: missing_path.clone(),
                offset: 0,
                length: 1024,
            },
        });
        let fb_err = try_lower_to_loop_ir_nonstrict(&fb_mod, &cfg)
            .expect_err("non-strict fallback path must propagate to_f32_vec error")
            .to_string();
        assert!(
            fb_err.contains(&missing_path.display().to_string()),
            "got: {fb_err}"
        );
        assert_no_zero_splat(&lower_to_loop_ir(&fb_mod, &cfg));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn checked_collapsed_extent_rejects_usize_and_u32_overflow() {
        assert_eq!(
            checked_collapsed_extent("conv2d", &[1, 14, 14, 64]).expect("valid extent"),
            12_544
        );
        let usize_err = checked_collapsed_extent("conv2d", &[usize::MAX, 2])
            .expect_err("usize overflow must return Err")
            .to_string();
        assert!(usize_err.contains("overflows usize"), "got: {usize_err}");

        let u32_err = checked_collapsed_extent("matmul", &[70_000, 70_000])
            .expect_err("u32 overflow must return Err")
            .to_string();
        assert!(u32_err.contains("overflows u32"), "got: {u32_err}");
    }

    #[test]
    fn lower_gemm_propagates_unroll_factor_to_inner_p_loop() {
        let mlir = r#"
module @gemm_unroll {
  func.func @forward(%a: tensor<4x8xf32>, %b: tensor<8x6xf32>) -> tensor<4x6xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<4x8xf32>, tensor<8x6xf32>) -> tensor<4x6xf32>
    func.return %c : tensor<4x6xf32>
  }
}
"#;
        let module = parse_mlir(mlir).expect("parse gemm_unroll");
        let cfg = TargetConfig {
            unroll_factor: 4,
            ..TargetConfig::default()
        };
        let loop_mod = try_lower_to_loop_ir(&module, &cfg).expect("lower gemm_unroll");
        let outer = loop_mod.kernels[0]
            .body
            .iter()
            .find_map(|stmt| match stmt {
                LoopStmt::For { var, body, .. } if var == "out_idx" => Some(body),
                _ => None,
            })
            .expect("collapsed out_idx loop");
        let p_unroll = outer
            .iter()
            .find_map(|stmt| match stmt {
                LoopStmt::For { var, unroll, .. } if var == "p" => Some(*unroll),
                _ => None,
            })
            .expect("inner p loop");
        assert_eq!(p_unroll, 4);
    }
}
