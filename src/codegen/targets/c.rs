//! Portable C99 Code Generator (`CodegenTarget::C`), C/C++ FFI Header Generator
//! (`codegen-header`), and Native Shared Library Compiler (`compile-lib`).

pub use super::c_composites::{
    CHeaderTranslator, CompiledNativeOutput, NativeCompileOptions, NativeEmitFormat,
    SharedLibTranslator, compile_native_artifact, compile_native_artifact_detailed,
    compile_shared_lib, compile_shared_lib_cached, emit_c_from_loop_ir,
    emit_c_from_loop_ir_with_config, emit_c_header, emit_c_header_with_config,
};
use super::c_composites::{
    emit_c_fused_attention, emit_c_fused_loop_chain, emit_c_gated_mlp, emit_c_layernorm,
    emit_c_qmatmul, emit_c_residual_rmsnorm,
};
use crate::codegen::{
    ConcatenateInput, DotGeneralPlan, GemmLoopOrder, Im2ColParams, MAX_INLINE_CONST_ELEMS,
    MatmulEpilogue, MemoryPlan, ModuleMemoryPlanSummary, ReduceWindowGeneralPlan,
    ReduceWindowNchwPool2dPlan, ReduceWindowPlan, ReduceWindowReducer, ReduceWindowSpec,
    STACK_ARENA_MAX_ELEMS, SimdIsa, SlicePlan, TargetConfig, broadcast_in_dim_index_expr,
    build_function_memory_plan, build_module_function_memory_plans, collect_module_profiled_ops,
    compute_strides, concatenate_plan, conv2d_params, dot_general_plan,
    estimate_module_output_capacity, format_c_f32, fused_attention_params, gather_index_plan,
    im2col_params, is_profiled_codegen_op, matmul_dims_ex, norm_params, packed_rhs_index_expr,
    parse_matmul_epilogue, reduce_non_trailing_index_expr, reduce_window_plan, reverse_index_expr,
    rowwise_shape, sanitize_ident, scatter_update_kind, slice_plan, tensor_len, tensor_shape_dims,
    transpose_nd_index_expr, value_ident, write_c_f32, write_c_f32_hex_array,
};
use crate::ir::{Attribute, DType, Module, OpId, ValueId};
use crate::stablehlo::StableHloOp;
use anyhow::{Result, anyhow, bail};
use std::collections::HashMap;
use std::fmt::Write;

/// Planned `f32` activation workspace layout for a direct C99 function, extending
/// [`MemoryPlan`] with folded large splat constants and non-arena temporaries so steady-state
/// calls perform zero secondary `calloc` allocations.
struct DirectFuncWorkspaceLayout {
    total_arena_elems: usize,
    total_workspace_bytes: usize,
    extra_offsets: HashMap<ValueId, usize>,
}

impl DirectFuncWorkspaceLayout {
    fn build(module: &Module, fn_op_id: OpId, plan: &MemoryPlan) -> Self {
        let mut cursor = plan.arena_f32_len();
        let mut extra_offsets = HashMap::new();
        let fn_op = &module.ops[fn_op_id];
        if let Some(&reg_id) = fn_op.regions.first()
            && let Some(&blk_id) = module.regions[reg_id].blocks.first()
        {
            for &op_id in &module.blocks[blk_id].ops {
                let op = &module.ops[op_id];
                let Some(&res_val) = op.results.first() else {
                    continue;
                };
                let res_len = tensor_len(module, res_val);
                if op.is_op("stablehlo", "constant") {
                    let is_quant = module.values[res_val]
                        .ty
                        .as_tensor()
                        .is_some_and(|t| matches!(t.dtype, DType::QuantUniform { .. }));
                    if res_len > MAX_INLINE_CONST_ELEMS
                        && !is_quant
                        && op
                            .attributes
                            .get("value")
                            .and_then(|a| module.tensor_store.resolve_f32_splat(a))
                            .is_some()
                    {
                        extra_offsets.insert(res_val, cursor);
                        cursor = cursor.saturating_add(res_len);
                    }
                    continue;
                }
                let has_arena_slot = plan
                    .allocation_for(res_val)
                    .is_some_and(|a| a.arena_slot.is_some() && a.arena_offset.is_some());
                if !has_arena_slot && res_len > STACK_ARENA_MAX_ELEMS {
                    extra_offsets.insert(res_val, cursor);
                    cursor = cursor.saturating_add(res_len);
                }
            }
        }
        let total_workspace_bytes = plan
            .arena_workspace_bytes
            .max(cursor.saturating_mul(size_of::<f32>()));
        Self {
            total_arena_elems: cursor,
            total_workspace_bytes,
            extra_offsets,
        }
    }
}

/// Computes the required caller-owned `f32` activation arena capacity for `fn_op_id` in
/// `module`, matching the exact layout emitted by C99 codegen (direct or Loop-IR).
pub(crate) fn required_function_arena_f32_len(
    module: &Module,
    fn_op_id: OpId,
    base_cfg: &TargetConfig,
) -> Result<usize> {
    if crate::codegen::module_has_native_non_f32_signature(module) {
        let mod_cfg = base_cfg.with_module_attributes(module);
        let loop_mod = crate::codegen::try_lower_to_loop_ir(module, &mod_cfg)?;
        let fn_name = sanitize_ident(
            module.ops[fn_op_id]
                .attributes
                .get("sym_name")
                .and_then(|a| a.as_str())
                .unwrap_or("forward"),
        );
        let elems = loop_mod
            .kernels
            .iter()
            .find(|k| k.name == fn_name)
            .map_or(0, |k| {
                if k.arena_len > 0 && !k.arena_offsets.is_empty() {
                    k.arena_len
                } else {
                    0
                }
            });
        return Ok(elems);
    }
    let plan = build_function_memory_plan(module, fn_op_id);
    let layout = DirectFuncWorkspaceLayout::build(module, fn_op_id, &plan);
    Ok(layout.total_arena_elems)
}

/// Portable C99 Code Generator (`CodegenTarget::C`)
pub fn emit_c_module(module: &Module) -> Result<String> {
    emit_c_module_with_config(module, &TargetConfig::default())
}

pub(super) fn write_omp_parallel_for(
    out: &mut String,
    config: &TargetConfig,
    collapse_2: bool,
) -> Result<()> {
    if !config.uses_openmp_parallel() {
        return Ok(());
    }
    out.push_str("    #pragma omp parallel for");
    if collapse_2 {
        out.push_str(" collapse(2)");
    }
    writeln!(
        out,
        " schedule(static) if(cf_num_threads != 1) num_threads(cf_num_threads)"
    )?;
    Ok(())
}

pub(super) fn ensure_i32_extent(op_name: &str, label: &str, val: usize) -> Result<()> {
    if i32::try_from(val).is_err() {
        bail!(
            "{op_name}: {label} ({val}) exceeds C99 int32 range ({})",
            i32::MAX
        );
    }
    Ok(())
}

pub(super) fn ensure_positive_i32_extent(op_name: &str, label: &str, val: usize) -> Result<()> {
    if val == 0 {
        bail!("{op_name}: {label} must be > 0");
    }
    ensure_i32_extent(op_name, label, val)
}

pub(super) fn checked_mul_i32(op_name: &str, label: &str, a: usize, b: usize) -> Result<usize> {
    let prod = a
        .checked_mul(b)
        .ok_or_else(|| anyhow!("{op_name}: {label} overflow ({a} * {b})"))?;
    ensure_positive_i32_extent(op_name, label, prod)?;
    Ok(prod)
}

pub(super) fn checked_tensor_len(
    module: &Module,
    val_id: ValueId,
    op_name: &str,
    label: &str,
) -> Result<usize> {
    let len = if let Some(ty) = module.values[val_id].ty.as_tensor() {
        if ty
            .shape
            .iter()
            .any(|d| matches!(d, crate::ir::Dim::Dynamic | crate::ir::Dim::Symbolic(_)))
        {
            bail!(
                "{op_name}: {label} has non-static shape `{ty}`; \
                 run `specialize-shapes` first"
            );
        }
        let n = ty
            .num_elements()
            .ok_or_else(|| anyhow!("{op_name}: {label} element count overflow"))?;
        usize::try_from(n).map_err(|_| anyhow!("{op_name}: {label} ({n}) is negative"))?
    } else {
        1
    };
    ensure_positive_i32_extent(op_name, label, len)?;
    Ok(len)
}

fn checked_tensor_shape_dims(
    module: &Module,
    val_id: ValueId,
    op_name: &str,
    label: &str,
) -> Result<Vec<usize>> {
    let Some(ty) = module.values[val_id].ty.as_tensor() else {
        return Ok(vec![1]);
    };
    let mut dims = Vec::with_capacity(ty.shape.len());
    for (ax, d) in ty.shape.iter().enumerate() {
        match d {
            crate::ir::Dim::Static(n) if *n > 0 => {
                let u = usize::try_from(*n)
                    .map_err(|_| anyhow!("{op_name}: {label} axis {ax} dim {n} out of range"))?;
                ensure_positive_i32_extent(op_name, label, u)?;
                dims.push(u);
            }
            crate::ir::Dim::Static(n) => {
                bail!("{op_name}: {label} axis {ax} dim ({n}) must be > 0");
            }
            crate::ir::Dim::Dynamic | crate::ir::Dim::Symbolic(_) => {
                bail!(
                    "{op_name}: {label} has non-static shape `{ty}`; \
                     run `specialize-shapes` first"
                );
            }
        }
    }
    Ok(dims)
}

fn checked_dims_product(op_name: &str, label: &str, dims: &[usize]) -> Result<usize> {
    let prod = dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| anyhow!("{op_name}: {label} product overflow"))?;
    ensure_positive_i32_extent(op_name, label, prod)?;
    Ok(prod)
}

fn ensure_i32_attr_range(op_name: &str, key: &str, val: i64, min: i64) -> Result<()> {
    if val < min || val > i64::from(i32::MAX) {
        bail!(
            "{op_name}: attribute `{key}`={val} out of C99 int32 range [{min}, {}]",
            i32::MAX
        );
    }
    Ok(())
}

fn validate_dot_general_extents(
    batch_count: Option<usize>,
    m: usize,
    k: usize,
    n: usize,
    lhs_len: usize,
    rhs_len: usize,
    res_len: usize,
) -> Result<()> {
    let bc = batch_count.unwrap_or(1);
    if let Some(b) = batch_count {
        ensure_positive_i32_extent("stablehlo.dot_general", "batch_count", b)?;
    }
    ensure_positive_i32_extent("stablehlo.dot_general", "m", m)?;
    ensure_positive_i32_extent("stablehlo.dot_general", "k", k)?;
    ensure_positive_i32_extent("stablehlo.dot_general", "n", n)?;
    let mk = checked_mul_i32("stablehlo.dot_general", "m * k", m, k)?;
    let kn = checked_mul_i32("stablehlo.dot_general", "k * n", k, n)?;
    let mn = checked_mul_i32("stablehlo.dot_general", "m * n", m, n)?;
    let lhs_needed = checked_mul_i32("stablehlo.dot_general", "lhs extent", bc, mk)?;
    let rhs_needed = checked_mul_i32("stablehlo.dot_general", "rhs extent", bc, kn)?;
    let out_needed = checked_mul_i32("stablehlo.dot_general", "out extent", bc, mn)?;
    ensure_positive_i32_extent("stablehlo.dot_general", "lhs buffer length", lhs_len)?;
    ensure_positive_i32_extent("stablehlo.dot_general", "rhs buffer length", rhs_len)?;
    ensure_positive_i32_extent("stablehlo.dot_general", "out buffer length", res_len)?;
    if lhs_needed > lhs_len {
        bail!(
            "stablehlo.dot_general: lhs loop extent {lhs_needed} ({bc}x{m}x{k}) exceeds \
             lhs buffer length {lhs_len}"
        );
    }
    if rhs_needed > rhs_len {
        bail!(
            "stablehlo.dot_general: rhs loop extent {rhs_needed} ({bc}x{k}x{n}) exceeds \
             rhs buffer length {rhs_len}"
        );
    }
    if out_needed > res_len {
        bail!(
            "stablehlo.dot_general: output loop extent {out_needed} ({bc}x{m}x{n}) exceeds \
             result buffer length {res_len}"
        );
    }
    Ok(())
}

fn validate_rowwise_composite_extents(
    module: &Module,
    op_name: &str,
    input: ValueId,
    rows: usize,
    cols: usize,
    res_len: usize,
) -> Result<usize> {
    ensure_positive_i32_extent(op_name, "result extent", res_len)?;
    let ext = checked_mul_i32(op_name, "rows * cols", rows, cols)?;
    if ext > res_len {
        bail!("{op_name}: loop extent {ext} ({rows}x{cols}) > result length {res_len}");
    }
    let x_len = checked_tensor_len(module, input, op_name, "input length")?;
    if x_len < ext {
        bail!("{op_name}: input length {x_len} < required {ext}");
    }
    Ok(ext)
}

fn is_fused_attention_op(op: &crate::ir::Operation) -> bool {
    op.operands.len() >= 3
        && (op.is_op("castforge", "fused_attention")
            || (op.is_op("stablehlo", "composite")
                && op
                    .attributes
                    .get("name")
                    .and_then(|a| a.as_str())
                    .is_some_and(|n| n == "castforge.fused_attention")))
}

#[derive(Clone, Copy)]
struct CSimdUkSpec {
    guard: &'static str,
    uk_4x: &'static str,
    uk_1x: &'static str,
    mr: usize,
    nr: usize,
    lanes: usize,
}

fn select_c_simd_uk(simd_isa: SimdIsa, packed: bool, n_cap: usize) -> Option<CSimdUkSpec> {
    if packed {
        return None;
    }
    match simd_isa {
        SimdIsa::Avx2 if n_cap >= 8 => Some(CSimdUkSpec {
            guard: "defined(__AVX2__) && defined(__FMA__)",
            uk_4x: "castforge_avx2_uk_4x16",
            uk_1x: "castforge_avx2_uk_1x8",
            mr: 4,
            nr: 16,
            lanes: 8,
        }),
        SimdIsa::Neon if n_cap >= 4 => Some(CSimdUkSpec {
            guard: "defined(__ARM_NEON)",
            uk_4x: "castforge_neon_uk_4x8",
            uk_1x: "castforge_neon_uk_1x4",
            mr: 4,
            nr: 8,
            lanes: 4,
        }),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_c_simd_uk_1x_rows(
    out: &mut String,
    spec: CSimdUkSpec,
    (res_name, a, b): (&str, &str, &str),
    (k_stride, n_stride): (usize, usize),
    (m_loop_start, m_end): (&str, &str),
    (n_start, n_vec_expr, n_end): (&str, &str, &str),
    (k_start, k_end, k_len): (&str, &str, &str),
    init_zero_expr: &str,
    n_vec_aligned: bool,
    indent: &str,
) -> Result<()> {
    let CSimdUkSpec { uk_1x, lanes, .. } = spec;
    writeln!(
        out,
        "{indent}for (int m = {m_loop_start}; m < {m_end}; ++m) {{"
    )?;
    writeln!(
        out,
        "{indent}    for (int n = {n_start}; n < {n_vec_expr}; n += {lanes}) {{"
    )?;
    writeln!(
        out,
        "{indent}        {uk_1x}(&{res_name}[m * {n_stride} + n], \
         &{a}[m * {k_stride} + {k_start}], &{b}[{k_start} * {n_stride} + n], \
         {k_len}, {n_stride}, {init_zero_expr});"
    )?;
    writeln!(out, "{indent}    }}")?;
    if !n_vec_aligned {
        writeln!(
            out,
            "{indent}    for (int n = {n_vec_expr}; n < {n_end}; ++n) {{"
        )?;
        writeln!(
            out,
            "{indent}        float acc = ({init_zero_expr}) ? 0.0f : \
             {res_name}[m * {n_stride} + n];"
        )?;
        writeln!(
            out,
            "{indent}        for (int k = {k_start}; k < {k_end}; ++k) \
             acc += {a}[m * {k_stride} + k] * {b}[k * {n_stride} + n];"
        )?;
        writeln!(out, "{indent}        {res_name}[m * {n_stride} + n] = acc;")?;
        writeln!(out, "{indent}    }}")?;
    }
    writeln!(out, "{indent}}}")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_c_simd_uk_tile(
    out: &mut String,
    spec: CSimdUkSpec,
    (res_name, a, b): (&str, &str, &str),
    (k_stride, n_stride): (usize, usize),
    (m_start, m_end): (&str, &str),
    (n_start, n_end): (&str, &str),
    (k_start, k_end, k_len): (&str, &str, &str),
    init_zero_expr: &str,
    (m_aligned, n_uk_aligned, n_vec_aligned, can_4x): (bool, bool, bool, bool),
    omp_cfg: Option<&TargetConfig>,
    indent: &str,
) -> Result<()> {
    let CSimdUkSpec {
        guard,
        uk_4x,
        uk_1x,
        mr,
        nr,
        lanes,
    } = spec;
    writeln!(out, "#if {guard}")?;
    writeln!(out, "{indent}{{")?;
    let m_and_n_uk = if can_4x {
        let m_main_expr = if m_aligned {
            m_end.to_string()
        } else {
            writeln!(
                out,
                "{indent}int m_main = {m_start} + (({m_end} - {m_start}) / {mr}) * {mr};"
            )?;
            "m_main".to_string()
        };
        let n_uk_expr = if n_uk_aligned {
            n_end.to_string()
        } else {
            writeln!(
                out,
                "{indent}int n_uk = {n_start} + (({n_end} - {n_start}) / {nr}) * {nr};"
            )?;
            "n_uk".to_string()
        };
        Some((m_main_expr, n_uk_expr))
    } else {
        None
    };
    let n_vec_expr = if n_vec_aligned {
        n_end.to_string()
    } else {
        writeln!(
            out,
            "{indent}int n_vec = {n_start} + (({n_end} - {n_start}) / {lanes}) * {lanes};"
        )?;
        "n_vec".to_string()
    };
    if let Some((m_main_expr, n_uk_expr)) = m_and_n_uk {
        if let Some(cfg) = omp_cfg {
            write_omp_parallel_for(out, cfg, false)?;
        }
        writeln!(
            out,
            "{indent}for (int m = {m_start}; m < {m_main_expr}; m += {mr}) {{"
        )?;
        writeln!(
            out,
            "{indent}    for (int n = {n_start}; n < {n_uk_expr}; n += {nr}) {{"
        )?;
        writeln!(
            out,
            "{indent}        {uk_4x}(&{res_name}[m * {n_stride} + n], \
             &{a}[m * {k_stride} + {k_start}], &{b}[{k_start} * {n_stride} + n], \
             {k_len}, {k_stride}, {n_stride}, {n_stride}, {init_zero_expr});"
        )?;
        writeln!(out, "{indent}    }}")?;
        if !n_uk_aligned {
            writeln!(
                out,
                "{indent}    for (int n = {n_uk_expr}; n < {n_vec_expr}; n += {lanes}) {{"
            )?;
            writeln!(out, "{indent}        for (int r = 0; r < {mr}; ++r) {{")?;
            writeln!(
                out,
                "{indent}            {uk_1x}(&{res_name}[(m + r) * {n_stride} + n], \
                 &{a}[(m + r) * {k_stride} + {k_start}], &{b}[{k_start} * {n_stride} + n], \
                 {k_len}, {n_stride}, {init_zero_expr});"
            )?;
            writeln!(out, "{indent}        }}")?;
            writeln!(out, "{indent}    }}")?;
        }
        if !n_vec_aligned {
            writeln!(out, "{indent}    for (int r = 0; r < {mr}; ++r) {{")?;
            writeln!(
                out,
                "{indent}        for (int n = {n_vec_expr}; n < {n_end}; ++n) {{"
            )?;
            writeln!(
                out,
                "{indent}            float acc = ({init_zero_expr}) ? 0.0f : \
                 {res_name}[(m + r) * {n_stride} + n];"
            )?;
            writeln!(
                out,
                "{indent}            for (int k = {k_start}; k < {k_end}; ++k) \
                 acc += {a}[(m + r) * {k_stride} + k] * {b}[k * {n_stride} + n];"
            )?;
            writeln!(
                out,
                "{indent}            {res_name}[(m + r) * {n_stride} + n] = acc;"
            )?;
            writeln!(out, "{indent}        }}")?;
            writeln!(out, "{indent}    }}")?;
        }
        writeln!(out, "{indent}}}")?;
        if !m_aligned {
            emit_c_simd_uk_1x_rows(
                out,
                spec,
                (res_name, a, b),
                (k_stride, n_stride),
                (&m_main_expr, m_end),
                (n_start, &n_vec_expr, n_end),
                (k_start, k_end, k_len),
                init_zero_expr,
                n_vec_aligned,
                indent,
            )?;
        }
    } else {
        emit_c_simd_uk_1x_rows(
            out,
            spec,
            (res_name, a, b),
            (k_stride, n_stride),
            (m_start, m_end),
            (n_start, &n_vec_expr, n_end),
            (k_start, k_end, k_len),
            init_zero_expr,
            n_vec_aligned,
            indent,
        )?;
    }
    writeln!(out, "{indent}}}")?;
    writeln!(out, "#else")?;
    if let Some(cfg) = omp_cfg {
        write_omp_parallel_for(out, cfg, true)?;
    }
    writeln!(out, "{indent}for (int m = {m_start}; m < {m_end}; ++m) {{")?;
    writeln!(
        out,
        "{indent}    for (int n = {n_start}; n < {n_end}; ++n) {{"
    )?;
    writeln!(
        out,
        "{indent}        float acc = ({init_zero_expr}) ? 0.0f : {res_name}[m * {n_stride} + n];"
    )?;
    writeln!(
        out,
        "{indent}        for (int k = {k_start}; k < {k_end}; ++k) \
         acc += {a}[m * {k_stride} + k] * {b}[k * {n_stride} + n];"
    )?;
    writeln!(out, "{indent}        {res_name}[m * {n_stride} + n] = acc;")?;
    writeln!(out, "{indent}    }}")?;
    writeln!(out, "{indent}}}")?;
    writeln!(out, "#endif")?;
    Ok(())
}

fn try_emit_c_simd_uk_full_gemm(
    out: &mut String,
    config: &TargetConfig,
    (res_name, a, b): (&str, &str, &str),
    (m, k, n): (usize, usize, usize),
    packed: bool,
) -> Result<bool> {
    if let Some(uk) = select_c_simd_uk(config.simd_isa, packed, n)
        && m >= uk.mr
        && n >= uk.nr
        && k > 0
    {
        let m_s = m.to_string();
        let n_s = n.to_string();
        let k_s = k.to_string();
        let m_aligned = m.is_multiple_of(uk.mr);
        let n_uk_aligned = n.is_multiple_of(uk.nr);
        let n_vec_aligned = n.is_multiple_of(uk.lanes);
        emit_c_simd_uk_tile(
            out,
            uk,
            (res_name, a, b),
            (k, n),
            ("0", &m_s),
            ("0", &n_s),
            ("0", &k_s, &k_s),
            "1",
            (m_aligned, n_uk_aligned, n_vec_aligned, true),
            Some(config),
            "    ",
        )?;
        Ok(true)
    } else {
        Ok(false)
    }
}

#[derive(Clone, Copy)]
struct CSimdMknSpec {
    guard: &'static str,
    helper: &'static str,
    lanes: usize,
}

fn select_c_simd_mkn(simd_isa: SimdIsa, packed: bool, n_cap: usize) -> Option<CSimdMknSpec> {
    if packed {
        return None;
    }
    match simd_isa {
        SimdIsa::Avx2 if n_cap >= 8 => Some(CSimdMknSpec {
            guard: "defined(__AVX2__) && defined(__FMA__)",
            helper: "castforge_avx2_fmadd_sv8",
            lanes: 8,
        }),
        SimdIsa::Neon if n_cap >= 4 => Some(CSimdMknSpec {
            guard: "defined(__ARM_NEON)",
            helper: "castforge_neon_fmadd_sv4",
            lanes: 4,
        }),
        SimdIsa::Avx512 if n_cap >= 16 => Some(CSimdMknSpec {
            guard: "defined(__AVX512F__)",
            helper: "castforge_avx512_fmadd_sv16",
            lanes: 16,
        }),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_c_simd_mkn_inner(
    out: &mut String,
    spec: CSimdMknSpec,
    (res_name, b): (&str, &str),
    n: usize,
    indent: &str,
    (col_start, vec_end, col_end): (&str, &str, &str),
    aligned_tile_n: Option<usize>,
    emit_tail: bool,
) -> Result<()> {
    let CSimdMknSpec {
        guard,
        helper,
        lanes,
    } = spec;
    writeln!(out, "#if {guard}")?;
    writeln!(out, "{indent}{{")?;
    if let Some(tn) = aligned_tile_n {
        writeln!(
            out,
            "{indent}for (int j = 0; j < {tn}; j += {lanes}) \
             {helper}(&{res_name}[m * {n} + {col_start} + j], a_s, \
             &{b}[k * {n} + {col_start} + j]);"
        )?;
    } else {
        writeln!(
            out,
            "{indent}for (int n = {col_start}; n < {vec_end}; n += {lanes}) \
             {helper}(&{res_name}[m * {n} + n], a_s, &{b}[k * {n} + n]);"
        )?;
        if emit_tail {
            writeln!(
                out,
                "{indent}for (int n = {vec_end}; n < {col_end}; ++n) \
                 {res_name}[m * {n} + n] += a_s * {b}[k * {n} + n];"
            )?;
        }
    }
    writeln!(out, "{indent}}}")?;
    writeln!(out, "#else")?;
    writeln!(
        out,
        "{indent}for (int n = {col_start}; n < {col_end}; ++n) \
         {res_name}[m * {n} + n] += a_s * {b}[k * {n} + n];"
    )?;
    writeln!(out, "#endif")?;
    Ok(())
}

/// Portable C99 Code Generator parameterized by `TargetConfig`.
pub fn emit_c_module_with_config(module: &Module, base_cfg: &TargetConfig) -> Result<String> {
    module.verify_strict()?;
    emit_c_module_with_config_verified(module, base_cfg)
}

/// Internal C99 code generator entry point for callers that have already run `verify_strict()`.
pub(crate) fn emit_c_module_with_config_verified(
    module: &Module,
    base_cfg: &TargetConfig,
) -> Result<String> {
    crate::codegen::ensure_static_tensor_shapes(module, "C99")?;
    let mod_cfg = base_cfg.with_module_attributes(module);
    let config = &mod_cfg;
    if crate::codegen::module_has_native_non_f32_signature(module) {
        let loop_mod = crate::codegen::try_lower_to_loop_ir(module, config)?;
        return emit_c_from_loop_ir_with_config(&loop_mod, config);
    }
    let funcs = module.functions();
    let ModuleMemoryPlanSummary {
        fn_plans,
        total_constant_bytes,
        total_activation_bytes,
        naive_activation_bytes,
        reusable_slot_count,
        saved_activation_bytes,
    } = build_module_function_memory_plans(module, &funcs);
    let fn_layouts: Vec<DirectFuncWorkspaceLayout> = funcs
        .iter()
        .zip(&fn_plans)
        .map(|(&fn_op_id, fn_plan)| DirectFuncWorkspaceLayout::build(module, fn_op_id, fn_plan))
        .collect();
    let mut out = String::with_capacity(estimate_module_output_capacity(module));
    let needs_stdlib = funcs.iter().zip(&fn_layouts).any(|(&fn_op_id, fn_layout)| {
        if fn_layout.total_arena_elems > STACK_ARENA_MAX_ELEMS {
            return true;
        }
        let fn_op = &module.ops[fn_op_id];
        if let Some(&reg_id) = fn_op.regions.first()
            && let Some(&blk_id) = module.regions[reg_id].blocks.first()
        {
            return module.blocks[blk_id].ops.iter().any(|&op_id| {
                let op = &module.ops[op_id];
                op.results.first().is_some_and(|&_rv| {
                    is_fused_attention_op(op)
                        && fused_attention_params(module, op, op.operands[0], op.operands[2], None)
                            .d_v
                            > STACK_ARENA_MAX_ELEMS
                })
            });
        }
        false
    });
    writeln!(
        out,
        "/* Auto-generated by CastForge Codegen (Target: C99) */"
    )?;
    writeln!(
        out,
        "/* Constant Weights: {total_constant_bytes} B | \
         Activation Workspace: {total_activation_bytes} B \
         (Naive: {naive_activation_bytes} B, Saved: {saved_activation_bytes} B \
         across {reusable_slot_count} arena slots) */"
    )?;
    if config.is_tiled() {
        writeln!(
            out,
            "/* Hardware Config: Tiled GEMM ({}x{}x{}), SIMD Width: {} lanes */",
            config.tile_m, config.tile_n, config.tile_k, config.simd_width
        )?;
    }
    if config.profile_ops {
        writeln!(out, "#ifndef _POSIX_C_SOURCE")?;
        writeln!(out, "#define _POSIX_C_SOURCE 200809L")?;
        writeln!(out, "#endif")?;
    }
    if needs_stdlib {
        writeln!(
            out,
            "#include <stddef.h>\n#include <stdint.h>\n#include <stdlib.h>\n#include <math.h>"
        )?;
    } else {
        writeln!(
            out,
            "#include <stddef.h>\n#include <stdint.h>\n#include <math.h>"
        )?;
    }
    writeln!(out, "#ifdef _OPENMP")?;
    writeln!(out, "#include <omp.h>")?;
    writeln!(
        out,
        "static inline int cf_resolve_num_threads(int32_t requested) {{"
    )?;
    writeln!(out, "    if (requested > 0) return (int)requested;")?;
    writeln!(out, "    int n = omp_get_max_threads();")?;
    writeln!(out, "    return n > 0 ? n : 1;")?;
    writeln!(out, "}}")?;
    writeln!(out, "#else")?;
    writeln!(
        out,
        "static inline int cf_resolve_num_threads(int32_t requested) {{"
    )?;
    writeln!(out, "    (void)requested;")?;
    writeln!(out, "    return 1;")?;
    writeln!(out, "}}")?;
    writeln!(out, "#endif")?;
    let has_round_nearest_even = module
        .live_ops()
        .into_iter()
        .any(|op_id| module.ops[op_id].is_op("stablehlo", "round_nearest_even"));
    if has_round_nearest_even {
        writeln!(
            out,
            "static inline float cf_round_ties_even_f32(float x) {{"
        )?;
        writeln!(
            out,
            "    if (!(x == x) || fabsf(x) >= 8388608.0f) return x;"
        )?;
        writeln!(out, "    float a = fabsf(x);")?;
        writeln!(out, "    if (a < 0.5f) return copysignf(0.0f, x);")?;
        writeln!(out, "    float f = floorf(a);")?;
        writeln!(out, "    float d = a - f;")?;
        writeln!(
            out,
            "    float r = (d > 0.5f) ? (f + 1.0f) : (d < 0.5f) ? f \
             : ((floorf(f * 0.5f) == f * 0.5f) ? f : (f + 1.0f));"
        )?;
        writeln!(out, "    return copysignf(r, x);")?;
        writeln!(out, "}}")?;
    }
    let has_profiling = module.live_ops().into_iter().any(|op_id| {
        let op = &module.ops[op_id];
        op.attributes.contains_key("castforge.profiled")
            || op
                .attributes
                .get("name")
                .and_then(|a| a.as_str())
                .is_some_and(|n| n == "castforge.profile_region")
    });
    if has_profiling {
        writeln!(out, "#ifdef CASTFORGE_ENABLE_NVTX")?;
        writeln!(out, "#include <nvToolsExt.h>")?;
        writeln!(out, "#endif")?;
    }
    match config.simd_isa {
        SimdIsa::Avx2 => {
            writeln!(out, "#if defined(__AVX2__) && defined(__FMA__)")?;
            writeln!(out, "#include <immintrin.h>")?;
            writeln!(
                out,
                "static inline void castforge_avx2_fma8(\
                 float* dst, const float* a, const float* b) {{"
            )?;
            writeln!(
                out,
                "    __m256 va = _mm256_loadu_ps(a), \
                 vb = _mm256_loadu_ps(b), vc = _mm256_loadu_ps(dst);"
            )?;
            writeln!(
                out,
                "    _mm256_storeu_ps(dst, _mm256_fmadd_ps(va, vb, vc));"
            )?;
            writeln!(out, "}}")?;
            writeln!(
                out,
                "static inline void castforge_avx2_fmadd_sv8(\
                 float* dst, float a, const float* b) {{"
            )?;
            writeln!(
                out,
                "    __m256 va = _mm256_set1_ps(a), \
                 vb = _mm256_loadu_ps(b), vc = _mm256_loadu_ps(dst);"
            )?;
            writeln!(
                out,
                "    _mm256_storeu_ps(dst, _mm256_fmadd_ps(va, vb, vc));"
            )?;
            writeln!(out, "}}")?;
            writeln!(
                out,
                "static inline void castforge_avx2_uk_4x16(\
                 float* restrict c, const float* a, const float* b, \
                 int k_len, int lda, int ldb, int ldc, int init_zero) {{"
            )?;
            writeln!(out, "    __m256 c00, c01, c10, c11, c20, c21, c30, c31;")?;
            writeln!(out, "    if (init_zero) {{")?;
            writeln!(
                out,
                "        c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();"
            )?;
            writeln!(
                out,
                "        c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();"
            )?;
            writeln!(
                out,
                "        c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps();"
            )?;
            writeln!(
                out,
                "        c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps();"
            )?;
            writeln!(out, "    }} else {{")?;
            writeln!(
                out,
                "        c00 = _mm256_loadu_ps(c); c01 = _mm256_loadu_ps(c + 8);"
            )?;
            writeln!(
                out,
                "        c10 = _mm256_loadu_ps(c + ldc); c11 = _mm256_loadu_ps(c + ldc + 8);"
            )?;
            writeln!(
                out,
                "        c20 = _mm256_loadu_ps(c + 2 * ldc); \
                 c21 = _mm256_loadu_ps(c + 2 * ldc + 8);"
            )?;
            writeln!(
                out,
                "        c30 = _mm256_loadu_ps(c + 3 * ldc); \
                 c31 = _mm256_loadu_ps(c + 3 * ldc + 8);"
            )?;
            writeln!(out, "    }}")?;
            writeln!(
                out,
                "    const float *a0 = a, *a1 = a + lda, *a2 = a + 2 * lda, *a3 = a + 3 * lda;"
            )?;
            writeln!(out, "    for (int k = 0; k < k_len; ++k) {{")?;
            writeln!(
                out,
                "        const float* brow = b + (size_t)k * (size_t)ldb;"
            )?;
            writeln!(
                out,
                "        __m256 b0 = _mm256_loadu_ps(brow), b1 = _mm256_loadu_ps(brow + 8);"
            )?;
            writeln!(
                out,
                "        __m256 va = _mm256_set1_ps(a0[k]); \
                 c00 = _mm256_fmadd_ps(va, b0, c00); c01 = _mm256_fmadd_ps(va, b1, c01);"
            )?;
            writeln!(
                out,
                "        va = _mm256_set1_ps(a1[k]); \
                 c10 = _mm256_fmadd_ps(va, b0, c10); c11 = _mm256_fmadd_ps(va, b1, c11);"
            )?;
            writeln!(
                out,
                "        va = _mm256_set1_ps(a2[k]); \
                 c20 = _mm256_fmadd_ps(va, b0, c20); c21 = _mm256_fmadd_ps(va, b1, c21);"
            )?;
            writeln!(
                out,
                "        va = _mm256_set1_ps(a3[k]); \
                 c30 = _mm256_fmadd_ps(va, b0, c30); c31 = _mm256_fmadd_ps(va, b1, c31);"
            )?;
            writeln!(out, "    }}")?;
            writeln!(
                out,
                "    _mm256_storeu_ps(c, c00); _mm256_storeu_ps(c + 8, c01);"
            )?;
            writeln!(
                out,
                "    _mm256_storeu_ps(c + ldc, c10); _mm256_storeu_ps(c + ldc + 8, c11);"
            )?;
            writeln!(
                out,
                "    _mm256_storeu_ps(c + 2 * ldc, c20); \
                 _mm256_storeu_ps(c + 2 * ldc + 8, c21);"
            )?;
            writeln!(
                out,
                "    _mm256_storeu_ps(c + 3 * ldc, c30); \
                 _mm256_storeu_ps(c + 3 * ldc + 8, c31);"
            )?;
            writeln!(out, "}}")?;
            writeln!(
                out,
                "static inline void castforge_avx2_uk_1x8(\
                 float* restrict c, const float* a, const float* b, \
                 int k_len, int ldb, int init_zero) {{"
            )?;
            writeln!(
                out,
                "    __m256 c0 = init_zero ? _mm256_setzero_ps() : _mm256_loadu_ps(c);"
            )?;
            writeln!(out, "    for (int k = 0; k < k_len; ++k) {{")?;
            writeln!(
                out,
                "        const float* brow = b + (size_t)k * (size_t)ldb;"
            )?;
            writeln!(
                out,
                "        c0 = _mm256_fmadd_ps(_mm256_set1_ps(a[k]), _mm256_loadu_ps(brow), c0);"
            )?;
            writeln!(out, "    }}")?;
            writeln!(out, "    _mm256_storeu_ps(c, c0);")?;
            writeln!(out, "}}")?;
            writeln!(out, "#endif\n")?;
        }
        SimdIsa::Neon => {
            writeln!(out, "#if defined(__ARM_NEON)")?;
            writeln!(out, "#include <arm_neon.h>")?;
            writeln!(
                out,
                "static inline void castforge_neon_fma4(\
                 float* dst, const float* a, const float* b) {{"
            )?;
            writeln!(
                out,
                "    float32x4_t va = vld1q_f32(a), vb = vld1q_f32(b), vc = vld1q_f32(dst);"
            )?;
            writeln!(out, "    vst1q_f32(dst, vfmaq_f32(vc, va, vb));")?;
            writeln!(out, "}}")?;
            writeln!(
                out,
                "static inline void castforge_neon_fmadd_sv4(\
                 float* dst, float a, const float* b) {{"
            )?;
            writeln!(
                out,
                "    float32x4_t va = vdupq_n_f32(a), vb = vld1q_f32(b), vc = vld1q_f32(dst);"
            )?;
            writeln!(out, "    vst1q_f32(dst, vfmaq_f32(vc, va, vb));")?;
            writeln!(out, "}}")?;
            writeln!(
                out,
                "static inline void castforge_neon_uk_4x8(\
                 float* restrict c, const float* a, const float* b, \
                 int k_len, int lda, int ldb, int ldc, int init_zero) {{"
            )?;
            writeln!(
                out,
                "    float32x4_t c00, c01, c10, c11, c20, c21, c30, c31;"
            )?;
            writeln!(out, "    if (init_zero) {{")?;
            writeln!(
                out,
                "        c00 = vdupq_n_f32(0.0f); c01 = vdupq_n_f32(0.0f);"
            )?;
            writeln!(
                out,
                "        c10 = vdupq_n_f32(0.0f); c11 = vdupq_n_f32(0.0f);"
            )?;
            writeln!(
                out,
                "        c20 = vdupq_n_f32(0.0f); c21 = vdupq_n_f32(0.0f);"
            )?;
            writeln!(
                out,
                "        c30 = vdupq_n_f32(0.0f); c31 = vdupq_n_f32(0.0f);"
            )?;
            writeln!(out, "    }} else {{")?;
            writeln!(out, "        c00 = vld1q_f32(c); c01 = vld1q_f32(c + 4);")?;
            writeln!(
                out,
                "        c10 = vld1q_f32(c + ldc); c11 = vld1q_f32(c + ldc + 4);"
            )?;
            writeln!(
                out,
                "        c20 = vld1q_f32(c + 2 * ldc); c21 = vld1q_f32(c + 2 * ldc + 4);"
            )?;
            writeln!(
                out,
                "        c30 = vld1q_f32(c + 3 * ldc); c31 = vld1q_f32(c + 3 * ldc + 4);"
            )?;
            writeln!(out, "    }}")?;
            writeln!(
                out,
                "    const float *a0 = a, *a1 = a + lda, *a2 = a + 2 * lda, *a3 = a + 3 * lda;"
            )?;
            writeln!(out, "    for (int k = 0; k < k_len; ++k) {{")?;
            writeln!(
                out,
                "        const float* brow = b + (size_t)k * (size_t)ldb;"
            )?;
            writeln!(
                out,
                "        float32x4_t b0 = vld1q_f32(brow), b1 = vld1q_f32(brow + 4);"
            )?;
            writeln!(
                out,
                "        float32x4_t va = vdupq_n_f32(a0[k]); \
                 c00 = vfmaq_f32(c00, va, b0); c01 = vfmaq_f32(c01, va, b1);"
            )?;
            writeln!(
                out,
                "        va = vdupq_n_f32(a1[k]); \
                 c10 = vfmaq_f32(c10, va, b0); c11 = vfmaq_f32(c11, va, b1);"
            )?;
            writeln!(
                out,
                "        va = vdupq_n_f32(a2[k]); \
                 c20 = vfmaq_f32(c20, va, b0); c21 = vfmaq_f32(c21, va, b1);"
            )?;
            writeln!(
                out,
                "        va = vdupq_n_f32(a3[k]); \
                 c30 = vfmaq_f32(c30, va, b0); c31 = vfmaq_f32(c31, va, b1);"
            )?;
            writeln!(out, "    }}")?;
            writeln!(out, "    vst1q_f32(c, c00); vst1q_f32(c + 4, c01);")?;
            writeln!(
                out,
                "    vst1q_f32(c + ldc, c10); vst1q_f32(c + ldc + 4, c11);"
            )?;
            writeln!(
                out,
                "    vst1q_f32(c + 2 * ldc, c20); vst1q_f32(c + 2 * ldc + 4, c21);"
            )?;
            writeln!(
                out,
                "    vst1q_f32(c + 3 * ldc, c30); vst1q_f32(c + 3 * ldc + 4, c31);"
            )?;
            writeln!(out, "}}")?;
            writeln!(
                out,
                "static inline void castforge_neon_uk_1x4(\
                 float* restrict c, const float* a, const float* b, \
                 int k_len, int ldb, int init_zero) {{"
            )?;
            writeln!(
                out,
                "    float32x4_t c0 = init_zero ? vdupq_n_f32(0.0f) : vld1q_f32(c);"
            )?;
            writeln!(out, "    for (int k = 0; k < k_len; ++k) {{")?;
            writeln!(
                out,
                "        const float* brow = b + (size_t)k * (size_t)ldb;"
            )?;
            writeln!(
                out,
                "        c0 = vfmaq_f32(c0, vdupq_n_f32(a[k]), vld1q_f32(brow));"
            )?;
            writeln!(out, "    }}")?;
            writeln!(out, "    vst1q_f32(c, c0);")?;
            writeln!(out, "}}")?;
            writeln!(out, "#endif\n")?;
        }
        SimdIsa::Avx512 => {
            writeln!(out, "#if defined(__AVX512F__)")?;
            writeln!(out, "#include <immintrin.h>")?;
            writeln!(
                out,
                "static inline void castforge_avx512_fma16(\
                 float* dst, const float* a, const float* b) {{"
            )?;
            writeln!(
                out,
                "    __m512 va = _mm512_loadu_ps(a), \
                 vb = _mm512_loadu_ps(b), vc = _mm512_loadu_ps(dst);"
            )?;
            writeln!(
                out,
                "    _mm512_storeu_ps(dst, _mm512_fmadd_ps(va, vb, vc));"
            )?;
            writeln!(out, "}}")?;
            writeln!(
                out,
                "static inline void castforge_avx512_fmadd_sv16(\
                 float* dst, float a, const float* b) {{"
            )?;
            writeln!(
                out,
                "    __m512 va = _mm512_set1_ps(a), \
                 vb = _mm512_loadu_ps(b), vc = _mm512_loadu_ps(dst);"
            )?;
            writeln!(
                out,
                "    _mm512_storeu_ps(dst, _mm512_fmadd_ps(va, vb, vc));"
            )?;
            writeln!(out, "}}")?;
            writeln!(out, "#endif\n")?;
        }
        SimdIsa::Sve | SimdIsa::Rvv | SimdIsa::WasmSimd128 => {
            writeln!(
                out,
                "/* [arch:simd_target(isa={}, intrinsic=\"{}\", lanes={})] */\n",
                config.simd_isa.as_str(),
                config.simd_isa.intrinsic_name(),
                config.simd_isa.default_lanes()
            )?;
        }
        SimdIsa::Scalar => writeln!(out)?,
    }

    if funcs.len() > 1 {
        for &fn_op_id in &funcs {
            let fn_op = &module.ops[fn_op_id];
            let fn_name = sanitize_ident(
                fn_op
                    .attributes
                    .get("sym_name")
                    .and_then(|a| a.as_str())
                    .unwrap_or("forward"),
            );
            if let Some(&reg_id) = fn_op.regions.first()
                && let Some(&blk_id) = module.regions[reg_id].blocks.first()
            {
                let num_outputs = c_func_output_count(module, fn_op, &module.blocks[blk_id]);
                let mut proto_params: Vec<String> = (0..module.blocks[blk_id].arguments.len())
                    .map(|i| format!("const float* restrict arg_{i}"))
                    .collect();
                if num_outputs == 1 {
                    proto_params.push("float* restrict out_buf".to_string());
                } else {
                    for out_idx in 0..num_outputs {
                        proto_params.push(format!("float* restrict out_buf_{out_idx}"));
                    }
                }
                let mut impl_proto_params = proto_params.clone();
                impl_proto_params.push("int32_t cf_requested_threads".to_string());
                impl_proto_params.push("float* cf_ext_arena".to_string());
                impl_proto_params.push("size_t cf_ext_arena_elems".to_string());
                writeln!(
                    out,
                    "static int32_t {fn_name}__cf_impl({});",
                    impl_proto_params.join(", ")
                )?;
                writeln!(out, "void {fn_name}({});", proto_params.join(", "))?;
            }
        }
        writeln!(out)?;
    }

    if config.profile_ops {
        let total_slots = collect_module_profiled_ops(module).len();
        emit_c_profiler_prelude(&mut out, total_slots)?;
    }

    let mut prof_slot = 0usize;
    for ((&fn_op_id, fn_plan), fn_layout) in funcs.iter().zip(&fn_plans).zip(&fn_layouts) {
        emit_c_func(
            module,
            fn_op_id,
            fn_plan,
            fn_layout,
            base_cfg,
            &mut prof_slot,
            &mut out,
        )?;
    }

    Ok(out)
}

fn emit_c_profiler_prelude(out: &mut String, num_slots: usize) -> Result<()> {
    let arr_len = num_slots.max(1);
    writeln!(out, "#include <stdio.h>")?;
    writeln!(out, "#include <time.h>\n")?;
    writeln!(out, "typedef struct {{")?;
    writeln!(out, "    unsigned long long calls;")?;
    writeln!(out, "    double total_ns;")?;
    writeln!(out, "    double min_ns;")?;
    writeln!(out, "}} castforge_op_prof_slot_t;\n")?;
    writeln!(out, "static int castforge_op_prof_enabled = 0;")?;
    writeln!(
        out,
        "static castforge_op_prof_slot_t castforge_op_prof_slots[{arr_len}];\n"
    )?;
    writeln!(
        out,
        "static inline void castforge_prof_reset(int enabled) {{"
    )?;
    writeln!(out, "    castforge_op_prof_enabled = enabled;")?;
    writeln!(out, "    for (int i = 0; i < {num_slots}; ++i) {{")?;
    writeln!(out, "        castforge_op_prof_slots[i].calls = 0;")?;
    writeln!(out, "        castforge_op_prof_slots[i].total_ns = 0.0;")?;
    writeln!(out, "        castforge_op_prof_slots[i].min_ns = 1e18;")?;
    writeln!(out, "    }}")?;
    writeln!(out, "}}\n")?;
    writeln!(
        out,
        "static inline void castforge_prof_record(\
         int idx, struct timespec t0, struct timespec t1) {{"
    )?;
    writeln!(out, "    if (castforge_op_prof_enabled) {{")?;
    writeln!(
        out,
        "        double dt = (double)(t1.tv_sec - t0.tv_sec) * 1e9 + \
         (double)(t1.tv_nsec - t0.tv_nsec);"
    )?;
    writeln!(
        out,
        "        castforge_op_prof_slot_t* s = &castforge_op_prof_slots[idx];"
    )?;
    writeln!(out, "        s->calls += 1;")?;
    writeln!(out, "        s->total_ns += dt;")?;
    writeln!(out, "        if (dt < s->min_ns) s->min_ns = dt;")?;
    writeln!(out, "    }}")?;
    writeln!(out, "}}\n")?;
    writeln!(out, "static inline void castforge_prof_dump(void) {{")?;
    writeln!(out, "    for (int i = 0; i < {num_slots}; ++i) {{")?;
    writeln!(
        out,
        "        castforge_op_prof_slot_t* s = &castforge_op_prof_slots[i];"
    )?;
    writeln!(out, "        if (s->calls > 0) {{")?;
    writeln!(
        out,
        "            double avg = s->total_ns / (double)s->calls;"
    )?;
    writeln!(
        out,
        "            printf(\"OP_PROF:%d:%llu:%.3f:%.3f:%.3f\\n\", \
         i, s->calls, s->min_ns, avg, s->total_ns);"
    )?;
    writeln!(out, "        }}")?;
    writeln!(out, "    }}")?;
    writeln!(out, "}}\n")?;
    writeln!(out, "void castforge_prof_api_reset(int32_t enabled) {{")?;
    writeln!(out, "    castforge_prof_reset((int)enabled);")?;
    writeln!(out, "}}\n")?;
    writeln!(out, "int32_t castforge_prof_api_num_slots(void) {{")?;
    writeln!(out, "    return {num_slots};")?;
    writeln!(out, "}}\n")?;
    writeln!(
        out,
        "int32_t castforge_prof_api_read_slot(\
         int32_t idx, uint64_t *out_calls, double *out_min_ns, double *out_total_ns) {{"
    )?;
    writeln!(out, "    if (idx < 0 || idx >= {num_slots}) return 0;")?;
    writeln!(
        out,
        "    castforge_op_prof_slot_t* s = &castforge_op_prof_slots[idx];"
    )?;
    writeln!(out, "    if (out_calls) *out_calls = (uint64_t)s->calls;")?;
    writeln!(out, "    if (out_min_ns) *out_min_ns = s->min_ns;")?;
    writeln!(out, "    if (out_total_ns) *out_total_ns = s->total_ns;")?;
    writeln!(out, "    return 1;")?;
    writeln!(out, "}}\n")?;
    Ok(())
}

fn c_func_output_count(
    module: &Module,
    fn_op: &crate::ir::Operation,
    block: &crate::ir::Block,
) -> usize {
    if let Some(Attribute::Type(crate::ir::Type::Function { results, .. })) =
        fn_op.attributes.get("function_type")
    {
        return results.len();
    }
    block
        .ops
        .iter()
        .copied()
        .find(|&op_id| module.ops[op_id].is_op("func", "return"))
        .map(|op_id| module.ops[op_id].operands.len())
        .unwrap_or(1)
}

fn emit_c_func(
    module: &Module,
    fn_op_id: OpId,
    plan: &MemoryPlan,
    layout: &DirectFuncWorkspaceLayout,
    config: &TargetConfig,
    prof_slot: &mut usize,
    out: &mut String,
) -> Result<()> {
    let fn_op = &module.ops[fn_op_id];
    let fn_cfg = config.with_op_attributes(fn_op);
    let config = &fn_cfg;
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
    let region_id = fn_op.regions[0];
    let block_id = module.regions[region_id].blocks[0];
    let block = &module.blocks[block_id];
    let num_outputs = c_func_output_count(module, fn_op, block);

    let mut names: HashMap<ValueId, String> = HashMap::new();
    let mut counter = 0usize;

    let mut params = Vec::new();
    let mut param_names = Vec::new();
    for &arg_id in &block.arguments {
        let name = value_ident(module, arg_id, &mut names, &mut counter);
        params.push(format!("const float* restrict {name}"));
        param_names.push(name);
    }
    if num_outputs == 1 {
        params.push("float* restrict out_buf".to_string());
        param_names.push("out_buf".to_string());
    } else {
        for out_idx in 0..num_outputs {
            params.push(format!("float* restrict out_buf_{out_idx}"));
            param_names.push(format!("out_buf_{out_idx}"));
        }
    }

    let arena_elems = layout.total_arena_elems;
    let heap_arena = arena_elems > STACK_ARENA_MAX_ELEMS;
    let stack_arena = !heap_arena && arena_elems > 0;

    let mut impl_params = params.clone();
    impl_params.push("int32_t cf_requested_threads".to_string());
    impl_params.push("float* cf_ext_arena".to_string());
    impl_params.push("size_t cf_ext_arena_elems".to_string());

    if stack_arena {
        let mut kernel_params = params.clone();
        kernel_params.push("int32_t cf_requested_threads".to_string());
        kernel_params.push("float* arena".to_string());
        writeln!(
            out,
            "static int32_t {fn_name}__cf_kernel({}) {{",
            kernel_params.join(", ")
        )?;
        writeln!(
            out,
            "    const int cf_num_threads = cf_resolve_num_threads(cf_requested_threads);"
        )?;
        writeln!(out, "    (void)cf_num_threads;")?;
        writeln!(out, "    (void)arena;")?;
    } else {
        writeln!(
            out,
            "static int32_t {fn_name}__cf_impl({}) {{",
            impl_params.join(", ")
        )?;
        writeln!(
            out,
            "    const int cf_num_threads = cf_resolve_num_threads(cf_requested_threads);"
        )?;
        writeln!(out, "    (void)cf_num_threads;")?;
        writeln!(out, "    (void)cf_ext_arena;")?;
        writeln!(out, "    (void)cf_ext_arena_elems;")?;
    }

    if heap_arena {
        writeln!(out, "    int cf_arena_owned = 0;")?;
        writeln!(out, "    float* arena = NULL;")?;
        writeln!(out, "    if (cf_ext_arena != NULL) {{")?;
        writeln!(
            out,
            "        if (cf_ext_arena_elems < (size_t){arena_elems}ULL) return -2;"
        )?;
        writeln!(out, "        arena = cf_ext_arena;")?;
        writeln!(out, "    }} else {{")?;
        writeln!(
            out,
            "        arena = (float*)calloc({arena_elems}, sizeof(float)); \
             /* {} B heap activation workspace */",
            layout.total_workspace_bytes
        )?;
        writeln!(out, "        if (!arena) return -1;")?;
        writeln!(out, "        cf_arena_owned = 1;")?;
        writeln!(out, "    }}")?;
    }
    let heap_temps: Vec<String> = Vec::new();
    if config.profile_ops {
        writeln!(out, "    struct timespec __castforge_t0, __castforge_t1;")?;
    }
    let expected_ret_lens: Vec<Option<usize>> = match fn_op.attributes.get("function_type") {
        Some(Attribute::Type(crate::ir::Type::Function { results, .. })) => results
            .iter()
            .map(|t| {
                t.as_tensor()
                    .and_then(|t| t.num_elements())
                    .and_then(|n| usize::try_from(n).ok())
                    .map(|n| n.max(1))
            })
            .collect(),
        _ => Vec::new(),
    };

    for &op_id in &block.ops {
        let op = &module.ops[op_id];
        if op.is_op("func", "return") {
            if !expected_ret_lens.is_empty() && op.operands.len() != expected_ret_lens.len() {
                if op.operands.is_empty()
                    && let Some(Some(exp_len)) = expected_ret_lens.first()
                {
                    bail!(
                        "func.return in `{fn_name}` has no operand, expected {exp_len}-element \
                         result"
                    );
                }
                bail!(
                    "func.return in `{fn_name}` returns {} operand(s), expected {}",
                    op.operands.len(),
                    expected_ret_lens.len()
                );
            }
            for (out_idx, &ret_val) in op.operands.iter().enumerate() {
                let r_name = value_ident(module, ret_val, &mut names, &mut counter);
                let r_len = tensor_len(module, ret_val);
                if let Some(Some(exp_len)) = expected_ret_lens.get(out_idx)
                    && r_len != *exp_len
                {
                    bail!(
                        "func.return in `{fn_name}` returns {r_len} elements, expected {exp_len}"
                    );
                }
                ensure_i32_extent("func.return", "return length", r_len)?;
                let out_param = if num_outputs == 1 {
                    "out_buf".to_string()
                } else {
                    format!("out_buf_{out_idx}")
                };
                writeln!(
                    out,
                    "    for (int i = 0; i < {r_len}; ++i) {out_param}[i] = {r_name}[i];"
                )?;
            }
            continue;
        }
        let Some(&res_val) = op.results.first() else {
            continue;
        };
        let res_name = value_ident(module, res_val, &mut names, &mut counter);
        let res_len = tensor_len(module, res_val);

        if op.is_op("stablehlo", "constant") {
            let t_ty = module.values[res_val]
                .ty
                .as_tensor()
                .ok_or_else(|| anyhow!("constant without tensor type"))?;
            let val_attr = op.attributes.get("value");
            if res_len > MAX_INLINE_CONST_ELEMS {
                if !matches!(t_ty.dtype, DType::QuantUniform { .. })
                    && let Some(splat) =
                        val_attr.and_then(|a| module.tensor_store.resolve_f32_splat(a))
                    && let Some(&elem_off) = layout.extra_offsets.get(&res_val)
                {
                    let s = format_c_f32(splat);
                    writeln!(
                        out,
                        "    /* [arena:splat] {res_name}: offset {} B ({res_len} elems) */",
                        elem_off.saturating_mul(4)
                    )?;
                    writeln!(out, "    float* const {res_name} = &arena[{elem_off}];")?;
                    writeln!(
                        out,
                        "    for (size_t i = 0; i < (size_t){res_len}ULL; ++i) {res_name}[i] = {s};"
                    )?;
                    continue;
                }
                bail!(
                    "Constant `{res_name}` ({res_len} elements) exceeds inline C99 codegen \
                     limit ({MAX_INLINE_CONST_ELEMS})"
                );
            }
            if let DType::QuantUniform { .. } = &t_ty.dtype {
                let q_vals =
                    super::resolve_const_i8_values(&module.tensor_store, val_attr, res_len)?;
                write!(out, "    static const int8_t {res_name}[{res_len}] = {{ ")?;
                for (i, &v) in q_vals.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write!(out, "{v}")?;
                }
                writeln!(out, " }};")?;
            } else {
                let vals =
                    super::resolve_const_f32_values(&module.tensor_store, val_attr, res_len)?;
                write!(out, "    static const float {res_name}[{res_len}] = {{ ")?;
                if vals.len() >= config.dense_const_fast_threshold {
                    write_c_f32_hex_array(out, &vals);
                } else {
                    for (i, &v) in vals.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        write_c_f32(out, v)?;
                    }
                }
                writeln!(out, " }};")?;
            }
            continue;
        }

        if let Some(alloc) = plan.allocation_for(res_val)
            && let (Some(slot), Some(off)) = (alloc.arena_slot, alloc.arena_offset)
        {
            let elem_off = off / 4;
            let tag = if alloc.inplace_from.is_some() {
                "arena:inplace"
            } else {
                "arena"
            };
            writeln!(
                out,
                "    /* [{tag}] {res_name}: slot #{slot} @ offset {off} B \
                 (live steps {}..={}) */",
                alloc.first_def, alloc.last_use
            )?;
            writeln!(out, "    float* const {res_name} = &arena[{elem_off}];")?;
        } else if let Some(&elem_off) = layout.extra_offsets.get(&res_val) {
            writeln!(
                out,
                "    /* [arena:temp] {res_name}: offset {} B ({res_len} elems) */",
                elem_off.saturating_mul(4)
            )?;
            writeln!(out, "    float* const {res_name} = &arena[{elem_off}];")?;
        } else {
            writeln!(out, "    float {res_name}[{res_len}];")?;
        }

        let active_prof_slot = if config.profile_ops && is_profiled_codegen_op(module, op) {
            let slot = *prof_slot;
            *prof_slot += 1;
            writeln!(out, "    clock_gettime(CLOCK_MONOTONIC, &__castforge_t0);")?;
            Some(slot)
        } else {
            None
        };

        if op.is_op("stablehlo", "uniform_dequantize") {
            let src_val = op.operands[0];
            let src_len = tensor_len(module, src_val);
            if src_len != res_len {
                bail!("stablehlo.uniform_dequantize operand length {src_len} != result {res_len}");
            }
            ensure_i32_extent("stablehlo.uniform_dequantize", "result length", res_len)?;
            let src_name = value_ident(module, src_val, &mut names, &mut counter);
            let (scale, zp) = match module.values[src_val].ty.as_tensor().map(|t| &t.dtype) {
                Some(DType::QuantUniform {
                    scale, zero_point, ..
                }) => (scale.parse::<f32>().unwrap_or(1.0), *zero_point),
                _ => (1.0, 0),
            };
            let sc_s = format_c_f32(scale);
            writeln!(out, "    for (int i = 0; i < {res_len}; ++i) {{")?;
            writeln!(
                out,
                "        {res_name}[i] = ((float)((int32_t){src_name}[i] - {zp})) * {sc_s};"
            )?;
            writeln!(out, "    }}")?;
            if let Some(slot) = active_prof_slot {
                writeln!(out, "    clock_gettime(CLOCK_MONOTONIC, &__castforge_t1);")?;
                writeln!(
                    out,
                    "    castforge_prof_record({slot}, __castforge_t0, __castforge_t1);"
                )?;
            }
            continue;
        }

        if op.is_op("func", "call") {
            let raw_callee = op
                .attributes
                .get("callee")
                .and_then(|a| a.as_str())
                .unwrap_or("callee");
            let mut is_module_callee = false;
            if let Some(callee_id) = module.functions().into_iter().find(|&fid| {
                module.ops[fid]
                    .attributes
                    .get("sym_name")
                    .and_then(|a| a.as_str())
                    == Some(raw_callee)
            }) {
                is_module_callee = true;
                let callee_op = &module.ops[callee_id];
                let c_blk_id = module.regions[callee_op.regions[0]].blocks[0];
                let c_args = &module.blocks[c_blk_id].arguments;
                if c_args.len() != op.operands.len() {
                    bail!(
                        "func.call @{raw_callee} passes {} operands, expected {}",
                        op.operands.len(),
                        c_args.len()
                    );
                }
                for (i, (&arg_v, &op_v)) in c_args.iter().zip(&op.operands).enumerate() {
                    let al = tensor_len(module, arg_v);
                    let ol = tensor_len(module, op_v);
                    if al != ol {
                        bail!(
                            "func.call @{raw_callee} arg {i} length mismatch: \
                             caller {ol} vs callee {al}"
                        );
                    }
                }
                if let Some(Attribute::Type(crate::ir::Type::Function { results, .. })) =
                    callee_op.attributes.get("function_type")
                    && let Some(ret_t) = results.first().and_then(|t| t.as_tensor())
                    && let Some(ret_n) = ret_t.num_elements()
                    && res_len != (ret_n.max(1) as usize)
                {
                    bail!(
                        "func.call @{raw_callee} result length mismatch: \
                         caller {res_len} vs callee {ret_n}"
                    );
                }
            }
            let callee = sanitize_ident(raw_callee);
            let mut call_args: Vec<String> = op
                .operands
                .iter()
                .map(|&v| value_ident(module, v, &mut names, &mut counter))
                .collect();
            call_args.push(res_name.clone());
            if is_module_callee {
                call_args.push("cf_requested_threads".to_string());
                call_args.push("NULL".to_string());
                call_args.push("0".to_string());
                writeln!(
                    out,
                    "    {{ int32_t cf_rc = {callee}__cf_impl({});",
                    call_args.join(", ")
                )?;
                writeln!(out, "      if (cf_rc != 0) {{")?;
                for temp in heap_temps.iter().rev() {
                    writeln!(out, "          free({temp});")?;
                }
                if heap_arena {
                    writeln!(out, "          if (cf_arena_owned) free(arena);")?;
                }
                writeln!(out, "          return cf_rc;")?;
                writeln!(out, "      }} }}")?;
            } else {
                writeln!(out, "    {callee}({});", call_args.join(", "))?;
            }
            if let Some(slot) = active_prof_slot {
                writeln!(out, "    clock_gettime(CLOCK_MONOTONIC, &__castforge_t1);")?;
                writeln!(
                    out,
                    "    castforge_prof_record({slot}, __castforge_t0, __castforge_t1);"
                )?;
            }
            continue;
        }

        emit_c_hlo_op(
            module,
            config,
            op_id,
            &res_name,
            res_len,
            &mut names,
            &mut counter,
            &heap_temps,
            heap_arena,
            out,
        )?;
        if let Some(slot) = active_prof_slot {
            writeln!(out, "    clock_gettime(CLOCK_MONOTONIC, &__castforge_t1);")?;
            writeln!(
                out,
                "    castforge_prof_record({slot}, __castforge_t0, __castforge_t1);"
            )?;
        }
    }
    for temp in heap_temps.iter().rev() {
        writeln!(out, "    free({temp});")?;
    }
    if heap_arena {
        writeln!(out, "    if (cf_arena_owned) free(arena);")?;
    }
    writeln!(out, "    return 0;")?;
    writeln!(out, "}}")?;
    if stack_arena {
        let mut fallback_params = params.clone();
        fallback_params.push("int32_t cf_requested_threads".to_string());
        let mut fallback_call_args = param_names.clone();
        fallback_call_args.push("cf_requested_threads".to_string());
        fallback_call_args.push("arena".to_string());
        writeln!(out, "\n#if defined(__GNUC__) || defined(__clang__)")?;
        writeln!(out, "__attribute__((noinline))")?;
        writeln!(out, "#endif")?;
        writeln!(
            out,
            "static int32_t {fn_name}__cf_stack_fallback({}) {{",
            fallback_params.join(", ")
        )?;
        writeln!(
            out,
            "    float arena[{arena_elems}]; /* {} B shared activation workspace */",
            layout.total_workspace_bytes
        )?;
        writeln!(
            out,
            "    return {fn_name}__cf_kernel({});",
            fallback_call_args.join(", ")
        )?;
        writeln!(out, "}}")?;

        let mut ext_call_args = param_names.clone();
        ext_call_args.push("cf_requested_threads".to_string());
        ext_call_args.push("cf_ext_arena".to_string());
        let mut fb_args = param_names.clone();
        fb_args.push("cf_requested_threads".to_string());
        writeln!(
            out,
            "\nstatic int32_t {fn_name}__cf_impl({}) {{",
            impl_params.join(", ")
        )?;
        writeln!(out, "    if (cf_ext_arena != NULL) {{")?;
        writeln!(
            out,
            "        if (cf_ext_arena_elems < (size_t){arena_elems}ULL) return -2;"
        )?;
        writeln!(
            out,
            "        return {fn_name}__cf_kernel({});",
            ext_call_args.join(", ")
        )?;
        writeln!(out, "    }}")?;
        writeln!(
            out,
            "    return {fn_name}__cf_stack_fallback({});",
            fb_args.join(", ")
        )?;
        writeln!(out, "}}")?;
    }
    let mut wrapper_call_args = param_names.clone();
    wrapper_call_args.push("0".to_string());
    wrapper_call_args.push("NULL".to_string());
    wrapper_call_args.push("0".to_string());
    writeln!(out, "\nvoid {fn_name}({}) {{", params.join(", "))?;
    writeln!(
        out,
        "    (void){fn_name}__cf_impl({});",
        wrapper_call_args.join(", ")
    )?;
    writeln!(out, "}}")?;
    if !is_private {
        let ws_const = format!("{}_WORKSPACE_F32_ELEMS", fn_name.to_ascii_uppercase());
        writeln!(out, "\n#define {ws_const} ((size_t){arena_elems}ULL)")?;
        let mut ws_params = params;
        ws_params.push("float* arena".to_string());
        ws_params.push("size_t arena_elems".to_string());
        let mut ws_call_args = param_names;
        ws_call_args.push("0".to_string());
        ws_call_args.push("arena".to_string());
        ws_call_args.push("arena_elems".to_string());
        writeln!(
            out,
            "\nint32_t {fn_name}_with_workspace({}) {{",
            ws_params.join(", ")
        )?;
        writeln!(
            out,
            "    return {fn_name}__cf_impl({});",
            ws_call_args.join(", ")
        )?;
        writeln!(out, "}}")?;
        let mut call_args = Vec::with_capacity(block.arguments.len() + num_outputs + 3);
        for i in 0..block.arguments.len() {
            call_args.push(format!("(const float*)inputs[{i}]"));
        }
        for i in 0..num_outputs {
            call_args.push(format!("(float*)outputs[{i}]"));
        }
        call_args.push("intra_op_num_threads".to_string());
        call_args.push("arena".to_string());
        call_args.push("arena_elems".to_string());
        writeln!(
            out,
            "\nint32_t {fn_name}__cf_session_entry(\
             const void* const* inputs, void* const* outputs, \
             int32_t intra_op_num_threads, float* arena, size_t arena_elems) {{"
        )?;
        writeln!(out, "    (void)inputs;")?;
        writeln!(out, "    (void)outputs;")?;
        writeln!(
            out,
            "    return {fn_name}__cf_impl({});",
            call_args.join(", ")
        )?;
        writeln!(out, "}}")?;
    }
    Ok(())
}

pub(super) fn c_idx(
    module: &Module,
    vid: ValueId,
    res_len: usize,
    name: &str,
    idx_var: &str,
) -> String {
    let len = tensor_len(module, vid).max(1);
    if len == 1 && res_len > 1 {
        format!("{name}[0]")
    } else if len < res_len {
        format!("{name}[{idx_var} % {len}]")
    } else {
        format!("{name}[{idx_var}]")
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_c_hlo_op(
    module: &Module,
    config: &TargetConfig,
    op_id: OpId,
    res_name: &str,
    res_len: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    heap_temps: &[String],
    heap_arena: bool,
    out: &mut String,
) -> Result<()> {
    let op = &module.ops[op_id];
    let op_config = config.with_op_attributes(op);
    let config = &op_config;
    if let Some(Attribute::Int(sid)) = op.attributes.get("stream_id") {
        writeln!(out, "    /* [stream:launch(stream_id={sid})] */")?;
    }
    let hlo_opt = StableHloOp::from_op(op).or_else(|| {
        (op.name.dialect == "castforge").then(|| StableHloOp::Composite {
            name: format!("castforge.{}", op.name.name),
            decomposition: String::new(),
            inputs: op.operands.to_vec(),
            results: op.results.to_vec(),
        })
    });
    let Some(hlo) = hlo_opt else {
        bail!("Unsupported operation `{}` in C99 codegen", op.name);
    };

    match hlo {
        StableHloOp::Add { lhs, rhs, .. }
        | StableHloOp::Subtract { lhs, rhs, .. }
        | StableHloOp::Multiply { lhs, rhs, .. }
        | StableHloOp::Divide { lhs, rhs, .. }
        | StableHloOp::Maximum { lhs, rhs, .. }
        | StableHloOp::Minimum { lhs, rhs, .. }
        | StableHloOp::And { lhs, rhs, .. }
        | StableHloOp::Or { lhs, rhs, .. }
        | StableHloOp::Xor { lhs, rhs, .. } => {
            ensure_i32_extent(&op.name.full_name(), "result extent", res_len)?;
            let a_n = value_ident(module, lhs, names, counter);
            let b_n = value_ident(module, rhs, names, counter);
            let a = c_idx(module, lhs, res_len, &a_n, "i");
            let b = c_idx(module, rhs, res_len, &b_n, "i");
            let is_bool = op.results.first().is_some_and(|&rv| {
                matches!(
                    module.values[rv].ty.as_tensor().map(|t| &t.dtype),
                    Some(DType::I1)
                )
            });
            let expr = match op.name.name.as_str() {
                "add" => format!("{a} + {b}"),
                "subtract" => format!("{a} - {b}"),
                "multiply" => format!("{a} * {b}"),
                "divide" => format!("{a} / {b}"),
                "maximum" => format!("fmaxf({a}, {b})"),
                "and" if is_bool => format!("(({a} != 0.0f && {b} != 0.0f) ? 1.0f : 0.0f)"),
                "and" => format!("(float)((int32_t)({a}) & (int32_t)({b}))"),
                "or" if is_bool => format!("(({a} != 0.0f || {b} != 0.0f) ? 1.0f : 0.0f)"),
                "or" => format!("(float)((int32_t)({a}) | (int32_t)({b}))"),
                "xor" if is_bool => format!("((({a} != 0.0f) != ({b} != 0.0f)) ? 1.0f : 0.0f)"),
                "xor" => format!("(float)((int32_t)({a}) ^ (int32_t)({b}))"),
                _ => format!("fminf({a}, {b})"),
            };
            writeln!(
                out,
                "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {expr};"
            )?;
        }
        StableHloOp::Exp { operand, .. }
        | StableHloOp::Tanh { operand, .. }
        | StableHloOp::Rsqrt { operand, .. }
        | StableHloOp::Sqrt { operand, .. }
        | StableHloOp::Log { operand, .. }
        | StableHloOp::Sine { operand, .. }
        | StableHloOp::Cosine { operand, .. }
        | StableHloOp::Abs { operand, .. }
        | StableHloOp::Negate { operand, .. }
        | StableHloOp::Logistic { operand, .. }
        | StableHloOp::RoundNearestEven { operand, .. }
        | StableHloOp::Floor { operand, .. }
        | StableHloOp::Ceil { operand, .. }
        | StableHloOp::Not { operand, .. }
        | StableHloOp::Reshape { operand, .. } => {
            let op_name = op.name.full_name();
            let src_len = tensor_len(module, operand);
            if res_len > src_len {
                bail!("{op_name}: result length {res_len} exceeds operand length {src_len}");
            }
            ensure_i32_extent(&op_name, "result extent", res_len)?;
            let x = value_ident(module, operand, names, counter);
            let is_bool = op.results.first().is_some_and(|&rv| {
                matches!(
                    module.values[rv].ty.as_tensor().map(|t| &t.dtype),
                    Some(DType::I1)
                )
            });
            let expr = match op.name.name.as_str() {
                "exponential" => format!("expf({x}[i])"),
                "tanh" => format!("tanhf({x}[i])"),
                "rsqrt" => format!("1.0f / sqrtf({x}[i])"),
                "sqrt" => format!("sqrtf({x}[i])"),
                "log" => format!("logf({x}[i])"),
                "sine" => format!("sinf({x}[i])"),
                "cosine" => format!("cosf({x}[i])"),
                "abs" => format!("fabsf({x}[i])"),
                "negate" => format!("-{x}[i]"),
                "logistic" => format!("1.0f / (1.0f + expf(-{x}[i]))"),
                "round_nearest_even" => format!("cf_round_ties_even_f32({x}[i])"),
                "floor" => format!("floorf({x}[i])"),
                "ceil" => format!("ceilf({x}[i])"),
                "not" if is_bool => format!("({x}[i] == 0.0f ? 1.0f : 0.0f)"),
                "not" => format!("(float)(~(int32_t)({x}[i]))"),
                _ => format!("{x}[i]"),
            };
            writeln!(
                out,
                "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {expr};"
            )?;
        }
        StableHloOp::Convert { operand, result } => {
            let op_name = op.name.full_name();
            let src_len = tensor_len(module, operand);
            if res_len > src_len {
                bail!("{op_name}: result length {res_len} exceeds operand length {src_len}");
            }
            ensure_i32_extent(&op_name, "result extent", res_len)?;
            let x = value_ident(module, operand, names, counter);
            let dst_dtype = module.values[result].ty.as_tensor().map(|t| &t.dtype);
            let expr = match dst_dtype {
                Some(DType::I1) => format!("({x}[i] != 0.0f ? 1.0f : 0.0f)"),
                Some(DType::I4) => format!("fminf(fmaxf(truncf({x}[i]), -8.0f), 7.0f)"),
                Some(DType::U4) => format!("fminf(fmaxf(truncf({x}[i]), 0.0f), 15.0f)"),
                Some(DType::I8) => format!("fminf(fmaxf(truncf({x}[i]), -128.0f), 127.0f)"),
                Some(DType::U8) => format!("fminf(fmaxf(truncf({x}[i]), 0.0f), 255.0f)"),
                Some(DType::I16) => format!("fminf(fmaxf(truncf({x}[i]), -32768.0f), 32767.0f)"),
                Some(DType::U16) => format!("fminf(fmaxf(truncf({x}[i]), 0.0f), 65535.0f)"),
                Some(DType::I32) => {
                    format!("fminf(fmaxf(truncf({x}[i]), -2147483648.0f), 2147483520.0f)")
                }
                Some(DType::U32) => format!("fminf(fmaxf(truncf({x}[i]), 0.0f), 4294967040.0f)"),
                _ => format!("{x}[i]"),
            };
            writeln!(
                out,
                "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {expr};"
            )?;
        }
        StableHloOp::Power { lhs, rhs, .. } => {
            ensure_i32_extent("stablehlo.power", "result extent", res_len)?;
            let a_n = value_ident(module, lhs, names, counter);
            let b_n = value_ident(module, rhs, names, counter);
            let a = c_idx(module, lhs, res_len, &a_n, "i");
            let b = c_idx(module, rhs, res_len, &b_n, "i");
            writeln!(
                out,
                "    for (int i = 0; i < {res_len}; ++i) \
                 {res_name}[i] = powf({a}, {b});"
            )?;
        }
        StableHloOp::Clamp {
            min, operand, max, ..
        } => {
            let src_len = tensor_len(module, operand);
            if res_len > src_len {
                bail!("stablehlo.clamp: result length {res_len} exceeds operand length {src_len}");
            }
            ensure_i32_extent("stablehlo.clamp", "result extent", res_len)?;
            let lo = value_ident(module, min, names, counter);
            let x = value_ident(module, operand, names, counter);
            let hi = value_ident(module, max, names, counter);
            let mn_len = tensor_len(module, min).max(1);
            let mx_len = tensor_len(module, max).max(1);
            writeln!(
                out,
                "    for (int i = 0; i < {res_len}; ++i) \
                 {res_name}[i] = fminf(fmaxf({x}[i], {lo}[i % {mn_len}]), {hi}[i % {mx_len}]);"
            )?;
        }
        StableHloOp::Gather {
            operand,
            start_indices,
            ..
        } => {
            let tbl = value_ident(module, operand, names, counter);
            let idx = value_ident(module, start_indices, names, counter);
            let spec = crate::stablehlo::ResolvedGatherSpec::from_module_op(module, op)
                .map_err(|e| anyhow!("{e}"))?;
            let tbl_len = checked_tensor_len(module, operand, "stablehlo.gather", "table extent")?;
            let idx_len =
                checked_tensor_len(module, start_indices, "stablehlo.gather", "indices extent")?;
            ensure_positive_i32_extent("stablehlo.gather", "result extent", res_len)?;

            if let Some((num_rows, row_width, num_idx)) = spec.is_contiguous_axis0_row_lookup() {
                let tbl_needed =
                    checked_mul_i32("stablehlo.gather", "table extent", num_rows, row_width)?;
                if tbl_needed > tbl_len {
                    bail!(
                        "stablehlo.gather: table loop extent {tbl_needed} exceeds table length \
                         {tbl_len}"
                    );
                }
                if num_idx > idx_len {
                    bail!(
                        "stablehlo.gather: requires {num_idx} indices, start_indices has {idx_len}"
                    );
                }
                writeln!(out, "    for (int k = 0; k < {num_idx}; ++k) {{")?;
                writeln!(out, "        int row = (int)roundf({idx}[k]);")?;
                writeln!(
                    out,
                    "        if (row < 0) row = 0;\n        if (row >= {num_rows}) row = {};",
                    num_rows - 1
                )?;
                writeln!(
                    out,
                    "        for (int c = 0; c < {row_width}; ++c) \
                     {res_name}[k * {row_width} + c] = {tbl}[row * {row_width} + c];"
                )?;
                writeln!(out, "    }}")?;
            } else {
                let gather_plan = gather_index_plan(&spec, tbl_len, idx_len)?;
                writeln!(out, "    for (int i = 0; i < {res_len}; ++i) {{")?;
                for coord in &gather_plan.result_coords {
                    let expr = coord.index_expr("");
                    writeln!(out, "        int c_{} = {expr};", coord.res_dim)?;
                }
                if gather_plan.need_si {
                    let si_base = gather_plan.si_base_expr("0", "");
                    writeln!(out, "        int si_base = {si_base};")?;
                }
                writeln!(out, "        int op_idx = 0;")?;
                for dim_term in &gather_plan.operand_dims {
                    if let Some(si) = dim_term.start_index {
                        let si_expr = si.si_index_expr("");
                        let j = si.index_pos;
                        let max_start = si.max_start;
                        writeln!(out, "        int s_{j} = (int)roundf({idx}[{si_expr}]);")?;
                        writeln!(
                            out,
                            "        if (s_{j} < 0) s_{j} = 0;\n        \
                             if (s_{j} > {max_start}) s_{j} = {max_start};"
                        )?;
                    }
                    if let Some(coord) = dim_term.coord_expr() {
                        if dim_term.operand_stride == 1 {
                            writeln!(out, "        op_idx += {coord};")?;
                        } else {
                            writeln!(
                                out,
                                "        op_idx += {coord} * {};",
                                dim_term.operand_stride
                            )?;
                        }
                    }
                }
                writeln!(out, "        {res_name}[i] = {tbl}[op_idx];")?;
                writeln!(out, "    }}")?;
            }
        }
        StableHloOp::Scatter {
            operand,
            scatter_indices,
            updates,
            ..
        } => {
            let src = value_ident(module, operand, names, counter);
            let idx = value_ident(module, scatter_indices, names, counter);
            let upd = value_ident(module, updates, names, counter);
            let dst_dims = module.values[operand]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len, 1]);
            let num_rows = dst_dims
                .first()
                .copied()
                .filter(|&r| r >= 1)
                .ok_or_else(|| anyhow!("stablehlo.scatter: operand leading dim must be >= 1"))?;
            let row_width = dst_dims[1..]
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .filter(|&w| w >= 1)
                .ok_or_else(|| anyhow!("stablehlo.scatter: invalid row width"))?;
            let src_len =
                checked_tensor_len(module, operand, "stablehlo.scatter", "operand extent")?;
            let num_idx = checked_tensor_len(
                module,
                scatter_indices,
                "stablehlo.scatter",
                "indices extent",
            )?;
            let upd_len =
                checked_tensor_len(module, updates, "stablehlo.scatter", "updates extent")?;
            ensure_positive_i32_extent("stablehlo.scatter", "result extent", res_len)?;
            if res_len > src_len {
                bail!(
                    "stablehlo.scatter: result length {res_len} exceeds operand length {src_len}"
                );
            }
            let dst_needed = checked_mul_i32(
                "stablehlo.scatter",
                "destination extent",
                num_rows,
                row_width,
            )?;
            if dst_needed > res_len || dst_needed > src_len {
                bail!(
                    "stablehlo.scatter: destination extent {dst_needed} exceeds buffer lengths \
                     (operand {src_len}, result {res_len})"
                );
            }
            let upd_needed =
                checked_mul_i32("stablehlo.scatter", "updates extent", num_idx, row_width)?;
            if upd_needed > upd_len {
                bail!(
                    "stablehlo.scatter: updates extent {upd_needed} exceeds updates length \
                     {upd_len}"
                );
            }
            writeln!(
                out,
                "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {src}[i];"
            )?;
            writeln!(out, "    for (int k = 0; k < {num_idx}; ++k) {{")?;
            writeln!(out, "        int row = (int)roundf({idx}[k]);")?;
            writeln!(
                out,
                "        if (row < 0) row = 0;\n        if (row >= {num_rows}) row = {};",
                num_rows - 1
            )?;
            let kind = scatter_update_kind(module, op);
            let upd_stmt = match kind {
                "add" => {
                    format!("{res_name}[row * {row_width} + c] += {upd}[k * {row_width} + c];")
                }
                "mul" => {
                    format!("{res_name}[row * {row_width} + c] *= {upd}[k * {row_width} + c];")
                }
                "max" => format!(
                    "{res_name}[row * {row_width} + c] = \
                     fmaxf({res_name}[row * {row_width} + c], {upd}[k * {row_width} + c]);"
                ),
                "min" => format!(
                    "{res_name}[row * {row_width} + c] = \
                     fminf({res_name}[row * {row_width} + c], {upd}[k * {row_width} + c]);"
                ),
                _ => format!("{res_name}[row * {row_width} + c] = {upd}[k * {row_width} + c];"),
            };
            writeln!(
                out,
                "        for (int c = 0; c < {row_width}; ++c) {upd_stmt}"
            )?;
            writeln!(out, "    }}")?;
        }
        StableHloOp::Transpose {
            operand,
            permutation,
            result,
            ..
        } => {
            let x = value_ident(module, operand, names, counter);
            let in_len =
                checked_tensor_len(module, operand, "stablehlo.transpose", "input extent")?;
            ensure_positive_i32_extent("stablehlo.transpose", "result extent", res_len)?;
            let in_dims =
                checked_tensor_shape_dims(module, operand, "stablehlo.transpose", "input shape")?;
            let out_dims =
                checked_tensor_shape_dims(module, result, "stablehlo.transpose", "output shape")?;
            let in_prod = checked_dims_product("stablehlo.transpose", "input shape", &in_dims)?;
            let out_prod = checked_dims_product("stablehlo.transpose", "output shape", &out_dims)?;
            if in_prod > in_len || out_prod > res_len || res_len > in_len {
                bail!(
                    "stablehlo.transpose: extent mismatch (in_prod={in_prod}, in_len={in_len}, \
                     out_prod={out_prod}, res_len={res_len})"
                );
            }
            let rank = in_dims.len();
            if rank == 2 && permutation == vec![1, 0] {
                let (r, c) = (in_dims[0], in_dims[1]);
                let rc = checked_mul_i32("stablehlo.transpose", "2D transpose extent", r, c)?;
                if rc > in_len || rc > res_len {
                    bail!(
                        "stablehlo.transpose: 2D extent {rc} exceeds buffer lengths \
                         (in={in_len}, out={res_len})"
                    );
                }
                writeln!(out, "    for (int r = 0; r < {r}; ++r) {{")?;
                writeln!(
                    out,
                    "        for (int c = 0; c < {c}; ++c) \
                     {res_name}[c * {r} + r] = {x}[r * {c} + c];"
                )?;
                writeln!(out, "    }}")?;
            } else if rank >= 2 && permutation.len() == rank && out_dims.len() == rank {
                let mut seen = vec![false; rank];
                for (out_ax, &raw_in_ax) in permutation.iter().enumerate() {
                    let in_ax = usize::try_from(raw_in_ax).map_err(|_| {
                        anyhow!(
                            "stablehlo.transpose: negative permutation axis {raw_in_ax} at \
                             {out_ax}"
                        )
                    })?;
                    if in_ax >= rank || seen[in_ax] {
                        bail!("stablehlo.transpose: invalid or duplicate axis {in_ax}");
                    }
                    seen[in_ax] = true;
                    if out_dims[out_ax] != in_dims[in_ax] {
                        bail!(
                            "stablehlo.transpose: axis {out_ax} dim {} != input axis {in_ax} \
                             dim {}",
                            out_dims[out_ax],
                            in_dims[in_ax]
                        );
                    }
                }
                let idx_expr = transpose_nd_index_expr(&in_dims, &out_dims, &permutation);
                writeln!(
                    out,
                    "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {x}[{idx_expr}];"
                )?;
            } else {
                writeln!(
                    out,
                    "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {x}[i];"
                )?;
            }
        }
        StableHloOp::BroadcastInDim {
            operand,
            broadcast_dimensions,
            result,
            ..
        } => {
            let in_len = checked_tensor_len(
                module,
                operand,
                "stablehlo.broadcast_in_dim",
                "input extent",
            )?;
            ensure_positive_i32_extent("stablehlo.broadcast_in_dim", "output extent", res_len)?;
            let in_dims = checked_tensor_shape_dims(
                module,
                operand,
                "stablehlo.broadcast_in_dim",
                "input shape",
            )?;
            let out_dims = checked_tensor_shape_dims(
                module,
                result,
                "stablehlo.broadcast_in_dim",
                "output shape",
            )?;
            let in_prod =
                checked_dims_product("stablehlo.broadcast_in_dim", "input shape", &in_dims)?;
            let out_prod =
                checked_dims_product("stablehlo.broadcast_in_dim", "output shape", &out_dims)?;
            if in_prod > in_len || out_prod > res_len {
                bail!(
                    "stablehlo.broadcast_in_dim: shape extent mismatch (in_prod={in_prod}, \
                     in_len={in_len}, out_prod={out_prod}, res_len={res_len})"
                );
            }
            if !broadcast_dimensions.is_empty() {
                if broadcast_dimensions.len() != in_dims.len() || out_dims.len() < in_dims.len() {
                    bail!(
                        "stablehlo.broadcast_in_dim: broadcast_dimensions len {} incompatible \
                         with input rank {} and output rank {}",
                        broadcast_dimensions.len(),
                        in_dims.len(),
                        out_dims.len()
                    );
                }
                let in_strides = compute_strides(&in_dims);
                let mut seen = vec![false; out_dims.len()];
                let mut max_src_idx = 0usize;
                for (in_ax, &raw_out_ax) in broadcast_dimensions.iter().enumerate() {
                    let out_ax = usize::try_from(raw_out_ax).map_err(|_| {
                        anyhow!("stablehlo.broadcast_in_dim: negative broadcast dim {raw_out_ax}")
                    })?;
                    if out_ax >= out_dims.len() || seen[out_ax] {
                        bail!(
                            "stablehlo.broadcast_in_dim: invalid or duplicate broadcast dim \
                             {out_ax}"
                        );
                    }
                    seen[out_ax] = true;
                    if in_dims[in_ax] != 1 && in_dims[in_ax] != out_dims[out_ax] {
                        bail!(
                            "stablehlo.broadcast_in_dim: input dim {} at axis {in_ax} cannot \
                             broadcast to output dim {} at axis {out_ax}",
                            in_dims[in_ax],
                            out_dims[out_ax]
                        );
                    }
                    if in_dims[in_ax] > 1 {
                        let term = (out_dims[out_ax] - 1)
                            .checked_mul(in_strides[in_ax])
                            .ok_or_else(|| {
                                anyhow!("stablehlo.broadcast_in_dim: source index overflow")
                            })?;
                        max_src_idx = max_src_idx.checked_add(term).ok_or_else(|| {
                            anyhow!("stablehlo.broadcast_in_dim: source index overflow")
                        })?;
                    }
                }
                if max_src_idx >= in_len {
                    bail!(
                        "stablehlo.broadcast_in_dim: max source index {max_src_idx} >= input \
                         length {in_len}"
                    );
                }
            }
            let x = value_ident(module, operand, names, counter);
            let idx_expr = broadcast_in_dim_index_expr(
                module,
                operand,
                result,
                res_len,
                &broadcast_dimensions,
            );
            writeln!(
                out,
                "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {x}[{idx_expr}];"
            )?;
        }
        StableHloOp::Reduce {
            inputs,
            init_values,
            dimensions,
            reducer_op,
            ..
        } => {
            if inputs.is_empty() || init_values.is_empty() {
                bail!("stablehlo.reduce: requires at least 1 input and 1 init_value");
            }
            let inp = value_ident(module, inputs[0], names, counter);
            let init = value_ident(module, init_values[0], names, counter);
            let in_len = checked_tensor_len(module, inputs[0], "stablehlo.reduce", "input extent")?;
            let _ = checked_tensor_len(module, init_values[0], "stablehlo.reduce", "init extent")?;
            ensure_positive_i32_extent("stablehlo.reduce", "output extent", res_len)?;
            let in_dims =
                checked_tensor_shape_dims(module, inputs[0], "stablehlo.reduce", "input shape")?;
            let in_prod = checked_dims_product("stablehlo.reduce", "input shape", &in_dims)?;
            if in_prod > in_len {
                bail!(
                    "stablehlo.reduce: input shape product {in_prod} exceeds input length \
                     {in_len}"
                );
            }
            let inner = (in_len / res_len.max(1)).max(1);
            let red_op = reducer_op.as_deref().unwrap_or("add");
            let reduce_dim0 = in_dims.len() == 2 && dimensions.as_slice() == [0];
            let is_trailing = !dimensions.is_empty()
                && in_dims.len() >= dimensions.len()
                && dimensions
                    .iter()
                    .enumerate()
                    .all(|(i, &d)| d as usize == in_dims.len() - dimensions.len() + i);
            let (outer_k, elem) =
                if dimensions.is_empty() || in_dims.len() < 2 || reduce_dim0 || is_trailing {
                    let needed =
                        checked_mul_i32("stablehlo.reduce", "reduction extent", res_len, inner)?;
                    if needed > in_len {
                        bail!(
                            "stablehlo.reduce: loop extent {needed} ({res_len} * {inner}) \
                             exceeds input length {in_len}"
                        );
                    }
                    let e = if reduce_dim0 {
                        format!("{inp}[k * {res_len} + o]")
                    } else {
                        format!("{inp}[o * {inner} + k]")
                    };
                    (inner, e)
                } else {
                    let mut seen = vec![false; in_dims.len()];
                    for &raw_ax in &dimensions {
                        let ax = usize::try_from(raw_ax).map_err(|_| {
                            anyhow!("stablehlo.reduce: negative reduction axis {raw_ax}")
                        })?;
                        if ax >= in_dims.len() || seen[ax] {
                            bail!("stablehlo.reduce: invalid or duplicate reduction axis {ax}");
                        }
                        seen[ax] = true;
                    }
                    let (red_total, idx_expr) =
                        reduce_non_trailing_index_expr(&in_dims, &dimensions);
                    let needed = checked_mul_i32(
                        "stablehlo.reduce",
                        "non-trailing reduction extent",
                        res_len,
                        red_total,
                    )?;
                    if needed > in_len {
                        bail!(
                            "stablehlo.reduce: loop extent {needed} ({res_len} * {red_total}) \
                             exceeds input length {in_len}"
                        );
                    }
                    (red_total, format!("{inp}[{idx_expr}]"))
                };
            let step_stmt = if red_op.contains("maximum") || red_op.contains("max") {
                format!("acc = fmaxf(acc, {elem});")
            } else if red_op.contains("minimum") || red_op.contains("min") {
                format!("acc = fminf(acc, {elem});")
            } else if red_op.contains("multiply") || red_op.contains("mul") {
                format!("acc *= {elem};")
            } else {
                format!("acc += {elem};")
            };
            writeln!(out, "    for (int o = 0; o < {res_len}; ++o) {{")?;
            writeln!(out, "        float acc = {init}[0];")?;
            writeln!(
                out,
                "        for (int k = 0; k < {outer_k}; ++k) {step_stmt}"
            )?;
            writeln!(out, "        {res_name}[o] = acc;")?;
            writeln!(out, "    }}")?;
        }
        StableHloOp::ReduceWindow {
            inputs,
            init_values,
            window_dimensions,
            window_strides,
            base_dilations,
            window_dilations,
            padding,
            reducer_op,
            results,
        } => {
            if inputs.len() != 1 || init_values.len() != 1 || results.len() != 1 {
                bail!(
                    "stablehlo.reduce_window: requires exactly 1 input, 1 init_value, and 1 result"
                );
            }
            let inp = value_ident(module, inputs[0], names, counter);
            let init = value_ident(module, init_values[0], names, counter);
            let spec = ReduceWindowSpec {
                window_dimensions: &window_dimensions,
                window_strides: &window_strides,
                base_dilations: &base_dilations,
                window_dilations: &window_dilations,
                padding: &padding,
                reducer_op: reducer_op.as_deref(),
            };
            let rw_plan = reduce_window_plan(module, inputs[0], results[0], &spec)?;
            ensure_i32_extent(
                "stablehlo.reduce_window",
                "input extent",
                tensor_len(module, inputs[0]),
            )?;
            ensure_i32_extent("stablehlo.reduce_window", "output extent", res_len)?;
            let step_for = |reducer: ReduceWindowReducer, val_expr: &str| -> String {
                match reducer {
                    ReduceWindowReducer::Max => format!("acc = fmaxf(acc, {val_expr});"),
                    ReduceWindowReducer::Min => format!("acc = fminf(acc, {val_expr});"),
                    ReduceWindowReducer::Mul => format!("acc *= {val_expr};"),
                    ReduceWindowReducer::Add => format!("acc += {val_expr};"),
                }
            };
            match rw_plan {
                ReduceWindowPlan::NchwPool2d(ReduceWindowNchwPool2dPlan {
                    reducer,
                    nc,
                    ih,
                    iw,
                    oh,
                    ow,
                    kh,
                    kw,
                    sh,
                    sw,
                    dh,
                    dw,
                    ph,
                    pw,
                }) => {
                    ensure_i32_extent("stablehlo.reduce_window", "N*C extent", nc)?;
                    ensure_i32_extent("stablehlo.reduce_window", "kernel height", kh)?;
                    ensure_i32_extent("stablehlo.reduce_window", "kernel width", kw)?;
                    let step_in =
                        step_for(reducer, &format!("{inp}[(nc * {ih} + iy) * {iw} + ix]"));
                    let step_pad = step_for(reducer, &format!("{init}[0]"));
                    writeln!(out, "    for (int nc = 0; nc < {nc}; ++nc) {{")?;
                    writeln!(out, "        for (int oy = 0; oy < {oh}; ++oy) {{")?;
                    writeln!(out, "            for (int ox = 0; ox < {ow}; ++ox) {{")?;
                    writeln!(out, "                float acc = {init}[0];")?;
                    writeln!(out, "                for (int ky = 0; ky < {kh}; ++ky) {{")?;
                    writeln!(
                        out,
                        "                    int iy = oy * {sh} + ky * {dh} - ({ph});"
                    )?;
                    writeln!(
                        out,
                        "                    for (int kx = 0; kx < {kw}; ++kx) {{"
                    )?;
                    writeln!(
                        out,
                        "                        int ix = ox * {sw} + kx * {dw} - ({pw});"
                    )?;
                    writeln!(
                        out,
                        "                        if (iy >= 0 && iy < {ih} && ix >= 0 && ix < {iw}) \
                         {{ {step_in} }} else {{ {step_pad} }}"
                    )?;
                    writeln!(out, "                    }}")?;
                    writeln!(out, "                }}")?;
                    writeln!(
                        out,
                        "                {res_name}[(nc * {oh} + oy) * {ow} + ox] = acc;"
                    )?;
                    writeln!(out, "            }}")?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "    }}")?;
                }
                ReduceWindowPlan::General(ReduceWindowGeneralPlan {
                    reducer,
                    in_dims,
                    out_dims,
                    win_dims,
                    strides,
                    base_dils,
                    win_dils,
                    pad_low,
                    in_strides,
                    out_strides,
                    win_strides_flat,
                    win_total,
                }) => {
                    ensure_i32_extent("stablehlo.reduce_window", "window extent", win_total)?;
                    let step_in = step_for(reducer, &format!("{inp}[in_idx]"));
                    let step_pad = step_for(reducer, &format!("{init}[0]"));
                    writeln!(out, "    for (int o = 0; o < {res_len}; ++o) {{")?;
                    writeln!(out, "        float acc = {init}[0];")?;
                    writeln!(out, "        for (int wk = 0; wk < {win_total}; ++wk) {{")?;
                    writeln!(out, "            int in_idx = 0;")?;
                    writeln!(out, "            int in_bounds = 1;")?;
                    for d in 0..in_dims.len() {
                        let od = out_dims[d].max(1);
                        let wd = win_dims[d];
                        let os = out_strides[d];
                        let ws = win_strides_flat[d];
                        let st = strides[d];
                        let wdil = win_dils[d];
                        let pl = pad_low[d];
                        let bd = base_dils[d];
                        let id = in_dims[d];
                        let ins = in_strides[d];
                        writeln!(
                            out,
                            "            if (in_bounds) {{ int oc = (o / {os}) % {od}; \
                             int wc = (wk / {ws}) % {wd}; \
                             int pos = oc * {st} + wc * {wdil} - ({pl}); \
                             if (pos < 0 || pos % {bd} != 0) {{ in_bounds = 0; }} else {{ \
                             int ic = pos / {bd}; if (ic >= {id}) {{ in_bounds = 0; }} \
                             else {{ in_idx += ic * {ins}; }} }} }}"
                        )?;
                    }
                    writeln!(
                        out,
                        "            if (in_bounds) {{ {step_in} }} else {{ {step_pad} }}"
                    )?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "        {res_name}[o] = acc;")?;
                    writeln!(out, "    }}")?;
                }
            }
        }
        StableHloOp::DotGeneral {
            lhs,
            rhs,
            dimension_numbers: dims,
            ..
        } => {
            let a = value_ident(module, lhs, names, counter);
            let b = value_ident(module, rhs, names, counter);
            if dims.lhs_batching_dimensions.is_empty()
                && dims.rhs_batching_dimensions.is_empty()
                && ((dims.lhs_contracting_dimensions != [1]
                    && dims.lhs_contracting_dimensions != [0])
                    || (dims.rhs_contracting_dimensions != [0]
                        && dims.rhs_contracting_dimensions != [1]))
            {
                bail!(
                    "stablehlo.dot_general: C99 non-batched emitter requires contracting dims \
                     in {{[0], [1]}}, got {:?} x {:?}",
                    dims.lhs_contracting_dimensions,
                    dims.rhs_contracting_dimensions
                );
            }
            let lhs_len =
                checked_tensor_len(module, lhs, "stablehlo.dot_general", "lhs buffer length")?;
            let rhs_len =
                checked_tensor_len(module, rhs, "stablehlo.dot_general", "rhs buffer length")?;
            match dot_general_plan(module, lhs, rhs, &dims) {
                DotGeneralPlan::Batched {
                    batch_count,
                    m,
                    k,
                    n,
                    a_idx,
                    b_idx,
                    c_bs,
                } => {
                    validate_dot_general_extents(
                        Some(batch_count),
                        m,
                        k,
                        n,
                        lhs_len,
                        rhs_len,
                        res_len,
                    )?;
                    let c_span = checked_mul_i32(
                        "stablehlo.dot_general",
                        "batched output span",
                        batch_count,
                        c_bs,
                    )?;
                    if c_span > res_len {
                        bail!(
                            "stablehlo.dot_general: batched output stride extent {c_span} exceeds \
                             result buffer length {res_len}"
                        );
                    }
                    writeln!(
                        out,
                        "    for (int batch = 0; batch < {batch_count}; ++batch) {{"
                    )?;
                    writeln!(out, "        for (int m = 0; m < {m}; ++m) {{")?;
                    writeln!(out, "            for (int n = 0; n < {n}; ++n) {{")?;
                    writeln!(out, "                float acc = 0.0f;")?;
                    writeln!(
                        out,
                        "                for (int k = 0; k < {k}; ++k) \
                     acc += {a}[{a_idx}] * {b}[{b_idx}];"
                    )?;
                    writeln!(
                        out,
                        "                {res_name}[batch * {c_bs} + m * {n} + n] = acc;"
                    )?;
                    writeln!(out, "            }}")?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "    }}")?;
                }
                DotGeneralPlan::TwoD {
                    m,
                    k,
                    n,
                    lhs_transposed: true,
                    b_idx,
                    ..
                } => {
                    validate_dot_general_extents(None, m, k, n, lhs_len, rhs_len, res_len)?;
                    writeln!(out, "    for (int m = 0; m < {m}; ++m) {{")?;
                    writeln!(out, "        for (int n = 0; n < {n}; ++n) {{")?;
                    writeln!(out, "            float acc = 0.0f;")?;
                    writeln!(
                        out,
                        "            for (int k = 0; k < {k}; ++k) \
                     acc += {a}[k * {m} + m] * {b}[{b_idx}];"
                    )?;
                    writeln!(out, "            {res_name}[m * {n} + n] = acc;")?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "    }}")?;
                }
                DotGeneralPlan::TwoD {
                    m,
                    k,
                    n,
                    lhs_transposed: false,
                    packed,
                    b_idx,
                } => {
                    validate_dot_general_extents(None, m, k, n, lhs_len, rhs_len, res_len)?;
                    if config.l2_tile_size > 0 {
                        let l2 = config.l2_tile_size;
                        let l1 = config.tile_m.max(1);
                        writeln!(out, "    /* [loop:l2_tile(L2={l2}, L1={l1})] */")?;
                    }
                    if config.prefetch_distance > 0 {
                        let pd = config.prefetch_distance;
                        writeln!(
                            out,
                            "    /* [loop:software_pipeline(prefetch_dist={pd})] \
                             __builtin_prefetch */"
                        )?;
                    }
                    match config.simd_isa {
                        SimdIsa::Avx2 => {
                            writeln!(
                                out,
                                "    /* [simd:isa(avx2, intrinsic=\"_mm256_fmadd_ps\", \
                                 width=8)] */"
                            )?;
                        }
                        SimdIsa::Neon => {
                            writeln!(
                                out,
                                "    /* [simd:isa(neon, intrinsic=\"vfmaq_f32\", width=4)] */"
                            )?;
                        }
                        SimdIsa::Avx512 | SimdIsa::Sve | SimdIsa::Rvv | SimdIsa::WasmSimd128 => {
                            writeln!(
                                out,
                                "    /* [simd:isa({}, intrinsic=\"{}\", width={})] */",
                                config.simd_isa.as_str(),
                                config.simd_isa.intrinsic_name(),
                                config.simd_isa.default_lanes()
                            )?;
                        }
                        SimdIsa::Scalar => {}
                    }
                    if config.split_k > 1 {
                        let sk = config.split_k;
                        let chunk = k.div_ceil(sk).max(1);
                        writeln!(out, "    /* [loop:split_k(splits={sk}, chunk={chunk})] */")?;
                        write_omp_parallel_for(out, config, true)?;
                        writeln!(out, "    for (int m = 0; m < {m}; ++m) {{")?;
                        writeln!(out, "        for (int n = 0; n < {n}; ++n) {{")?;
                        writeln!(out, "            float acc_parts[{sk}] = {{0}};")?;
                        writeln!(out, "            for (int s = 0; s < {sk}; ++s) {{")?;
                        writeln!(
                            out,
                            "                int k_start = (s * {chunk} < {k}) ? s * {chunk} : {k};"
                        )?;
                        writeln!(
                            out,
                            "                int k_end = ((s + 1) * {chunk} < {k}) \
                     ? (s + 1) * {chunk} : {k};"
                        )?;
                        writeln!(
                            out,
                            "                for (int k = k_start; k < k_end; ++k) \
                     acc_parts[s] += {a}[m * {k} + k] * {b}[{b_idx}];"
                        )?;
                        writeln!(out, "            }}")?;
                        writeln!(out, "            float total = 0.0f;")?;
                        writeln!(
                            out,
                            "            for (int s = 0; s < {sk}; ++s) total += acc_parts[s];"
                        )?;
                        writeln!(out, "            {res_name}[m * {n} + n] = total;")?;
                        writeln!(out, "        }}")?;
                        writeln!(out, "    }}")?;
                    } else if config.loop_skew {
                        let waves = (m + n).saturating_sub(1).max(1);
                        writeln!(out, "    /* [loop:skew(wavefront=\"w = m + n\")] */")?;
                        write_omp_parallel_for(out, config, false)?;
                        writeln!(out, "    for (int w = 0; w < {waves}; ++w) {{")?;
                        writeln!(out, "        int m_min = (w >= {n}) ? (w - {n} + 1) : 0;")?;
                        writeln!(out, "        int m_max = (w + 1 < {m}) ? (w + 1) : {m};")?;
                        writeln!(out, "        for (int m = m_min; m < m_max; ++m) {{")?;
                        writeln!(out, "            int n = w - m;")?;
                        writeln!(out, "            float acc = 0.0f;")?;
                        writeln!(
                            out,
                            "            for (int k = 0; k < {k}; ++k) \
                     acc += {a}[m * {k} + k] * {b}[{b_idx}];"
                        )?;
                        writeln!(out, "            {res_name}[m * {n} + n] = acc;")?;
                        writeln!(out, "        }}")?;
                        writeln!(out, "    }}")?;
                    } else if config.is_tiled() {
                        let (tm, tn, tk) = (config.tile_m, config.tile_n, config.tile_k);
                        let uk_spec = select_c_simd_uk(config.simd_isa, packed, tn.min(n));
                        let simd_spec = select_c_simd_mkn(config.simd_isa, packed, tn.min(n));
                        if config.is_register_tiled() {
                            let (mr, nr) = (config.reg_tile_m, config.reg_tile_n);
                            writeln!(out, "    /* [loop:unroll_and_jam(mr={mr}, nr={nr})] */")?;
                        }
                        if config.double_buffer {
                            writeln!(
                                out,
                                "    /* [loop:double_buffer(stages=2, ping_pong, tile_k={tk})] */"
                            )?;
                        }
                        write_omp_parallel_for(out, config, true)?;
                        let m_tile_aligned = m.is_multiple_of(tm);
                        let n_tile_aligned = n.is_multiple_of(tn);
                        writeln!(out, "    for (int m0 = 0; m0 < {m}; m0 += {tm}) {{")?;
                        writeln!(out, "        for (int n0 = 0; n0 < {n}; n0 += {tn}) {{")?;
                        if m_tile_aligned {
                            writeln!(out, "            int m_end = m0 + {tm};")?;
                        } else {
                            writeln!(
                                out,
                                "            int m_end = (m0 + {tm} < {m}) ? (m0 + {tm}) : {m};"
                            )?;
                        }
                        if n_tile_aligned {
                            writeln!(out, "            int n_end = n0 + {tn};")?;
                        } else {
                            writeln!(
                                out,
                                "            int n_end = (n0 + {tn} < {n}) ? (n0 + {tn}) : {n};"
                            )?;
                        }
                        if let Some(uk) = uk_spec
                            && k > 0
                        {
                            if config.double_buffer {
                                writeln!(out, "            int stage = 0;")?;
                            }
                            writeln!(out, "            for (int k0 = 0; k0 < {k}; k0 += {tk}) {{")?;
                            if config.double_buffer {
                                writeln!(out, "                stage ^= 1;")?;
                            }
                            let k_end_expr = if k.is_multiple_of(tk) {
                                format!("k0 + {tk}")
                            } else {
                                writeln!(
                                    out,
                                    "                int k_end = (k0 + {tk} < {k}) \
                                     ? (k0 + {tk}) : {k};"
                                )?;
                                "k_end".to_string()
                            };
                            let k_len_expr = if k.is_multiple_of(tk) {
                                tk.to_string()
                            } else {
                                "k_end - k0".to_string()
                            };
                            let m_aligned = m_tile_aligned && tm.is_multiple_of(uk.mr);
                            let n_uk_aligned = n_tile_aligned && tn.is_multiple_of(uk.nr);
                            let n_vec_aligned = n_tile_aligned && tn.is_multiple_of(uk.lanes);
                            let can_4x = tm.min(m) >= uk.mr && tn.min(n) >= uk.nr;
                            emit_c_simd_uk_tile(
                                out,
                                uk,
                                (res_name, &a, &b),
                                (k, n),
                                ("m0", "m_end"),
                                ("n0", "n_end"),
                                ("k0", &k_end_expr, &k_len_expr),
                                "k0 == 0",
                                (m_aligned, n_uk_aligned, n_vec_aligned, can_4x),
                                None,
                                "                ",
                            )?;
                            writeln!(out, "            }}")?;
                        } else {
                            if let Some(spec) = simd_spec
                                && uk_spec.is_none()
                                && !(n_tile_aligned && tn.is_multiple_of(spec.lanes))
                            {
                                writeln!(out, "#if {}", spec.guard)?;
                                writeln!(
                                    out,
                                    "            int n_vec = n0 + ((n_end - n0) / {}) * {};",
                                    spec.lanes, spec.lanes
                                )?;
                                writeln!(out, "#endif")?;
                            }
                            writeln!(out, "            for (int m = m0; m < m_end; ++m) {{")?;
                            writeln!(
                                out,
                                "                for (int n = n0; n < n_end; ++n) \
                                 {res_name}[m * {n} + n] = 0.0f;"
                            )?;
                            writeln!(out, "            }}")?;
                            if config.double_buffer {
                                writeln!(out, "            int stage = 0;")?;
                            }
                            writeln!(out, "            for (int k0 = 0; k0 < {k}; k0 += {tk}) {{")?;
                            if config.double_buffer {
                                writeln!(out, "                stage ^= 1;")?;
                            }
                            if k.is_multiple_of(tk) {
                                writeln!(out, "                int k_end = k0 + {tk};")?;
                            } else {
                                writeln!(
                                    out,
                                    "                int k_end = (k0 + {tk} < {k}) \
                                     ? (k0 + {tk}) : {k};"
                                )?;
                            }
                            if let Some(spec) = simd_spec
                                && uk_spec.is_none()
                            {
                                writeln!(
                                    out,
                                    "                for (int m = m0; m < m_end; ++m) {{"
                                )?;
                                writeln!(
                                    out,
                                    "                    for (int k = k0; k < k_end; ++k) {{"
                                )?;
                                writeln!(
                                    out,
                                    "                        const float a_s = {a}[m * {k} + k];"
                                )?;
                                let aligned_tile_n =
                                    (n_tile_aligned && tn.is_multiple_of(spec.lanes)).then_some(tn);
                                emit_c_simd_mkn_inner(
                                    out,
                                    spec,
                                    (res_name, &b),
                                    n,
                                    "                        ",
                                    ("n0", "n_vec", "n_end"),
                                    aligned_tile_n,
                                    true,
                                )?;
                                writeln!(out, "                    }}")?;
                                writeln!(out, "                }}")?;
                            } else if config.is_register_tiled() {
                                let (mr, nr) = (config.reg_tile_m, config.reg_tile_n);
                                writeln!(
                                    out,
                                    "                int m_main = \
                                     m0 + ((m_end - m0) / {mr}) * {mr};"
                                )?;
                                writeln!(
                                    out,
                                    "                int n_main = \
                                     n0 + ((n_end - n0) / {nr}) * {nr};"
                                )?;
                                writeln!(
                                    out,
                                    "                for (int m = m0; m < m_main; m += {mr}) {{"
                                )?;
                                writeln!(
                                    out,
                                    "                    for (int n = n0; n < n_main; n += {nr}) {{"
                                )?;
                                writeln!(out, "                        float acc[{mr}][{nr}];")?;
                                for mi in 0..mr {
                                    for nj in 0..nr {
                                        writeln!(
                                            out,
                                            "                        acc[{mi}][{nj}] = \
                                             {res_name}[(m + {mi}) * {n} + n + {nj}];"
                                        )?;
                                    }
                                }
                                writeln!(
                                    out,
                                    "                        for (int k = k0; k < k_end; ++k) {{"
                                )?;
                                for mi in 0..mr {
                                    for nj in 0..nr {
                                        let b_nj_idx = if packed {
                                            format!("(n + {nj}) * {k} + k")
                                        } else {
                                            format!("k * {n} + n + {nj}")
                                        };
                                        writeln!(
                                            out,
                                            "                            acc[{mi}][{nj}] += \
                                             {a}[(m + {mi}) * {k} + k] * {b}[{b_nj_idx}];"
                                        )?;
                                    }
                                }
                                writeln!(out, "                        }}")?;
                                for mi in 0..mr {
                                    for nj in 0..nr {
                                        writeln!(
                                            out,
                                            "                        \
                                             {res_name}[(m + {mi}) * {n} + n + {nj}] = \
                                             acc[{mi}][{nj}];"
                                        )?;
                                    }
                                }
                                writeln!(out, "                    }}")?;
                                writeln!(
                                    out,
                                    "                    for (int n = n_main; n < n_end; ++n) {{"
                                )?;
                                for mi in 0..mr {
                                    writeln!(
                                        out,
                                        "                        for (int k = k0; k < k_end; ++k) \
                                         {res_name}[(m + {mi}) * {n} + n] += \
                                         {a}[(m + {mi}) * {k} + k] * {b}[{b_idx}];"
                                    )?;
                                }
                                writeln!(out, "                    }}")?;
                                writeln!(out, "                }}")?;
                                writeln!(
                                    out,
                                    "                for (int m = m_main; m < m_end; ++m) {{"
                                )?;
                                writeln!(
                                    out,
                                    "                    for (int k = k0; k < k_end; ++k) {{"
                                )?;
                                writeln!(
                                    out,
                                    "                        const float a_s = {a}[m * {k} + k];"
                                )?;
                                writeln!(
                                    out,
                                    "                        for (int n = n0; n < n_end; ++n) \
                                     {res_name}[m * {n} + n] += a_s * {b}[{b_idx}];"
                                )?;
                                writeln!(out, "                    }}")?;
                                writeln!(out, "                }}")?;
                            } else {
                                writeln!(
                                    out,
                                    "                for (int m = m0; m < m_end; ++m) {{"
                                )?;
                                writeln!(
                                    out,
                                    "                    for (int k = k0; k < k_end; ++k) {{"
                                )?;
                                writeln!(
                                    out,
                                    "                        const float a_s = {a}[m * {k} + k];"
                                )?;
                                writeln!(
                                    out,
                                    "                        for (int n = n0; n < n_end; ++n) \
                                     {res_name}[m * {n} + n] += a_s * {b}[{b_idx}];"
                                )?;
                                writeln!(out, "                    }}")?;
                                writeln!(out, "                }}")?;
                            }
                            writeln!(out, "            }}")?;
                        }
                        writeln!(out, "        }}")?;
                        writeln!(out, "    }}")?;
                    } else if config.is_register_tiled() {
                        let (mr, nr) = (config.reg_tile_m, config.reg_tile_n);
                        writeln!(out, "    /* [loop:unroll_and_jam(mr={mr}, nr={nr})] */")?;
                        if !try_emit_c_simd_uk_full_gemm(
                            out,
                            config,
                            (res_name, &a, &b),
                            (m, k, n),
                            packed,
                        )? {
                            let (m_main, n_main) = ((m / mr) * mr, (n / nr) * nr);
                            write_omp_parallel_for(out, config, n_main == n)?;
                            writeln!(out, "    for (int m0 = 0; m0 < {m_main}; m0 += {mr}) {{")?;
                            writeln!(
                                out,
                                "        for (int n0 = 0; n0 < {n_main}; n0 += {nr}) {{"
                            )?;
                            writeln!(out, "            float acc[{mr}][{nr}] = {{0}};")?;
                            writeln!(out, "            for (int k = 0; k < {k}; ++k) {{")?;
                            for mi in 0..mr {
                                for nj in 0..nr {
                                    let b_nj_idx = if packed {
                                        format!("(n0 + {nj}) * {k} + k")
                                    } else {
                                        format!("k * {n} + n0 + {nj}")
                                    };
                                    writeln!(
                                        out,
                                        "                acc[{mi}][{nj}] += \
                                         {a}[(m0 + {mi}) * {k} + k] * {b}[{b_nj_idx}];"
                                    )?;
                                }
                            }
                            writeln!(out, "            }}")?;
                            for mi in 0..mr {
                                for nj in 0..nr {
                                    writeln!(
                                        out,
                                        "            {res_name}[(m0 + {mi}) * {n} + n0 + {nj}] = \
                                         acc[{mi}][{nj}];"
                                    )?;
                                }
                            }
                            writeln!(out, "        }}")?;
                            if n_main < n {
                                writeln!(out, "        for (int n = {n_main}; n < {n}; ++n) {{")?;
                                for mi in 0..mr {
                                    writeln!(out, "            float acc = 0.0f;")?;
                                    writeln!(
                                        out,
                                        "            for (int k = 0; k < {k}; ++k) \
                                         acc += {a}[(m0 + {mi}) * {k} + k] * {b}[{b_idx}];"
                                    )?;
                                    writeln!(
                                        out,
                                        "            {res_name}[(m0 + {mi}) * {n} + n] = acc;"
                                    )?;
                                }
                                writeln!(out, "        }}")?;
                            }
                            writeln!(out, "    }}")?;
                            if m_main < m {
                                writeln!(out, "    for (int m = {m_main}; m < {m}; ++m) {{")?;
                                writeln!(out, "        for (int n = 0; n < {n}; ++n) {{")?;
                                writeln!(out, "            float acc = 0.0f;")?;
                                writeln!(
                                    out,
                                    "            for (int k = 0; k < {k}; ++k) \
                                     acc += {a}[m * {k} + k] * {b}[{b_idx}];"
                                )?;
                                writeln!(out, "            {res_name}[m * {n} + n] = acc;")?;
                                writeln!(out, "        }}")?;
                                writeln!(out, "    }}")?;
                            }
                        }
                    } else if config.loop_order == GemmLoopOrder::Mkn {
                        writeln!(
                            out,
                            "    /* [loop:interchange(MKN)] Broadcast-A row-streaming */"
                        )?;
                        write_omp_parallel_for(out, config, false)?;
                        writeln!(out, "    for (int m = 0; m < {m}; ++m) {{")?;
                        writeln!(
                            out,
                            "        for (int n = 0; n < {n}; ++n) {res_name}[m * {n} + n] = 0.0f;"
                        )?;
                        writeln!(out, "        for (int k = 0; k < {k}; ++k) {{")?;
                        writeln!(out, "            float a_val = {a}[m * {k} + k];")?;
                        if config.vectorize {
                            writeln!(out, "            #pragma omp simd")?;
                        }
                        writeln!(
                            out,
                            "            for (int n = 0; n < {n}; ++n) \
                     {res_name}[m * {n} + n] += a_val * {b}[{b_idx}];"
                        )?;
                        writeln!(out, "        }}")?;
                        writeln!(out, "    }}")?;
                    } else if config.loop_order == GemmLoopOrder::Nkm {
                        writeln!(out, "    /* [loop:interchange(NKM)] Column-stationary */")?;
                        write_omp_parallel_for(out, config, false)?;
                        writeln!(out, "    for (int n = 0; n < {n}; ++n) {{")?;
                        writeln!(
                            out,
                            "        for (int m = 0; m < {m}; ++m) {res_name}[m * {n} + n] = 0.0f;"
                        )?;
                        writeln!(out, "        for (int k = 0; k < {k}; ++k) {{")?;
                        writeln!(
                            out,
                            "            for (int m = 0; m < {m}; ++m) \
                     {res_name}[m * {n} + n] += {a}[m * {k} + k] * {b}[{b_idx}];"
                        )?;
                        writeln!(out, "        }}")?;
                        writeln!(out, "    }}")?;
                    } else if config.unroll_factor > 1 {
                        let uf = config.unroll_factor;
                        let k_main = (k / uf) * uf;
                        writeln!(out, "    /* [loop:unroll(factor={uf})] */")?;
                        write_omp_parallel_for(out, config, true)?;
                        writeln!(out, "    for (int m = 0; m < {m}; ++m) {{")?;
                        writeln!(out, "        for (int n = 0; n < {n}; ++n) {{")?;
                        writeln!(out, "            float acc = 0.0f;")?;
                        writeln!(
                            out,
                            "            for (int k_base = 0; k_base < {k_main}; k_base += {uf}) {{"
                        )?;
                        for u in 0..uf {
                            let b_u_idx = if packed {
                                format!("n * {k} + k_base + {u}")
                            } else {
                                format!("(k_base + {u}) * {n} + n")
                            };
                            writeln!(
                                out,
                                "                acc += {a}[m * {k} + k_base + {u}] \
                                 * {b}[{b_u_idx}];"
                            )?;
                        }
                        writeln!(out, "            }}")?;
                        writeln!(
                            out,
                            "            for (int k = {k_main}; k < {k}; ++k) \
                     acc += {a}[m * {k} + k] * {b}[{b_idx}];"
                        )?;
                        writeln!(out, "            {res_name}[m * {n} + n] = acc;")?;
                        writeln!(out, "        }}")?;
                        writeln!(out, "    }}")?;
                    } else if try_emit_c_simd_uk_full_gemm(
                        out,
                        config,
                        (res_name, &a, &b),
                        (m, k, n),
                        packed,
                    )? {
                    } else if let Some(spec) = select_c_simd_mkn(config.simd_isa, packed, n) {
                        let n_vec = (n / spec.lanes) * spec.lanes;
                        let n_vec_s = n_vec.to_string();
                        let n_s = n.to_string();
                        write_omp_parallel_for(out, config, false)?;
                        writeln!(out, "    for (int m = 0; m < {m}; ++m) {{")?;
                        writeln!(
                            out,
                            "        for (int n = 0; n < {n}; ++n) \
                             {res_name}[m * {n} + n] = 0.0f;"
                        )?;
                        writeln!(out, "        for (int k = 0; k < {k}; ++k) {{")?;
                        writeln!(out, "            const float a_s = {a}[m * {k} + k];")?;
                        emit_c_simd_mkn_inner(
                            out,
                            spec,
                            (res_name, &b),
                            n,
                            "            ",
                            ("0", &n_vec_s, &n_s),
                            None,
                            n_vec < n,
                        )?;
                        writeln!(out, "        }}")?;
                        writeln!(out, "    }}")?;
                    } else {
                        write_omp_parallel_for(out, config, true)?;
                        writeln!(out, "    for (int m = 0; m < {m}; ++m) {{")?;
                        writeln!(out, "        for (int n = 0; n < {n}; ++n) {{")?;
                        writeln!(out, "            float acc = 0.0f;")?;
                        if config.vectorize {
                            writeln!(out, "            #pragma omp simd reduction(+:acc)")?;
                        }
                        writeln!(
                            out,
                            "            for (int k = 0; k < {k}; ++k) \
                             acc += {a}[m * {k} + k] * {b}[{b_idx}];"
                        )?;
                        writeln!(out, "            {res_name}[m * {n} + n] = acc;")?;
                        writeln!(out, "        }}")?;
                        writeln!(out, "    }}")?;
                    }
                }
            }
        }
        StableHloOp::Composite { name, inputs, .. } => {
            if name == "castforge.fused_add_max" && inputs.len() == 3 {
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                for (idx, &inp) in inputs.iter().enumerate() {
                    let len = checked_tensor_len(module, inp, &name, "operand extent")?;
                    if len < res_len {
                        bail!("{name}: operand {idx} length {len} < result length {res_len}");
                    }
                }
                let a = value_ident(module, inputs[0], names, counter);
                let b = value_ident(module, inputs[1], names, counter);
                let c = value_ident(module, inputs[2], names, counter);
                writeln!(
                    out,
                    "    for (int i = 0; i < {res_len}; ++i) \
                     {res_name}[i] = fmaxf({a}[i] + {b}[i], {c}[i]);"
                )?;
            } else if name == "castforge.fused_matmul_epilogue" && inputs.len() >= 3 {
                let packed = op
                    .attributes
                    .get("packed_rhs")
                    .is_some_and(|a| matches!(a, Attribute::Bool(true)));
                let (m, k, n) = matmul_dims_ex(module, inputs[0], inputs[1], packed);
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                let a_ext = checked_mul_i32(&name, "lhs extent (m * k)", m, k)?;
                let b_ext = checked_mul_i32(&name, "rhs extent (k * n)", k, n)?;
                let out_ext = checked_mul_i32(&name, "output extent (m * n)", m, n)?;
                let a_len = checked_tensor_len(module, inputs[0], &name, "lhs length")?;
                let b_len = checked_tensor_len(module, inputs[1], &name, "rhs length")?;
                if a_len < a_ext {
                    bail!("{name}: lhs length {a_len} < required {a_ext} ({m}x{k})");
                }
                if b_len < b_ext {
                    bail!("{name}: rhs length {b_len} < required {b_ext} ({k}x{n})");
                }
                if out_ext > res_len {
                    bail!("{name}: loop extent {out_ext} ({m}x{n}) > result length {res_len}");
                }
                for &extra_id in &inputs[2..] {
                    let _ = checked_tensor_len(module, extra_id, &name, "epilogue operand")?;
                }
                let a = value_ident(module, inputs[0], names, counter);
                let b = value_ident(module, inputs[1], names, counter);
                let bias = value_ident(module, inputs[2], names, counter);
                let b_idx = packed_rhs_index_expr(packed, k, n);
                let MatmulEpilogue {
                    base: base_ep,
                    has_residual: has_res,
                } = parse_matmul_epilogue(op);
                writeln!(out, "    for (int m = 0; m < {m}; ++m) {{")?;
                writeln!(out, "        for (int n = 0; n < {n}; ++n) {{")?;
                writeln!(out, "            float acc = 0.0f;")?;
                writeln!(
                    out,
                    "            for (int k = 0; k < {k}; ++k) \
                     acc += {a}[m * {k} + k] * {b}[{b_idx}];"
                )?;
                writeln!(out, "            int idx = m * {n} + n;")?;
                let bias_expr = c_idx(module, inputs[2], out_ext, &bias, "idx");
                writeln!(out, "            float val = acc + {bias_expr};")?;
                match base_ep {
                    "bias_relu" | "relu" if inputs.len() >= 4 => {
                        let z = value_ident(module, inputs[3], names, counter);
                        let z_expr = c_idx(module, inputs[3], out_ext, &z, "idx");
                        writeln!(out, "            float act = fmaxf(val, {z_expr});")?;
                    }
                    "bias_tanh" | "tanh" => {
                        writeln!(out, "            float act = tanhf(val);")?;
                    }
                    "bias_silu" | "silu" => {
                        writeln!(out, "            float act = val / (1.0f + expf(-val));")?;
                    }
                    "bias_gelu" | "gelu" => {
                        writeln!(
                            out,
                            "            float act = 0.5f * val * \
                             (1.0f + tanhf(0.79788456f * (val + 0.044715f * val * val * val)));"
                        )?;
                    }
                    "bias_scale" if inputs.len() >= 4 => {
                        let s = value_ident(module, inputs[3], names, counter);
                        let s_expr = c_idx(module, inputs[3], out_ext, &s, "idx");
                        writeln!(out, "            float act = val * {s_expr};")?;
                    }
                    _ => {
                        writeln!(out, "            float act = val;")?;
                    }
                }
                if has_res && let Some(&res_id) = inputs.last() {
                    let r = value_ident(module, res_id, names, counter);
                    let r_expr = c_idx(module, res_id, out_ext, &r, "idx");
                    writeln!(out, "            {res_name}[idx] = act + {r_expr};")?;
                } else {
                    writeln!(out, "            {res_name}[idx] = act;")?;
                }
                writeln!(out, "        }}")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_softmax" && !inputs.is_empty() {
                let (rows, cols) = rowwise_shape(module, inputs[0], res_len);
                validate_rowwise_composite_extents(module, &name, inputs[0], rows, cols, res_len)?;
                let x = value_ident(module, inputs[0], names, counter);
                writeln!(out, "    for (int r = 0; r < {rows}; ++r) {{")?;
                writeln!(out, "        float max_v = {x}[r * {cols}];")?;
                writeln!(
                    out,
                    "        for (int c = 1; c < {cols}; ++c) \
                     max_v = fmaxf(max_v, {x}[r * {cols} + c]);"
                )?;
                writeln!(out, "        float sum = 0.0f;")?;
                writeln!(out, "        for (int c = 0; c < {cols}; ++c) {{")?;
                writeln!(
                    out,
                    "            float e = expf({x}[r * {cols} + c] - max_v);"
                )?;
                writeln!(out, "            {res_name}[r * {cols} + c] = e;")?;
                writeln!(out, "            sum += e;")?;
                writeln!(out, "        }}")?;
                writeln!(
                    out,
                    "        for (int c = 0; c < {cols}; ++c) \
                     {res_name}[r * {cols} + c] /= sum;"
                )?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_rmsnorm" && !inputs.is_empty() {
                let (rows, cols, eps) = norm_params(module, op, inputs[0], res_len);
                let ext = validate_rowwise_composite_extents(
                    module, &name, inputs[0], rows, cols, res_len,
                )?;
                let x = value_ident(module, inputs[0], names, counter);
                writeln!(out, "    for (int r = 0; r < {rows}; ++r) {{")?;
                writeln!(out, "        float sq = 0.0f;")?;
                writeln!(out, "        for (int c = 0; c < {cols}; ++c) {{")?;
                writeln!(out, "            float v = {x}[r * {cols} + c];")?;
                writeln!(out, "            sq += v * v;")?;
                writeln!(out, "        }}")?;
                let eps_s = format_c_f32(eps);
                writeln!(
                    out,
                    "        float inv = 1.0f / sqrtf(sq / {cols}.0f + {eps_s});"
                )?;
                if let Some(&w_id) = inputs.get(1) {
                    let w_len = checked_tensor_len(module, w_id, &name, "weight length")?;
                    let w_idx = if w_len <= cols {
                        if w_len < cols {
                            bail!("{name}: weight length {w_len} < cols {cols}");
                        }
                        "c".to_string()
                    } else {
                        if w_len < ext {
                            bail!("{name}: weight length {w_len} < required {ext}");
                        }
                        format!("r * {cols} + c")
                    };
                    let w = value_ident(module, w_id, names, counter);
                    writeln!(
                        out,
                        "        for (int c = 0; c < {cols}; ++c) \
                         {res_name}[r * {cols} + c] = \
                         {x}[r * {cols} + c] * inv * {w}[{w_idx}];"
                    )?;
                } else {
                    writeln!(
                        out,
                        "        for (int c = 0; c < {cols}; ++c) \
                         {res_name}[r * {cols} + c] = {x}[r * {cols} + c] * inv;"
                    )?;
                }
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_swiglu" && inputs.len() >= 2 {
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                let g_len = checked_tensor_len(module, inputs[0], &name, "gate length")?;
                let u_len = checked_tensor_len(module, inputs[1], &name, "up length")?;
                if g_len < res_len || u_len < res_len {
                    bail!("{name}: operand lengths ({g_len}, {u_len}) < result length {res_len}");
                }
                let g = value_ident(module, inputs[0], names, counter);
                let u = value_ident(module, inputs[1], names, counter);
                writeln!(
                    out,
                    "    for (int i = 0; i < {res_len}; ++i) \
                     {res_name}[i] = ({g}[i] / (1.0f + expf(-{g}[i]))) * {u}[i];"
                )?;
            } else if name == "castforge.fused_rope" && inputs.len() >= 3 {
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                let dims = module.values[inputs[0]]
                    .ty
                    .as_tensor()
                    .map(tensor_shape_dims)
                    .unwrap_or_else(|| vec![1, res_len]);
                let cols = *dims.last().unwrap_or(&res_len);
                if cols < 2 || !cols.is_multiple_of(2) || !res_len.is_multiple_of(cols) {
                    bail!("{name}: trailing dim {cols} must be even, >= 2, and divide {res_len}");
                }
                let rows = res_len / cols;
                let ext = checked_mul_i32(&name, "rows * cols", rows, cols)?;
                if ext != res_len {
                    bail!("{name}: loop extent {ext} != result length {res_len}");
                }
                for (idx, &inp) in inputs[..3].iter().enumerate() {
                    let len = checked_tensor_len(module, inp, &name, "operand length")?;
                    if len < ext {
                        bail!("{name}: operand {idx} length {len} < required {ext}");
                    }
                }
                let x = value_ident(module, inputs[0], names, counter);
                let c_arr = value_ident(module, inputs[1], names, counter);
                let s_arr = value_ident(module, inputs[2], names, counter);
                let half = cols / 2;
                if config.collapse_loops {
                    writeln!(out, "    /* [loop:coalesce(2D->1D, len={res_len})] */")?;
                    writeln!(out, "    for (int idx = 0; idx < {res_len}; ++idx) {{")?;
                    writeln!(out, "        int c = idx % {cols};")?;
                    writeln!(
                        out,
                        "        float rot = (c < {half}) ? -{x}[idx + {half}] : {x}[idx - {half}];"
                    )?;
                    writeln!(
                        out,
                        "        {res_name}[idx] = {x}[idx] * {c_arr}[idx] + rot * {s_arr}[idx];"
                    )?;
                    writeln!(out, "    }}")?;
                } else {
                    writeln!(out, "    for (int r = 0; r < {rows}; ++r) {{")?;
                    writeln!(out, "        for (int c = 0; c < {cols}; ++c) {{")?;
                    writeln!(out, "            int idx = r * {cols} + c;")?;
                    writeln!(
                        out,
                        "            float rot = (c < {half}) \
                         ? -{x}[idx + {half}] : {x}[idx - {half}];"
                    )?;
                    writeln!(
                        out,
                        "            {res_name}[idx] = \
                         {x}[idx] * {c_arr}[idx] + rot * {s_arr}[idx];"
                    )?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "    }}")?;
                }
            } else if name == "castforge.fused_attention" && inputs.len() >= 3 {
                emit_c_fused_attention(
                    module, op, inputs[0], inputs[1], inputs[2], res_name, res_len, names, counter,
                    heap_temps, heap_arena, config, out,
                )?;
            } else if name == "castforge.fused_loop_chain" {
                let steps_str = op
                    .attributes
                    .get("steps")
                    .and_then(|a| a.as_str())
                    .unwrap_or("");
                emit_c_fused_loop_chain(
                    module, &inputs, res_name, res_len, steps_str, names, counter, out,
                )?;
            } else if name == "castforge.fused_qmatmul" && inputs.len() >= 2 {
                emit_c_qmatmul(
                    module, op, &inputs, res_name, res_len, names, counter, config, out,
                )?;
            } else if name == "castforge.fused_residual_rmsnorm" && inputs.len() >= 2 {
                emit_c_residual_rmsnorm(
                    module, op, &inputs, res_name, res_len, names, counter, config, out,
                )?;
            } else if name == "castforge.fused_layernorm" && !inputs.is_empty() {
                emit_c_layernorm(
                    module, op, &inputs, res_name, res_len, names, counter, config, out,
                )?;
            } else if name == "castforge.fused_gelu" && !inputs.is_empty() {
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                let x_len = checked_tensor_len(module, inputs[0], &name, "input length")?;
                if x_len < res_len {
                    bail!("{name}: input length {x_len} < result length {res_len}");
                }
                let x = value_ident(module, inputs[0], names, counter);
                writeln!(out, "    for (int i = 0; i < {res_len}; ++i) {{")?;
                writeln!(out, "        float v = {x}[i];")?;
                writeln!(
                    out,
                    "        {res_name}[i] = 0.5f * v * \
                     (1.0f + tanhf(0.79788456f * (v + 0.044715f * v * v * v)));"
                )?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_geglu" && inputs.len() >= 2 {
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                let g_len = checked_tensor_len(module, inputs[0], &name, "gate length")?;
                let u_len = checked_tensor_len(module, inputs[1], &name, "up length")?;
                if g_len < res_len || u_len < res_len {
                    bail!("{name}: operand lengths ({g_len}, {u_len}) < result length {res_len}");
                }
                let g = value_ident(module, inputs[0], names, counter);
                let u = value_ident(module, inputs[1], names, counter);
                writeln!(out, "    for (int i = 0; i < {res_len}; ++i) {{")?;
                writeln!(out, "        float v = {g}[i];")?;
                writeln!(
                    out,
                    "        float gv = 0.5f * v * \
                     (1.0f + tanhf(0.79788456f * (v + 0.044715f * v * v * v)));"
                )?;
                writeln!(out, "        {res_name}[i] = gv * {u}[i];")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_gated_mlp" && inputs.len() == 2 {
                emit_c_gated_mlp(
                    module, op, inputs[0], inputs[1], res_name, res_len, names, counter, config,
                    out,
                )?;
            } else if name == "castforge.fused_map_reduce" && inputs.len() >= 2 {
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                let in_len = checked_tensor_len(module, inputs[0], &name, "input length")?;
                let _ = checked_tensor_len(module, inputs[1], &name, "init length")?;
                if in_len < res_len || !in_len.is_multiple_of(res_len) {
                    bail!("{name}: input length {in_len} must be a positive multiple of {res_len}");
                }
                let inner = in_len / res_len;
                let _ = checked_mul_i32(&name, "res_len * inner", res_len, inner)?;
                let x = value_ident(module, inputs[0], names, counter);
                let init = value_ident(module, inputs[1], names, counter);
                let map_op = op
                    .attributes
                    .get("map_op")
                    .and_then(|a| a.as_str())
                    .unwrap_or("exponential");
                let idx_s = format!("o * {inner} + k");
                let map_expr = match map_op {
                    "square" => format!("{x}[{idx_s}] * {x}[{idx_s}]"),
                    "exponential" => format!("expf({x}[{idx_s}])"),
                    "tanh" => format!("tanhf({x}[{idx_s}])"),
                    "rsqrt" => format!("1.0f / sqrtf({x}[{idx_s}])"),
                    _ => format!("{x}[{idx_s}]"),
                };
                writeln!(out, "    for (int o = 0; o < {res_len}; ++o) {{")?;
                writeln!(out, "        float acc = {init}[0];")?;
                writeln!(
                    out,
                    "        for (int k = 0; k < {inner}; ++k) acc += {map_expr};"
                )?;
                writeln!(out, "        {res_name}[o] = acc;")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_log_softmax" && !inputs.is_empty() {
                let (rows, cols) = rowwise_shape(module, inputs[0], res_len);
                validate_rowwise_composite_extents(module, &name, inputs[0], rows, cols, res_len)?;
                let x = value_ident(module, inputs[0], names, counter);
                writeln!(out, "    for (int r = 0; r < {rows}; ++r) {{")?;
                writeln!(out, "        float max_v = {x}[r * {cols}];")?;
                writeln!(
                    out,
                    "        for (int c = 1; c < {cols}; ++c) \
                     max_v = fmaxf(max_v, {x}[r * {cols} + c]);"
                )?;
                writeln!(out, "        float sum = 0.0f;")?;
                writeln!(
                    out,
                    "        for (int c = 0; c < {cols}; ++c) \
                     sum += expf({x}[r * {cols} + c] - max_v);"
                )?;
                writeln!(out, "        float lse = logf(sum);")?;
                writeln!(
                    out,
                    "        for (int c = 0; c < {cols}; ++c) \
                     {res_name}[r * {cols} + c] = ({x}[r * {cols} + c] - max_v) - lse;"
                )?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.im2col" && !inputs.is_empty() {
                let src = value_ident(module, inputs[0], names, counter);
                let Im2ColParams {
                    n,
                    h,
                    w,
                    c,
                    kh,
                    kw,
                    sh,
                    sw,
                    ph,
                    pw,
                    oh,
                    ow,
                    k_dim,
                } = im2col_params(module, op, inputs[0]);
                for (key, val, min) in [
                    ("kh", kh, 1),
                    ("kw", kw, 1),
                    ("stride_h", sh, 1),
                    ("stride_w", sw, 1),
                    ("pad_h", ph, 0),
                    ("pad_w", pw, 0),
                    ("oh", oh, 1),
                    ("ow", ow, 1),
                ] {
                    ensure_i32_attr_range("castforge.im2col", key, val as i64, min)?;
                }
                let in_len =
                    checked_tensor_len(module, inputs[0], "castforge.im2col", "input extent")?;
                ensure_positive_i32_extent("castforge.im2col", "output extent", res_len)?;
                let in_nh = checked_mul_i32("castforge.im2col", "n * h", n, h)?;
                let in_nhw = checked_mul_i32("castforge.im2col", "n * h * w", in_nh, w)?;
                let in_needed = checked_mul_i32("castforge.im2col", "n * h * w * c", in_nhw, c)?;
                if in_needed > in_len {
                    bail!(
                        "castforge.im2col: input loop extent {in_needed} ({n}x{h}x{w}x{c}) \
                         exceeds input buffer length {in_len}"
                    );
                }
                let k_hw = checked_mul_i32("castforge.im2col", "kh * kw", kh, kw)?;
                let k_needed = checked_mul_i32("castforge.im2col", "kh * kw * c", k_hw, c)?;
                if k_needed > k_dim {
                    bail!(
                        "castforge.im2col: kernel column extent {k_needed} exceeds k_dim {k_dim}"
                    );
                }
                let out_noh = checked_mul_i32("castforge.im2col", "n * oh", n, oh)?;
                let out_nohow = checked_mul_i32("castforge.im2col", "n * oh * ow", out_noh, ow)?;
                let out_needed =
                    checked_mul_i32("castforge.im2col", "n * oh * ow * k_dim", out_nohow, k_dim)?;
                if out_needed > res_len {
                    bail!(
                        "castforge.im2col: output loop extent {out_needed} \
                         ({n}x{oh}x{ow}x{k_dim}) exceeds result buffer length {res_len}"
                    );
                }
                writeln!(out, "    for (int b = 0; b < {n}; ++b) {{")?;
                writeln!(out, "        for (int y = 0; y < {oh}; ++y) {{")?;
                writeln!(out, "            for (int ox = 0; ox < {ow}; ++ox) {{")?;
                writeln!(out, "                int row = (b * {oh} + y) * {ow} + ox;")?;
                writeln!(out, "                for (int r = 0; r < {kh}; ++r) {{")?;
                writeln!(out, "                    for (int s = 0; s < {kw}; ++s) {{")?;
                writeln!(out, "                        int ih = y * {sh} + r - {ph};")?;
                writeln!(
                    out,
                    "                        int iw = ox * {sw} + s - {pw};"
                )?;
                writeln!(
                    out,
                    "                        int valid = (ih >= 0 && ih < {h} && \
                     iw >= 0 && iw < {w});"
                )?;
                writeln!(
                    out,
                    "                        for (int ci = 0; ci < {c}; ++ci) {{"
                )?;
                writeln!(
                    out,
                    "                            int col = (r * {kw} + s) * {c} + ci;"
                )?;
                writeln!(
                    out,
                    "                            {res_name}[row * {k_dim} + col] = valid ? \
                     {src}[((b * {h} + ih) * {w} + iw) * {c} + ci] : 0.0f;"
                )?;
                writeln!(out, "                        }}")?;
                writeln!(out, "                    }}")?;
                writeln!(out, "                }}")?;
                writeln!(out, "            }}")?;
                writeln!(out, "        }}")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fma" && inputs.len() >= 3 {
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                for (idx, &inp) in inputs[..3].iter().enumerate() {
                    let len = checked_tensor_len(module, inp, &name, "operand length")?;
                    if len < res_len {
                        bail!("{name}: operand {idx} length {len} < result length {res_len}");
                    }
                }
                let a = value_ident(module, inputs[0], names, counter);
                let b = value_ident(module, inputs[1], names, counter);
                let c = value_ident(module, inputs[2], names, counter);
                writeln!(
                    out,
                    "    for (int i = 0; i < {res_len}; ++i) \
                     {res_name}[i] = fmaf({a}[i], {b}[i], {c}[i]);"
                )?;
            } else if name == "castforge.fused_moe" && inputs.len() >= 5 {
                let (m, k, n) = matmul_dims_ex(module, inputs[0], inputs[1], false);
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                let x_ext = checked_mul_i32(&name, "x extent (m * k)", m, k)?;
                let w_ext = checked_mul_i32(&name, "weight extent (k * n)", k, n)?;
                let out_ext = checked_mul_i32(&name, "output extent (m * n)", m, n)?;
                if out_ext > res_len {
                    bail!("{name}: loop extent {out_ext} ({m}x{n}) > result length {res_len}");
                }
                let x_len = checked_tensor_len(module, inputs[0], &name, "x length")?;
                let w0_len = checked_tensor_len(module, inputs[1], &name, "w0 length")?;
                let w1_len = checked_tensor_len(module, inputs[2], &name, "w1 length")?;
                let g0_len = checked_tensor_len(module, inputs[3], &name, "g0 length")?;
                let g1_len = checked_tensor_len(module, inputs[4], &name, "g1 length")?;
                if x_len < x_ext {
                    bail!("{name}: x length {x_len} < required {x_ext}");
                }
                if w0_len < w_ext || w1_len < w_ext {
                    bail!("{name}: weight lengths ({w0_len}, {w1_len}) < required {w_ext}");
                }
                if g0_len < out_ext || g1_len < out_ext {
                    bail!("{name}: gate lengths ({g0_len}, {g1_len}) < required {out_ext}");
                }
                let x = value_ident(module, inputs[0], names, counter);
                let w0 = value_ident(module, inputs[1], names, counter);
                let w1 = value_ident(module, inputs[2], names, counter);
                let g0 = value_ident(module, inputs[3], names, counter);
                let g1 = value_ident(module, inputs[4], names, counter);
                writeln!(out, "    /* [moe:fused_routed_experts(num_experts=2)] */")?;
                writeln!(out, "    for (int m = 0; m < {m}; ++m) {{")?;
                writeln!(out, "        for (int n = 0; n < {n}; ++n) {{")?;
                writeln!(out, "            float acc0 = 0.0f, acc1 = 0.0f;")?;
                writeln!(out, "            for (int k = 0; k < {k}; ++k) {{")?;
                writeln!(out, "                float xv = {x}[m * {k} + k];")?;
                writeln!(out, "                acc0 += xv * {w0}[k * {n} + n];")?;
                writeln!(out, "                acc1 += xv * {w1}[k * {n} + n];")?;
                writeln!(out, "            }}")?;
                writeln!(out, "            int idx = m * {n} + n;")?;
                writeln!(
                    out,
                    "            {res_name}[idx] = acc0 * {g0}[idx] + acc1 * {g1}[idx];"
                )?;
                writeln!(out, "        }}")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.static_quantize" && !inputs.is_empty() {
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                let src_len = checked_tensor_len(module, inputs[0], &name, "input length")?;
                if src_len < res_len {
                    bail!("{name}: input length {src_len} < result length {res_len}");
                }
                let sc = match op.attributes.get("scale") {
                    Some(Attribute::Float(f)) if *f > 0.0 => *f as f32,
                    _ => 1.0 / 127.0,
                };
                let bits = match op.attributes.get("bits") {
                    Some(Attribute::Int(b)) => *b,
                    _ => 8,
                };
                let qmax = if bits == 4 { 7.0_f32 } else { 127.0_f32 };
                let src = value_ident(module, inputs[0], names, counter);
                let sc_s = format_c_f32(sc);
                let qmax_s = format_c_f32(qmax);
                writeln!(out, "    // [quant:w{bits}a{bits}_static(scale={sc_s})]")?;
                writeln!(out, "    for (int i = 0; i < {res_len}; ++i) {{")?;
                writeln!(out, "        float q = roundf({src}[i] / {sc_s});")?;
                writeln!(out, "        q = fminf(fmaxf(q, -{qmax_s}), {qmax_s});")?;
                writeln!(out, "        {res_name}[i] = q * {sc_s};")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.stream_wait" && !inputs.is_empty() {
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                let src_len = checked_tensor_len(module, inputs[0], &name, "input length")?;
                if src_len < res_len {
                    bail!("{name}: input length {src_len} < result length {res_len}");
                }
                let ws = match op.attributes.get("wait_stream") {
                    Some(Attribute::Int(s)) => *s,
                    _ => 1,
                };
                let ts = match op.attributes.get("target_stream") {
                    Some(Attribute::Int(s)) => *s,
                    _ => 0,
                };
                let src = value_ident(module, inputs[0], names, counter);
                writeln!(
                    out,
                    "    /* [stream:wait(wait_stream={ws}, target_stream={ts})] */"
                )?;
                writeln!(
                    out,
                    "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {src}[i];"
                )?;
            } else if name == "castforge.nan_guard" && !inputs.is_empty() {
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                let src_len = checked_tensor_len(module, inputs[0], &name, "input length")?;
                if src_len < res_len {
                    bail!("{name}: input length {src_len} < result length {res_len}");
                }
                let cmax = match op.attributes.get("clamp_max") {
                    Some(Attribute::Float(f)) if *f > 0.0 => *f as f32,
                    _ => 65504.0_f32,
                };
                let src = value_ident(module, inputs[0], names, counter);
                writeln!(out, "    /* [sanitize:nan_guard(clamp_max={cmax:.1})] */")?;
                writeln!(out, "    for (int i = 0; i < {res_len}; ++i) {{")?;
                writeln!(out, "        float v = {src}[i];")?;
                writeln!(
                    out,
                    "        {res_name}[i] = isnan(v) ? 0.0f : \
                     fminf(fmaxf(v, -{cmax:.1}f), {cmax:.1}f);"
                )?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.host_offload" && !inputs.is_empty() {
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                let src_len = checked_tensor_len(module, inputs[0], &name, "input length")?;
                if src_len < res_len {
                    bail!("{name}: input length {src_len} < result length {res_len}");
                }
                let bytes = match op.attributes.get("bytes") {
                    Some(Attribute::Int(b)) => *b,
                    _ => (res_len * 4) as i64,
                };
                let dist = match op.attributes.get("distance") {
                    Some(Attribute::Int(d)) => *d,
                    _ => 1,
                };
                let src = value_ident(module, inputs[0], names, counter);
                writeln!(
                    out,
                    "    /* [offload:d2h_h2d_pinned(bytes={bytes}, distance={dist})] */"
                )?;
                writeln!(
                    out,
                    "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {src}[i];"
                )?;
            } else if name == "castforge.profile_region" && !inputs.is_empty() {
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                let src_len = checked_tensor_len(module, inputs[0], &name, "input length")?;
                if src_len < res_len {
                    bail!("{name}: input length {src_len} < result length {res_len}");
                }
                let pid = match op.attributes.get("profile_id") {
                    Some(Attribute::Int(v)) => *v,
                    _ => 0,
                };
                let label = crate::codegen::sanitize_label(
                    op.attributes
                        .get("profile_label")
                        .and_then(|a| a.as_str())
                        .unwrap_or("op"),
                );
                let src = value_ident(module, inputs[0], names, counter);
                writeln!(
                    out,
                    "    /* [profile:region(id={pid}, label=\"{label}\")] */"
                )?;
                writeln!(out, "#ifdef CASTFORGE_ENABLE_NVTX")?;
                writeln!(out, "    nvtxRangePushA(\"{label}\");")?;
                writeln!(out, "#endif")?;
                writeln!(
                    out,
                    "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {src}[i];"
                )?;
                writeln!(out, "#ifdef CASTFORGE_ENABLE_NVTX")?;
                writeln!(out, "    nvtxRangePop();")?;
                writeln!(out, "#endif")?;
            } else if matches!(
                name.as_str(),
                "castforge.kv_cache_update" | "castforge.stream_wait" | "castforge.all_reduce"
            ) && !inputs.is_empty()
            {
                ensure_positive_i32_extent(&name, "result extent", res_len)?;
                let src_len = checked_tensor_len(module, inputs[0], &name, "input length")?;
                if src_len < res_len {
                    bail!("{name}: input length {src_len} < result length {res_len}");
                }
                let src = value_ident(module, inputs[0], names, counter);
                writeln!(
                    out,
                    "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {src}[i];"
                )?;
            } else {
                bail!("Unsupported composite `{name}` in C99 codegen");
            }
        }
        StableHloOp::Compare {
            lhs,
            rhs,
            direction,
            ..
        } => {
            ensure_i32_extent("stablehlo.compare", "output extent", res_len)?;
            let a_n = value_ident(module, lhs, names, counter);
            let b_n = value_ident(module, rhs, names, counter);
            let a = c_idx(module, lhs, res_len, &a_n, "i");
            let b = c_idx(module, rhs, res_len, &b_n, "i");
            let cmp = match direction.as_str() {
                "EQ" => format!("{a} == {b}"),
                "NE" => format!("{a} != {b}"),
                "LT" => format!("{a} < {b}"),
                "LE" => format!("{a} <= {b}"),
                "GT" => format!("{a} > {b}"),
                "GE" => format!("{a} >= {b}"),
                _ => "0".to_string(),
            };
            writeln!(
                out,
                "    for (int i = 0; i < {res_len}; ++i) \
                 {res_name}[i] = ({cmp}) ? 1.0f : 0.0f;"
            )?;
        }
        StableHloOp::Select {
            pred,
            on_true,
            on_false,
            ..
        } => {
            ensure_i32_extent("stablehlo.select", "output extent", res_len)?;
            let p_n = value_ident(module, pred, names, counter);
            let t_n = value_ident(module, on_true, names, counter);
            let f_n = value_ident(module, on_false, names, counter);
            let p = c_idx(module, pred, res_len, &p_n, "i");
            let t = c_idx(module, on_true, res_len, &t_n, "i");
            let f = c_idx(module, on_false, res_len, &f_n, "i");
            writeln!(
                out,
                "    for (int i = 0; i < {res_len}; ++i) \
                 {res_name}[i] = ({p} != 0.0f) ? {t} : {f};"
            )?;
        }
        StableHloOp::Iota { iota_dimension, .. } => {
            ensure_i32_extent("stablehlo.iota", "output extent", res_len)?;
            let dims = module.values[op.results[0]]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            let d = (iota_dimension.max(0) as usize).min(dims.len().saturating_sub(1));
            let dim_size = (*dims.get(d).unwrap_or(&res_len)).max(1);
            let inner: usize = dims.iter().skip(d + 1).product::<usize>().max(1);
            writeln!(
                out,
                "    for (int i = 0; i < {res_len}; ++i) \
                 {res_name}[i] = (float)((i / {inner}) % {dim_size});"
            )?;
        }
        StableHloOp::Slice {
            operand,
            start_indices,
            strides,
            ..
        } => {
            let x = value_ident(module, operand, names, counter);
            for &st in &strides {
                ensure_i32_attr_range("stablehlo.slice", "strides", st, 1)?;
            }
            let in_len = checked_tensor_len(module, operand, "stablehlo.slice", "input extent")?;
            ensure_positive_i32_extent("stablehlo.slice", "output extent", res_len)?;
            match slice_plan(
                module,
                operand,
                op.results[0],
                res_len,
                &start_indices,
                &strides,
            ) {
                SlicePlan::TwoD {
                    s0,
                    s1,
                    st0,
                    st1,
                    in_c,
                    out_r,
                    out_c,
                } => {
                    let out_needed =
                        checked_mul_i32("stablehlo.slice", "2D output extent", out_r, out_c)?;
                    if out_needed > res_len {
                        bail!(
                            "stablehlo.slice: 2D output extent {out_needed} exceeds result \
                             length {res_len}"
                        );
                    }
                    if out_r > 0 && out_c > 0 {
                        let max_r = (out_r - 1)
                            .checked_mul(st0)
                            .and_then(|v| v.checked_add(s0))
                            .ok_or_else(|| anyhow!("stablehlo.slice: row index overflow"))?;
                        let max_c = (out_c - 1)
                            .checked_mul(st1)
                            .and_then(|v| v.checked_add(s1))
                            .ok_or_else(|| anyhow!("stablehlo.slice: col index overflow"))?;
                        let max_in_idx = max_r
                            .checked_mul(in_c)
                            .and_then(|v| v.checked_add(max_c))
                            .ok_or_else(|| anyhow!("stablehlo.slice: input index overflow"))?;
                        ensure_i32_extent("stablehlo.slice", "max input index", max_in_idx)?;
                        if max_in_idx >= in_len {
                            bail!(
                                "stablehlo.slice: max input index {max_in_idx} >= input length \
                                 {in_len}"
                            );
                        }
                    }
                    writeln!(out, "    for (int r = 0; r < {out_r}; ++r) {{")?;
                    writeln!(
                        out,
                        "        for (int c = 0; c < {out_c}; ++c) \
                         {res_name}[r * {out_c} + c] = \
                         {x}[({s0} + r * {st0}) * {in_c} + ({s1} + c * {st1})];"
                    )?;
                    writeln!(out, "    }}")?;
                }
                SlicePlan::OneD { x_len, s0, st0 } => {
                    if x_len > in_len {
                        bail!("stablehlo.slice: x_len {x_len} exceeds input length {in_len}");
                    }
                    if res_len > 0 {
                        let max_raw = (res_len - 1)
                            .checked_mul(st0)
                            .and_then(|v| v.checked_add(s0))
                            .ok_or_else(|| anyhow!("stablehlo.slice: 1D index overflow"))?;
                        ensure_i32_extent("stablehlo.slice", "max 1D slice index", max_raw)?;
                    }
                    writeln!(
                        out,
                        "    for (int i = 0; i < {res_len}; ++i) \
                         {res_name}[i] = {x}[({s0} + i * {st0}) % {x_len}];"
                    )?;
                }
            }
        }
        StableHloOp::DynamicSlice {
            operand,
            start_indices,
            ..
        } => {
            let raw_x_len = tensor_len(module, operand);
            ensure_i32_extent("stablehlo.dynamic_slice", "input extent", raw_x_len)?;
            ensure_i32_extent("stablehlo.dynamic_slice", "output extent", res_len)?;
            if res_len > raw_x_len {
                bail!(
                    "stablehlo.dynamic_slice: output extent ({res_len}) exceeds \
                     input extent ({raw_x_len})"
                );
            }
            let x = value_ident(module, operand, names, counter);
            let x_len = raw_x_len.max(1);
            let max_start = x_len.saturating_sub(res_len);
            if let Some(&s_id) = start_indices.first() {
                let s0 = value_ident(module, s_id, names, counter);
                writeln!(out, "    int start_off_{res_name} = (int)roundf({s0}[0]);")?;
                writeln!(
                    out,
                    "    if (start_off_{res_name} < 0) start_off_{res_name} = 0;"
                )?;
                writeln!(
                    out,
                    "    if (start_off_{res_name} > {max_start}) \
                     start_off_{res_name} = {max_start};"
                )?;
                writeln!(
                    out,
                    "    for (int i = 0; i < {res_len}; ++i) \
                     {res_name}[i] = {x}[start_off_{res_name} + i];"
                )?;
            } else {
                writeln!(
                    out,
                    "    for (int i = 0; i < {res_len}; ++i) \
                     {res_name}[i] = {x}[i % {x_len}];"
                )?;
            }
        }
        StableHloOp::Pad {
            operand,
            padding_value,
            edge_padding_low,
            interior_padding,
            result,
            ..
        } => {
            let x = value_ident(module, operand, names, counter);
            let pv = value_ident(module, padding_value, names, counter);
            let x_len = tensor_len(module, operand);
            ensure_i32_extent("stablehlo.pad", "input extent", x_len)?;
            ensure_i32_extent("stablehlo.pad", "output extent", res_len)?;
            let raw_in = module.values[operand]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![x_len]);
            let raw_out = module.values[result]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            let (in_dims, out_dims) = if !raw_in.is_empty() && raw_in.len() == raw_out.len() {
                (raw_in, raw_out)
            } else {
                (vec![x_len.max(1)], vec![res_len.max(1)])
            };
            let in_strides = compute_strides(&in_dims);
            let out_strides = compute_strides(&out_dims);
            writeln!(
                out,
                "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {pv}[0];"
            )?;
            writeln!(out, "    for (int k = 0; k < {x_len}; ++k) {{")?;
            let mut conds = Vec::with_capacity(in_dims.len());
            let mut offs = Vec::with_capacity(in_dims.len());
            for (d, &in_d) in in_dims.iter().enumerate() {
                let in_s = in_strides[d].max(1);
                let out_s = out_strides[d].max(1);
                let out_d = out_dims[d];
                let lo = edge_padding_low.get(d).copied().unwrap_or(0);
                let step = interior_padding.get(d).copied().unwrap_or(0).max(0) + 1;
                writeln!(
                    out,
                    "        int pad_c{d} = {lo} + ((k / {in_s}) % {}) * {step};",
                    in_d.max(1)
                )?;
                conds.push(format!("pad_c{d} >= 0 && pad_c{d} < {out_d}"));
                offs.push(format!("pad_c{d} * {out_s}"));
            }
            let cond_s = conds.join(" && ");
            let off_s = offs.join(" + ");
            writeln!(out, "        if ({cond_s}) {res_name}[{off_s}] = {x}[k];")?;
            writeln!(out, "    }}")?;
        }
        StableHloOp::DynamicUpdateSlice {
            operand,
            update,
            start_indices,
            ..
        } => {
            let src_len = tensor_len(module, operand);
            if res_len > src_len {
                bail!(
                    "stablehlo.dynamic_update_slice: result length {res_len} \
                     exceeds operand length {src_len}"
                );
            }
            ensure_i32_extent("stablehlo.dynamic_update_slice", "result extent", res_len)?;
            let x = value_ident(module, operand, names, counter);
            let u = value_ident(module, update, names, counter);
            let u_len = tensor_len(module, update).min(res_len);
            let max_start = res_len.saturating_sub(u_len);
            writeln!(
                out,
                "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {x}[i];"
            )?;
            if let Some(&s_id) = start_indices.first() {
                let s0 = value_ident(module, s_id, names, counter);
                writeln!(out, "    int upd_off_{res_name} = (int)roundf({s0}[0]);")?;
                writeln!(
                    out,
                    "    if (upd_off_{res_name} < 0) upd_off_{res_name} = 0;"
                )?;
                writeln!(
                    out,
                    "    if (upd_off_{res_name} > {max_start}) upd_off_{res_name} = {max_start};"
                )?;
                writeln!(
                    out,
                    "    for (int i = 0; i < {u_len}; ++i) \
                     {res_name}[upd_off_{res_name} + i] = {u}[i];"
                )?;
            } else {
                writeln!(
                    out,
                    "    for (int i = 0; i < {u_len}; ++i) {res_name}[i] = {u}[i];"
                )?;
            }
        }
        StableHloOp::Concatenate {
            inputs, dimension, ..
        } => {
            ensure_positive_i32_extent("stablehlo.concatenate", "result extent", res_len)?;
            let cat_plan = concatenate_plan(module, &inputs, op.results[0], res_len, dimension);
            let outer = cat_plan.outer;
            let out_cat_stride = cat_plan.out_cat_stride;
            ensure_i32_extent("stablehlo.concatenate", "outer extent", outer)?;
            ensure_i32_extent("stablehlo.concatenate", "out_cat_stride", out_cat_stride)?;
            for ConcatenateInput {
                value: inp,
                chunk,
                cat_offset,
            } in cat_plan.inputs
            {
                let in_len =
                    checked_tensor_len(module, inp, "stablehlo.concatenate", "input extent")?;
                let in_needed =
                    checked_mul_i32("stablehlo.concatenate", "input read extent", outer, chunk)?;
                if in_needed > in_len {
                    bail!(
                        "stablehlo.concatenate: input read extent {in_needed} exceeds input \
                         length {in_len}"
                    );
                }
                if outer > 0 && chunk > 0 {
                    let max_out_idx = (outer - 1)
                        .checked_mul(out_cat_stride)
                        .and_then(|v| v.checked_add(cat_offset))
                        .and_then(|v| v.checked_add(chunk - 1))
                        .ok_or_else(|| anyhow!("stablehlo.concatenate: output index overflow"))?;
                    ensure_i32_extent("stablehlo.concatenate", "max output index", max_out_idx)?;
                    if max_out_idx >= res_len {
                        bail!(
                            "stablehlo.concatenate: max output index {max_out_idx} >= result \
                             length {res_len}"
                        );
                    }
                }
                let a = value_ident(module, inp, names, counter);
                writeln!(out, "    for (int o = 0; o < {outer}; ++o) {{")?;
                writeln!(
                    out,
                    "        for (int c = 0; c < {chunk}; ++c) \
                     {res_name}[o * {out_cat_stride} + {cat_offset} + c] = {a}[o * {chunk} + c];"
                )?;
                writeln!(out, "    }}")?;
            }
        }
        StableHloOp::Convolution {
            lhs, rhs, result, ..
        } => {
            let a = value_ident(module, lhs, names, counter);
            let b = value_ident(module, rhs, names, counter);
            let in_dims = module.values[lhs]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![1]);
            let w_dims = module.values[rhs]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![1]);
            let out_dims = module.values[result]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            if in_dims.len() == 4 && w_dims.len() == 4 && out_dims.len() == 4 {
                let (b_sz, ih, iw, ic) = (in_dims[0], in_dims[1], in_dims[2], in_dims[3]);
                let (kh, kw, w_ic, oc) = (w_dims[0], w_dims[1], w_dims[2], w_dims[3]);
                let (out_b, oh, ow, out_c) = (out_dims[0], out_dims[1], out_dims[2], out_dims[3]);
                let (sh, sw, ph, pw, dh, dw, groups) = conv2d_params(op);
                if out_b != b_sz {
                    bail!(
                        "stablehlo.convolution: C99 NHWC emitter batch mismatch {out_b} != {b_sz}"
                    );
                }
                if out_c != oc {
                    bail!(
                        "stablehlo.convolution: C99 NHWC emitter channel mismatch {out_c} != {oc}"
                    );
                }
                if groups == 0 || !ic.is_multiple_of(groups) || !oc.is_multiple_of(groups) {
                    bail!(
                        "stablehlo.convolution: feature_group_count={groups} incompatible with \
                         ic={ic}, oc={oc}"
                    );
                }
                if w_ic != ic / groups {
                    bail!(
                        "stablehlo.convolution: C99 NHWC filter ic {w_ic} != ic/groups ({})",
                        ic / groups
                    );
                }
                for (key, val, min) in [
                    ("stride_h", sh as i64, 1),
                    ("stride_w", sw as i64, 1),
                    ("pad_h", ph as i64, 0),
                    ("pad_w", pw as i64, 0),
                    ("dilation_h", dh as i64, 1),
                    ("dilation_w", dw as i64, 1),
                ] {
                    ensure_i32_attr_range("stablehlo.convolution", key, val, min)?;
                }
                let in_len =
                    checked_tensor_len(module, lhs, "stablehlo.convolution", "input extent")?;
                let w_len =
                    checked_tensor_len(module, rhs, "stablehlo.convolution", "filter extent")?;
                ensure_positive_i32_extent("stablehlo.convolution", "output extent", res_len)?;
                let in_needed = checked_dims_product(
                    "stablehlo.convolution",
                    "input extent",
                    &[b_sz, ih, iw, ic],
                )?;
                if in_needed > in_len {
                    bail!(
                        "stablehlo.convolution: input extent {in_needed} exceeds input length \
                         {in_len}"
                    );
                }
                let w_needed = checked_dims_product(
                    "stablehlo.convolution",
                    "filter extent",
                    &[kh, kw, w_ic, oc],
                )?;
                if w_needed > w_len {
                    bail!(
                        "stablehlo.convolution: filter extent {w_needed} exceeds filter length \
                         {w_len}"
                    );
                }
                let out_needed = checked_dims_product(
                    "stablehlo.convolution",
                    "output extent",
                    &[b_sz, oh, ow, oc],
                )?;
                if out_needed > res_len {
                    bail!(
                        "stablehlo.convolution: output extent {out_needed} exceeds result length \
                         {res_len}"
                    );
                }
                let g = groups.min(ic.max(1)).min(oc.max(1)).max(1);
                let ic_g = w_ic.max(1).min((ic / g).max(1));
                let oc_g = (oc / g).max(1);
                let raw_co_tile = if config.tile_n > 0 { config.tile_n } else { 64 };
                let co_tile = if g > 1 {
                    raw_co_tile.min(oc_g).clamp(1, 256)
                } else {
                    raw_co_tile.min(oc).clamp(1, 256)
                };
                ensure_positive_i32_extent("stablehlo.convolution", "co tile", co_tile)?;
                write_omp_parallel_for(out, config, true)?;
                writeln!(out, "    for (int b = 0; b < {b_sz}; ++b) {{")?;
                writeln!(out, "        for (int oy = 0; oy < {oh}; ++oy) {{")?;
                writeln!(out, "            for (int ox = 0; ox < {ow}; ++ox) {{")?;
                let ci_bound = if g > 1 { ic_g } else { ic };
                let in_grp_off = if g > 1 {
                    format!(" + grp * {ic_g}")
                } else {
                    String::new()
                };
                let even_groups = g > 1 && g.checked_mul(oc_g) == Some(oc);
                let tile_ind = if even_groups {
                    "                    "
                } else {
                    "                "
                };
                if even_groups {
                    writeln!(
                        out,
                        "                for (int grp = 0; grp < {g}; ++grp) {{"
                    )?;
                    writeln!(out, "{tile_ind}int g_co_base = grp * {oc_g};")?;
                    writeln!(
                        out,
                        "{tile_ind}for (int co0 = 0; co0 < {oc_g}; co0 += {co_tile}) {{"
                    )?;
                    writeln!(
                        out,
                        "{tile_ind}    int co_end = ({oc_g} - co0 < {co_tile}) \
                         ? {oc_g} : (co0 + {co_tile});"
                    )?;
                    writeln!(out, "{tile_ind}    int co_base = g_co_base + co0;")?;
                    writeln!(out, "{tile_ind}    int co_len = co_end - co0;")?;
                } else if g > 1 {
                    writeln!(out, "{tile_ind}for (int co0 = 0; co0 < {oc}; ) {{")?;
                    writeln!(out, "{tile_ind}    int grp = co0 / {oc_g};")?;
                    writeln!(out, "{tile_ind}    int grp_end = (grp + 1) * {oc_g};")?;
                    writeln!(out, "{tile_ind}    if (grp_end > {oc}) grp_end = {oc};")?;
                    writeln!(
                        out,
                        "{tile_ind}    int co_end = (grp_end - co0 < {co_tile}) \
                         ? grp_end : (co0 + {co_tile});"
                    )?;
                    writeln!(out, "{tile_ind}    int co_base = co0;")?;
                    writeln!(out, "{tile_ind}    int co_len = co_end - co0;")?;
                } else {
                    writeln!(
                        out,
                        "{tile_ind}for (int co0 = 0; co0 < {oc}; co0 += {co_tile}) {{"
                    )?;
                    writeln!(
                        out,
                        "{tile_ind}    int co_end = ({oc} - co0 < {co_tile}) \
                         ? {oc} : (co0 + {co_tile});"
                    )?;
                    writeln!(out, "{tile_ind}    int co_base = co0;")?;
                    writeln!(out, "{tile_ind}    int co_len = co_end - co0;")?;
                }
                writeln!(out, "{tile_ind}    float acc_tile[{co_tile}];")?;
                writeln!(
                    out,
                    "{tile_ind}    for (int ct = 0; ct < co_len; ++ct) acc_tile[ct] = 0.0f;"
                )?;
                writeln!(out, "{tile_ind}    for (int ky = 0; ky < {kh}; ++ky) {{")?;
                writeln!(
                    out,
                    "{tile_ind}        int iy = oy * {sh} + ky * {dh} - ({ph});"
                )?;
                writeln!(out, "{tile_ind}        if (iy >= 0 && iy < {ih}) {{")?;
                writeln!(
                    out,
                    "{tile_ind}            for (int kx = 0; kx < {kw}; ++kx) {{"
                )?;
                writeln!(
                    out,
                    "{tile_ind}                int ix = ox * {sw} + kx * {dw} - ({pw});"
                )?;
                writeln!(
                    out,
                    "{tile_ind}                if (ix >= 0 && ix < {iw}) {{"
                )?;
                writeln!(
                    out,
                    "{tile_ind}                    int in_base = \
                     ((b * {ih} + iy) * {iw} + ix) * {ic}{in_grp_off};"
                )?;
                writeln!(
                    out,
                    "{tile_ind}                    for (int ci = 0; ci < {ci_bound}; ++ci) {{"
                )?;
                writeln!(
                    out,
                    "{tile_ind}                        float in_val = {a}[in_base + ci];"
                )?;
                writeln!(
                    out,
                    "{tile_ind}                        int w_base = \
                     ((ky * {kw} + kx) * {w_ic} + ci) * {oc} + co_base;"
                )?;
                writeln!(
                    out,
                    "{tile_ind}                        for (int ct = 0; ct < co_len; ++ct) \
                     acc_tile[ct] += in_val * {b}[w_base + ct];"
                )?;
                writeln!(out, "{tile_ind}                    }}")?;
                writeln!(out, "{tile_ind}                }}")?;
                writeln!(out, "{tile_ind}            }}")?;
                writeln!(out, "{tile_ind}        }}")?;
                writeln!(out, "{tile_ind}    }}")?;
                writeln!(
                    out,
                    "{tile_ind}    int out_base = \
                     ((b * {oh} + oy) * {ow} + ox) * {oc} + co_base;"
                )?;
                writeln!(
                    out,
                    "{tile_ind}    for (int ct = 0; ct < co_len; ++ct) \
                     {res_name}[out_base + ct] = acc_tile[ct];"
                )?;
                if g > 1 && !even_groups {
                    writeln!(out, "{tile_ind}    co0 = co_end;")?;
                }
                writeln!(out, "{tile_ind}}}")?;
                if even_groups {
                    writeln!(out, "                }}")?;
                }
                writeln!(out, "            }}")?;
                writeln!(out, "        }}")?;
                writeln!(out, "    }}")?;
            } else {
                let a_len =
                    checked_tensor_len(module, lhs, "stablehlo.convolution", "input extent")?;
                let b_len =
                    checked_tensor_len(module, rhs, "stablehlo.convolution", "filter extent")?;
                ensure_positive_i32_extent("stablehlo.convolution", "output extent", res_len)?;
                let sum_idx = res_len
                    .checked_add(b_len)
                    .ok_or_else(|| anyhow!("stablehlo.convolution: 1D index sum overflow"))?;
                ensure_i32_extent("stablehlo.convolution", "1D index sum", sum_idx)?;
                writeln!(out, "    for (int i = 0; i < {res_len}; ++i) {{")?;
                writeln!(out, "        float acc = 0.0f;")?;
                writeln!(
                    out,
                    "        for (int k = 0; k < {b_len}; ++k) \
                     if (i + k < {a_len}) acc += {a}[i + k] * {b}[k];"
                )?;
                writeln!(out, "        {res_name}[i] = acc;")?;
                writeln!(out, "    }}")?;
            }
        }
        StableHloOp::CustomCall {
            call_target_name, ..
        } => {
            bail!("Unsupported custom_call `{call_target_name}` in C99 codegen");
        }
        StableHloOp::Other { op_name } => match op_name.as_str() {
            "reverse" if !op.operands.is_empty() => {
                let src_len = checked_tensor_len(
                    module,
                    op.operands[0],
                    "stablehlo.reverse",
                    "input extent",
                )?;
                ensure_positive_i32_extent("stablehlo.reverse", "output extent", res_len)?;
                let in_dims = checked_tensor_shape_dims(
                    module,
                    op.operands[0],
                    "stablehlo.reverse",
                    "input shape",
                )?;
                let in_prod = checked_dims_product("stablehlo.reverse", "input shape", &in_dims)?;
                if in_prod > src_len || res_len > src_len {
                    bail!(
                        "stablehlo.reverse: extent mismatch (in_prod={in_prod}, \
                         src_len={src_len}, res_len={res_len})"
                    );
                }
                let src = value_ident(module, op.operands[0], names, counter);
                let idx_expr = reverse_index_expr(module, op, op.operands[0], true);
                writeln!(
                    out,
                    "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {src}[{idx_expr}];"
                )?;
            }
            "all_reduce" | "all_gather" | "reduce_scatter" | "collective_permute"
                if !op.operands.is_empty() =>
            {
                let src = value_ident(module, op.operands[0], names, counter);
                let src_len = tensor_len(module, op.operands[0]).max(1);
                writeln!(
                    out,
                    "    for (int i = 0; i < {res_len}; ++i) {res_name}[i] = {src}[i % {src_len}];"
                )?;
            }
            other => bail!("Unsupported operation `stablehlo.{other}` in C99 codegen"),
        },
        _ => bail!("Unsupported operation `{}` in C99 codegen", op.name),
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::validate_thread_count;
    use crate::ir::parse_mlir;

    const GEMM_MLIR: &str = r#"
module @omp_threads_test {
  func.func @gemm(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
    func.return %c : tensor<16x16xf32>
  }
}
"#;

    #[test]
    fn test_c_openmp_num_threads_emission_across_schedules() {
        let module = parse_mlir(GEMM_MLIR).expect("parse gemm mlir");

        let schedules = [
            TargetConfig::default().with_intra_op_num_threads(4),
            TargetConfig::cpu_tiled(8).with_intra_op_num_threads(4),
            TargetConfig::default()
                .with_loop_order(GemmLoopOrder::Mkn)
                .with_intra_op_num_threads(4),
            TargetConfig::default()
                .with_loop_order(GemmLoopOrder::Nkm)
                .with_intra_op_num_threads(4),
            TargetConfig::default()
                .with_unroll(2)
                .with_intra_op_num_threads(4),
            TargetConfig::default()
                .with_register_tile(2, 2)
                .with_intra_op_num_threads(4),
            TargetConfig::default()
                .with_split_k(2)
                .with_intra_op_num_threads(4),
            TargetConfig::default()
                .with_loop_skew(true)
                .with_intra_op_num_threads(4),
            TargetConfig::default()
                .with_simd_isa(SimdIsa::Avx2)
                .with_intra_op_num_threads(4),
        ];

        for cfg in schedules {
            assert!(cfg.uses_openmp_parallel());
            let code = emit_c_module_with_config(&module, &cfg).expect("emit c");
            assert!(
                code.contains("if(cf_num_threads != 1) num_threads(cf_num_threads)"),
                "expected runtime OpenMP thread clause for {cfg:?}, got:\n{code}"
            );
            assert!(
                !code.contains("num_threads(4)"),
                "compile-time num_threads(4) literal must not be emitted for {cfg:?}, got:\n{code}"
            );
        }
    }

    #[test]
    fn test_c_openmp_single_thread_omits_parallel_pragma_and_none_uses_runtime_threads() {
        let module = parse_mlir(GEMM_MLIR).expect("parse gemm mlir");

        // N = 1 must omit `#pragma omp parallel for` even if `parallel` was set manually.
        let single_cfg = TargetConfig {
            parallel: true,
            intra_op_num_threads: Some(1),
            ..TargetConfig::default()
        };
        assert!(!single_cfg.uses_openmp_parallel());
        let single_code = emit_c_module_with_config(&module, &single_cfg).expect("emit single");
        assert!(
            !single_code.contains("#pragma omp parallel for"),
            "single-threaded config must omit OpenMP parallel pragma:\n{single_code}"
        );

        // None + parallel=true uses runtime `cf_num_threads` without compile-time literals.
        let legacy_cfg = TargetConfig::default().with_parallel(true);
        assert!(legacy_cfg.uses_openmp_parallel());
        let legacy_code = emit_c_module_with_config(&module, &legacy_cfg).expect("emit legacy");
        assert!(
            legacy_code.contains(
                "#pragma omp parallel for collapse(2) schedule(static) \
                 if(cf_num_threads != 1) num_threads(cf_num_threads)\n"
            ),
            "runtime parallel pragma mismatch:\n{legacy_code}"
        );
        assert!(legacy_code.contains("#ifdef _OPENMP\n#include <omp.h>"));
        assert!(
            legacy_code.contains("int32_t intra_op_num_threads, float* arena, size_t arena_elems)")
        );
        assert!(!legacy_code.contains("num_threads(4)"));

        assert!(validate_thread_count(0).is_err());
        assert_eq!(validate_thread_count(1).expect("1 valid"), 1);
    }

    #[test]
    fn test_validate_dot_general_extents_bounds_and_overflow() {
        // Exact match passes for both 2D and batched.
        assert!(validate_dot_general_extents(None, 4, 8, 16, 32, 128, 64).is_ok());
        assert!(validate_dot_general_extents(Some(2), 4, 8, 16, 64, 256, 128).is_ok());

        // Under-allocated output buffer (mirrors dynamic tensor<?x1024xf32> fallback of 1).
        let out_err = validate_dot_general_extents(None, 1, 4, 1024, 4, 4096, 1)
            .expect_err("must reject output extent exceeding res_len");
        assert!(out_err.to_string().contains("result buffer length"));

        // Under-allocated lhs buffer.
        let lhs_err = validate_dot_general_extents(Some(2), 4, 8, 16, 32, 256, 128)
            .expect_err("must reject lhs extent exceeding lhs_len");
        assert!(lhs_err.to_string().contains("lhs buffer length"));

        // Under-allocated rhs buffer.
        let rhs_err = validate_dot_general_extents(Some(2), 4, 8, 16, 64, 128, 128)
            .expect_err("must reject rhs extent exceeding rhs_len");
        assert!(rhs_err.to_string().contains("rhs buffer length"));

        // Overflowing extents rejected cleanly.
        assert!(validate_dot_general_extents(Some(usize::MAX), 2, 2, 2, 8, 8, 8).is_err());
    }

    #[test]
    fn test_c99_rejects_dynamic_and_symbolic_dimensions_and_im2col_oob() {
        let dyn_dot = r#"
module @dyn_dot {
  func.func @main(%a: tensor<?x4xf32>, %b: tensor<4x1024xf32>) -> tensor<?x1024xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<?x4xf32>, tensor<4x1024xf32>) -> tensor<?x1024xf32>
    func.return %c : tensor<?x1024xf32>
  }
}
"#;
        let dyn_mod = parse_mlir(dyn_dot).expect("parse dyn_dot");
        let dyn_err = emit_c_module(&dyn_mod).expect_err("dynamic dims must be rejected");
        assert!(
            dyn_err.to_string().contains("static tensor shapes")
                && dyn_err.to_string().contains("specialize-shapes"),
            "unexpected error: {dyn_err}"
        );

        let sym_dot = r#"
module @sym_dot {
  func.func @main(%a: tensor<Bx4xf32>, %b: tensor<4x8xf32>) -> tensor<Bx8xf32> {
    %c = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<Bx4xf32>, tensor<4x8xf32>) -> tensor<Bx8xf32>
    func.return %c : tensor<Bx8xf32>
  }
}
"#;
        let sym_mod = parse_mlir(sym_dot).expect("parse sym_dot");
        let sym_err = emit_c_module(&sym_mod).expect_err("symbolic dims must be rejected");
        assert!(
            sym_err.to_string().contains("static tensor shapes"),
            "unexpected error: {sym_err}"
        );

        // castforge.im2col with output buffer smaller than n * oh * ow * k_dim is rejected.
        let bad_im2col = r#"
module @bad_im2col {
  func.func @main(%x: tensor<1x4x4x2xf32>) -> tensor<1x2xf32> {
    %y = stablehlo.composite %x
      {name = "castforge.im2col", kh = 3, kw = 3, stride_h = 1, stride_w = 1, pad_h = 0, pad_w = 0}
      : (tensor<1x4x4x2xf32>) -> tensor<1x2xf32>
    func.return %y : tensor<1x2xf32>
  }
}
"#;
        let im2col_mod = parse_mlir(bad_im2col).expect("parse bad_im2col");
        assert!(
            emit_c_module(&im2col_mod).is_err(),
            "under-allocated castforge.im2col must be rejected"
        );
    }

    #[test]
    fn test_emit_c_module_with_config_verified_matches_public_api() {
        let mlir = concat!(
            "module @verified_multi {\n",
            "  func.func @helper(%x: tensor<8xf32>) -> tensor<8xf32> {\n",
            "    %t = stablehlo.tanh %x : tensor<8xf32>\n",
            "    func.return %t : tensor<8xf32>\n",
            "  }\n",
            "  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {\n",
            "    %a = stablehlo.negate %x : tensor<8xf32>\n",
            "    %b = stablehlo.exponential %a : tensor<8xf32>\n",
            "    func.return %b : tensor<8xf32>\n",
            "  }\n",
            "}\n",
        );
        let module = parse_mlir(mlir).expect("parse multi-func mlir");
        let cfg = TargetConfig::default();
        let checked = emit_c_module_with_config(&module, &cfg).expect("emit checked");
        let verified = emit_c_module_with_config_verified(&module, &cfg).expect("emit verified");
        assert_eq!(checked, verified);
        assert!(verified.contains("void helper("));
        assert!(verified.contains("void main("));
    }
}
