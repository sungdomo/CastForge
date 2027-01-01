//! Standalone Rust (`no_std`-compatible) source code generator (`CodegenTarget::Rust`).

pub use super::rust_composites::emit_rust_from_loop_ir;
use super::rust_composites::{
    emit_rust_fused_attention, emit_rust_fused_loop_chain, emit_rust_gated_mlp,
    emit_rust_layernorm, emit_rust_qmatmul, emit_rust_residual_rmsnorm,
};
use crate::codegen::{
    ConcatenateInput, DotGeneralPlan, GemmLoopOrder, Im2ColParams, MAX_INLINE_CONST_ELEMS,
    MatmulEpilogue, MemoryPlan, ReduceWindowGeneralPlan, ReduceWindowNchwPool2dPlan,
    ReduceWindowPlan, ReduceWindowReducer, ReduceWindowSpec, STACK_ARENA_MAX_ELEMS, SimdIsa,
    SlicePlan, TargetConfig, broadcast_in_dim_index_expr, build_function_memory_plan,
    collect_module_profiled_ops, compute_strides, concatenate_plan, conv2d_params,
    dot_general_plan, estimate_module_output_capacity, format_rust_f32, im2col_params,
    is_profiled_codegen_op, matmul_dims_ex, norm_params, packed_rhs_index_expr,
    parse_matmul_epilogue, reduce_non_trailing_index_expr, reduce_window_plan, reverse_index_expr,
    rowwise_shape, sanitize_ident, scatter_update_kind, slice_plan, tensor_len, tensor_shape_dims,
    transpose_nd_index_expr, value_ident, write_rust_f32, write_rust_f32_bits_array,
};
use crate::ir::{Attribute, DType, Module, OpId, ValueId};
use crate::stablehlo::StableHloOp;
use anyhow::{Result, anyhow, bail};
use std::collections::HashMap;
use std::fmt::Write;

/// Standalone Rust Code Generator (`CodegenTarget::Rust`)
pub fn emit_rust_module(module: &Module) -> Result<String> {
    emit_rust_module_with_config(module, &TargetConfig::default())
}

#[allow(clippy::too_many_arguments)]
fn emit_rust_rowwise_softmax(
    module: &Module,
    plan: &MemoryPlan,
    input: ValueId,
    res_val: ValueId,
    res_len: usize,
    log_softmax: bool,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    out: &mut String,
) -> Result<()> {
    let (rows, cols) = rowwise_shape(module, res_val, res_len);
    let src0 = r_idx(module, plan, input, &format!("r * {cols}"), names, counter);
    let src = r_idx(
        module,
        plan,
        input,
        &format!("r * {cols} + c"),
        names,
        counter,
    );
    let dst = r_idx(
        module,
        plan,
        res_val,
        &format!("r * {cols} + c"),
        names,
        counter,
    );
    writeln!(out, "    for r in 0..{rows} {{")?;
    writeln!(out, "        let mut max_v = {src0};")?;
    writeln!(
        out,
        "        for c in 1..{cols} {{ max_v = max_v.max({src}); }}"
    )?;
    writeln!(out, "        let mut sum = 0.0_f32;")?;
    if log_softmax {
        writeln!(
            out,
            "        for c in 0..{cols} {{ sum += ({src} - max_v).exp(); }}"
        )?;
        writeln!(out, "        let lse = sum.ln();")?;
        writeln!(
            out,
            "        for c in 0..{cols} {{ {dst} = ({src} - max_v) - lse; }}"
        )?;
    } else {
        writeln!(out, "        for c in 0..{cols} {{")?;
        writeln!(out, "            let e = ({src} - max_v).exp();")?;
        writeln!(out, "            {dst} = e;")?;
        writeln!(out, "            sum += e;")?;
        writeln!(out, "        }}")?;
        writeln!(out, "        for c in 0..{cols} {{")?;
        writeln!(out, "            {dst} /= sum;")?;
        writeln!(out, "        }}")?;
    }
    writeln!(out, "    }}")?;
    Ok(())
}

struct RustSimdUkPlan {
    cfg_pred: &'static str,
    uk_4x: &'static str,
    uk_1x: &'static str,
    mr: usize,
    nr: usize,
    lanes: usize,
    c_off: Option<usize>,
    a_off: Option<usize>,
    b_off: Option<usize>,
    c_name: Option<String>,
    a_name: Option<String>,
    b_name: Option<String>,
}

#[allow(clippy::too_many_arguments)]
fn resolve_rust_simd_uk_plan(
    module: &Module,
    plan: &MemoryPlan,
    config: &TargetConfig,
    (lhs, rhs, res_val): (ValueId, ValueId, ValueId),
    res_len: usize,
    (m, k, n): (usize, usize, usize),
    packed: bool,
    n_cap: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
) -> Option<RustSimdUkPlan> {
    let (cfg_pred, uk_4x, uk_1x, mr, nr, lanes) = match config.simd_isa {
        SimdIsa::Avx2 if n_cap >= 8 => (
            "all(target_arch = \"x86_64\", target_feature = \"avx2\", \
             target_feature = \"fma\")",
            "castforge_avx2_uk_4x16",
            "castforge_avx2_uk_1x8",
            4usize,
            16usize,
            8usize,
        ),
        SimdIsa::Neon if n_cap >= 4 => (
            "target_arch = \"aarch64\"",
            "castforge_neon_uk_4x8",
            "castforge_neon_uk_1x4",
            4usize,
            8usize,
            4usize,
        ),
        _ => return None,
    };
    let c_off = plan.arena_f32_offset(res_val);
    let a_off = plan.arena_f32_offset(lhs);
    let b_off = plan.arena_f32_offset(rhs);
    let lhs_is_f32 = matches!(
        module.values[lhs].ty.as_tensor().map(|t| &t.dtype),
        Some(DType::F32)
    );
    let rhs_is_f32 = matches!(
        module.values[rhs].ty.as_tensor().map(|t| &t.dtype),
        Some(DType::F32)
    );
    let res_is_f32 = matches!(
        module.values[res_val].ty.as_tensor().map(|t| &t.dtype),
        Some(DType::F32)
    );
    let simd_bounds_ok = !packed
        && lhs_is_f32
        && rhs_is_f32
        && res_is_f32
        && m.checked_mul(k)
            .is_some_and(|mk| tensor_len(module, lhs) >= mk)
        && k.checked_mul(n)
            .is_some_and(|kn| tensor_len(module, rhs) >= kn)
        && m.checked_mul(n).is_some_and(|mn| res_len >= mn)
        && (c_off.is_none() || (c_off != a_off && c_off != b_off));
    if !simd_bounds_ok {
        return None;
    }
    let c_name = c_off
        .is_none()
        .then(|| value_ident(module, res_val, names, counter));
    let a_name = a_off
        .is_none()
        .then(|| value_ident(module, lhs, names, counter));
    let b_name = b_off
        .is_none()
        .then(|| value_ident(module, rhs, names, counter));
    Some(RustSimdUkPlan {
        cfg_pred,
        uk_4x,
        uk_1x,
        mr,
        nr,
        lanes,
        c_off,
        a_off,
        b_off,
        c_name,
        a_name,
        b_name,
    })
}

fn emit_rust_uk_base_ptrs(out: &mut String, uk: &RustSimdUkPlan, indent: &str) -> Result<()> {
    let arena_shared = uk.c_off.is_some() && (uk.a_off.is_some() || uk.b_off.is_some());
    if arena_shared {
        writeln!(out, "{indent}let ap = arena.as_mut_ptr();")?;
    }
    match uk.c_off {
        Some(co) if arena_shared => {
            if co == 0 {
                writeln!(out, "{indent}let c_base = ap;")?;
            } else {
                writeln!(out, "{indent}let c_base = ap.add({co});")?;
            }
        }
        Some(co) => {
            if co == 0 {
                writeln!(out, "{indent}let c_base = arena.as_mut_ptr();")?;
            } else {
                writeln!(out, "{indent}let c_base = arena.as_mut_ptr().add({co});")?;
            }
        }
        None => {
            let cn = uk.c_name.as_deref().unwrap_or("dst");
            writeln!(out, "{indent}let c_base = {cn}.as_mut_ptr();")?;
        }
    }
    match uk.a_off {
        Some(ao) if arena_shared => {
            if ao == 0 {
                writeln!(out, "{indent}let a_base = ap.cast_const();")?;
            } else {
                writeln!(out, "{indent}let a_base = ap.add({ao}).cast_const();")?;
            }
        }
        Some(ao) => {
            if ao == 0 {
                writeln!(out, "{indent}let a_base = arena.as_ptr();")?;
            } else {
                writeln!(out, "{indent}let a_base = arena.as_ptr().add({ao});")?;
            }
        }
        None => {
            let an = uk.a_name.as_deref().unwrap_or("lhs");
            writeln!(out, "{indent}let a_base = {an}.as_ptr();")?;
        }
    }
    match uk.b_off {
        Some(bo) if arena_shared => {
            if bo == 0 {
                writeln!(out, "{indent}let b_base = ap.cast_const();")?;
            } else {
                writeln!(out, "{indent}let b_base = ap.add({bo}).cast_const();")?;
            }
        }
        Some(bo) => {
            if bo == 0 {
                writeln!(out, "{indent}let b_base = arena.as_ptr();")?;
            } else {
                writeln!(out, "{indent}let b_base = arena.as_ptr().add({bo});")?;
            }
        }
        None => {
            let bn = uk.b_name.as_deref().unwrap_or("rhs");
            writeln!(out, "{indent}let b_base = {bn}.as_ptr();")?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_rust_simd_uk_1x_rows(
    out: &mut String,
    uk: &RustSimdUkPlan,
    (k_stride, n_stride): (usize, usize),
    (m_loop_start, m_end): (&str, &str),
    (n_start, n_vec_expr, n_end): (&str, &str, &str),
    (k_start, k_end, k_len): (&str, &str, &str),
    init_zero_expr: &str,
    n_vec_aligned: bool,
    indent: &str,
) -> Result<()> {
    let RustSimdUkPlan { uk_1x, lanes, .. } = *uk;
    writeln!(out, "{indent}        for m in {m_loop_start}..{m_end} {{")?;
    writeln!(
        out,
        "{indent}            for n in ({n_start}..{n_vec_expr}).step_by({lanes}) {{"
    )?;
    writeln!(
        out,
        "{indent}                {uk_1x}(c_base.add(m * {n_stride} + n), \
         a_base.add(m * {k_stride} + {k_start}), b_base.add({k_start} * {n_stride} + n), \
         {k_len}, {n_stride}, {init_zero_expr});"
    )?;
    writeln!(out, "{indent}            }}")?;
    if !n_vec_aligned {
        writeln!(out, "{indent}            for n in {n_vec_expr}..{n_end} {{")?;
        writeln!(
            out,
            "{indent}                let mut acc = if {init_zero_expr} {{ 0.0_f32 }} \
             else {{ *c_base.add(m * {n_stride} + n) }};"
        )?;
        writeln!(
            out,
            "{indent}                for k in {k_start}..{k_end} {{ \
             acc += *a_base.add(m * {k_stride} + k) * *b_base.add(k * {n_stride} + n); }}"
        )?;
        writeln!(
            out,
            "{indent}                *c_base.add(m * {n_stride} + n) = acc;"
        )?;
        writeln!(out, "{indent}            }}")?;
    }
    writeln!(out, "{indent}        }}")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_rust_simd_uk_tile(
    out: &mut String,
    uk: &RustSimdUkPlan,
    (dst, a, b): (&str, &str, &str),
    (k_stride, n_stride): (usize, usize),
    (m_start, m_end): (&str, &str),
    (n_start, n_end): (&str, &str),
    (k_start, k_end, k_len): (&str, &str, &str),
    init_zero_expr: &str,
    (m_aligned, n_uk_aligned, n_vec_aligned, can_4x): (bool, bool, bool, bool),
    indent: &str,
) -> Result<()> {
    let RustSimdUkPlan {
        cfg_pred,
        uk_4x,
        uk_1x,
        mr,
        nr,
        lanes,
        ..
    } = *uk;
    writeln!(out, "{indent}#[cfg({cfg_pred})]")?;
    writeln!(out, "{indent}{{")?;
    writeln!(out, "{indent}    unsafe {{")?;
    emit_rust_uk_base_ptrs(out, uk, &format!("{indent}        "))?;
    let m_and_n_uk = if can_4x {
        let m_main_expr = if m_aligned {
            m_end.to_string()
        } else {
            writeln!(
                out,
                "{indent}        let m_main = {m_start} + (({m_end} - {m_start}) / {mr}) * {mr};"
            )?;
            "m_main".to_string()
        };
        let n_uk_expr = if n_uk_aligned {
            n_end.to_string()
        } else {
            writeln!(
                out,
                "{indent}        let n_uk = {n_start} + (({n_end} - {n_start}) / {nr}) * {nr};"
            )?;
            "n_uk".to_string()
        };
        Some((m_main_expr, n_uk_expr))
    } else {
        None
    };
    let n_vec_expr = if n_vec_aligned {
        n_end.to_string()
    } else if n_start == "0"
        && let Ok(ne) = n_end.parse::<usize>()
    {
        ((ne / lanes) * lanes).to_string()
    } else {
        writeln!(
            out,
            "{indent}        let n_vec = {n_start} + (({n_end} - {n_start}) / {lanes}) * \
             {lanes};"
        )?;
        "n_vec".to_string()
    };
    if let Some((m_main_expr, n_uk_expr)) = m_and_n_uk {
        writeln!(
            out,
            "{indent}        for m in ({m_start}..{m_main_expr}).step_by({mr}) {{"
        )?;
        writeln!(
            out,
            "{indent}            for n in ({n_start}..{n_uk_expr}).step_by({nr}) {{"
        )?;
        writeln!(
            out,
            "{indent}                {uk_4x}(c_base.add(m * {n_stride} + n), \
             a_base.add(m * {k_stride} + {k_start}), b_base.add({k_start} * {n_stride} + n), \
             {k_len}, {k_stride}, {n_stride}, {n_stride}, {init_zero_expr});"
        )?;
        writeln!(out, "{indent}            }}")?;
        if !n_uk_aligned {
            writeln!(
                out,
                "{indent}            for n in ({n_uk_expr}..{n_vec_expr}).step_by({lanes}) {{"
            )?;
            writeln!(out, "{indent}                for r in 0..{mr} {{")?;
            writeln!(
                out,
                "{indent}                    {uk_1x}(c_base.add((m + r) * {n_stride} + n), \
                 a_base.add((m + r) * {k_stride} + {k_start}), \
                 b_base.add({k_start} * {n_stride} + n), {k_len}, {n_stride}, {init_zero_expr});"
            )?;
            writeln!(out, "{indent}                }}")?;
            writeln!(out, "{indent}            }}")?;
        }
        if !n_vec_aligned {
            writeln!(out, "{indent}            for r in 0..{mr} {{")?;
            writeln!(
                out,
                "{indent}                for n in {n_vec_expr}..{n_end} {{"
            )?;
            writeln!(
                out,
                "{indent}                    let mut acc = if {init_zero_expr} {{ 0.0_f32 }} \
                 else {{ *c_base.add((m + r) * {n_stride} + n) }};"
            )?;
            writeln!(
                out,
                "{indent}                    for k in {k_start}..{k_end} {{ \
                 acc += *a_base.add((m + r) * {k_stride} + k) * *b_base.add(k * {n_stride} + n); \
                 }}"
            )?;
            writeln!(
                out,
                "{indent}                    *c_base.add((m + r) * {n_stride} + n) = acc;"
            )?;
            writeln!(out, "{indent}                }}")?;
            writeln!(out, "{indent}            }}")?;
        }
        writeln!(out, "{indent}        }}")?;
        if !m_aligned {
            emit_rust_simd_uk_1x_rows(
                out,
                uk,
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
        emit_rust_simd_uk_1x_rows(
            out,
            uk,
            (k_stride, n_stride),
            (m_start, m_end),
            (n_start, &n_vec_expr, n_end),
            (k_start, k_end, k_len),
            init_zero_expr,
            n_vec_aligned,
            indent,
        )?;
    }
    writeln!(out, "{indent}    }}")?;
    writeln!(out, "{indent}}}")?;
    writeln!(out, "{indent}#[cfg(not({cfg_pred}))]")?;
    writeln!(out, "{indent}{{")?;
    writeln!(out, "{indent}    for m in {m_start}..{m_end} {{")?;
    writeln!(out, "{indent}        for n in {n_start}..{n_end} {{")?;
    writeln!(
        out,
        "{indent}            let mut acc = if {init_zero_expr} {{ 0.0_f32 }} else {{ {dst} }};"
    )?;
    writeln!(
        out,
        "{indent}            for k in {k_start}..{k_end} {{ acc += {a} * {b}; }}"
    )?;
    writeln!(out, "{indent}            {dst} = acc;")?;
    writeln!(out, "{indent}        }}")?;
    writeln!(out, "{indent}    }}")?;
    writeln!(out, "{indent}}}")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn try_emit_rust_simd_uk_full_gemm(
    out: &mut String,
    module: &Module,
    plan: &MemoryPlan,
    config: &TargetConfig,
    (lhs, rhs, res_val): (ValueId, ValueId, ValueId),
    res_len: usize,
    (dst, a, b): (&str, &str, &str),
    (m, k, n): (usize, usize, usize),
    packed: bool,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
) -> Result<bool> {
    if let Some(uk) = resolve_rust_simd_uk_plan(
        module,
        plan,
        config,
        (lhs, rhs, res_val),
        res_len,
        (m, k, n),
        packed,
        n,
        names,
        counter,
    ) && m >= uk.mr
        && n >= uk.nr
        && k > 0
    {
        let m_s = m.to_string();
        let n_s = n.to_string();
        let k_s = k.to_string();
        let m_aligned = m.is_multiple_of(uk.mr);
        let n_uk_aligned = n.is_multiple_of(uk.nr);
        let n_vec_aligned = n.is_multiple_of(uk.lanes);
        emit_rust_simd_uk_tile(
            out,
            &uk,
            (dst, a, b),
            (k, n),
            ("0", &m_s),
            ("0", &n_s),
            ("0", &k_s, &k_s),
            "true",
            (m_aligned, n_uk_aligned, n_vec_aligned, true),
            "    ",
        )?;
        Ok(true)
    } else {
        Ok(false)
    }
}

struct RustSimdMknPlan {
    cfg_pred: &'static str,
    helper: &'static str,
    lanes: usize,
    c_off: Option<usize>,
    b_off: Option<usize>,
    c_name: Option<String>,
    b_name: Option<String>,
}

fn arena_offset_expr(off: usize, idx: &str) -> String {
    if off == 0 {
        idx.to_string()
    } else {
        format!("{off} + {idx}")
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_rust_simd_mkn_plan(
    module: &Module,
    plan: &MemoryPlan,
    config: &TargetConfig,
    rhs: ValueId,
    res_val: ValueId,
    res_len: usize,
    (m, k, n): (usize, usize, usize),
    packed: bool,
    n_cap: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
) -> Option<RustSimdMknPlan> {
    let (cfg_pred, helper, lanes) = match config.simd_isa {
        SimdIsa::Avx2 if n_cap >= 8 => (
            "all(target_arch = \"x86_64\", target_feature = \"avx2\", \
             target_feature = \"fma\")",
            "castforge_avx2_fmadd_sv8",
            8usize,
        ),
        SimdIsa::Neon if n_cap >= 4 => (
            "target_arch = \"aarch64\"",
            "castforge_neon_fmadd_sv4",
            4usize,
        ),
        _ => return None,
    };
    let c_off = plan.arena_f32_offset(res_val);
    let b_off = plan.arena_f32_offset(rhs);
    let rhs_is_f32 = matches!(
        module.values[rhs].ty.as_tensor().map(|t| &t.dtype),
        Some(DType::F32)
    );
    let res_is_f32 = matches!(
        module.values[res_val].ty.as_tensor().map(|t| &t.dtype),
        Some(DType::F32)
    );
    let simd_bounds_ok = !packed
        && rhs_is_f32
        && res_is_f32
        && k.checked_mul(n)
            .is_some_and(|kn| tensor_len(module, rhs) >= kn)
        && m.checked_mul(n).is_some_and(|mn| res_len >= mn)
        && (c_off != b_off || c_off.is_none());
    if !simd_bounds_ok {
        return None;
    }
    let c_name = c_off
        .is_none()
        .then(|| value_ident(module, res_val, names, counter));
    let b_name = b_off
        .is_none()
        .then(|| value_ident(module, rhs, names, counter));
    Some(RustSimdMknPlan {
        cfg_pred,
        helper,
        lanes,
        c_off,
        b_off,
        c_name,
        b_name,
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_rust_simd_mkn_inner(
    out: &mut String,
    simd: &RustSimdMknPlan,
    n: usize,
    (dst, b): (&str, &str),
    indent: &str,
    vec_var: &str,
    (col_start, vec_end, col_end): (&str, &str, &str),
    emit_tail: bool,
) -> Result<()> {
    let RustSimdMknPlan {
        cfg_pred,
        helper,
        lanes,
        ..
    } = *simd;
    writeln!(out, "{indent}#[cfg({cfg_pred})]")?;
    writeln!(out, "{indent}{{")?;
    writeln!(out, "{indent}    unsafe {{")?;
    if let (Some(co), Some(bo)) = (simd.c_off, simd.b_off) {
        let c_idx = arena_offset_expr(co, &format!("m * {n}"));
        let b_idx = arena_offset_expr(bo, &format!("k * {n}"));
        writeln!(out, "{indent}        let ap = arena.as_mut_ptr();")?;
        writeln!(out, "{indent}        let c_row = ap.add({c_idx});")?;
        writeln!(
            out,
            "{indent}        let b_row = ap.add({b_idx}).cast_const();"
        )?;
    } else {
        match simd.c_off {
            Some(co) => {
                let c_idx = arena_offset_expr(co, &format!("m * {n}"));
                writeln!(
                    out,
                    "{indent}        let c_row = arena.as_mut_ptr().add({c_idx});"
                )?;
            }
            None => {
                let cn = simd.c_name.as_deref().unwrap_or("dst");
                writeln!(
                    out,
                    "{indent}        let c_row = {cn}.as_mut_ptr().add(m * {n});"
                )?;
            }
        }
        match simd.b_off {
            Some(bo) => {
                let b_idx = arena_offset_expr(bo, &format!("k * {n}"));
                writeln!(
                    out,
                    "{indent}        let b_row = arena.as_ptr().add({b_idx});"
                )?;
            }
            None => {
                let bn = simd.b_name.as_deref().unwrap_or("rhs");
                writeln!(
                    out,
                    "{indent}        let b_row = {bn}.as_ptr().add(k * {n});"
                )?;
            }
        }
    }
    writeln!(
        out,
        "{indent}        for {vec_var} in ({col_start}..{vec_end}).step_by({lanes}) {{"
    )?;
    writeln!(
        out,
        "{indent}            {helper}(c_row.add({vec_var}), a_s, b_row.add({vec_var}));"
    )?;
    writeln!(out, "{indent}        }}")?;
    writeln!(out, "{indent}    }}")?;
    if emit_tail {
        writeln!(
            out,
            "{indent}    for n in {vec_end}..{col_end} {{ {dst} += a_s * {b}; }}"
        )?;
    }
    writeln!(out, "{indent}}}")?;
    writeln!(out, "{indent}#[cfg(not({cfg_pred}))]")?;
    writeln!(out, "{indent}{{")?;
    writeln!(
        out,
        "{indent}    for n in {col_start}..{col_end} {{ {dst} += a_s * {b}; }}"
    )?;
    writeln!(out, "{indent}}}")?;
    Ok(())
}

/// Standalone Rust Code Generator parameterized by `TargetConfig`.
pub fn emit_rust_module_with_config(module: &Module, base_cfg: &TargetConfig) -> Result<String> {
    crate::codegen::ensure_static_tensor_shapes(module, "Rust")?;
    let mod_cfg = base_cfg.with_module_attributes(module);
    let config = &mod_cfg;
    if crate::codegen::module_has_native_non_f32_signature(module) {
        let loop_mod = crate::codegen::try_lower_to_loop_ir(module, config)?;
        return crate::codegen::targets::rust_composites::emit_rust_from_loop_ir_with_threshold(
            &loop_mod,
            config.dense_const_fast_threshold,
        );
    }
    let funcs = module.functions();
    let fn_plans: Vec<MemoryPlan> = funcs
        .iter()
        .map(|&fn_op_id| build_function_memory_plan(module, fn_op_id))
        .collect();
    let mut total_constant_bytes = 0usize;
    let mut total_activation_bytes = 0usize;
    let mut naive_activation_bytes = 0usize;
    let mut reusable_slot_count = 0usize;
    for fn_plan in &fn_plans {
        total_constant_bytes = total_constant_bytes.saturating_add(fn_plan.total_constant_bytes);
        total_activation_bytes =
            total_activation_bytes.saturating_add(fn_plan.total_activation_bytes);
        naive_activation_bytes =
            naive_activation_bytes.saturating_add(fn_plan.naive_activation_bytes);
        reusable_slot_count = reusable_slot_count.saturating_add(fn_plan.reusable_slot_count);
    }
    let saved_activation_bytes = naive_activation_bytes.saturating_sub(total_activation_bytes);
    let mut out = String::with_capacity(estimate_module_output_capacity(module));
    let mod_name =
        crate::codegen::sanitize_comment(module.name.as_deref().unwrap_or("castforge_model"));

    writeln!(out, "// Auto-generated by CastForge Codegen (Target: Rust)")?;
    writeln!(
        out,
        "// Module: @{mod_name} | Constant Weights: {total_constant_bytes} B | \
         Activation Workspace: {total_activation_bytes} B \
         (Naive: {naive_activation_bytes} B, Saved: {saved_activation_bytes} B \
         across {reusable_slot_count} arena slots)"
    )?;
    if config.is_tiled() {
        writeln!(
            out,
            "// Hardware Config: Tiled GEMM ({}x{}x{}), SIMD Width: {} lanes",
            config.tile_m, config.tile_n, config.tile_k, config.simd_width
        )?;
    }
    writeln!(
        out,
        "#![allow(clippy::excessive_precision, unused_variables, clippy::identity_op, dead_code)]\n"
    )?;
    match config.simd_isa {
        SimdIsa::Avx2 => {
            writeln!(
                out,
                "#[cfg(all(target_arch = \"x86_64\", target_feature = \"avx2\", \
                 target_feature = \"fma\"))]"
            )?;
            writeln!(
                out,
                "#[inline(always)] unsafe fn castforge_avx2_fmadd_sv8(\
                 dst: *mut f32, a: f32, b: *const f32) {{"
            )?;
            writeln!(out, "    use std::arch::x86_64::*;")?;
            writeln!(out, "    unsafe {{")?;
            writeln!(
                out,
                "        let r = _mm256_fmadd_ps(\
                 _mm256_set1_ps(a), _mm256_loadu_ps(b), _mm256_loadu_ps(dst));"
            )?;
            writeln!(out, "        _mm256_storeu_ps(dst, r);")?;
            writeln!(out, "    }}")?;
            writeln!(out, "}}\n")?;
            writeln!(
                out,
                "#[cfg(all(target_arch = \"x86_64\", target_feature = \"avx2\", \
                 target_feature = \"fma\"))]"
            )?;
            writeln!(
                out,
                "#[inline(always)] unsafe fn castforge_avx2_uk_4x16(\
                 c: *mut f32, a: *const f32, b: *const f32, k_len: usize, \
                 lda: usize, ldb: usize, ldc: usize, init_zero: bool) {{"
            )?;
            writeln!(out, "    use std::arch::x86_64::*;")?;
            writeln!(out, "    unsafe {{")?;
            writeln!(
                out,
                "        let (mut c00, mut c01, mut c10, mut c11, \
                 mut c20, mut c21, mut c30, mut c31) = if init_zero {{"
            )?;
            writeln!(
                out,
                "            (_mm256_setzero_ps(), _mm256_setzero_ps(), \
                 _mm256_setzero_ps(), _mm256_setzero_ps(), \
                 _mm256_setzero_ps(), _mm256_setzero_ps(), \
                 _mm256_setzero_ps(), _mm256_setzero_ps())"
            )?;
            writeln!(out, "        }} else {{")?;
            writeln!(
                out,
                "            (_mm256_loadu_ps(c), _mm256_loadu_ps(c.add(8)), \
                 _mm256_loadu_ps(c.add(ldc)), _mm256_loadu_ps(c.add(ldc + 8)), \
                 _mm256_loadu_ps(c.add(2 * ldc)), _mm256_loadu_ps(c.add(2 * ldc + 8)), \
                 _mm256_loadu_ps(c.add(3 * ldc)), _mm256_loadu_ps(c.add(3 * ldc + 8)))"
            )?;
            writeln!(out, "        }};")?;
            writeln!(
                out,
                "        let (a0, a1, a2, a3) = (a, a.add(lda), a.add(2 * lda), a.add(3 * lda));"
            )?;
            writeln!(out, "        for k in 0..k_len {{")?;
            writeln!(out, "            let brow = b.add(k * ldb);")?;
            writeln!(
                out,
                "            let b0 = _mm256_loadu_ps(brow); let b1 = _mm256_loadu_ps(brow.add(8));"
            )?;
            writeln!(
                out,
                "            let va = _mm256_set1_ps(*a0.add(k)); \
                 c00 = _mm256_fmadd_ps(va, b0, c00); c01 = _mm256_fmadd_ps(va, b1, c01);"
            )?;
            writeln!(
                out,
                "            let va = _mm256_set1_ps(*a1.add(k)); \
                 c10 = _mm256_fmadd_ps(va, b0, c10); c11 = _mm256_fmadd_ps(va, b1, c11);"
            )?;
            writeln!(
                out,
                "            let va = _mm256_set1_ps(*a2.add(k)); \
                 c20 = _mm256_fmadd_ps(va, b0, c20); c21 = _mm256_fmadd_ps(va, b1, c21);"
            )?;
            writeln!(
                out,
                "            let va = _mm256_set1_ps(*a3.add(k)); \
                 c30 = _mm256_fmadd_ps(va, b0, c30); c31 = _mm256_fmadd_ps(va, b1, c31);"
            )?;
            writeln!(out, "        }}")?;
            writeln!(
                out,
                "        _mm256_storeu_ps(c, c00); _mm256_storeu_ps(c.add(8), c01);"
            )?;
            writeln!(
                out,
                "        _mm256_storeu_ps(c.add(ldc), c10); \
                 _mm256_storeu_ps(c.add(ldc + 8), c11);"
            )?;
            writeln!(
                out,
                "        _mm256_storeu_ps(c.add(2 * ldc), c20); \
                 _mm256_storeu_ps(c.add(2 * ldc + 8), c21);"
            )?;
            writeln!(
                out,
                "        _mm256_storeu_ps(c.add(3 * ldc), c30); \
                 _mm256_storeu_ps(c.add(3 * ldc + 8), c31);"
            )?;
            writeln!(out, "    }}")?;
            writeln!(out, "}}\n")?;
            writeln!(
                out,
                "#[cfg(all(target_arch = \"x86_64\", target_feature = \"avx2\", \
                 target_feature = \"fma\"))]"
            )?;
            writeln!(
                out,
                "#[inline(always)] unsafe fn castforge_avx2_uk_1x8(\
                 c: *mut f32, a: *const f32, b: *const f32, \
                 k_len: usize, ldb: usize, init_zero: bool) {{"
            )?;
            writeln!(out, "    use std::arch::x86_64::*;")?;
            writeln!(out, "    unsafe {{")?;
            writeln!(
                out,
                "        let mut c0 = if init_zero {{ _mm256_setzero_ps() }} \
                 else {{ _mm256_loadu_ps(c) }};"
            )?;
            writeln!(out, "        for k in 0..k_len {{")?;
            writeln!(out, "            let brow = b.add(k * ldb);")?;
            writeln!(
                out,
                "            c0 = _mm256_fmadd_ps(_mm256_set1_ps(*a.add(k)), \
                 _mm256_loadu_ps(brow), c0);"
            )?;
            writeln!(out, "        }}")?;
            writeln!(out, "        _mm256_storeu_ps(c, c0);")?;
            writeln!(out, "    }}")?;
            writeln!(out, "}}\n")?;
        }
        SimdIsa::Neon => {
            writeln!(out, "#[cfg(target_arch = \"aarch64\")]")?;
            writeln!(
                out,
                "#[inline(always)] unsafe fn castforge_neon_fmadd_sv4(\
                 dst: *mut f32, a: f32, b: *const f32) {{"
            )?;
            writeln!(out, "    use std::arch::aarch64::*;")?;
            writeln!(out, "    unsafe {{")?;
            writeln!(
                out,
                "        let r = vfmaq_f32(vld1q_f32(dst), vdupq_n_f32(a), vld1q_f32(b));"
            )?;
            writeln!(out, "        vst1q_f32(dst, r);")?;
            writeln!(out, "    }}")?;
            writeln!(out, "}}\n")?;
            writeln!(out, "#[cfg(target_arch = \"aarch64\")]")?;
            writeln!(
                out,
                "#[inline(always)] unsafe fn castforge_neon_uk_4x8(\
                 c: *mut f32, a: *const f32, b: *const f32, k_len: usize, \
                 lda: usize, ldb: usize, ldc: usize, init_zero: bool) {{"
            )?;
            writeln!(out, "    use std::arch::aarch64::*;")?;
            writeln!(out, "    unsafe {{")?;
            writeln!(
                out,
                "        let (mut c00, mut c01, mut c10, mut c11, \
                 mut c20, mut c21, mut c30, mut c31) = if init_zero {{"
            )?;
            writeln!(
                out,
                "            (vdupq_n_f32(0.0), vdupq_n_f32(0.0), \
                 vdupq_n_f32(0.0), vdupq_n_f32(0.0), \
                 vdupq_n_f32(0.0), vdupq_n_f32(0.0), \
                 vdupq_n_f32(0.0), vdupq_n_f32(0.0))"
            )?;
            writeln!(out, "        }} else {{")?;
            writeln!(
                out,
                "            (vld1q_f32(c), vld1q_f32(c.add(4)), \
                 vld1q_f32(c.add(ldc)), vld1q_f32(c.add(ldc + 4)), \
                 vld1q_f32(c.add(2 * ldc)), vld1q_f32(c.add(2 * ldc + 4)), \
                 vld1q_f32(c.add(3 * ldc)), vld1q_f32(c.add(3 * ldc + 4)))"
            )?;
            writeln!(out, "        }};")?;
            writeln!(
                out,
                "        let (a0, a1, a2, a3) = (a, a.add(lda), a.add(2 * lda), a.add(3 * lda));"
            )?;
            writeln!(out, "        for k in 0..k_len {{")?;
            writeln!(out, "            let brow = b.add(k * ldb);")?;
            writeln!(
                out,
                "            let b0 = vld1q_f32(brow); let b1 = vld1q_f32(brow.add(4));"
            )?;
            writeln!(
                out,
                "            let va = vdupq_n_f32(*a0.add(k)); \
                 c00 = vfmaq_f32(c00, va, b0); c01 = vfmaq_f32(c01, va, b1);"
            )?;
            writeln!(
                out,
                "            let va = vdupq_n_f32(*a1.add(k)); \
                 c10 = vfmaq_f32(c10, va, b0); c11 = vfmaq_f32(c11, va, b1);"
            )?;
            writeln!(
                out,
                "            let va = vdupq_n_f32(*a2.add(k)); \
                 c20 = vfmaq_f32(c20, va, b0); c21 = vfmaq_f32(c21, va, b1);"
            )?;
            writeln!(
                out,
                "            let va = vdupq_n_f32(*a3.add(k)); \
                 c30 = vfmaq_f32(c30, va, b0); c31 = vfmaq_f32(c31, va, b1);"
            )?;
            writeln!(out, "        }}")?;
            writeln!(out, "        vst1q_f32(c, c00); vst1q_f32(c.add(4), c01);")?;
            writeln!(
                out,
                "        vst1q_f32(c.add(ldc), c10); vst1q_f32(c.add(ldc + 4), c11);"
            )?;
            writeln!(
                out,
                "        vst1q_f32(c.add(2 * ldc), c20); vst1q_f32(c.add(2 * ldc + 4), c21);"
            )?;
            writeln!(
                out,
                "        vst1q_f32(c.add(3 * ldc), c30); vst1q_f32(c.add(3 * ldc + 4), c31);"
            )?;
            writeln!(out, "    }}")?;
            writeln!(out, "}}\n")?;
            writeln!(out, "#[cfg(target_arch = \"aarch64\")]")?;
            writeln!(
                out,
                "#[inline(always)] unsafe fn castforge_neon_uk_1x4(\
                 c: *mut f32, a: *const f32, b: *const f32, \
                 k_len: usize, ldb: usize, init_zero: bool) {{"
            )?;
            writeln!(out, "    use std::arch::aarch64::*;")?;
            writeln!(out, "    unsafe {{")?;
            writeln!(
                out,
                "        let mut c0 = if init_zero {{ vdupq_n_f32(0.0) }} \
                 else {{ vld1q_f32(c) }};"
            )?;
            writeln!(out, "        for k in 0..k_len {{")?;
            writeln!(out, "            let brow = b.add(k * ldb);")?;
            writeln!(
                out,
                "            c0 = vfmaq_f32(c0, vdupq_n_f32(*a.add(k)), vld1q_f32(brow));"
            )?;
            writeln!(out, "        }}")?;
            writeln!(out, "        vst1q_f32(c, c0);")?;
            writeln!(out, "    }}")?;
            writeln!(out, "}}\n")?;
        }
        SimdIsa::Avx512 | SimdIsa::Sve | SimdIsa::Rvv | SimdIsa::WasmSimd128 => {
            writeln!(
                out,
                "// [arch:simd_target(isa={}, intrinsic=\"{}\", lanes={})]\n",
                config.simd_isa.as_str(),
                config.simd_isa.intrinsic_name(),
                config.simd_isa.default_lanes()
            )?;
        }
        SimdIsa::Scalar => {}
    }

    if config.profile_ops {
        let total_slots = collect_module_profiled_ops(module).len();
        emit_rust_profiler_prelude(&mut out, total_slots)?;
    }

    let mut prof_slot = 0usize;
    for (&fn_op_id, fn_plan) in funcs.iter().zip(&fn_plans) {
        emit_rust_func(
            module,
            fn_op_id,
            fn_plan,
            base_cfg,
            &mut prof_slot,
            &mut out,
        )?;
    }

    Ok(out)
}

fn emit_rust_profiler_prelude(out: &mut String, num_slots: usize) -> Result<()> {
    writeln!(out, "struct CastforgeOpProfSlot {{")?;
    writeln!(out, "    calls: u64,")?;
    writeln!(out, "    total_ns: f64,")?;
    writeln!(out, "    min_ns: f64,")?;
    writeln!(out, "}}\n")?;
    let arr_len = num_slots.max(1);
    writeln!(out, "thread_local! {{")?;
    writeln!(
        out,
        "    static CASTFORGE_OP_PROF_ENABLED: std::cell::Cell<bool> = \
         const {{ std::cell::Cell::new(false) }};"
    )?;
    writeln!(
        out,
        "    static CASTFORGE_OP_PROF: std::cell::RefCell<[CastforgeOpProfSlot; {arr_len}]> = \
         const {{ std::cell::RefCell::new([const {{ CastforgeOpProfSlot {{ \
         calls: 0, total_ns: 0.0, min_ns: f64::MAX }} }}; {arr_len}]) }};"
    )?;
    writeln!(out, "}}\n")?;
    writeln!(out, "pub fn castforge_prof_reset(enabled: bool) {{")?;
    writeln!(
        out,
        "    CASTFORGE_OP_PROF_ENABLED.with(|e| e.set(enabled));"
    )?;
    writeln!(out, "    CASTFORGE_OP_PROF.with(|slots| {{")?;
    writeln!(out, "        for s in slots.borrow_mut().iter_mut() {{")?;
    writeln!(out, "            s.calls = 0;")?;
    writeln!(out, "            s.total_ns = 0.0;")?;
    writeln!(out, "            s.min_ns = f64::MAX;")?;
    writeln!(out, "        }}")?;
    writeln!(out, "    }});")?;
    writeln!(out, "}}\n")?;
    writeln!(out, "#[inline(always)]")?;
    writeln!(
        out,
        "fn castforge_prof_record(idx: usize, elapsed_ns: f64) {{"
    )?;
    writeln!(out, "    if CASTFORGE_OP_PROF_ENABLED.with(|e| e.get()) {{")?;
    writeln!(out, "        CASTFORGE_OP_PROF.with(|slots| {{")?;
    writeln!(out, "            let mut slots = slots.borrow_mut();")?;
    writeln!(out, "            let s = &mut slots[idx];")?;
    writeln!(out, "            s.calls += 1;")?;
    writeln!(out, "            s.total_ns += elapsed_ns;")?;
    writeln!(
        out,
        "            if elapsed_ns < s.min_ns {{ s.min_ns = elapsed_ns; }}"
    )?;
    writeln!(out, "        }});")?;
    writeln!(out, "    }}")?;
    writeln!(out, "}}\n")?;
    writeln!(out, "pub fn castforge_prof_dump() {{")?;
    writeln!(out, "    CASTFORGE_OP_PROF.with(|slots| {{")?;
    writeln!(out, "        let slots = slots.borrow();")?;
    writeln!(
        out,
        "        for (idx, s) in slots.iter().take({num_slots}).enumerate() {{"
    )?;
    writeln!(out, "            if s.calls > 0 {{")?;
    writeln!(
        out,
        "                let avg = s.total_ns / (s.calls as f64);"
    )?;
    writeln!(
        out,
        "                println!(\"OP_PROF:{{}}:{{}}:{{:.3}}:{{:.3}}:{{:.3}}\", \
         idx, s.calls, s.min_ns, avg, s.total_ns);"
    )?;
    writeln!(out, "            }}")?;
    writeln!(out, "        }}")?;
    writeln!(out, "    }});")?;
    writeln!(out, "}}\n")?;
    Ok(())
}

pub(super) fn r_idx(
    module: &Module,
    plan: &MemoryPlan,
    val_id: ValueId,
    idx_expr: &str,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
) -> String {
    if let Some(off) = plan.arena_f32_offset(val_id) {
        if off == 0 {
            format!("arena[{idx_expr}]")
        } else {
            format!("arena[{off} + {idx_expr}]")
        }
    } else {
        let name = value_ident(module, val_id, names, counter);
        format!("{name}[{idx_expr}]")
    }
}

pub(super) fn r_bcast_idx(
    module: &Module,
    plan: &MemoryPlan,
    val_id: ValueId,
    idx_expr: &str,
    res_len: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
) -> String {
    let op_len = tensor_len(module, val_id).max(1);
    let idx = if op_len == 1 && res_len > 1 {
        "0".to_string()
    } else if op_len < res_len {
        format!("({idx_expr}) % {op_len}")
    } else {
        idx_expr.to_string()
    };
    r_idx(module, plan, val_id, &idx, names, counter)
}

fn emit_rust_func(
    module: &Module,
    fn_op_id: OpId,
    plan: &MemoryPlan,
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

    let region_id = fn_op.regions[0];
    let block_id = module.regions[region_id].blocks[0];
    let block = &module.blocks[block_id];

    let mut names: HashMap<ValueId, String> = HashMap::new();
    let mut counter = 0usize;

    let mut params = Vec::new();
    let mut param_names = Vec::new();
    for &arg_id in &block.arguments {
        let name = value_ident(module, arg_id, &mut names, &mut counter);
        let len = tensor_len(module, arg_id);
        params.push(format!("{name}: &[f32; {len}]"));
        param_names.push(name);
    }

    // Determine return value from last op (`func.return`)
    let mut ret_len = 1usize;
    let mut ret_val_opt = None;
    for &op_id in &block.ops {
        let op = &module.ops[op_id];
        if op.is_op("func", "return")
            && let Some(&ret_val) = op.operands.first()
        {
            ret_len = tensor_len(module, ret_val);
            ret_val_opt = Some(ret_val);
        }
    }

    let arena_elems = plan.arena_f32_len();
    let ws_const = format!("{}_WORKSPACE_F32_ELEMS", fn_name.to_ascii_uppercase());
    writeln!(out, "pub const {ws_const}: usize = {arena_elems};\n")?;

    let mut ws_params = params.clone();
    ws_params.push("workspace: &mut [f32]".to_string());
    writeln!(
        out,
        "pub fn {fn_name}_with_workspace({}) -> [f32; {ret_len}] {{",
        ws_params.join(", ")
    )?;

    if arena_elems > 0 {
        writeln!(
            out,
            "    assert!(\n        workspace.len() >= {arena_elems},\n        \
             \"{fn_name}_with_workspace requires at least {arena_elems} f32 workspace elements, \
             got {{}}\",\n        workspace.len()\n    );"
        )?;
        writeln!(
            out,
            "    let arena = &mut workspace[..{arena_elems}]; // {} B caller-owned workspace",
            plan.arena_workspace_bytes
        )?;
    } else {
        writeln!(out, "    let _ = workspace;")?;
    }

    for &op_id in &block.ops {
        let op = &module.ops[op_id];
        if op.is_op("func", "return") {
            if let Some(ret_val) = ret_val_opt {
                if let Some(off) = plan.arena_f32_offset(ret_val) {
                    let end = off + ret_len;
                    writeln!(out, "    let mut out = [0.0_f32; {ret_len}];")?;
                    writeln!(out, "    out.copy_from_slice(&arena[{off}..{end}]);")?;
                    writeln!(out, "    out")?;
                } else {
                    let r_name = value_ident(module, ret_val, &mut names, &mut counter);
                    if matches!(
                        module.values[ret_val].def,
                        crate::ir::ValueDef::BlockArgument { .. }
                    ) {
                        writeln!(out, "    *{r_name}")?;
                    } else {
                        writeln!(out, "    {r_name}")?;
                    }
                }
            }
            continue;
        }

        let Some(&res_val) = op.results.first() else {
            continue;
        };
        let res_name = value_ident(module, res_val, &mut names, &mut counter);
        let res_len = tensor_len(module, res_val);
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
                "    // [{tag}] {res_name}: slot #{slot} @ offset {off} B \
                     (arena[{elem_off}..{}], live steps {}..={})",
                elem_off + res_len,
                alloc.first_def,
                alloc.last_use
            )?;
        }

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
                {
                    let lit = format_rust_f32(splat);
                    writeln!(out, "    let {res_name} = vec![{lit}; {res_len}];")?;
                    continue;
                }
                bail!(
                    "Constant `{res_name}` ({res_len} elements) exceeds inline Rust codegen \
                     limit ({MAX_INLINE_CONST_ELEMS})"
                );
            }

            if let DType::QuantUniform { .. } = &t_ty.dtype {
                let q_vals =
                    super::resolve_const_i8_values(&module.tensor_store, val_attr, res_len)?;
                write!(out, "    let {res_name}: [i8; {res_len}] = [")?;
                for (i, &v) in q_vals.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write!(out, "{v}")?;
                }
                writeln!(out, "];")?;
            } else {
                let vals =
                    super::resolve_const_f32_values(&module.tensor_store, val_attr, res_len)?;
                if vals.len() == res_len && vals.len() >= config.dense_const_fast_threshold {
                    writeln!(out, "    let {res_name}: [f32; {res_len}] = {{")?;
                    write!(out, "        static _CF_BITS: [u32; {}] = [", vals.len())?;
                    write_rust_f32_bits_array(out, &vals);
                    writeln!(out, "];")?;
                    writeln!(out, "        let mut _cf_arr = [0.0_f32; {res_len}];")?;
                    writeln!(out, "        let mut _cf_i = 0usize;")?;
                    writeln!(out, "        while _cf_i < {res_len} {{")?;
                    writeln!(
                        out,
                        "            _cf_arr[_cf_i] = f32::from_bits(_CF_BITS[_cf_i]);"
                    )?;
                    writeln!(out, "            _cf_i += 1;")?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "        _cf_arr")?;
                    writeln!(out, "    }};")?;
                } else {
                    write!(out, "    let {res_name}: [f32; {res_len}] = [")?;
                    for (i, &v) in vals.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        write_rust_f32(out, v)?;
                    }
                    writeln!(out, "];")?;
                }
            }
            continue;
        }

        let active_prof_slot = if config.profile_ops && is_profiled_codegen_op(module, op) {
            let slot = *prof_slot;
            *prof_slot += 1;
            writeln!(out, "    let __castforge_t0 = std::time::Instant::now();")?;
            Some(slot)
        } else {
            None
        };

        if op.is_op("stablehlo", "uniform_dequantize") {
            let src_val = op.operands[0];
            let src_name = value_ident(module, src_val, &mut names, &mut counter);
            let (scale, zp) = match module.values[src_val].ty.as_tensor().map(|t| &t.dtype) {
                Some(DType::QuantUniform {
                    scale, zero_point, ..
                }) => (scale.parse::<f32>().unwrap_or(1.0), *zero_point),
                _ => (1.0, 0),
            };
            let sc_s = format_rust_f32(scale);
            let dst = r_idx(module, plan, res_val, "i", &mut names, &mut counter);
            writeln!(out, "    for i in 0..{res_len} {{")?;
            writeln!(
                out,
                "        {dst} = ({src_name}[i] as i32 - {zp}) as f32 * {sc_s};"
            )?;
            writeln!(out, "    }}")?;
            if let Some(slot) = active_prof_slot {
                writeln!(
                    out,
                    "    castforge_prof_record({slot}, \
                     __castforge_t0.elapsed().as_secs_f64() * 1e9_f64);"
                )?;
            }
            continue;
        }

        if op.is_op("func", "call") {
            let callee = sanitize_ident(
                op.attributes
                    .get("callee")
                    .and_then(|a| a.as_str())
                    .unwrap_or("callee"),
            );
            let mut call_args = Vec::new();
            for (arg_i, &opnd) in op.operands.iter().enumerate() {
                let opnd_len = tensor_len(module, opnd);
                if let Some(off) = plan.arena_f32_offset(opnd) {
                    let tmp = format!("{res_name}_arg{arg_i}");
                    writeln!(out, "    let mut {tmp} = [0.0_f32; {opnd_len}];")?;
                    writeln!(
                        out,
                        "    {tmp}.copy_from_slice(&arena[{off}..{}]);",
                        off + opnd_len
                    )?;
                    call_args.push(format!("&{tmp}"));
                } else {
                    let n = value_ident(module, opnd, &mut names, &mut counter);
                    if block.arguments.contains(&opnd) {
                        call_args.push(n);
                    } else {
                        call_args.push(format!("&{n}"));
                    }
                }
            }
            if let Some(off) = plan.arena_f32_offset(res_val) {
                writeln!(
                    out,
                    "    let {res_name}_ret = {callee}({});",
                    call_args.join(", ")
                )?;
                writeln!(
                    out,
                    "    arena[{off}..{}].copy_from_slice(&{res_name}_ret);",
                    off + res_len
                )?;
            } else {
                writeln!(
                    out,
                    "    let {res_name}: [f32; {res_len}] = {callee}({});",
                    call_args.join(", ")
                )?;
            }
            if let Some(slot) = active_prof_slot {
                writeln!(
                    out,
                    "    castforge_prof_record({slot}, \
                     __castforge_t0.elapsed().as_secs_f64() * 1e9_f64);"
                )?;
            }
            continue;
        }

        emit_rust_hlo_op(
            module,
            plan,
            config,
            op_id,
            res_val,
            res_len,
            &mut names,
            &mut counter,
            out,
        )?;
        if let Some(slot) = active_prof_slot {
            writeln!(
                out,
                "    castforge_prof_record({slot}, \
                 __castforge_t0.elapsed().as_secs_f64() * 1e9_f64);"
            )?;
        }
    }

    writeln!(out, "}}\n")?;
    writeln!(
        out,
        "pub fn {fn_name}({}) -> [f32; {ret_len}] {{",
        params.join(", ")
    )?;
    let mut call_args = param_names;
    if arena_elems > STACK_ARENA_MAX_ELEMS {
        writeln!(
            out,
            "    let mut arena = vec![0.0_f32; {arena_elems}]; // {} B heap activation workspace",
            plan.arena_workspace_bytes
        )?;
        call_args.push("&mut arena".to_string());
    } else if arena_elems > 0 {
        writeln!(
            out,
            "    let mut arena = [0.0_f32; {arena_elems}]; // {} B shared activation workspace",
            plan.arena_workspace_bytes
        )?;
        call_args.push("&mut arena".to_string());
    } else {
        call_args.push("&mut []".to_string());
    }
    writeln!(
        out,
        "    {fn_name}_with_workspace({})",
        call_args.join(", ")
    )?;
    writeln!(out, "}}")?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_rust_hlo_op(
    module: &Module,
    plan: &MemoryPlan,
    config: &TargetConfig,
    op_id: OpId,
    res_val: ValueId,
    res_len: usize,
    names: &mut HashMap<ValueId, String>,
    counter: &mut usize,
    out: &mut String,
) -> Result<()> {
    let op = &module.ops[op_id];
    let op_config = config.with_op_attributes(op);
    let config = &op_config;
    if let Some(Attribute::Int(sid)) = op.attributes.get("stream_id") {
        writeln!(out, "    // [stream:launch(stream_id={sid})]")?;
    }
    let hlo = if op.name.dialect == "castforge" {
        StableHloOp::Composite {
            name: format!("castforge.{}", op.name.name),
            inputs: op.operands.to_vec(),
            decomposition: String::new(),
            results: op.results.to_vec(),
        }
    } else if let Some(h) = StableHloOp::from_op(op) {
        h
    } else {
        bail!("Unsupported operation `{}` in Rust codegen", op.name);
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
            let a = r_bcast_idx(module, plan, lhs, "i", res_len, names, counter);
            let b = r_bcast_idx(module, plan, rhs, "i", res_len, names, counter);
            let dst = r_idx(module, plan, res_val, "i", names, counter);
            let is_bool = matches!(
                module.values[res_val].ty.as_tensor().map(|t| &t.dtype),
                Some(DType::I1)
            );
            let expr = match op.name.name.as_str() {
                "add" => format!("{a} + {b}"),
                "subtract" => format!("{a} - {b}"),
                "multiply" => format!("{a} * {b}"),
                "divide" => format!("{a} / {b}"),
                "maximum" => format!("({a}).max({b})"),
                "and" if is_bool => {
                    format!(
                        "if ({a}) != 0.0_f32 && ({b}) != 0.0_f32 {{ 1.0_f32 }} else {{ 0.0_f32 }}"
                    )
                }
                "and" => format!("((({a}) as i32) & (({b}) as i32)) as f32"),
                "or" if is_bool => {
                    format!(
                        "if ({a}) != 0.0_f32 || ({b}) != 0.0_f32 {{ 1.0_f32 }} else {{ 0.0_f32 }}"
                    )
                }
                "or" => format!("((({a}) as i32) | (({b}) as i32)) as f32"),
                "xor" if is_bool => format!(
                    "if (({a}) != 0.0_f32) != (({b}) != 0.0_f32) {{ 1.0_f32 }} else {{ 0.0_f32 }}"
                ),
                "xor" => format!("((({a}) as i32) ^ (({b}) as i32)) as f32"),
                _ => format!("({a}).min({b})"),
            };
            writeln!(out, "    for i in 0..{res_len} {{")?;
            writeln!(out, "        {dst} = {expr};")?;
            writeln!(out, "    }}")?;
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
            let x = r_idx(module, plan, operand, "i", names, counter);
            let dst = r_idx(module, plan, res_val, "i", names, counter);
            let is_bool = matches!(
                module.values[res_val].ty.as_tensor().map(|t| &t.dtype),
                Some(DType::I1)
            );
            let expr = match op.name.name.as_str() {
                "exponential" => format!("({x}).exp()"),
                "tanh" => format!("({x}).tanh()"),
                "rsqrt" => format!("1.0_f32 / ({x}).sqrt()"),
                "sqrt" => format!("({x}).sqrt()"),
                "log" => format!("({x}).ln()"),
                "sine" => format!("({x}).sin()"),
                "cosine" => format!("({x}).cos()"),
                "abs" => format!("({x}).abs()"),
                "negate" => format!("-({x})"),
                "logistic" => format!("1.0_f32 / (1.0_f32 + (-({x})).exp())"),
                "round_nearest_even" => format!("({x}).round_ties_even()"),
                "floor" => format!("({x}).floor()"),
                "ceil" => format!("({x}).ceil()"),
                "not" if is_bool => {
                    format!("if ({x}) == 0.0_f32 {{ 1.0_f32 }} else {{ 0.0_f32 }}")
                }
                "not" => format!("(!(({x}) as i32)) as f32"),
                _ => x,
            };
            writeln!(out, "    for i in 0..{res_len} {{")?;
            writeln!(out, "        {dst} = {expr};")?;
            writeln!(out, "    }}")?;
        }
        StableHloOp::Convert { operand, result } => {
            let x = r_idx(module, plan, operand, "i", names, counter);
            let dst = r_idx(module, plan, res_val, "i", names, counter);
            let dst_dtype = module.values[result].ty.as_tensor().map(|t| &t.dtype);
            let expr = match dst_dtype {
                Some(DType::I1) => {
                    format!("if ({x}) != 0.0_f32 {{ 1.0_f32 }} else {{ 0.0_f32 }}")
                }
                Some(DType::I4) => format!("({x}).trunc().clamp(-8.0_f32, 7.0_f32)"),
                Some(DType::U4) => format!("({x}).trunc().clamp(0.0_f32, 15.0_f32)"),
                Some(DType::I8) => format!("({x}).trunc().clamp(-128.0_f32, 127.0_f32)"),
                Some(DType::U8) => format!("({x}).trunc().clamp(0.0_f32, 255.0_f32)"),
                Some(DType::I16) => format!("({x}).trunc().clamp(-32768.0_f32, 32767.0_f32)"),
                Some(DType::U16) => format!("({x}).trunc().clamp(0.0_f32, 65535.0_f32)"),
                Some(DType::I32) => {
                    format!("({x}).trunc().clamp(-2147483648.0_f32, 2147483520.0_f32)")
                }
                Some(DType::U32) => format!("({x}).trunc().clamp(0.0_f32, 4294967040.0_f32)"),
                _ => x,
            };
            writeln!(out, "    for i in 0..{res_len} {{")?;
            writeln!(out, "        {dst} = {expr};")?;
            writeln!(out, "    }}")?;
        }
        StableHloOp::Power { lhs, rhs, .. } => {
            let a = r_bcast_idx(module, plan, lhs, "i", res_len, names, counter);
            let b = r_bcast_idx(module, plan, rhs, "i", res_len, names, counter);
            let dst = r_idx(module, plan, res_val, "i", names, counter);
            writeln!(out, "    for i in 0..{res_len} {{")?;
            writeln!(out, "        {dst} = ({a}).powf({b});")?;
            writeln!(out, "    }}")?;
        }
        StableHloOp::Clamp {
            min, operand, max, ..
        } => {
            let mn_len = tensor_len(module, min).max(1);
            let mx_len = tensor_len(module, max).max(1);
            let lo = r_idx(module, plan, min, &format!("i % {mn_len}"), names, counter);
            let x = r_idx(module, plan, operand, "i", names, counter);
            let hi = r_idx(module, plan, max, &format!("i % {mx_len}"), names, counter);
            let dst = r_idx(module, plan, res_val, "i", names, counter);
            writeln!(out, "    for i in 0..{res_len} {{")?;
            writeln!(out, "        {dst} = ({x}).max({lo}).min({hi});")?;
            writeln!(out, "    }}")?;
        }
        StableHloOp::Gather {
            operand,
            start_indices,
            ..
        } => {
            let spec = crate::stablehlo::ResolvedGatherSpec::from_module_op(module, op)
                .map_err(|e| anyhow!("{e}"))?;
            if res_len == 0 {
                return Ok(());
            }
            if let Some((num_rows, row_width, num_idx)) = spec.is_contiguous_axis0_row_lookup() {
                let idx_e = r_idx(module, plan, start_indices, "k", names, counter);
                let tbl_e = r_idx(
                    module,
                    plan,
                    operand,
                    &format!("row * {row_width} + c"),
                    names,
                    counter,
                );
                let dst_e = r_idx(
                    module,
                    plan,
                    res_val,
                    &format!("k * {row_width} + c"),
                    names,
                    counter,
                );
                writeln!(out, "    for k in 0..{num_idx} {{")?;
                writeln!(
                    out,
                    "        let row = (({idx_e}).round() as isize)\
                     .clamp(0, {}) as usize;",
                    (num_rows as isize) - 1
                )?;
                writeln!(
                    out,
                    "        for c in 0..{row_width} {{ {dst_e} = {tbl_e}; }}"
                )?;
                writeln!(out, "    }}")?;
            } else {
                let tbl_len = tensor_len(module, operand);
                let idx_len = tensor_len(module, start_indices);
                if tbl_len == 0 {
                    bail!("stablehlo.gather: operand table cannot be empty for non-empty result");
                }
                if !spec.start_index_map.is_empty() && idx_len == 0 {
                    bail!("stablehlo.gather: start_indices cannot be empty");
                }
                let need_si = !spec.start_index_map.is_empty();
                let mut used_res_dims = vec![false; spec.result_shape.len()];
                if need_si {
                    for &rd in &spec.result_batch_dims {
                        used_res_dims[rd] = true;
                    }
                }
                for dim_plan in &spec.operand_dim_plans {
                    if let Some(rd) = dim_plan.batch_result_dim {
                        used_res_dims[rd] = true;
                    }
                    if let Some(rd) = dim_plan.offset_result_dim {
                        used_res_dims[rd] = true;
                    }
                }
                let has_op_contrib = spec.operand_dim_plans.iter().any(|p| {
                    p.batch_result_dim.is_some()
                        || p.start_index_pos.is_some()
                        || p.offset_result_dim.is_some()
                });
                writeln!(out, "    for i in 0..{res_len} {{")?;
                for (r, &used) in used_res_dims.iter().enumerate() {
                    if !used {
                        continue;
                    }
                    let stride = spec.result_strides[r];
                    let dim = spec.result_shape[r];
                    let expr = if stride == 1 && r == 0 {
                        "i".to_string()
                    } else if stride == 1 {
                        format!("i % {dim}")
                    } else if r == 0 {
                        format!("i / {stride}")
                    } else {
                        format!("(i / {stride}) % {dim}")
                    };
                    writeln!(out, "        let c_{r} = {expr};")?;
                }
                if need_si {
                    let mut si_terms = Vec::new();
                    for (&rd, &sd) in spec.result_batch_dims.iter().zip(spec.si_batch_dims.iter()) {
                        let s = spec.start_indices_strides[sd];
                        if s == 1 {
                            si_terms.push(format!("c_{rd}"));
                        } else {
                            si_terms.push(format!("c_{rd} * {s}"));
                        }
                    }
                    let si_base = if si_terms.is_empty() {
                        "0usize".to_string()
                    } else {
                        si_terms.join(" + ")
                    };
                    writeln!(out, "        let si_base: usize = {si_base};")?;
                }
                let ivd_stride = if spec.index_vector_dim == spec.start_indices_shape.len() {
                    0
                } else {
                    spec.start_indices_strides[spec.index_vector_dim]
                };
                if has_op_contrib {
                    writeln!(out, "        let mut op_idx: usize = 0;")?;
                } else {
                    writeln!(out, "        let op_idx: usize = 0;")?;
                }
                for (d, dim_plan) in spec.operand_dim_plans.iter().enumerate() {
                    let mut parts = Vec::new();
                    if let Some(rd) = dim_plan.batch_result_dim {
                        parts.push(format!("c_{rd}"));
                    }
                    if let Some((j, max_start)) = dim_plan.start_index_pos {
                        let off = j * ivd_stride;
                        let si_expr = if off == 0 {
                            "si_base".to_string()
                        } else {
                            format!("si_base + {off}")
                        };
                        let idx_e = r_idx(module, plan, start_indices, &si_expr, names, counter);
                        writeln!(
                            out,
                            "        let s_{j} = (({idx_e}).round() as isize)\
                             .clamp(0, {max_start}) as usize;"
                        )?;
                        parts.push(format!("s_{j}"));
                    }
                    if let Some(rd) = dim_plan.offset_result_dim {
                        parts.push(format!("c_{rd}"));
                    }
                    if !parts.is_empty() {
                        let coord = if parts.len() == 1 {
                            parts[0].clone()
                        } else {
                            format!("({})", parts.join(" + "))
                        };
                        let stride = spec.operand_strides[d];
                        if stride == 1 {
                            writeln!(out, "        op_idx += {coord};")?;
                        } else {
                            writeln!(out, "        op_idx += {coord} * {stride};")?;
                        }
                    }
                }
                let tbl_e = r_idx(module, plan, operand, "op_idx", names, counter);
                let dst_e = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "        {dst_e} = {tbl_e};")?;
                writeln!(out, "    }}")?;
            }
        }
        StableHloOp::Scatter {
            operand,
            scatter_indices,
            updates,
            ..
        } => {
            let dst_dims = module.values[operand]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len, 1]);
            let num_rows = (*dst_dims.first().unwrap_or(&1)).max(1);
            let row_width = (res_len / num_rows).max(1);
            let num_idx = tensor_len(module, scatter_indices).max(1);
            let src_e = r_idx(module, plan, operand, "i", names, counter);
            let dst_i = r_idx(module, plan, res_val, "i", names, counter);
            let idx_e = r_idx(module, plan, scatter_indices, "k", names, counter);
            let upd_e = r_idx(
                module,
                plan,
                updates,
                &format!("k * {row_width} + c"),
                names,
                counter,
            );
            let dst_rc = r_idx(
                module,
                plan,
                res_val,
                &format!("row * {row_width} + c"),
                names,
                counter,
            );
            writeln!(out, "    for i in 0..{res_len} {{ {dst_i} = {src_e}; }}")?;
            writeln!(out, "    for k in 0..{num_idx} {{")?;
            writeln!(
                out,
                "        let row = (({idx_e}).round() as isize)\
                 .clamp(0, {}) as usize;",
                (num_rows as isize) - 1
            )?;
            let kind = scatter_update_kind(module, op);
            let upd_stmt = match kind {
                "add" => format!("{dst_rc} += {upd_e};"),
                "mul" => format!("{dst_rc} *= {upd_e};"),
                "max" => format!("{dst_rc} = {dst_rc}.max({upd_e});"),
                "min" => format!("{dst_rc} = {dst_rc}.min({upd_e});"),
                _ => format!("{dst_rc} = {upd_e};"),
            };
            writeln!(out, "        for c in 0..{row_width} {{ {upd_stmt} }}")?;
            writeln!(out, "    }}")?;
        }
        StableHloOp::Transpose {
            operand,
            permutation,
            ..
        } => {
            let in_dims = module.values[operand]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            let out_dims = module.values[res_val]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            let rank = in_dims.len();
            if rank == 2 && permutation == vec![1, 0] {
                let (r, c) = (in_dims[0], in_dims[1]);
                let src = r_idx(
                    module,
                    plan,
                    operand,
                    &format!("r * {c} + c"),
                    names,
                    counter,
                );
                let dst = r_idx(
                    module,
                    plan,
                    res_val,
                    &format!("c * {r} + r"),
                    names,
                    counter,
                );
                writeln!(out, "    for r in 0..{r} {{")?;
                writeln!(out, "        for c in 0..{c} {{")?;
                writeln!(out, "            {dst} = {src};")?;
                writeln!(out, "        }}")?;
                writeln!(out, "    }}")?;
            } else if rank >= 2 && permutation.len() == rank && out_dims.len() == rank {
                let idx_expr = transpose_nd_index_expr(&in_dims, &out_dims, &permutation);
                let src = r_idx(module, plan, operand, &idx_expr, names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(out, "        {dst} = {src};")?;
                writeln!(out, "    }}")?;
            } else {
                let src = r_idx(module, plan, operand, "i", names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(out, "        {dst} = {src};")?;
                writeln!(out, "    }}")?;
            }
        }
        StableHloOp::BroadcastInDim {
            operand,
            broadcast_dimensions,
            ..
        } => {
            let idx_expr = broadcast_in_dim_index_expr(
                module,
                operand,
                res_val,
                res_len,
                &broadcast_dimensions,
            );
            let src = r_idx(module, plan, operand, &idx_expr, names, counter);
            let dst = r_idx(module, plan, res_val, "i", names, counter);
            writeln!(out, "    for i in 0..{res_len} {{")?;
            writeln!(out, "        {dst} = {src};")?;
            writeln!(out, "    }}")?;
        }
        StableHloOp::Reduce {
            inputs,
            init_values,
            dimensions,
            reducer_op,
            ..
        } => {
            let in_dims = module.values[inputs[0]]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_default();
            let in_len = tensor_len(module, inputs[0]);
            let inner = (in_len / res_len.max(1)).max(1);
            let init0 = r_idx(module, plan, init_values[0], "0", names, counter);
            let reduce_dim0 = in_dims.len() == 2 && dimensions.as_slice() == [0];
            let is_trailing = !dimensions.is_empty()
                && in_dims.len() >= dimensions.len()
                && dimensions
                    .iter()
                    .enumerate()
                    .all(|(i, &d)| d as usize == in_dims.len() - dimensions.len() + i);
            let (outer_k, src_idx) =
                if dimensions.is_empty() || in_dims.len() < 2 || reduce_dim0 || is_trailing {
                    let idx_s = if reduce_dim0 {
                        format!("k * {res_len} + o")
                    } else {
                        format!("o * {inner} + k")
                    };
                    (inner, idx_s)
                } else {
                    reduce_non_trailing_index_expr(&in_dims, &dimensions)
                };
            let src = r_idx(module, plan, inputs[0], &src_idx, names, counter);
            let dst = r_idx(module, plan, res_val, "o", names, counter);
            let red_op = reducer_op.as_deref().unwrap_or("add");
            let red_stmt = if red_op.contains("max") {
                format!("acc = acc.max({src});")
            } else if red_op.contains("min") {
                format!("acc = acc.min({src});")
            } else if red_op.contains("mul") {
                format!("acc *= {src};")
            } else {
                format!("acc += {src};")
            };
            writeln!(out, "    for o in 0..{res_len} {{")?;
            writeln!(out, "        let mut acc = {init0};")?;
            writeln!(out, "        for k in 0..{outer_k} {{")?;
            writeln!(out, "            {red_stmt}")?;
            writeln!(out, "        }}")?;
            writeln!(out, "        {dst} = acc;")?;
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
            ..
        } => {
            if inputs.len() != 1 || init_values.len() != 1 {
                bail!("stablehlo.reduce_window: requires exactly 1 input and 1 init_value");
            }
            let spec = ReduceWindowSpec {
                window_dimensions: &window_dimensions,
                window_strides: &window_strides,
                base_dilations: &base_dilations,
                window_dilations: &window_dilations,
                padding: &padding,
                reducer_op: reducer_op.as_deref(),
            };
            let rw_plan = reduce_window_plan(module, inputs[0], res_val, &spec)?;
            let init0 = r_idx(module, plan, init_values[0], "0", names, counter);
            let step_for = |reducer: ReduceWindowReducer, val_expr: &str| -> String {
                match reducer {
                    ReduceWindowReducer::Max => format!("acc = acc.max({val_expr});"),
                    ReduceWindowReducer::Min => format!("acc = acc.min({val_expr});"),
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
                    let src = r_idx(
                        module,
                        plan,
                        inputs[0],
                        &format!("(nc * {ih} + iy as usize) * {iw} + ix as usize"),
                        names,
                        counter,
                    );
                    let dst = r_idx(
                        module,
                        plan,
                        res_val,
                        &format!("(nc * {oh} + oy) * {ow} + ox"),
                        names,
                        counter,
                    );
                    let step_in = step_for(reducer, &src);
                    let step_pad = step_for(reducer, &init0);
                    writeln!(out, "    for nc in 0..{nc} {{")?;
                    writeln!(out, "        for oy in 0..{oh} {{")?;
                    writeln!(out, "            for ox in 0..{ow} {{")?;
                    writeln!(out, "                let mut acc = {init0};")?;
                    writeln!(out, "                for ky in 0..{kh} {{")?;
                    writeln!(
                        out,
                        "                    let iy = (oy * {sh} + ky * {dh}) as isize - ({ph});"
                    )?;
                    writeln!(out, "                    for kx in 0..{kw} {{")?;
                    writeln!(
                        out,
                        "                        \
                         let ix = (ox * {sw} + kx * {dw}) as isize - ({pw});"
                    )?;
                    writeln!(
                        out,
                        "                        if iy >= 0 && (iy as usize) < {ih} \
                         && ix >= 0 && (ix as usize) < {iw} {{ {step_in} }} else {{ {step_pad} }}"
                    )?;
                    writeln!(out, "                    }}")?;
                    writeln!(out, "                }}")?;
                    writeln!(out, "                {dst} = acc;")?;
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
                    let src = r_idx(module, plan, inputs[0], "in_idx", names, counter);
                    let dst = r_idx(module, plan, res_val, "o", names, counter);
                    let step_in = step_for(reducer, &src);
                    let step_pad = step_for(reducer, &init0);
                    writeln!(out, "    for o in 0..{res_len} {{")?;
                    writeln!(out, "        let mut acc = {init0};")?;
                    writeln!(out, "        for wk in 0..{win_total} {{")?;
                    writeln!(out, "            let mut in_idx = 0usize;")?;
                    writeln!(out, "            let mut in_bounds = true;")?;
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
                            "            if in_bounds {{ let oc = (o / {os}) % {od}; \
                             let wc = (wk / {ws}) % {wd}; \
                             let pos = (oc * {st} + wc * {wdil}) as isize - ({pl}); \
                             if pos < 0 || pos % {bd} != 0 {{ in_bounds = false; }} else {{ \
                             let ic = (pos / {bd}) as usize; \
                             if ic >= {id} {{ in_bounds = false; }} \
                             else {{ in_idx += ic * {ins}; }} }} }}"
                        )?;
                    }
                    writeln!(
                        out,
                        "            if in_bounds {{ {step_in} }} else {{ {step_pad} }}"
                    )?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "        {dst} = acc;")?;
                    writeln!(out, "    }}")?;
                }
            }
        }
        StableHloOp::DotGeneral {
            lhs,
            rhs,
            dimension_numbers: dims,
            ..
        } => match dot_general_plan(module, lhs, rhs, &dims) {
            DotGeneralPlan::Batched {
                batch_count,
                m,
                k,
                n,
                a_idx,
                b_idx,
                c_bs,
            } => {
                let a = r_idx(module, plan, lhs, &a_idx, names, counter);
                let b = r_idx(module, plan, rhs, &b_idx, names, counter);
                let dst = r_idx(
                    module,
                    plan,
                    res_val,
                    &format!("batch * {c_bs} + m * {n} + n"),
                    names,
                    counter,
                );
                writeln!(out, "    for batch in 0..{batch_count} {{")?;
                writeln!(out, "        for m in 0..{m} {{")?;
                writeln!(out, "            for n in 0..{n} {{")?;
                writeln!(out, "                let mut acc = 0.0_f32;")?;
                writeln!(
                    out,
                    "                for k in 0..{k} {{ acc += {a} * {b}; }}"
                )?;
                writeln!(out, "                {dst} = acc;")?;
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
                let a = r_idx(module, plan, lhs, &format!("k * {m} + m"), names, counter);
                let b = r_idx(module, plan, rhs, &b_idx, names, counter);
                let dst = r_idx(
                    module,
                    plan,
                    res_val,
                    &format!("m * {n} + n"),
                    names,
                    counter,
                );
                writeln!(out, "    for m in 0..{m} {{")?;
                writeln!(out, "        for n in 0..{n} {{")?;
                writeln!(out, "            let mut acc = 0.0_f32;")?;
                writeln!(out, "            for k in 0..{k} {{ acc += {a} * {b}; }}")?;
                writeln!(out, "            {dst} = acc;")?;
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
                let a = r_idx(module, plan, lhs, &format!("m * {k} + k"), names, counter);
                let b = r_idx(module, plan, rhs, &b_idx, names, counter);
                let dst = r_idx(
                    module,
                    plan,
                    res_val,
                    &format!("m * {n} + n"),
                    names,
                    counter,
                );
                if config.uses_openmp_parallel() {
                    writeln!(out, "    // [loop:parallel(collapse=2, schedule=static)]")?;
                }
                if config.l2_tile_size > 0 {
                    let l2 = config.l2_tile_size;
                    let l1 = config.tile_m.max(1);
                    writeln!(out, "    // [loop:l2_tile(L2={l2}, L1={l1})]")?;
                }
                if config.prefetch_distance > 0 {
                    let pd = config.prefetch_distance;
                    writeln!(out, "    // [loop:software_pipeline(prefetch_dist={pd})]")?;
                }
                match config.simd_isa {
                    SimdIsa::Avx2 => {
                        writeln!(
                            out,
                            "    // [simd:isa(avx2, intrinsic=\"_mm256_fmadd_ps\", width=8)]"
                        )?;
                    }
                    SimdIsa::Neon => {
                        writeln!(
                            out,
                            "    // [simd:isa(neon, intrinsic=\"vfmaq_f32\", width=4)]"
                        )?;
                    }
                    SimdIsa::Avx512 | SimdIsa::Sve | SimdIsa::Rvv | SimdIsa::WasmSimd128 => {
                        writeln!(
                            out,
                            "    // [simd:isa({}, intrinsic=\"{}\", width={})]",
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
                    writeln!(out, "    // [loop:split_k(splits={sk}, chunk={chunk})]")?;
                    writeln!(out, "    for m in 0..{m} {{")?;
                    writeln!(out, "        for n in 0..{n} {{")?;
                    writeln!(out, "            let mut acc_parts = [0.0_f32; {sk}];")?;
                    writeln!(out, "            for s in 0..{sk} {{")?;
                    writeln!(out, "                let k_start = (s * {chunk}).min({k});")?;
                    writeln!(
                        out,
                        "                let k_end = ((s + 1) * {chunk}).min({k});"
                    )?;
                    writeln!(out, "                for k in k_start..k_end {{")?;
                    writeln!(out, "                    acc_parts[s] += {a} * {b};")?;
                    writeln!(out, "                }}")?;
                    writeln!(out, "            }}")?;
                    writeln!(
                        out,
                        "            {dst} = acc_parts.iter().copied().sum::<f32>();"
                    )?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "    }}")?;
                } else if config.loop_skew {
                    let waves = (m + n).saturating_sub(1).max(1);
                    writeln!(out, "    // [loop:skew(wavefront=\"w = m + n\")]")?;
                    writeln!(out, "    for w in 0..{waves} {{")?;
                    writeln!(out, "        let m_min = w.saturating_sub({n} - 1);")?;
                    writeln!(out, "        let m_max = (w + 1).min({m});")?;
                    writeln!(out, "        for m in m_min..m_max {{")?;
                    writeln!(out, "            let n = w - m;")?;
                    writeln!(out, "            let mut acc = 0.0_f32;")?;
                    writeln!(out, "            for k in 0..{k} {{")?;
                    writeln!(out, "                acc += {a} * {b};")?;
                    writeln!(out, "            }}")?;
                    writeln!(out, "            {dst} = acc;")?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "    }}")?;
                } else if config.is_tiled() {
                    let (tm, tn, tk) = (config.tile_m, config.tile_n, config.tile_k);
                    let uk_plan = resolve_rust_simd_uk_plan(
                        module,
                        plan,
                        config,
                        (lhs, rhs, res_val),
                        res_len,
                        (m, k, n),
                        packed,
                        tn.min(n),
                        names,
                        counter,
                    );
                    if config.is_register_tiled() {
                        let (mr, nr) = (config.reg_tile_m, config.reg_tile_n);
                        writeln!(out, "    // [loop:unroll_and_jam(mr={mr}, nr={nr})]")?;
                    }
                    if config.double_buffer {
                        writeln!(
                            out,
                            "    // [loop:double_buffer(stages=2, ping_pong, tile_k={tk})]"
                        )?;
                    }
                    let m_tile_aligned = m.is_multiple_of(tm);
                    let n_tile_aligned = n.is_multiple_of(tn);
                    writeln!(out, "    for m0 in (0..{m}).step_by({tm}) {{")?;
                    writeln!(out, "        let m_end = (m0 + {tm}).min({m});")?;
                    writeln!(out, "        for n0 in (0..{n}).step_by({tn}) {{")?;
                    writeln!(out, "            let n_end = (n0 + {tn}).min({n});")?;
                    if config.double_buffer {
                        writeln!(out, "            let mut stage_a = [[0.0_f32; {tk}]; 2];")?;
                        writeln!(out, "            let mut stage = 0usize;")?;
                    }
                    if let Some(uk) = &uk_plan
                        && k > 0
                    {
                        writeln!(out, "            for k0 in (0..{k}).step_by({tk}) {{")?;
                        if config.double_buffer {
                            writeln!(out, "                let _ = &mut stage_a[stage];")?;
                            writeln!(out, "                stage ^= 1;")?;
                        }
                        let k_end_expr = if k.is_multiple_of(tk) {
                            format!("k0 + {tk}")
                        } else {
                            writeln!(out, "                let k_end = (k0 + {tk}).min({k});")?;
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
                        emit_rust_simd_uk_tile(
                            out,
                            uk,
                            (&dst, &a, &b),
                            (k, n),
                            ("m0", "m_end"),
                            ("n0", "n_end"),
                            ("k0", &k_end_expr, &k_len_expr),
                            "k0 == 0",
                            (m_aligned, n_uk_aligned, n_vec_aligned, can_4x),
                            "                ",
                        )?;
                        writeln!(out, "            }}")?;
                    } else {
                        writeln!(out, "            for m in m0..m_end {{")?;
                        writeln!(
                            out,
                            "                for n in n0..n_end {{ {dst} = 0.0_f32; }}"
                        )?;
                        writeln!(out, "            }}")?;
                        writeln!(out, "            for k0 in (0..{k}).step_by({tk}) {{")?;
                        if config.double_buffer {
                            writeln!(out, "                let _ = &mut stage_a[stage];")?;
                            writeln!(out, "                stage ^= 1;")?;
                        }
                        writeln!(out, "                let k_end = (k0 + {tk}).min({k});")?;
                        if config.is_register_tiled() {
                            let (mr, nr) = (config.reg_tile_m, config.reg_tile_n);
                            writeln!(
                                out,
                                "                let m_main = m0 + ((m_end - m0) / {mr}) * {mr};"
                            )?;
                            writeln!(
                                out,
                                "                let n_main = n0 + ((n_end - n0) / {nr}) * {nr};"
                            )?;
                            writeln!(
                                out,
                                "                for m in (m0..m_main).step_by({mr}) {{"
                            )?;
                            writeln!(
                                out,
                                "                    for n in (n0..n_main).step_by({nr}) {{"
                            )?;
                            writeln!(
                                out,
                                "                        let mut acc = [[0.0_f32; {nr}]; {mr}];"
                            )?;
                            for mi in 0..mr {
                                for nj in 0..nr {
                                    let dst_ij = r_idx(
                                        module,
                                        plan,
                                        res_val,
                                        &format!("(m + {mi}) * {n} + n + {nj}"),
                                        names,
                                        counter,
                                    );
                                    writeln!(
                                        out,
                                        "                        acc[{mi}][{nj}] = {dst_ij};"
                                    )?;
                                }
                            }
                            writeln!(out, "                        for k in k0..k_end {{")?;
                            for mi in 0..mr {
                                let a_mi = r_idx(
                                    module,
                                    plan,
                                    lhs,
                                    &format!("(m + {mi}) * {k} + k"),
                                    names,
                                    counter,
                                );
                                for nj in 0..nr {
                                    let b_nj_idx = if packed {
                                        format!("(n + {nj}) * {k} + k")
                                    } else {
                                        format!("k * {n} + n + {nj}")
                                    };
                                    let b_nj = r_idx(module, plan, rhs, &b_nj_idx, names, counter);
                                    writeln!(
                                        out,
                                        "                            \
                                         acc[{mi}][{nj}] += {a_mi} * {b_nj};"
                                    )?;
                                }
                            }
                            writeln!(out, "                        }}")?;
                            for mi in 0..mr {
                                for nj in 0..nr {
                                    let dst_ij = r_idx(
                                        module,
                                        plan,
                                        res_val,
                                        &format!("(m + {mi}) * {n} + n + {nj}"),
                                        names,
                                        counter,
                                    );
                                    writeln!(
                                        out,
                                        "                        {dst_ij} = acc[{mi}][{nj}];"
                                    )?;
                                }
                            }
                            writeln!(out, "                    }}")?;
                            writeln!(out, "                    for n in n_main..n_end {{")?;
                            for mi in 0..mr {
                                let a_mi = r_idx(
                                    module,
                                    plan,
                                    lhs,
                                    &format!("(m + {mi}) * {k} + k"),
                                    names,
                                    counter,
                                );
                                let dst_i = r_idx(
                                    module,
                                    plan,
                                    res_val,
                                    &format!("(m + {mi}) * {n} + n"),
                                    names,
                                    counter,
                                );
                                writeln!(
                                    out,
                                    "                        \
                                     for k in k0..k_end {{ {dst_i} += {a_mi} * {b}; }}"
                                )?;
                            }
                            writeln!(out, "                    }}")?;
                            writeln!(out, "                }}")?;
                            writeln!(out, "                for m in m_main..m_end {{")?;
                            writeln!(out, "                    for k in k0..k_end {{")?;
                            writeln!(out, "                        let a_s = {a};")?;
                            writeln!(
                                out,
                                "                        \
                                 for n in n0..n_end {{ {dst} += a_s * {b}; }}"
                            )?;
                            writeln!(out, "                    }}")?;
                            writeln!(out, "                }}")?;
                        } else {
                            writeln!(out, "                for m in m0..m_end {{")?;
                            writeln!(out, "                    for k in k0..k_end {{")?;
                            writeln!(out, "                        let a_s = {a};")?;
                            writeln!(
                                out,
                                "                        \
                                 for n in n0..n_end {{ {dst} += a_s * {b}; }}"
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
                    writeln!(out, "    // [loop:unroll_and_jam(mr={mr}, nr={nr})]")?;
                    if !try_emit_rust_simd_uk_full_gemm(
                        out,
                        module,
                        plan,
                        config,
                        (lhs, rhs, res_val),
                        res_len,
                        (&dst, &a, &b),
                        (m, k, n),
                        packed,
                        names,
                        counter,
                    )? {
                        let (m_main, n_main) = ((m / mr) * mr, (n / nr) * nr);
                        writeln!(out, "    for m0 in (0..{m_main}).step_by({mr}) {{")?;
                        writeln!(out, "        for n0 in (0..{n_main}).step_by({nr}) {{")?;
                        writeln!(out, "            let mut acc = [[0.0_f32; {nr}]; {mr}];")?;
                        writeln!(out, "            for k in 0..{k} {{")?;
                        for mi in 0..mr {
                            let a_mi = r_idx(
                                module,
                                plan,
                                lhs,
                                &format!("(m0 + {mi}) * {k} + k"),
                                names,
                                counter,
                            );
                            for nj in 0..nr {
                                let b_nj_idx = if packed {
                                    format!("(n0 + {nj}) * {k} + k")
                                } else {
                                    format!("k * {n} + n0 + {nj}")
                                };
                                let b_nj = r_idx(module, plan, rhs, &b_nj_idx, names, counter);
                                writeln!(
                                    out,
                                    "                acc[{mi}][{nj}] += {a_mi} * {b_nj};"
                                )?;
                            }
                        }
                        writeln!(out, "            }}")?;
                        for mi in 0..mr {
                            for nj in 0..nr {
                                let dst_ij = r_idx(
                                    module,
                                    plan,
                                    res_val,
                                    &format!("(m0 + {mi}) * {n} + n0 + {nj}"),
                                    names,
                                    counter,
                                );
                                writeln!(out, "            {dst_ij} = acc[{mi}][{nj}];")?;
                            }
                        }
                        writeln!(out, "        }}")?;
                        writeln!(out, "    }}")?;
                        if n_main < n {
                            writeln!(out, "    for m in 0..{m_main} {{")?;
                            writeln!(out, "        for n in {n_main}..{n} {{")?;
                            writeln!(out, "            let mut acc = 0.0_f32;")?;
                            writeln!(out, "            for k in 0..{k} {{ acc += {a} * {b}; }}")?;
                            writeln!(out, "            {dst} = acc;")?;
                            writeln!(out, "        }}")?;
                            writeln!(out, "    }}")?;
                        }
                        if m_main < m {
                            writeln!(out, "    for m in {m_main}..{m} {{")?;
                            writeln!(out, "        for n in 0..{n} {{")?;
                            writeln!(out, "            let mut acc = 0.0_f32;")?;
                            writeln!(out, "            for k in 0..{k} {{ acc += {a} * {b}; }}")?;
                            writeln!(out, "            {dst} = acc;")?;
                            writeln!(out, "        }}")?;
                            writeln!(out, "    }}")?;
                        }
                    }
                } else if config.loop_order == GemmLoopOrder::Mkn {
                    writeln!(
                        out,
                        "    // [loop:interchange(MKN)] Broadcast-A row-streaming"
                    )?;
                    writeln!(out, "    for m in 0..{m} {{")?;
                    writeln!(out, "        for n in 0..{n} {{ {dst} = 0.0_f32; }}")?;
                    writeln!(out, "        for k in 0..{k} {{")?;
                    writeln!(out, "            let a_val = {a};")?;
                    if config.vectorize {
                        writeln!(
                            out,
                            "            // [simd:vectorize(width={})]",
                            config.simd_width
                        )?;
                    }
                    writeln!(
                        out,
                        "            for n in 0..{n} {{ {dst} += a_val * {b}; }}"
                    )?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "    }}")?;
                } else if config.loop_order == GemmLoopOrder::Nkm {
                    writeln!(out, "    // [loop:interchange(NKM)] Column-stationary")?;
                    writeln!(out, "    for n in 0..{n} {{")?;
                    writeln!(out, "        for m in 0..{m} {{ {dst} = 0.0_f32; }}")?;
                    writeln!(out, "        for k in 0..{k} {{")?;
                    writeln!(out, "            for m in 0..{m} {{ {dst} += {a} * {b}; }}")?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "    }}")?;
                } else if config.unroll_factor > 1 {
                    let uf = config.unroll_factor;
                    let k_main = (k / uf) * uf;
                    writeln!(out, "    // [loop:unroll(factor={uf})]")?;
                    writeln!(out, "    for m in 0..{m} {{")?;
                    writeln!(out, "        for n in 0..{n} {{")?;
                    writeln!(out, "            let mut acc = 0.0_f32;")?;
                    writeln!(
                        out,
                        "            for k_base in (0..{k_main}).step_by({uf}) {{"
                    )?;
                    for u in 0..uf {
                        let a_u = r_idx(
                            module,
                            plan,
                            lhs,
                            &format!("m * {k} + k_base + {u}"),
                            names,
                            counter,
                        );
                        let b_u_idx = if packed {
                            format!("n * {k} + k_base + {u}")
                        } else {
                            format!("(k_base + {u}) * {n} + n")
                        };
                        let b_u = r_idx(module, plan, rhs, &b_u_idx, names, counter);
                        writeln!(out, "                acc += {a_u} * {b_u};")?;
                    }
                    writeln!(out, "            }}")?;
                    writeln!(
                        out,
                        "            for k in {k_main}..{k} {{ acc += {a} * {b}; }}"
                    )?;
                    writeln!(out, "            {dst} = acc;")?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "    }}")?;
                } else {
                    if config.vectorize {
                        writeln!(out, "    // [simd:vectorize(width={})]", config.simd_width)?;
                    }
                    if try_emit_rust_simd_uk_full_gemm(
                        out,
                        module,
                        plan,
                        config,
                        (lhs, rhs, res_val),
                        res_len,
                        (&dst, &a, &b),
                        (m, k, n),
                        packed,
                        names,
                        counter,
                    )? {
                    } else if let Some(simd) = resolve_rust_simd_mkn_plan(
                        module,
                        plan,
                        config,
                        rhs,
                        res_val,
                        res_len,
                        (m, k, n),
                        packed,
                        n,
                        names,
                        counter,
                    ) {
                        let n_vec = (n / simd.lanes) * simd.lanes;
                        let n_vec_s = n_vec.to_string();
                        let n_s = n.to_string();
                        writeln!(out, "    for m in 0..{m} {{")?;
                        writeln!(out, "        for n in 0..{n} {{ {dst} = 0.0_f32; }}")?;
                        writeln!(out, "        for k in 0..{k} {{")?;
                        writeln!(out, "            let a_s = {a};")?;
                        emit_rust_simd_mkn_inner(
                            out,
                            &simd,
                            n,
                            (&dst, &b),
                            "            ",
                            "n0",
                            ("0", &n_vec_s, &n_s),
                            n_vec < n,
                        )?;
                        writeln!(out, "        }}")?;
                        writeln!(out, "    }}")?;
                    } else {
                        writeln!(out, "    for m in 0..{m} {{")?;
                        writeln!(out, "        for n in 0..{n} {{")?;
                        writeln!(out, "            let mut acc = 0.0_f32;")?;
                        writeln!(out, "            for k in 0..{k} {{")?;
                        if config.simd_isa != SimdIsa::Scalar {
                            writeln!(out, "                acc = ({a}).mul_add({b}, acc);")?;
                        } else {
                            writeln!(out, "                acc += {a} * {b};")?;
                        }
                        writeln!(out, "            }}")?;
                        writeln!(out, "            {dst} = acc;")?;
                        writeln!(out, "        }}")?;
                        writeln!(out, "    }}")?;
                    }
                }
            }
        },
        StableHloOp::Composite { name, inputs, .. } => {
            if name == "castforge.fused_add_max" && inputs.len() == 3 {
                let a = r_idx(module, plan, inputs[0], "i", names, counter);
                let b = r_idx(module, plan, inputs[1], "i", names, counter);
                let c = r_idx(module, plan, inputs[2], "i", names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(out, "        {dst} = ({a} + {b}).max({c});")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_matmul_epilogue" && inputs.len() >= 3 {
                let packed = op
                    .attributes
                    .get("packed_rhs")
                    .is_some_and(|a| matches!(a, Attribute::Bool(true)));
                let (m, k, n) = matmul_dims_ex(module, inputs[0], inputs[1], packed);
                let b_idx = packed_rhs_index_expr(packed, k, n);
                let a = r_idx(
                    module,
                    plan,
                    inputs[0],
                    &format!("m * {k} + k"),
                    names,
                    counter,
                );
                let b = r_idx(module, plan, inputs[1], &b_idx, names, counter);
                let bias_len = tensor_len(module, inputs[2]).max(1);
                let bias_idx_str = if bias_len <= n {
                    format!("n % {bias_len}")
                } else {
                    "idx".to_string()
                };
                let bias = r_idx(module, plan, inputs[2], &bias_idx_str, names, counter);
                let dst = r_idx(module, plan, res_val, "idx", names, counter);
                let MatmulEpilogue {
                    base: base_ep,
                    has_residual: has_res,
                } = parse_matmul_epilogue(op);
                writeln!(out, "    for m in 0..{m} {{")?;
                writeln!(out, "        for n in 0..{n} {{")?;
                writeln!(out, "            let mut acc = 0.0_f32;")?;
                writeln!(out, "            for k in 0..{k} {{")?;
                writeln!(out, "                acc += {a} * {b};")?;
                writeln!(out, "            }}")?;
                writeln!(out, "            let idx = m * {n} + n;")?;
                writeln!(out, "            let val = acc + {bias};")?;
                match base_ep {
                    "bias_relu" | "relu" if inputs.len() >= 4 => {
                        let z =
                            r_bcast_idx(module, plan, inputs[3], "idx", res_len, names, counter);
                        writeln!(out, "            let act = val.max({z});")?;
                    }
                    "bias_tanh" | "tanh" => {
                        writeln!(out, "            let act = val.tanh();")?;
                    }
                    "bias_silu" | "silu" => {
                        writeln!(out, "            let act = val / (1.0_f32 + (-val).exp());")?;
                    }
                    "bias_gelu" | "gelu" => {
                        writeln!(
                            out,
                            "            let act = 0.5_f32 * val * \
                             (1.0_f32 + (0.79788456_f32 * \
                             (val + 0.044715_f32 * val * val * val)).tanh());"
                        )?;
                    }
                    "bias_scale" if inputs.len() >= 4 => {
                        let s =
                            r_bcast_idx(module, plan, inputs[3], "idx", res_len, names, counter);
                        writeln!(out, "            let act = val * ({s});")?;
                    }
                    _ => {
                        writeln!(out, "            let act = val;")?;
                    }
                }
                if has_res && let Some(&res_id) = inputs.last() {
                    let r = r_bcast_idx(module, plan, res_id, "idx", res_len, names, counter);
                    writeln!(out, "            {dst} = act + ({r});")?;
                } else {
                    writeln!(out, "            {dst} = act;")?;
                }
                writeln!(out, "        }}")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_softmax" && !inputs.is_empty() {
                emit_rust_rowwise_softmax(
                    module, plan, inputs[0], res_val, res_len, false, names, counter, out,
                )?;
            } else if name == "castforge.fused_rmsnorm" && !inputs.is_empty() {
                let (rows, cols, eps) = norm_params(module, op, res_val, res_len);
                let src = r_idx(
                    module,
                    plan,
                    inputs[0],
                    &format!("r * {cols} + c"),
                    names,
                    counter,
                );
                let dst = r_idx(
                    module,
                    plan,
                    res_val,
                    &format!("r * {cols} + c"),
                    names,
                    counter,
                );
                writeln!(out, "    for r in 0..{rows} {{")?;
                writeln!(out, "        let mut sq = 0.0_f32;")?;
                writeln!(out, "        for c in 0..{cols} {{")?;
                writeln!(out, "            let v = {src};")?;
                writeln!(out, "            sq += v * v;")?;
                writeln!(out, "        }}")?;
                let eps_s = format_rust_f32(eps);
                writeln!(
                    out,
                    "        let inv = 1.0_f32 / (sq / {cols}.0_f32 + {eps_s}).sqrt();"
                )?;
                writeln!(out, "        for c in 0..{cols} {{")?;
                if let Some(&w_id) = inputs.get(1) {
                    let w_len = tensor_len(module, w_id).max(1);
                    let w_idx_s = if w_len <= cols {
                        format!("c % {w_len}")
                    } else {
                        format!("r * {cols} + c")
                    };
                    let w = r_idx(module, plan, w_id, &w_idx_s, names, counter);
                    writeln!(out, "            {dst} = ({src}) * inv * ({w});")?;
                } else {
                    writeln!(out, "            {dst} = ({src}) * inv;")?;
                }
                writeln!(out, "        }}")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_swiglu" && inputs.len() >= 2 {
                let gate = r_idx(module, plan, inputs[0], "i", names, counter);
                let up = r_idx(module, plan, inputs[1], "i", names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(out, "        let g = {gate};")?;
                writeln!(
                    out,
                    "        {dst} = (g / (1.0_f32 + (-g).exp())) * ({up});"
                )?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_rope" && inputs.len() >= 3 {
                let dims = module.values[res_val]
                    .ty
                    .as_tensor()
                    .map(tensor_shape_dims)
                    .unwrap_or_else(|| vec![1, res_len]);
                let cols = *dims.last().unwrap_or(&res_len).max(&2);
                let rows = (res_len / cols).max(1);
                let half = cols / 2;
                let x_cur = r_idx(module, plan, inputs[0], "idx", names, counter);
                let x_hi = r_idx(
                    module,
                    plan,
                    inputs[0],
                    &format!("idx + {half}"),
                    names,
                    counter,
                );
                let x_lo = r_idx(
                    module,
                    plan,
                    inputs[0],
                    &format!("idx - {half}"),
                    names,
                    counter,
                );
                let c_cur = r_idx(module, plan, inputs[1], "idx", names, counter);
                let s_cur = r_idx(module, plan, inputs[2], "idx", names, counter);
                let dst = r_idx(module, plan, res_val, "idx", names, counter);
                if config.collapse_loops {
                    writeln!(out, "    // [loop:coalesce(2D->1D, len={res_len})]")?;
                    writeln!(out, "    for idx in 0..{res_len} {{")?;
                    writeln!(out, "        let c = idx % {cols};")?;
                    writeln!(
                        out,
                        "        let rot = if c < {half} {{ -{x_hi} }} else {{ {x_lo} }};"
                    )?;
                    writeln!(out, "        {dst} = {x_cur} * {c_cur} + rot * {s_cur};")?;
                    writeln!(out, "    }}")?;
                } else {
                    writeln!(out, "    for r in 0..{rows} {{")?;
                    writeln!(out, "        for c in 0..{cols} {{")?;
                    writeln!(out, "            let idx = r * {cols} + c;")?;
                    writeln!(
                        out,
                        "            let rot = if c < {half} {{ -{x_hi} }} else {{ {x_lo} }};"
                    )?;
                    writeln!(
                        out,
                        "            {dst} = {x_cur} * {c_cur} + rot * {s_cur};"
                    )?;
                    writeln!(out, "        }}")?;
                    writeln!(out, "    }}")?;
                }
            } else if name == "castforge.fused_attention" && inputs.len() >= 3 {
                emit_rust_fused_attention(
                    module, plan, op, inputs[0], inputs[1], inputs[2], res_val, names, counter, out,
                )?;
            } else if name == "castforge.fused_loop_chain" {
                let steps_str = op
                    .attributes
                    .get("steps")
                    .and_then(|a| a.as_str())
                    .unwrap_or("");
                emit_rust_fused_loop_chain(
                    module, plan, &inputs, res_val, res_len, steps_str, names, counter, out,
                )?;
            } else if name == "castforge.fused_qmatmul" && inputs.len() >= 2 {
                emit_rust_qmatmul(module, plan, op, &inputs, res_val, names, counter, out)?;
            } else if name == "castforge.fused_residual_rmsnorm" && inputs.len() >= 2 {
                emit_rust_residual_rmsnorm(
                    module, plan, op, &inputs, res_val, res_len, names, counter, out,
                )?;
            } else if name == "castforge.fused_layernorm" && !inputs.is_empty() {
                emit_rust_layernorm(
                    module, plan, op, &inputs, res_val, res_len, names, counter, out,
                )?;
            } else if name == "castforge.fused_gelu" && !inputs.is_empty() {
                let src = r_idx(module, plan, inputs[0], "i", names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(out, "        let xv = {src};")?;
                writeln!(
                    out,
                    "        {dst} = 0.5_f32 * xv * \
                     (1.0_f32 + (0.79788456_f32 * (xv + 0.044715_f32 * xv * xv * xv)).tanh());"
                )?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_geglu" && inputs.len() >= 2 {
                let gate = r_idx(module, plan, inputs[0], "i", names, counter);
                let up = r_idx(module, plan, inputs[1], "i", names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(out, "        let g = {gate};")?;
                writeln!(
                    out,
                    "        let gelu_g = 0.5_f32 * g * \
                     (1.0_f32 + (0.79788456_f32 * (g + 0.044715_f32 * g * g * g)).tanh());"
                )?;
                writeln!(out, "        {dst} = gelu_g * ({up});")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_gated_mlp" && inputs.len() >= 2 {
                emit_rust_gated_mlp(
                    module, plan, op, inputs[0], inputs[1], res_val, res_len, names, counter, out,
                )?;
            } else if name == "castforge.fused_map_reduce" && inputs.len() >= 2 {
                let in_len = tensor_len(module, inputs[0]);
                let inner = (in_len / res_len.max(1)).max(1);
                let init0 = r_idx(module, plan, inputs[1], "0", names, counter);
                let src = r_idx(
                    module,
                    plan,
                    inputs[0],
                    &format!("o * {inner} + k"),
                    names,
                    counter,
                );
                let dst = r_idx(module, plan, res_val, "o", names, counter);
                let map_op = op
                    .attributes
                    .get("map_op")
                    .and_then(|a| a.as_str())
                    .unwrap_or("exponential");
                let map_expr = match map_op {
                    "square" => format!("({src}) * ({src})"),
                    "exponential" => format!("({src}).exp()"),
                    "tanh" => format!("({src}).tanh()"),
                    "rsqrt" => format!("1.0_f32 / ({src}).sqrt()"),
                    _ => src,
                };
                writeln!(out, "    for o in 0..{res_len} {{")?;
                writeln!(out, "        let mut acc = {init0};")?;
                writeln!(out, "        for k in 0..{inner} {{ acc += {map_expr}; }}")?;
                writeln!(out, "        {dst} = acc;")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_log_softmax" && !inputs.is_empty() {
                emit_rust_rowwise_softmax(
                    module, plan, inputs[0], res_val, res_len, true, names, counter, out,
                )?;
            } else if name == "castforge.im2col" && !inputs.is_empty() {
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
                let src = r_idx(
                    module,
                    plan,
                    inputs[0],
                    &format!("((b * {h} + ih as usize) * {w} + iw as usize) * {c} + ci"),
                    names,
                    counter,
                );
                let dst = r_idx(
                    module,
                    plan,
                    res_val,
                    &format!("row * {k_dim} + col"),
                    names,
                    counter,
                );
                writeln!(out, "    for b in 0..{n} {{")?;
                writeln!(out, "        for y in 0..{oh} {{")?;
                writeln!(out, "            for ox in 0..{ow} {{")?;
                writeln!(out, "                let row = (b * {oh} + y) * {ow} + ox;")?;
                writeln!(out, "                for r in 0..{kh} {{")?;
                writeln!(out, "                    for s in 0..{kw} {{")?;
                writeln!(
                    out,
                    "                        let ih = (y * {sh} + r) as isize - {ph};"
                )?;
                writeln!(
                    out,
                    "                        let iw = (ox * {sw} + s) as isize - {pw};"
                )?;
                writeln!(
                    out,
                    "                        let valid = ih >= 0 && (ih as usize) < {h} \
                     && iw >= 0 && (iw as usize) < {w};"
                )?;
                writeln!(out, "                        for ci in 0..{c} {{")?;
                writeln!(
                    out,
                    "                            let col = (r * {kw} + s) * {c} + ci;"
                )?;
                writeln!(
                    out,
                    "                            {dst} = if valid {{ {src} }} else {{ 0.0 }};"
                )?;
                writeln!(out, "                        }}")?;
                writeln!(out, "                    }}")?;
                writeln!(out, "                }}")?;
                writeln!(out, "            }}")?;
                writeln!(out, "        }}")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fma" && inputs.len() >= 3 {
                let a = r_idx(module, plan, inputs[0], "i", names, counter);
                let b = r_idx(module, plan, inputs[1], "i", names, counter);
                let c = r_idx(module, plan, inputs[2], "i", names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(out, "        {dst} = ({a}).mul_add({b}, {c});")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.fused_moe" && inputs.len() >= 5 {
                let (m, k, n) = matmul_dims_ex(module, inputs[0], inputs[1], false);
                let x = r_idx(
                    module,
                    plan,
                    inputs[0],
                    &format!("m * {k} + k"),
                    names,
                    counter,
                );
                let w0 = r_idx(
                    module,
                    plan,
                    inputs[1],
                    &format!("k * {n} + n"),
                    names,
                    counter,
                );
                let w1 = r_idx(
                    module,
                    plan,
                    inputs[2],
                    &format!("k * {n} + n"),
                    names,
                    counter,
                );
                let g0 = r_idx(module, plan, inputs[3], "idx", names, counter);
                let g1 = r_idx(module, plan, inputs[4], "idx", names, counter);
                let dst = r_idx(module, plan, res_val, "idx", names, counter);
                writeln!(out, "    // [moe:fused_routed_experts(num_experts=2)]")?;
                writeln!(out, "    for m in 0..{m} {{")?;
                writeln!(out, "        for n in 0..{n} {{")?;
                writeln!(
                    out,
                    "            let (mut acc0, mut acc1) = (0.0_f32, 0.0_f32);"
                )?;
                writeln!(out, "            for k in 0..{k} {{")?;
                writeln!(out, "                let xv = {x};")?;
                writeln!(out, "                acc0 += xv * {w0};")?;
                writeln!(out, "                acc1 += xv * {w1};")?;
                writeln!(out, "            }}")?;
                writeln!(out, "            let idx = m * {n} + n;")?;
                writeln!(out, "            {dst} = acc0 * {g0} + acc1 * {g1};")?;
                writeln!(out, "        }}")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.static_quantize" && !inputs.is_empty() {
                let sc = match op.attributes.get("scale") {
                    Some(Attribute::Float(f)) if *f > 0.0 => *f as f32,
                    _ => 1.0 / 127.0,
                };
                let bits = match op.attributes.get("bits") {
                    Some(Attribute::Int(b)) => *b,
                    _ => 8,
                };
                let qmax = if bits == 4 { 7.0_f32 } else { 127.0_f32 };
                let src = r_idx(module, plan, inputs[0], "i", names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                let sc_s = format_rust_f32(sc);
                let qmax_s = format_rust_f32(qmax);
                writeln!(out, "    // [quant:w{bits}a{bits}_static(scale={sc:?})]")?;
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(
                    out,
                    "        {dst} = (({src}) / {sc_s}).round()\
                     .max(-{qmax_s}).min({qmax_s}) * {sc_s};"
                )?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.stream_wait" && !inputs.is_empty() {
                let ws = match op.attributes.get("wait_stream") {
                    Some(Attribute::Int(s)) => *s,
                    _ => 1,
                };
                let ts = match op.attributes.get("target_stream") {
                    Some(Attribute::Int(s)) => *s,
                    _ => 0,
                };
                let src = r_idx(module, plan, inputs[0], "i", names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(
                    out,
                    "    // [stream:wait(wait_stream={ws}, target_stream={ts})]"
                )?;
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(out, "        {dst} = {src};")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.nan_guard" && !inputs.is_empty() {
                let cmax = match op.attributes.get("clamp_max") {
                    Some(Attribute::Float(f)) if *f > 0.0 => *f as f32,
                    _ => 65504.0_f32,
                };
                let src = r_idx(module, plan, inputs[0], "i", names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    // [sanitize:nan_guard(clamp_max={cmax:.1})]")?;
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(out, "        let v = {src};")?;
                writeln!(
                    out,
                    "        {dst} = if v.is_nan() {{ 0.0_f32 }} \
                     else {{ v.clamp(-{cmax:.1}_f32, {cmax:.1}_f32) }};"
                )?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.host_offload" && !inputs.is_empty() {
                let bytes = match op.attributes.get("bytes") {
                    Some(Attribute::Int(b)) => *b,
                    _ => (res_len * 4) as i64,
                };
                let dist = match op.attributes.get("distance") {
                    Some(Attribute::Int(d)) => *d,
                    _ => 1,
                };
                let src = r_idx(module, plan, inputs[0], "i", names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(
                    out,
                    "    // [offload:d2h_h2d_pinned(bytes={bytes}, distance={dist})]"
                )?;
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(out, "        {dst} = {src};")?;
                writeln!(out, "    }}")?;
            } else if name == "castforge.profile_region" && !inputs.is_empty() {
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
                let src = r_idx(module, plan, inputs[0], "i", names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    // [profile:region(id={pid}, label=\"{label}\")]")?;
                writeln!(out, "    let _ = std::hint::black_box(\"{label}\");")?;
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(out, "        {dst} = {src};")?;
                writeln!(out, "    }}")?;
            } else if matches!(
                name.as_str(),
                "castforge.kv_cache_update" | "castforge.stream_wait" | "castforge.all_reduce"
            ) && !inputs.is_empty()
            {
                let src = r_idx(module, plan, inputs[0], "i", names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(out, "        {dst} = {src};")?;
                writeln!(out, "    }}")?;
            } else {
                bail!("Unsupported composite `{name}` in Rust codegen");
            }
        }
        StableHloOp::Compare {
            lhs,
            rhs,
            direction,
            ..
        } => {
            let a = r_bcast_idx(module, plan, lhs, "i", res_len, names, counter);
            let b = r_bcast_idx(module, plan, rhs, "i", res_len, names, counter);
            let dst = r_idx(module, plan, res_val, "i", names, counter);
            let cmp_op = match direction.as_str() {
                "EQ" => "==",
                "NE" => "!=",
                "LT" => "<",
                "LE" => "<=",
                "GT" => ">",
                "GE" => ">=",
                _ => "==",
            };
            writeln!(out, "    for i in 0..{res_len} {{")?;
            writeln!(
                out,
                "        {dst} = if ({a}) {cmp_op} ({b}) {{ 1.0_f32 }} else {{ 0.0_f32 }};"
            )?;
            writeln!(out, "    }}")?;
        }
        StableHloOp::Select {
            pred,
            on_true,
            on_false,
            ..
        } => {
            let p = r_bcast_idx(module, plan, pred, "i", res_len, names, counter);
            let t = r_bcast_idx(module, plan, on_true, "i", res_len, names, counter);
            let f = r_bcast_idx(module, plan, on_false, "i", res_len, names, counter);
            let dst = r_idx(module, plan, res_val, "i", names, counter);
            writeln!(out, "    for i in 0..{res_len} {{")?;
            writeln!(
                out,
                "        {dst} = if ({p}) != 0.0_f32 {{ {t} }} else {{ {f} }};"
            )?;
            writeln!(out, "    }}")?;
        }
        StableHloOp::Iota { iota_dimension, .. } => {
            let dims = module.values[res_val]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            let d = (iota_dimension.max(0) as usize).min(dims.len().saturating_sub(1));
            let dim_size = (*dims.get(d).unwrap_or(&res_len)).max(1);
            let inner: usize = dims.iter().skip(d + 1).product::<usize>().max(1);
            let dst = r_idx(module, plan, res_val, "i", names, counter);
            writeln!(out, "    for i in 0..{res_len} {{")?;
            writeln!(out, "        {dst} = ((i / {inner}) % {dim_size}) as f32;")?;
            writeln!(out, "    }}")?;
        }
        StableHloOp::Slice {
            operand,
            start_indices,
            strides,
            ..
        } => match slice_plan(module, operand, res_val, res_len, &start_indices, &strides) {
            SlicePlan::TwoD {
                s0,
                s1,
                st0,
                st1,
                in_c,
                out_r,
                out_c,
            } => {
                let src = r_idx(
                    module,
                    plan,
                    operand,
                    &format!("({s0} + r * {st0}) * {in_c} + ({s1} + c * {st1})"),
                    names,
                    counter,
                );
                let dst = r_idx(
                    module,
                    plan,
                    res_val,
                    &format!("r * {out_c} + c"),
                    names,
                    counter,
                );
                writeln!(out, "    for r in 0..{out_r} {{")?;
                writeln!(out, "        for c in 0..{out_c} {{ {dst} = {src}; }}")?;
                writeln!(out, "    }}")?;
            }
            SlicePlan::OneD { x_len, s0, st0 } => {
                let src = r_idx(
                    module,
                    plan,
                    operand,
                    &format!("({s0} + i * {st0}) % {x_len}"),
                    names,
                    counter,
                );
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    for i in 0..{res_len} {{ {dst} = {src}; }}")?;
            }
        },
        StableHloOp::DynamicSlice {
            operand,
            start_indices,
            ..
        } => {
            let in_len = tensor_len(module, operand).max(1);
            let max_start = in_len.saturating_sub(res_len);
            let start_expr = if let Some(&s_id) = start_indices.first() {
                let s0 = r_idx(module, plan, s_id, "0", names, counter);
                format!("(({s0}).round() as isize).clamp(0, {max_start}) as usize")
            } else {
                "0usize".to_string()
            };
            let src = r_idx(module, plan, operand, "(start_off + i)", names, counter);
            let dst = r_idx(module, plan, res_val, "i", names, counter);
            writeln!(out, "    let start_off = {start_expr};")?;
            writeln!(out, "    for i in 0..{res_len} {{ {dst} = {src}; }}")?;
        }
        StableHloOp::DynamicUpdateSlice {
            operand,
            update,
            start_indices,
            ..
        } => {
            let upd_len = tensor_len(module, update).min(res_len);
            let max_start = res_len.saturating_sub(upd_len);
            let start_expr = if let Some(&s_id) = start_indices.first() {
                let s0 = r_idx(module, plan, s_id, "0", names, counter);
                format!("(({s0}).round() as isize).clamp(0, {max_start}) as usize")
            } else {
                "0usize".to_string()
            };
            let src = r_idx(module, plan, operand, "i", names, counter);
            let dst_i = r_idx(module, plan, res_val, "i", names, counter);
            let upd = r_idx(module, plan, update, "u", names, counter);
            let dst_u = r_idx(module, plan, res_val, "(start_off + u)", names, counter);
            writeln!(out, "    for i in 0..{res_len} {{ {dst_i} = {src}; }}")?;
            writeln!(out, "    let start_off = {start_expr};")?;
            writeln!(out, "    for u in 0..{upd_len} {{ {dst_u} = {upd}; }}")?;
        }
        StableHloOp::Pad {
            operand,
            padding_value,
            edge_padding_low,
            interior_padding,
            ..
        } => {
            let in_len = tensor_len(module, operand);
            let raw_in = module.values[operand]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![in_len]);
            let raw_out = module.values[res_val]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![res_len]);
            let (in_dims, out_dims) = if !raw_in.is_empty() && raw_in.len() == raw_out.len() {
                (raw_in, raw_out)
            } else {
                (vec![in_len.max(1)], vec![res_len.max(1)])
            };
            let in_strides = compute_strides(&in_dims);
            let out_strides = compute_strides(&out_dims);
            let pv = r_idx(module, plan, padding_value, "0", names, counter);
            let dst_i = r_idx(module, plan, res_val, "i", names, counter);
            let src = r_idx(module, plan, operand, "k", names, counter);
            let dst_k = r_idx(module, plan, res_val, "pad_dst", names, counter);
            writeln!(out, "    for i in 0..{res_len} {{ {dst_i} = {pv}; }}")?;
            writeln!(out, "    for k in 0..{in_len} {{")?;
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
                    "        let dc_{d} = {lo}_isize + (((k / {in_s}) % {}) as isize) * {step};",
                    in_d.max(1)
                )?;
                conds.push(format!("dc_{d} >= 0 && (dc_{d} as usize) < {out_d}"));
                offs.push(format!("(dc_{d} as usize) * {out_s}"));
            }
            let cond_s = conds.join(" && ");
            let off_s = offs.join(" + ");
            writeln!(out, "        if {cond_s} {{")?;
            writeln!(out, "            let pad_dst = {off_s};")?;
            writeln!(out, "            {dst_k} = {src};")?;
            writeln!(out, "        }}")?;
            writeln!(out, "    }}")?;
        }
        StableHloOp::Concatenate {
            inputs, dimension, ..
        } => {
            let cat_plan = concatenate_plan(module, &inputs, res_val, res_len, dimension);
            let outer = cat_plan.outer;
            let out_cat_stride = cat_plan.out_cat_stride;
            for ConcatenateInput {
                value: inp,
                chunk,
                cat_offset,
            } in cat_plan.inputs
            {
                let src = r_idx(
                    module,
                    plan,
                    inp,
                    &format!("o * {chunk} + c"),
                    names,
                    counter,
                );
                let dst = r_idx(
                    module,
                    plan,
                    res_val,
                    &format!("o * {out_cat_stride} + {cat_offset} + c"),
                    names,
                    counter,
                );
                writeln!(out, "    for o in 0..{outer} {{")?;
                writeln!(out, "        for c in 0..{chunk} {{ {dst} = {src}; }}")?;
                writeln!(out, "    }}")?;
            }
        }
        StableHloOp::Convolution { lhs, rhs, .. } => {
            let in_dims = module.values[lhs]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![1, 1, 1, 1]);
            let w_dims = module.values[rhs]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![1, 1, 1, 1]);
            let out_dims = module.values[res_val]
                .ty
                .as_tensor()
                .map(tensor_shape_dims)
                .unwrap_or_else(|| vec![1, 1, 1, 1]);
            if in_dims.len() == 4 && w_dims.len() == 4 && out_dims.len() == 4 {
                let (b_sz, ih, iw, ic) = (in_dims[0], in_dims[1], in_dims[2], in_dims[3]);
                let (kh, kw, w_ic, oc) = (w_dims[0], w_dims[1], w_dims[2], w_dims[3]);
                let (_, oh, ow, _) = (out_dims[0], out_dims[1], out_dims[2], out_dims[3]);
                let (sh, sw, ph, pw, dh, dw, groups) = conv2d_params(op);
                let g = groups.min(ic.max(1)).min(oc.max(1)).max(1);
                let ic_g = w_ic.max(1).min((ic / g).max(1));
                let oc_g = (oc / g).max(1);
                let src_idx = if g > 1 {
                    format!(
                        "((b * {ih} + iy as usize) * {iw} + ix as usize) * {ic} + grp * {ic_g} + ci"
                    )
                } else {
                    format!("((b * {ih} + iy as usize) * {iw} + ix as usize) * {ic} + ci")
                };
                let src = r_idx(module, plan, lhs, &src_idx, names, counter);
                let flt = r_idx(
                    module,
                    plan,
                    rhs,
                    &format!("((ky * {kw} + kx) * {w_ic} + ci) * {oc} + co"),
                    names,
                    counter,
                );
                let dst = r_idx(
                    module,
                    plan,
                    res_val,
                    &format!("((b * {oh} + oy) * {ow} + ox) * {oc} + co"),
                    names,
                    counter,
                );
                writeln!(out, "    for b in 0..{b_sz} {{")?;
                writeln!(out, "        for oy in 0..{oh} {{")?;
                writeln!(out, "            for ox in 0..{ow} {{")?;
                writeln!(out, "                for co in 0..{oc} {{")?;
                if g > 1 {
                    writeln!(out, "                    let grp = co / {oc_g};")?;
                }
                writeln!(out, "                    let mut acc = 0.0_f32;")?;
                writeln!(out, "                    for ky in 0..{kh} {{")?;
                writeln!(out, "                        for kx in 0..{kw} {{")?;
                writeln!(
                    out,
                    "                            let iy = (oy * {sh} + ky * {dh}) as isize - {ph};"
                )?;
                writeln!(
                    out,
                    "                            let ix = (ox * {sw} + kx * {dw}) as isize - {pw};"
                )?;
                writeln!(
                    out,
                    "                            if iy >= 0 && (iy as usize) < {ih} \
                     && ix >= 0 && (ix as usize) < {iw} {{"
                )?;
                let ci_lim = if g > 1 { ic_g } else { ic };
                writeln!(
                    out,
                    "                                for ci in 0..{ci_lim} \
                     {{ acc += {src} * {flt}; }}"
                )?;
                writeln!(out, "                            }}")?;
                writeln!(out, "                        }}")?;
                writeln!(out, "                    }}")?;
                writeln!(out, "                    {dst} = acc;")?;
                writeln!(out, "                }}")?;
                writeln!(out, "            }}")?;
                writeln!(out, "        }}")?;
                writeln!(out, "    }}")?;
            } else {
                let k_len = tensor_len(module, rhs).max(1);
                let in_len = tensor_len(module, lhs).max(1);
                let src = r_idx(module, plan, lhs, "i + k", names, counter);
                let flt = r_idx(module, plan, rhs, "k", names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    for i in 0..{res_len} {{")?;
                writeln!(out, "        let mut acc = 0.0_f32;")?;
                writeln!(
                    out,
                    "        for k in 0..{k_len} {{ \
                     if i + k < {in_len} {{ acc += {src} * {flt}; }} }}"
                )?;
                writeln!(out, "        {dst} = acc;")?;
                writeln!(out, "    }}")?;
            }
        }
        StableHloOp::CustomCall {
            call_target_name, ..
        } => {
            bail!("Unsupported custom_call `{call_target_name}` in Rust codegen");
        }
        StableHloOp::Other { op_name } => match op_name.as_str() {
            "reverse" if !op.operands.is_empty() => {
                let idx_expr = reverse_index_expr(module, op, op.operands[0], false);
                let src = r_idx(module, plan, op.operands[0], &idx_expr, names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    for i in 0..{res_len} {{ {dst} = {src}; }}")?;
            }
            "all_reduce" | "all_gather" | "reduce_scatter" | "collective_permute"
                if !op.operands.is_empty() =>
            {
                let src = r_bcast_idx(module, plan, op.operands[0], "i", res_len, names, counter);
                let dst = r_idx(module, plan, res_val, "i", names, counter);
                writeln!(out, "    for i in 0..{res_len} {{ {dst} = {src}; }}")?;
            }
            other => bail!("Unsupported operation `stablehlo.{other}` in Rust codegen"),
        },
        _ => bail!("Unsupported operation `{}` in Rust codegen", op.name),
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::codegen::{CodegenTarget, SimdIsa, TargetConfig, generate_code_with_config};
    use crate::ir::parse_mlir;

    #[test]
    fn test_simd_matmul_arena_emits_cast_const() {
        let mlir = r#"
module @simd_matmul_arena {
  func.func @forward(
    %a: tensor<13x17xf32>,
    %b: tensor<17x19xf32>,
    %bias: tensor<13x19xf32>
  ) -> tensor<13x19xf32> {
    %a1 = stablehlo.add %a, %a : tensor<13x17xf32>
    %b1 = stablehlo.add %b, %b : tensor<17x19xf32>
    %mm = stablehlo.dot_general %a1, %b1, contracting_dims = [1] x [0]
      : (tensor<13x17xf32>, tensor<17x19xf32>) -> tensor<13x19xf32>
    %out = stablehlo.add %mm, %bias : tensor<13x19xf32>
    func.return %out : tensor<13x19xf32>
  }
}
"#;
        let module = parse_mlir(mlir).expect("parse simd_matmul_arena");
        for cfg in [
            TargetConfig::cpu_tiled(8).with_simd_isa(SimdIsa::Avx2),
            TargetConfig::default().with_simd_isa(SimdIsa::Avx2),
        ] {
            let rust_code = generate_code_with_config(&module, CodegenTarget::Rust, &cfg)
                .expect("rust codegen");
            assert!(
                rust_code.contains(".cast_const()"),
                "expected .cast_const() in emitted Rust SIMD matmul code:\n{rust_code}"
            );
            assert!(
                !rust_code.contains("as *const f32"),
                "unexpected legacy `as *const f32` cast in emitted Rust code:\n{rust_code}"
            );
        }
    }
}
